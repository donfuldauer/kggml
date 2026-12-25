package com.donfuldauer.kggml.testing

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceEngine
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.completeWith
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/**
 * The AGENTS.md rule 3 lifecycle every engine shares, checked once here against each engine's fake native bridge
 * (issue #154): one serial dispatcher per instance that `close()` shuts down without stranding work, idempotent
 * `close()` that frees every native handle once and rejects later calls, cancellation of the calling coroutine and
 * `abortActive*()` / `close()` aborting the running native call through `AbortGate`, independent instances, and
 * streams whose collector stops early or closes the engine.
 *
 * Each engine's `*EngineLifecycleTest` (`commonTest`, so it runs on the JVM, the iOS simulator and Android) subclasses
 * it and maps the hooks below onto its own API; engine-specific behaviour stays in the engine's own tests.
 *
 * @param E the engine under test.
 * @param B its fake native bridge.
 */
public abstract class EngineLifecycleContract<E : InferenceEngine, B : Any> {
    /** A fresh fake bridge whose inference runs succeed. */
    protected abstract fun newBridge(): B

    /** Opens an engine on [bridge] with a CPU configuration whose engine thread comes from [dispatcherFactory]. */
    protected abstract suspend fun open(bridge: B, dispatcherFactory: SerialDispatcherFactory): E

    /** Native handles of [bridge] (contexts, models, samplers, ...) that are still allocated. */
    protected abstract fun liveHandles(bridge: B): Int

    /** The gate [bridge] passes its long-running inference call through. */
    protected abstract fun gate(bridge: B): NativeWorkGate

    /** Runs one inference on [engine] to completion and checks that it succeeded. */
    protected abstract suspend fun infer(engine: E)

    /**
     * Runs one inference on [engine] and returns its failure: the exception it threw, or the one carried by a
     * streaming API's terminal error event; `null` on success.
     */
    protected abstract suspend fun inferFailure(engine: E): Throwable?

    /** The engine's `abortActive*()`: aborts the running inference and returns whether there was one. */
    protected abstract fun abortActive(engine: E): Boolean

    /** Calls that must throw [IllegalStateException] once [engine] is closed; at least [infer]. */
    protected open fun callsAfterClose(engine: E): List<suspend () -> Unit> = listOf { infer(engine) }

    /** A long streaming inference on [engine] (a `generate` flow), or `null` to skip the streaming tests. */
    protected open fun stream(engine: E): Flow<Any?>? = null

    /** Whether the slow collector of the streaming close test closes the engine when it receives [event]. */
    protected open fun closesAt(event: Any?): Boolean = true

    private suspend fun open(bridge: B): E = open(bridge, SerialDispatcherFactory.Default)

    @Test
    public fun closeIsIdempotentAndFreesEveryNativeHandleOnce(): Unit = runTest {
        val bridge = newBridge()
        val engine = open(bridge)
        infer(engine)
        assertTrue(liveHandles(bridge) > 0)
        assertFalse(engine.isClosed)
        engine.close()
        engine.close()
        assertTrue(engine.isClosed)
        // The fakes fail a double free or a use of a freed handle themselves.
        awaitCondition { liveHandles(bridge) == 0 }
    }

    @Test
    public fun closeAndAwaitReturnsOnlyOnceEveryNativeHandleIsFreed(): Unit = runTest {
        val factory = RecordingDispatcherFactory()
        val bridge = newBridge()
        val engine = open(bridge, factory)
        infer(engine)
        assertTrue(liveHandles(bridge) > 0)
        withContext(Dispatchers.Default) { engine.closeAndAwait() }
        // No polling: the native release has completed when closeAndAwait() returns (#240).
        assertEquals(0, liveHandles(bridge), "native handles still allocated after closeAndAwait()")
        assertTrue(engine.isClosed)
        assertTrue(factory.created.items.single().isClosed, "the engine thread was not shut down")
        // Idempotent, and also after a plain close().
        engine.close()
        withContext(Dispatchers.Default) { engine.closeAndAwait() }
        assertFailsWith<IllegalStateException> { infer(engine) }
    }

    @Test
    public fun closeAndAwaitDuringInferenceAbortsItAndWaitsForTheRelease(): Unit = runTest {
        val bridge = newBridge()
        gate(bridge).blocking = true
        val engine = open(bridge)
        val run = async(Dispatchers.Default) { inferFailure(engine) }
        awaitCondition { gate(bridge).running == 1 }
        val waiters = List(2) { async(Dispatchers.Default) { engine.closeAndAwait() } }
        waiters.awaitAll()
        assertEquals(0, liveHandles(bridge), "native handles still allocated after closeAndAwait()")
        assertEquals(0, gate(bridge).running, "the aborted call is still in native code")
        assertIs<InferenceCancelledException>(run.await())
    }

    @Test
    public fun callsAfterCloseFailWithIllegalStateException(): Unit = runTest {
        val bridge = newBridge()
        val engine = open(bridge)
        engine.close()
        callsAfterClose(engine).forEach { call -> assertFailsWith<IllegalStateException> { call() } }
        assertFalse(abortActive(engine), "nothing to abort on a closed engine")
        assertEquals(0, gate(bridge).entered)
    }

    @Test
    public fun eachInstanceOwnsOneSerialDispatcherThatCloseShutsDownWithoutStrandingWork(): Unit = runTest {
        val factory = RecordingDispatcherFactory()
        val bridges = List(2) { newBridge() }
        val (first, second) = bridges.map { open(it, factory) }
        val (firstThread, secondThread) = factory.created.items.also { assertEquals(2, it.size) }
        infer(first)
        first.close()
        awaitCondition { firstThread.isClosed }
        assertFalse(secondThread.isClosed, "closing one engine leaves the other's thread running")
        infer(second)
        second.close()
        awaitCondition { secondThread.isClosed && bridges.sumOf(::liveHandles) == 0 }
        assertEquals(0, firstThread.lateDispatches + secondThread.lateDispatches, "work dispatched to a closed thread")
    }

    @Test
    public fun callsOnOneInstanceAreSerialized(): Unit = runTest {
        val bridge = newBridge()
        val engine = open(bridge)
        List(CONCURRENT_CALLS) { async(Dispatchers.Default) { infer(engine) } }.awaitAll()
        assertTrue(gate(bridge).entered >= CONCURRENT_CALLS, "every call reached native code")
        assertEquals(1, gate(bridge).maxConcurrent, "native calls of one engine overlapped")
        engine.close()
    }

    @Test
    public fun independentInstancesRunConcurrentlyAndCloseIndependently(): Unit = runTest {
        val bridges = List(INSTANCES) { newBridge() }
        val gates = bridges.map(::gate)
        val engines = bridges.map { open(it) }
        gates.forEach { it.blocking = true }
        val runs = engines.map { engine -> async(Dispatchers.Default) { inferFailure(engine) } }
        // All of them are inside native code at the same time: no lock or thread is shared between engines.
        awaitCondition { gates.all { it.running == 1 } }
        engines.forEach { assertTrue(abortActive(it)) }
        runs.awaitAll().forEach { assertIs<InferenceCancelledException>(it) }

        gates.forEach { it.blocking = false }
        engines[0].close()
        infer(engines[1])
        engines.drop(1).forEach { it.close() }
        awaitCondition { bridges.sumOf(::liveHandles) == 0 }
    }

    @Test
    public fun cancellingTheCallerAbortsTheNativeCallAndKeepsTheEngineUsable(): Unit = runTest {
        val bridge = newBridge()
        val gate = gate(bridge)
        val engine = open(bridge)
        gate.blocking = true
        val result = async(Dispatchers.Default) { infer(engine) }
        awaitCondition { gate.running == 1 }
        result.cancel()
        assertFailsWith<CancellationException> { result.await() }
        awaitCondition { gate.running == 0 }

        // The latched abort is cleared before the next call.
        gate.blocking = false
        infer(engine)
        engine.close()
    }

    @Test
    public fun alreadyCancelledCallerNeverStartsNativeWork(): Unit = runTest {
        val bridge = newBridge()
        val engine = open(bridge)
        val job = launch(Dispatchers.Default, start = CoroutineStart.LAZY) { infer(engine) }
        job.cancel()
        job.join()
        assertEquals(0, gate(bridge).entered)
        engine.close()
    }

    @Test
    public fun abortActiveFailsTheRunningCallOnly(): Unit = runTest {
        val bridge = newBridge()
        val gate = gate(bridge)
        val engine = open(bridge)
        assertFalse(abortActive(engine), "nothing to abort while idle")
        gate.blocking = true
        val run = async(Dispatchers.Default) { inferFailure(engine) }
        awaitCondition { gate.running == 1 }
        assertTrue(abortActive(engine))
        assertIs<InferenceCancelledException>(run.await())

        gate.blocking = false
        assertNull(inferFailure(engine), "the next call is not aborted")
        engine.close()
    }

    @Test
    public fun closeDuringInferenceAbortsItAndFreesAfterwards(): Unit = runTest {
        val bridge = newBridge()
        gate(bridge).blocking = true
        val engine = open(bridge)
        val run = async(Dispatchers.Default) { inferFailure(engine) }
        awaitCondition { gate(bridge).running == 1 }
        engine.close()
        val e = assertIs<InferenceCancelledException>(run.await())
        assertTrue(e.message.orEmpty().contains("closed"), e.message)
        awaitCondition { liveHandles(bridge) == 0 }
    }

    /** #534: `close()` never waits for the engine thread, however long the native call there takes to notice the abort. */
    @Test
    public fun closeReturnsWhileANativeCallIsStillRunning(): Unit = runTest(timeout = CLOSE_TEST_TIMEOUT) {
        val bridge = newBridge()
        val gate = gate(bridge)
        val hold = NativeHold()
        val engine = open(bridge)
        gate.blocking = true
        gate.hold = hold
        val run = async(Dispatchers.Default) { inferFailure(engine) }
        awaitCondition { hold.isHeld }
        val closer = async(Dispatchers.Default) { engine.close() }
        try {
            awaitCondition(CLOSE_DEADLINE) { closer.isCompleted }
            assertEquals(1, gate.running, "close() returned only after the native call")
            assertTrue(liveHandles(bridge) > 0, "native memory freed under a running native call")
        } finally {
            hold.release()
        }
        assertIs<InferenceCancelledException>(run.await())
        engine.closeAndAwait()
        assertEquals(0, liveHandles(bridge))
    }

    /**
     * #534: an unconfined coroutine goes on in the engine thread after an engine call, so `close()` there must not
     * wait for that thread. Launched outside the test's scope: a deadlock fails the wait instead of hanging the test.
     */
    @Test
    public fun closeOnTheEngineThreadReturnsAndFreesEveryNativeHandle(): Unit = runTest(timeout = CLOSE_TEST_TIMEOUT) {
        val bridge = newBridge()
        val engine = open(bridge)
        val closed = CompletableDeferred<Unit>()
        val _ = CoroutineScope(Dispatchers.Unconfined).launch {
            val _ = closed.completeWith(
                runCatching {
                    infer(engine)
                    engine.close()
                },
            )
        }
        awaitCondition(CLOSE_DEADLINE) { closed.isCompleted }
        closed.await()
        awaitCondition(CLOSE_DEADLINE) { liveHandles(bridge) == 0 }
        engine.closeAndAwait()
    }

    @Test
    public fun callsQueuedBehindARunningInferenceFailOnceTheEngineCloses(): Unit = runTest {
        val bridge = newBridge()
        gate(bridge).blocking = true
        val engine = open(bridge)
        val running = async(Dispatchers.Default) { inferFailure(engine) }
        awaitCondition { gate(bridge).running == 1 }
        val queued = async(Dispatchers.Default) { runCatching { inferFailure(engine) }.fold({ it }, { it }) }
        delay(QUEUE_SETTLE_MS)
        engine.close()
        assertIs<InferenceCancelledException>(running.await())
        assertIs<IllegalStateException>(queued.await())
        assertEquals(1, gate(bridge).entered, "the queued call never reached native code")
        awaitCondition { liveHandles(bridge) == 0 }
    }

    @Test
    public fun firstStreamedEventCancelsTheProducerWithoutLeaking(): Unit = runTest {
        val bridge = newBridge()
        val engine = open(bridge)
        infer(engine)
        val idle = liveHandles(bridge)
        val stream = stream(engine) ?: return@runTest engine.close()
        // first() cancels the producer as soon as one event arrived, typically while it is suspended in send().
        withContext(Dispatchers.Default) { stream.first() }
        awaitCondition { liveHandles(bridge) == idle && gate(bridge).running == 0 }
        infer(engine)
        engine.close()
    }

    @Test
    public fun closeFromASlowCollectorNeverStrandsTheStreamOnTheClosedEngineThread(): Unit = runTest {
        val factory = RecordingDispatcherFactory()
        val bridge = newBridge()
        val engine = open(bridge, factory)
        val stream = stream(engine) ?: return@runTest engine.close()
        // Rendezvous: the producer is suspended in send() on the engine thread whenever the collector holds an event.
        withContext(Dispatchers.Default) {
            stream.buffer(Channel.RENDEZVOUS).onEach { if (closesAt(it) && !engine.isClosed) engine.close() }.collect()
        }
        val thread = factory.created.items.single()
        awaitCondition { liveHandles(bridge) == 0 && thread.isClosed }
        assertEquals(0, thread.lateDispatches, "the engine thread was shut down under a suspended stream")
        assertFailsWith<IllegalStateException> { infer(engine) }
    }

    private companion object {
        const val CONCURRENT_CALLS = 8
        const val INSTANCES = 3
        const val QUEUE_SETTLE_MS = 50L

        /** Shorter than [NativeHold]'s own deadline, so a `close()` that waits for the held call is caught. */
        val CLOSE_DEADLINE = 5.seconds
        val CLOSE_TEST_TIMEOUT = 30.seconds
    }
}
