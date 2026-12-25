package com.donfuldauer.kggml.core

import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.coroutines.ContinuationInterceptor
import kotlin.coroutines.CoroutineContext
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotSame
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.Runnable
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.yield

/** Deterministic stand-in for a dedicated thread: forwards to the test scheduler and records lifecycle. */
private class FakeSerialDispatcher(private val delegate: CoroutineDispatcher) : CoroutineDispatcher(), AutoCloseable {
    var closeCount = 0
    val isClosed: Boolean get() = closeCount > 0

    override fun dispatch(context: CoroutineContext, block: Runnable) {
        check(!isClosed) { "dispatch after close" }
        delegate.dispatch(context, block)
    }

    override fun close() {
        closeCount++
    }
}

/** Holds dispatched tasks until [drain] is called, so tests can observe queue order. */
private class QueueDispatcher : CoroutineDispatcher(), AutoCloseable {
    private val queue = ArrayDeque<Runnable>()
    var isClosed = false
        private set
    val size: Int get() = queue.size

    override fun dispatch(context: CoroutineContext, block: Runnable) {
        check(!isClosed) { "dispatch after close" }
        queue.addLast(block)
    }

    override fun close() {
        isClosed = true
    }

    fun drain() {
        while (queue.isNotEmpty()) queue.removeFirst().run()
    }
}

/** Rejects every dispatch (like a shut-down executor), counting the attempts. */
private open class RejectingDispatcher(private val rejection: Throwable) : CoroutineDispatcher() {
    var dispatchCount = 0
        private set

    override fun dispatch(context: CoroutineContext, block: Runnable) {
        dispatchCount++
        throw rejection
    }
}

/** A [RejectingDispatcher] the executor owns and must close. */
private class CloseableRejectingDispatcher(rejection: Throwable) : RejectingDispatcher(rejection), AutoCloseable {
    var closeCount = 0
        private set

    override fun close() {
        closeCount++
    }
}

/**
 * Simulates JVM's `ExecutorCoroutineDispatcherImpl` rejection: once closed, [dispatch] cancels the
 * dispatched child context and forwards [block] to [delegate] so the cancelled continuation resumes
 * without invoking the user block.
 */
private class CancellingAfterCloseDispatcher(
    private val delegate: CoroutineDispatcher,
    private val onFirstDispatch: () -> Unit = {},
) : CoroutineDispatcher(), AutoCloseable {
    private var firstDispatch = true
    var isClosed = false
        private set

    override fun dispatch(context: CoroutineContext, block: Runnable) {
        if (firstDispatch) {
            firstDispatch = false
            onFirstDispatch()
        }
        if (isClosed) {
            context.cancel(CancellationException("The task was rejected"))
        }
        delegate.dispatch(context, block)
    }

    override fun close() {
        isClosed = true
    }
}

private class FakeFactory(private val scope: TestScope) : SerialDispatcherFactory {
    val created = mutableListOf<Pair<String, FakeSerialDispatcher>>()

    override fun create(name: String): CoroutineDispatcher =
        FakeSerialDispatcher(StandardTestDispatcher(scope.testScheduler)).also { created += name to it }
}

class SerialExecutorTest {

    @Test
    fun factoryReceivesNameAndExecutorRunsOnItsDispatcher() = runTest {
        val factory = FakeFactory(this)
        val executor = SerialExecutor("kggml-test-1", factory)
        assertEquals("kggml-test-1", factory.created.single().first)
        assertSame(factory.created.single().second, executor.dispatcher)

        val interceptor = executor.execute { coroutineContext[ContinuationInterceptor] }
        assertSame(executor.dispatcher, interceptor)
    }

    @Test
    fun executeReturnsValueAndPropagatesExceptions() = runTest {
        val executor = SerialExecutor("x", FakeFactory(this))
        assertEquals(42, executor.execute { 42 })
        val e = assertFailsWith<InvalidInputException> { executor.execute { throw InvalidInputException("bad") } }
        assertEquals("bad", e.message)
        // The executor remains usable after a failed block.
        assertEquals("ok", executor.execute { "ok" })
    }

    @Test
    fun blocksRunInInvocationOrderAndExclusivelyEvenWhenSuspending() = runTest {
        val executor = SerialExecutor("x", FakeFactory(this))
        val log = mutableListOf<String>()
        var active = 0
        var maxActive = 0
        repeat(10) { i ->
            launch {
                executor.execute {
                    active++
                    maxActive = maxOf(maxActive, active)
                    log += "start$i"
                    // Earlier blocks suspend more often: without block-level exclusion, later blocks would
                    // interleave with and overtake them on the shared dispatcher.
                    repeat(10 - i) { yield() }
                    log += "end$i"
                    active--
                }
            }
        }
        advanceUntilIdle()
        assertEquals(1, maxActive)
        assertEquals((0 until 10).flatMap { listOf("start$it", "end$it") }, log)
    }

    @Test
    fun executeAfterCloseFails() = runTest {
        val executor = SerialExecutor("closed-exec", FakeFactory(this))
        assertFalse(executor.isClosed)
        executor.close()
        assertTrue(executor.isClosed)
        val e = assertFailsWith<IllegalStateException> { executor.execute { 1 } }
        assertTrue(e.message!!.contains("closed-exec"))
    }

    @Test
    fun releaseRunsOnDispatcherAfterQueuedWork() = runTest {
        val queue = QueueDispatcher()
        val executor = SerialExecutor("x") { queue }
        val log = mutableListOf<String>()
        launch { executor.execute { log += "work" } }
        runCurrent() // `work` is now queued on the executor's dispatcher but has not run yet.
        assertEquals(1, queue.size)

        executor.close { log += "release" }
        assertTrue(queue.isClosed)
        assertEquals(2, queue.size)
        queue.drain()
        advanceUntilIdle()
        assertEquals(listOf("work", "release"), log)
    }

    @Test
    fun awaitReleasedSuspendsUntilTheReleaseStepHasRun() = runTest {
        val queue = QueueDispatcher()
        val executor = SerialExecutor("x") { queue }
        val log = mutableListOf<String>()
        launch { executor.execute { log += "work" } }
        runCurrent()
        val waiter = async { executor.awaitReleased().also { log += "awaited" } }
        runCurrent()
        assertFalse(waiter.isCompleted, "nothing to wait for before close")

        executor.close { log += "release" }
        runCurrent()
        assertFalse(executor.isReleased)
        assertFalse(waiter.isCompleted, "close() returned but the release step has not run yet")

        queue.drain()
        advanceUntilIdle()
        assertTrue(executor.isReleased)
        assertEquals(listOf("work", "release", "awaited"), log)
        executor.awaitReleased() // already released: returns at once
    }

    @Test
    fun awaitReleasedReturnsAfterAThrowingReleaseStep() = runTest {
        val executor = SerialExecutor("x", FakeFactory(this))
        executor.close { throw IllegalStateException("boom") }
        executor.awaitReleased()
        assertTrue(executor.isReleased)
    }

    @Test
    fun awaitReleasedFailsWhenTheReleaseStepCouldNotBeScheduled() = runTest {
        val rejection = IllegalStateException("rejected")
        val executor = SerialExecutor("rejecting") { CloseableRejectingDispatcher(rejection) }
        assertSame(rejection, assertFailsWith<IllegalStateException> { executor.close() })
        assertTrue(executor.isReleased)
        val e = assertFailsWith<IllegalStateException> { executor.awaitReleased() }
        assertTrue(e.message!!.contains("could not schedule its release step"), e.message)
    }

    @Test
    fun awaitReleasedOnTheDefaultFactoryWaitsForTheEngineThread() = runTest {
        val executor = SerialExecutor("kggml-await-test")
        var released = false
        withContext(Dispatchers.Default) {
            executor.close {
                // A release step that takes a while, like freeing a large model.
                val start = TimeSource.Monotonic.markNow()
                var spins = 0L
                while (start.elapsedNow() < 50.milliseconds) spins++
                released = spins >= 0
            }
            executor.awaitReleased()
        }
        assertTrue(released)
    }

    /** Real threads: on Kotlin/Native a dedicated thread's own `close()` would wait for the running block (#534). */
    @Test
    fun closeFromAnotherThreadReturnsWhileABlockIsRunning() = runTest(timeout = 15.seconds) {
        val executor = SerialExecutor("kggml-close-busy")
        val running = AtomicBoolean(false)
        val finish = AtomicBoolean(false)
        val released = AtomicBoolean(false)
        withContext(Dispatchers.Default) {
            val block = async {
                executor.execute {
                    running.store(true)
                    val start = TimeSource.Monotonic.markNow()
                    // Gives up by itself, so a close() that waits for it fails the test instead of hanging it.
                    while (!finish.load() && start.elapsedNow() < 5.seconds) continue
                    finish.load()
                }
            }
            withTimeout(5.seconds) { while (!running.load()) delay(1) }
            executor.close { released.store(true) }
            assertFalse(released.load(), "released under a running block")
            finish.store(true)
            assertTrue(block.await(), "close() waited for the running block")
            executor.awaitReleased()
        }
        assertTrue(released.load())
    }

    /** Outside the test's own scope, so a deadlocked engine thread fails the wait below instead of hanging the test. */
    @Test
    fun closeOnTheExecutorsOwnThreadReturnsAndReleasesAfterTheBlock() = runTest(timeout = 15.seconds) {
        val executor = SerialExecutor("kggml-close-self")
        val releasedInside = CompletableDeferred<Boolean>()
        val released = AtomicBoolean(false)
        val _ = CoroutineScope(Dispatchers.Default).launch {
            executor.execute {
                executor.close { released.store(true) }
                val _ = releasedInside.complete(released.load())
            }
        }
        withContext(Dispatchers.Default) {
            assertFalse(withTimeout(5.seconds) { releasedInside.await() }, "released under the block that closed it")
            withTimeout(5.seconds) { executor.awaitReleased() }
        }
        assertTrue(released.load())
    }

    /** How an app gets there: an unconfined coroutine goes on in the engine's thread after an engine call. */
    @Test
    fun closeFromAnUnconfinedCoroutineAfterExecuteReturns() = runTest(timeout = 15.seconds) {
        val executor = SerialExecutor("kggml-close-unconfined")
        val closed = CompletableDeferred<Unit>()
        val _ = CoroutineScope(Dispatchers.Unconfined).launch {
            executor.execute { }
            executor.close()
            val _ = closed.complete(Unit)
        }
        withContext(Dispatchers.Default) {
            withTimeout(5.seconds) { closed.await() }
            withTimeout(5.seconds) { executor.awaitReleased() }
        }
    }

    @Test
    fun closeIsIdempotent() = runTest {
        val factory = FakeFactory(this)
        val executor = SerialExecutor("x", factory)
        var releases = 0
        executor.close { releases++ }
        executor.close { releases++ }
        executor.close()
        advanceUntilIdle()
        assertEquals(1, releases)
        assertEquals(1, factory.created.single().second.closeCount)
    }

    @Test
    fun throwingReleaseIsContainedAndDispatcherStillClosed() = runTest {
        val factory = FakeFactory(this)
        val executor = SerialExecutor("x", factory)
        executor.close { throw IllegalStateException("boom") }
        advanceUntilIdle()
        assertTrue(executor.isClosed)
        assertTrue(factory.created.single().second.isClosed)
    }

    @Test
    fun dispatchFailureDuringClosePropagatesButTheDispatcherIsStillClosed() = runTest {
        val rejection = IllegalStateException("dispatcher rejected the release step")
        val dispatcher = CloseableRejectingDispatcher(rejection)
        val executor = SerialExecutor("rejecting") { dispatcher }
        var released = false

        val e = assertFailsWith<IllegalStateException> { executor.close { released = true } }

        assertSame(rejection, e)
        assertEquals(1, dispatcher.closeCount, "the dispatcher must be shut down even if scheduling release fails")
        assertFalse(released)
        assertTrue(executor.isClosed)
        executor.close() // idempotent: no second dispatch or shutdown attempt
        assertEquals(1, dispatcher.dispatchCount)
        assertEquals(1, dispatcher.closeCount)
        assertFailsWith<IllegalStateException> { executor.execute { } }
    }

    @Test
    fun dispatchFailureDuringCloseOfANonCloseableDispatcherPropagates() = runTest {
        val rejection = IllegalStateException("rejected")
        val dispatcher = RejectingDispatcher(rejection)
        val executor = SerialExecutor("rejecting") { dispatcher }
        assertSame(rejection, assertFailsWith<IllegalStateException> { executor.close() })
        assertTrue(executor.isClosed)
        assertEquals(1, dispatcher.dispatchCount)
    }

    @Test
    fun nonCloseableDispatcherIsAccepted() = runTest {
        val executor = SerialExecutor("x") { StandardTestDispatcher(testScheduler) }
        assertEquals(3, executor.execute { 3 })
        executor.close()
        assertTrue(executor.isClosed)
    }

    @Test
    fun defaultFactoryGivesEachExecutorItsOwnDispatcherAndSerializesCrossThreadCallers() = runTest {
        val first = SerialExecutor("kggml-serial-a")
        val second = SerialExecutor("kggml-serial-b")
        try {
            assertNotSame(first.dispatcher, second.dispatcher)
            var counter = 0 // Deliberately non-atomic: only safe if access is serialized.
            withContext(Dispatchers.Default) {
                (1..200).map {
                    async {
                        first.execute {
                            val read = counter
                            yield()
                            counter = read + 1
                        }
                    }
                }.awaitAll()
            }
            assertEquals(200, counter)
            assertEquals("b", second.execute { "b" })
        } finally {
            first.close()
            second.close()
        }
        assertFailsWith<IllegalStateException> { first.execute { } }
    }

    @Test
    fun closeRacingWithDispatchMapsRejectionToIllegalStateAndKeepsCallerActive() = runTest {
        lateinit var executor: SerialExecutor
        val dispatcher = CancellingAfterCloseDispatcher(StandardTestDispatcher(testScheduler)) {
            executor.close()
        }
        executor = SerialExecutor("racing-close") { dispatcher }
        var blockRan = false

        val e = assertFailsWith<IllegalStateException> {
            executor.execute { blockRan = true }
        }

        assertTrue(e.message!!.contains("racing-close"))
        assertFalse(blockRan)
        assertTrue(coroutineContext.isActive)
    }

    @Test
    fun cancellationInsideStartedBlockAfterCloseRemainsCancellationException() = runTest {
        val executor = SerialExecutor("started-cancel", FakeFactory(this))
        val e = assertFailsWith<CancellationException> {
            executor.execute {
                executor.close()
                throw CancellationException("block cancelled")
            }
        }

        assertEquals("block cancelled", e.message)
        assertTrue(coroutineContext.isActive)
    }

    @Test
    fun callerCancellationWinsOverConcurrentCloseDuringDispatch() = runTest {
        lateinit var executor: SerialExecutor
        lateinit var callerJob: Job
        val dispatcher = CancellingAfterCloseDispatcher(StandardTestDispatcher(testScheduler)) {
            callerJob.cancel(CancellationException("caller cancelled"))
            executor.close()
        }
        executor = SerialExecutor("caller-cancel") { dispatcher }
        var caught: Throwable? = null

        callerJob = launch {
            try {
                executor.execute { }
            } catch (e: Throwable) {
                caught = e
                throw e
            }
        }
        advanceUntilIdle()

        assertIs<CancellationException>(caught)
    }
}
