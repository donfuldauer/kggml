package com.donfuldauer.kggml.testing

import com.donfuldauer.kggml.core.SerialDispatcherFactory
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.plusAssign
import kotlin.coroutines.CoroutineContext
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Runnable
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/**
 * Polls [condition] in real time until it holds (fails after [timeout]). Engines run on real dedicated threads, so
 * tests inside `runTest` must wait on the wall clock, not on virtual time.
 */
public suspend fun awaitCondition(timeout: Duration = 10.seconds, condition: () -> Boolean) {
    withContext(Dispatchers.Default) {
        withTimeout(timeout) { while (!condition()) delay(1) }
    }
}

/**
 * Single-threaded dispatcher that, like Kotlin/Native's `newSingleThreadContext`, cannot run anything once closed:
 * every dispatch after [close] is recorded in [lateDispatches] (and still executed elsewhere so the test cannot hang).
 */
public class NativeLikeDispatcher : CoroutineDispatcher(), AutoCloseable {
    private val delegate = Dispatchers.Default.limitedParallelism(1)
    private val closedFlag = AtomicInt(0)
    private val late = AtomicInt(0)

    /** Whether the owning engine closed this dispatcher. */
    public val isClosed: Boolean get() = closedFlag.load() != 0

    /** Tasks dispatched after [close]: work the engine stranded on its shut-down thread. */
    public val lateDispatches: Int get() = late.load()

    override fun dispatch(context: CoroutineContext, block: Runnable) {
        if (isClosed) late += 1
        delegate.dispatch(context, block)
    }

    override fun close() {
        closedFlag.store(1)
    }
}

/** [SerialDispatcherFactory] creating a [NativeLikeDispatcher] per engine and recording each in [created]. */
public class RecordingDispatcherFactory : SerialDispatcherFactory {
    /** Every dispatcher created so far, in creation order. */
    public val created: ConcurrentLog<NativeLikeDispatcher> = ConcurrentLog()

    override fun create(name: String): CoroutineDispatcher = NativeLikeDispatcher().also(created::add)
}
