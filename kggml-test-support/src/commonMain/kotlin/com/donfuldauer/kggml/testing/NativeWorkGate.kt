package com.donfuldauer.kggml.testing

import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.minusAssign
import kotlin.concurrent.atomics.plusAssign
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource

/**
 * The part of a fake native bridge that stands for the long-running inference call (`whisper_full`, `llama_decode`,
 * a diffusion sampling step): it counts the calls, measures how many run at the same time and, while [blocking] is
 * set, holds each call inside "native code" until its abort is requested, exactly like ggml polling its abort
 * callback. Used by [EngineLifecycleContract] and the engines' own cancellation tests.
 */
public class NativeWorkGate {
    private val blockingFlag = AtomicBoolean(false)
    private val holdRef = AtomicReference<NativeHold?>(null)
    private val enteredCount = AtomicInt(0)
    private val runningCount = AtomicInt(0)
    private val maxRunningCount = AtomicInt(0)

    /** While `true`, every call [run] receives spins until its `isAborted` predicate holds (10 s deadline). */
    public var blocking: Boolean
        get() = blockingFlag.load()
        set(value) = blockingFlag.store(value)

    /** When set, every call [run] receives first waits there, deaf to aborts, like a long uninterruptible native step. */
    public var hold: NativeHold?
        get() = holdRef.load()
        set(value) = holdRef.store(value)

    /** Calls that entered "native code" so far. */
    public val entered: Int get() = enteredCount.load()

    /** Calls currently inside "native code" (blocked or working). */
    public val running: Int get() = runningCount.load()

    /** Highest number of calls observed inside "native code" at the same time. */
    public val maxConcurrent: Int get() = maxRunningCount.load()

    /** Runs [work] as one native call; while [blocking], first waits until [isAborted] returns `true`. */
    public fun <T> run(isAborted: () -> Boolean, work: () -> T): T {
        val now = runningCount.addAndFetch(1)
        while (true) {
            val max = maxRunningCount.load()
            if (now <= max || maxRunningCount.compareAndSet(max, now)) break
        }
        enteredCount += 1
        try {
            hold?.hold()
            if (blocking) {
                val deadline = TimeSource.Monotonic.markNow() + BLOCK_DEADLINE
                while (!isAborted()) check(deadline.hasNotPassedNow()) { "blocked fake native call was never aborted" }
            }
            return work()
        } finally {
            runningCount -= 1
        }
    }

    private companion object {
        val BLOCK_DEADLINE = 10.seconds
    }
}
