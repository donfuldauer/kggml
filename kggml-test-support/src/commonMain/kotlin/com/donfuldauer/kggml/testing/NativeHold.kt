package com.donfuldauer.kggml.testing

import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource

/**
 * Holds an engine thread at one point of a fake native call (inside `clearAbort`, a state creation, a model load …)
 * until the test [release]s it, so a test can act (close the engine, cancel the caller) exactly while the engine is
 * there. [hold] gives up with an [IllegalStateException] after 10 s, so a test that never releases fails instead of
 * hanging.
 */
public class NativeHold {
    private val heldFlag = AtomicBoolean(false)
    private val released = AtomicBoolean(false)

    /** `true` once a thread has reached [hold]. */
    public val isHeld: Boolean get() = heldFlag.load()

    /** Called by the fake on the engine thread: marks the hold reached, then waits until [release]. */
    public fun hold() {
        heldFlag.store(true)
        val deadline = TimeSource.Monotonic.markNow() + HOLD_DEADLINE
        while (!released.load()) check(deadline.hasNotPassedNow()) { "held fake native call was never released" }
    }

    /** Lets the held thread (and every later [hold]) continue. */
    public fun release() {
        released.store(true)
    }

    private companion object {
        val HOLD_DEADLINE = 10.seconds
    }
}
