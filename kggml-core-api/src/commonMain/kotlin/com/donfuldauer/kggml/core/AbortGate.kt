package com.donfuldauer.kggml.core

import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicLong
import kotlin.concurrent.atomics.minusAssign
import kotlin.concurrent.atomics.plusAssign

/**
 * Hands the native context of the running native inference to cancellation handlers on other threads without
 * ever letting them touch a context that has been freed.
 *
 * The engine [arm]s the gate with the context handle right before the blocking native call and [disarm]s it right
 * after. A coroutine cancellation handler (running on the cancelling thread) calls [fire], which invokes the
 * abort action only while armed. [disarm] waits until every [fire] that may still observe the handle has left,
 * so once it returns the handle can be reused or freed safely. The engines' abort actions
 * (`kggml_<engine>_request_abort`) are lock-free atomic stores, so that wait is a few instructions at most.
 *
 * Shared by the Kggml engine modules; not part of the public API ([InternalKggmlApi]).
 */
@InternalKggmlApi
public class AbortGate {
    private val armedHandle = AtomicLong(NONE)
    private val firing = AtomicInt(0)

    /** `true` between [arm] and [disarm], i.e. while a native inference may be running on the armed handle. */
    public val isArmed: Boolean
        get() = armedHandle.load() != NONE

    /**
     * Arms the gate with the native context [handle] of the inference about to start.
     *
     * @throws IllegalArgumentException if [handle] is `0L` (the null handle).
     */
    public fun arm(handle: Long) {
        require(handle != NONE) { "cannot arm with a null handle" }
        armedHandle.store(handle)
    }

    /**
     * Runs [abort] with the armed handle; returns `false` (doing nothing) when no native inference is running.
     * Exceptions thrown by [abort] propagate to the caller and leave the gate consistent.
     */
    public fun fire(abort: (Long) -> Unit): Boolean {
        firing += 1
        try {
            val handle = armedHandle.load()
            if (handle == NONE) return false
            abort(handle)
            return true
        } finally {
            firing -= 1
        }
    }

    /**
     * Disarms the gate. Returns only after every concurrent [fire] that may still hold the previously armed handle
     * has left, so the caller can then reuse or free that handle.
     */
    public fun disarm() {
        armedHandle.store(NONE)
        // A fire() that incremented before the store may still hold the old handle: wait for it to leave.
        // The critical section is a single atomic store in native code: spin with a hint, then yield, so a preempted
        // firing thread gets the CPU back.
        spinWaitUntil { firing.load() == 0 }
    }

    private companion object {
        const val NONE: Long = 0L
    }
}
