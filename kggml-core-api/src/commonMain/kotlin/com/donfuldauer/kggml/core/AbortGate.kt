package com.donfuldauer.kggml.core

import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicReference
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
 * A cancellation handler belongs to one call and may still be about to fire when that call has returned and the next
 * one has armed the gate (disposing a handler does not wait for one that is already running). It therefore fires with
 * the [Arming] its call got from [arm], which does nothing once that arming is over.
 *
 * Shared by the Kggml engine modules; not part of the public API ([InternalKggmlApi]).
 */
@InternalKggmlApi
public class AbortGate {
    private val armed = AtomicReference<Arming?>(null)
    private val firing = AtomicInt(0)

    /** `true` between [arm] and [disarm], i.e. while a native inference may be running on the armed handle. */
    public val isArmed: Boolean
        get() = armed.load() != null

    /**
     * Arms the gate with the native context [handle] of the inference about to start.
     *
     * @return this arming, which lets the inference's own cancellation handler [fire] at nothing but that inference.
     * @throws IllegalArgumentException if [handle] is `0L` (the null handle).
     */
    public fun arm(handle: Long): Arming {
        require(handle != 0L) { "cannot arm with a null handle" }
        return Arming(handle).also { armed.store(it) }
    }

    /**
     * Runs [abort] with the armed handle; returns `false` (doing nothing) when no native inference is running.
     * Exceptions thrown by [abort] propagate to the caller and leave the gate consistent.
     */
    public fun fire(abort: (Long) -> Unit): Boolean = fireIf({ true }, abort)

    /**
     * Like [fire], but only while the gate is still armed by [arming]: returns `false` (doing nothing) once that
     * inference has [disarm]ed the gate, also when a later one has armed it again, on whatever handle.
     */
    @IgnorableReturnValue
    public fun fire(arming: Arming, abort: (Long) -> Unit): Boolean = fireIf({ it === arming }, abort)

    private inline fun fireIf(matches: (Arming) -> Boolean, abort: (Long) -> Unit): Boolean {
        firing += 1
        try {
            // Read after the increment: from here on disarm() waits, so the arming seen here cannot end before abort
            // has returned.
            val current = armed.load()
            if (current == null || !matches(current)) return false
            abort(current.handle)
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
        armed.store(null)
        // A fire() that incremented before the store may still hold the old handle: wait for it to leave.
        // The critical section is a single atomic store in native code: spin with a hint, then yield, so a preempted
        // firing thread gets the CPU back.
        spinWaitUntil { firing.load() == 0 }
    }

    /** One [arm] of the gate, compared by identity. */
    @InternalKggmlApi
    public class Arming internal constructor(internal val handle: Long)
}
