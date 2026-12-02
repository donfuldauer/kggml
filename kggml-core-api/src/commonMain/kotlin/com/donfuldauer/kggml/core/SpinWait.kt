package com.donfuldauer.kggml.core

/**
 * Tells the CPU (or the scheduler) that the calling thread is in a spin-wait loop. Call it once per iteration of a
 * loop that waits for another thread to update shared state.
 */
internal expect fun spinWaitHint()

/** Yields the calling thread's time slice to another runnable thread. */
internal expect fun yieldThread()

/** Number of hinted busy iterations before [spinWaitUntil] starts yielding the thread on every iteration. */
internal const val SPIN_ITERATIONS_BEFORE_YIELD: Int = 100

/**
 * Waits on the calling thread until [done] returns `true`: about [SPIN_ITERATIONS_BEFORE_YIELD] iterations with a
 * [spinWaitHint], then a [yieldThread] on every iteration, so a preempted peer gets the CPU back instead of the
 * waiter burning a whole scheduler quantum. Only for waits that are expected to be very short.
 */
internal inline fun spinWaitUntil(done: () -> Boolean) {
    var spins = 0
    while (!done()) {
        if (spins < SPIN_ITERATIONS_BEFORE_YIELD) {
            spins++
            spinWaitHint()
        } else {
            yieldThread()
        }
    }
}
