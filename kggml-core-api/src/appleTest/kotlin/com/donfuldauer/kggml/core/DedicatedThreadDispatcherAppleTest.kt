@file:OptIn(ExperimentalNativeApi::class, ExperimentalStdlibApi::class, ObsoleteWorkersApi::class)

package com.donfuldauer.kggml.core

import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.experimental.ExperimentalNativeApi
import kotlin.native.concurrent.ObsoleteWorkersApi
import kotlin.native.concurrent.Worker
import kotlin.test.Test
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.coroutines.DelicateCoroutinesApi
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Runnable
import kotlinx.coroutines.delay
import kotlinx.coroutines.newSingleThreadContext
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import platform.posix.usleep

/** The Kotlin/Native side of [SerialExecutor]'s dedicated thread (#534). */
class DedicatedThreadDispatcherAppleTest {
    private fun liveThreads(name: String): Int = Worker.activeWorkers.count { nameIfLive(it)?.startsWith(name) == true }

    /** `null` when [worker] ended after `activeWorkers` listed it: `Worker.name` then throws (#572). */
    private fun nameIfLive(worker: Worker): String? = try {
        worker.name
    } catch (_: IllegalStateException) {
        null
    }

    private suspend fun awaitThreads(name: String, count: Int) {
        withContext(Dispatchers.Default) { withTimeout(5.seconds) { while (liveThreads(name) != count) delay(1) } }
    }

    /**
     * Why the wrapper exists: closing kotlinx.coroutines' own dispatcher waits for the running task. If this fails
     * after a kotlinx.coroutines update, the wrapper may no longer be needed.
     */
    @OptIn(DelicateCoroutinesApi::class)
    @Test
    fun closingAPlainSingleThreadContextWaitsForItsRunningTask() = runTest(timeout = 15.seconds) {
        val plain = newSingleThreadContext("kggml-plain-close")
        val finished = AtomicBoolean(false)
        plain.dispatch(
            EmptyCoroutineContext,
            Runnable {
                val _ = usleep(TASK_MICROS)
                finished.store(true)
            },
        )
        plain.close()
        assertTrue(finished.load(), "close() returned while the task was still running")
    }

    @Test
    fun closeReturnsAtOnceAndTheThreadStillEnds() = runTest(timeout = 15.seconds) {
        val name = "kggml-ends-after-close"
        val dispatcher = newDedicatedThreadDispatcher(name)
        val finished = AtomicBoolean(false)
        dispatcher.dispatch(
            EmptyCoroutineContext,
            Runnable {
                val _ = usleep(TASK_MICROS)
                finished.store(true)
            },
        )
        awaitThreads(name, 1)
        val start = TimeSource.Monotonic.markNow()
        (dispatcher as AutoCloseable).close()
        val elapsed = start.elapsedNow()
        assertTrue(elapsed < (TASK_MICROS / 2_000u).toInt().milliseconds, "close() took $elapsed")
        dispatcher.close() // idempotent
        assertFailsWith<IllegalStateException> { dispatcher.dispatch(EmptyCoroutineContext, Runnable { }) }
        awaitThreads(name, 0)
        assertTrue(finished.load(), "the thread ended before its queued work")
    }

    @Test
    fun closeOnItsOwnThreadEndsTheThread() = runTest(timeout = 15.seconds) {
        val name = "kggml-ends-after-self-close"
        val dispatcher = newDedicatedThreadDispatcher(name)
        val returned = AtomicBoolean(false)
        dispatcher.dispatch(
            EmptyCoroutineContext,
            Runnable {
                (dispatcher as AutoCloseable).close()
                returned.store(true)
            },
        )
        withContext(Dispatchers.Default) { withTimeout(5.seconds) { while (!returned.load()) delay(1) } }
        awaitThreads(name, 0)
    }

    private companion object {
        /** How long the running task takes: far longer than `close()` may, and below the 1 s `usleep` accepts. */
        const val TASK_MICROS = 900_000u
    }
}
