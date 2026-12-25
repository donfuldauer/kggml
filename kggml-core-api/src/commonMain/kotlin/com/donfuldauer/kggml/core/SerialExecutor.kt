package com.donfuldauer.kggml.core

import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.coroutines.EmptyCoroutineContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Runnable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Creates the dedicated dispatcher backing a [SerialExecutor].
 *
 * Production code uses [Default], which spawns one dedicated OS thread per executor. Tests may supply a
 * deterministic fake (e.g. one wrapping a `TestDispatcher`).
 *
 * Shared by the Kggml engine modules; not part of the public API ([InternalKggmlApi]).
 */
@InternalKggmlApi
public fun interface SerialDispatcherFactory {
    /**
     * Creates a new dispatcher named [name] that executes tasks one at a time, in submission order.
     * The [SerialExecutor] owns it: if it implements [AutoCloseable], it is closed by [SerialExecutor.close], from
     * any thread including its own, so its `close()` must run what is queued without waiting for it.
     */
    public fun create(name: String): CoroutineDispatcher

    /** Constants and factory functions of [SerialDispatcherFactory]. */
    @InternalKggmlApi
    public companion object {
        /** Backs each executor with its own dedicated single OS thread. */
        public val Default: SerialDispatcherFactory = SerialDispatcherFactory(::newDedicatedThreadDispatcher)
    }
}

/**
 * Platform implementation of [SerialDispatcherFactory.Default]: a dispatcher backed by one dedicated thread. It is
 * [AutoCloseable]; closing it returns at once, from any thread including its own, and the thread ends after the tasks
 * already queued.
 */
internal expect fun newDedicatedThreadDispatcher(name: String): CoroutineDispatcher

/**
 * Per-engine serialized native dispatch.
 *
 * `ggml` contexts are not safe for concurrent mutation, so every engine instance owns exactly one
 * [SerialExecutor] and routes all native calls (`init`, inference, `close`) through it:
 *
 * - All blocks run on a single dedicated thread ([dispatcher]).
 * - Blocks passed to [execute] are mutually exclusive **as a whole**, even if they suspend, and are
 *   admitted in FIFO order of invocation.
 * - [close] runs the engine's native release step on the same thread after all previously queued work,
 *   then shuts the thread down. It is idempotent and does not wait for the release step; [awaitReleased]
 *   suspends until it has run.
 *
 * Instances are independent: two executors never share a thread, so separate engines run concurrently.
 *
 * Shared by the Kggml engine modules; not part of the public API ([InternalKggmlApi]).
 *
 * @param name thread/dispatcher name, used for diagnostics (e.g. `"kggml-whisper-1"`).
 * @param factory creates the backing dispatcher; defaults to a dedicated OS thread.
 */
@InternalKggmlApi
public class SerialExecutor(
    public val name: String,
    factory: SerialDispatcherFactory = SerialDispatcherFactory.Default,
) : AutoCloseable {
    private val ownedDispatcher: CoroutineDispatcher = factory.create(name)
    private val mutex = Mutex()
    private val closed = AtomicBoolean(false)
    private val released = CompletableDeferred<Unit>()

    /** The single-threaded dispatcher all native work runs on. */
    public val dispatcher: CoroutineDispatcher get() = ownedDispatcher

    /** `true` once [close] has been called. */
    public val isClosed: Boolean get() = closed.load()

    /** `true` once the release step scheduled by [close] has finished (normally or by throwing). */
    public val isReleased: Boolean get() = released.isCompleted

    /**
     * Suspends until [close] has been called and its release step has finished running on [dispatcher], so the
     * native resources it frees are gone when this returns. Returns at once if that already happened. Cancellable;
     * cancelling the caller does not affect the release.
     *
     * Never call it from a block running on [dispatcher] (e.g. inside [execute]): the release step is queued
     * behind that block, so the wait would never end.
     *
     * @throws IllegalStateException if [close] could not schedule the release step (it then never runs).
     */
    public suspend fun awaitReleased() {
        released.await()
    }

    /**
     * Runs [block] on [dispatcher], exclusively with respect to every other [execute] call on this executor.
     *
     * @throws IllegalStateException if this executor has been closed.
     */
    public suspend fun <T> execute(block: suspend CoroutineScope.() -> T): T {
        checkOpen()
        return mutex.withLock {
            checkOpen()
            val started = AtomicBoolean(false)
            try {
                withContext(ownedDispatcher) {
                    started.store(true)
                    block()
                }
            } catch (e: CancellationException) {
                currentCoroutineContext().ensureActive()
                if (!started.load()) checkOpen()
                throw e
            }
        }
    }

    /**
     * Closes this executor without a native release step. Idempotent.
     *
     * @see close
     */
    override fun close() {
        close(release = {})
    }

    /**
     * Closes this executor, scheduling [release] (e.g. `whisper_free`) to run on [dispatcher] after all work
     * already queued on it, then shutting the dispatcher down. Only the first call has any effect; later
     * calls (with any [release]) are no-ops. New [execute] calls fail immediately afterwards.
     *
     * Returns without waiting for running work or [release]; [awaitReleased] waits for both. Safe from any thread,
     * including [dispatcher]'s own (inside an [execute] block, or resumed there by `Dispatchers.Unconfined`): the
     * release then runs once the current task has left the thread.
     *
     * [release] must not throw: an exception it throws is caught and discarded so the dispatcher can still
     * shut down.
     */
    public fun close(release: () -> Unit) {
        if (!closed.compareAndSet(expectedValue = false, newValue = true)) return
        var scheduled = false
        try {
            ownedDispatcher.dispatch(
                EmptyCoroutineContext,
                Runnable {
                    try {
                        release()
                    } catch (_: Throwable) {
                        // Swallowed by contract: the release step runs detached from any caller.
                    } finally {
                        val _ = released.complete(Unit) // false only if already completed, which cannot happen
                    }
                },
            )
            scheduled = true
        } finally {
            if (!scheduled) {
                // The release step will never run: fail the waiters instead of leaving them suspended forever.
                val _ = released.completeExceptionally( // first and only completion
                    IllegalStateException("SerialExecutor '$name' could not schedule its release step"),
                )
            }
            (ownedDispatcher as? AutoCloseable)?.close()
        }
    }

    private fun checkOpen() {
        check(!isClosed) { "SerialExecutor '$name' is closed" }
    }
}
