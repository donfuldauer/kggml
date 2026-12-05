package com.donfuldauer.kggml.core

/**
 * Common contract of every Kggml engine (`WhisperEngine`, `LlamaEngine`, `DiffusionEngine`, …).
 *
 * Engines are ordinary instantiable classes — never global singletons — and multiple instances may be
 * alive concurrently. Each instance serializes all of its native work (`init`, inference, `close`) on its
 * own dedicated single-threaded dispatcher.
 *
 * Closing contract:
 * - [close] releases all native resources held by the engine and is **idempotent**: calling it again (from
 *   any thread) is a no-op.
 * - After [close], [isClosed] returns `true` and any further inference call fails with
 *   [IllegalStateException].
 * - [close] does not wait for the native memory to be freed: it aborts a running inference and schedules the
 *   release on the engine thread, behind the work already there, then returns. [closeAndAwait] closes the engine
 *   the same way and suspends until that release has completed, so the engine's native memory (model weights,
 *   compute buffers, backends) is freed when it returns. Use it before measuring memory, or before loading another
 *   large model that needs the space.
 */
public interface InferenceEngine : AutoCloseable {
    /** The configuration this engine was constructed with. */
    public val backendConfig: BackendConfig

    /** The concrete backend selected for this engine after [ComputeBackend.resolve]; never [ComputeBackend.AUTO]. */
    public val activeBackend: ComputeBackend

    /** `true` once [close] has been called. */
    public val isClosed: Boolean

    /**
     * Closes the engine and schedules the release of its native resources on the engine thread, without waiting for
     * it (see [closeAndAwait]). Idempotent and safe from any thread.
     */
    override fun close()

    /**
     * [close]s the engine (if it is not closed yet) and suspends until its native resources have been released. A
     * running inference is aborted first, and the release follows once it has left native code. Idempotent: every
     * call, from any coroutine, returns once the release has completed. Cancelling the caller stops the wait, not the
     * release.
     *
     * Do not call it from a callback the engine invokes while it is running inference, or while collecting one of
     * the engine's own result flows (the release waits for that call or flow to finish, which waits for the caller).
     * There, call [close] and await the release with [closeAndAwait] after the collection has ended.
     */
    public suspend fun closeAndAwait()
}
