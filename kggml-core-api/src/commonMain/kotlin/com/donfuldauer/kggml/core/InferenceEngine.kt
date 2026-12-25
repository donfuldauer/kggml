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

    /**
     * Why [activeBackend] is not the backend of [backendConfig], or `null` when it is (and for a
     * [ComputeBackend.AUTO] request with nothing to report). Examples: `"PowerVR excluded (set
     * KGGML_VULKAN_ALLOW_POWERVR=1 to allow): PowerVR C-Series CXTP-48-1536"`, `"Vulkan backend failed the load-time
     * warm-up: vk::Device::createComputePipeline: ErrorUnknown"`, `"no Vulkan device"`, or, for an `AUTO` request that
     * ended on the CPU, the engine's AUTO policy (`"AUTO prefers the CPU for Whisper on Android"`) or why the
     * device's GPU cannot be used. Several reasons (a fallback chain) are joined with `"; "`. Each fallback is also
     * logged as one `kggml` line (logcat on Android).
     *
     * Diagnostic text for logs and UIs, not a stable format: do not parse it. Engines that do not report reasons
     * return `null`.
     *
     * Experimental: a free-text diagnostic that is likely to become a structured type before 1.0.
     */
    @ExperimentalKggmlApi
    public val backendFallbackReason: String?
        get() = null

    /**
     * The ggml description of the GPU the engine runs on (the driver's device name, e.g. `"Adreno (TM) 730"` or
     * `"Apple M2"`; the Metal device for [ComputeBackend.NPU_COREML]), or `null` on the CPU or when it is unknown.
     */
    public val activeDeviceName: String?
        get() = null

    /** `true` once [close] has been called. */
    public val isClosed: Boolean

    /**
     * Closes the engine and schedules the release of its native resources on the engine thread, without waiting for
     * it or for a running call (see [closeAndAwait]). Idempotent and safe from any thread, including the engine's own
     * (where `Dispatchers.Unconfined` resumes a coroutine after an engine call).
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
