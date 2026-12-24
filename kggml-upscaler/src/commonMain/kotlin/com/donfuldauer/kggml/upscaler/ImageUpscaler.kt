package com.donfuldauer.kggml.upscaler

import com.donfuldauer.kggml.core.AbortGate
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceEngine
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.SerialExecutor
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import com.donfuldauer.kggml.runtime.BackendFallbackTracker
import com.donfuldauer.kggml.runtime.KggmlRuntime
import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.plusAssign
import kotlinx.coroutines.InternalCoroutinesApi
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.ProducerScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.job

/**
 * Loads an ESRGAN / Real-ESRGAN model (`.pth`, `.safetensors` or a converted `.gguf`) with stable-diffusion.cpp's
 * upscaler and returns a ready [ImageUpscaler]. No diffusion model (and no `kggml-diffusion`) is needed.
 *
 * The weights are loaded on the new upscaler's own dedicated thread. [backendConfig] is enforced at load time:
 *
 * - [ComputeBackend.CPU_ONLY] pins the upscaler to the ggml CPU device, so no GPU backend is ever created.
 * - [ComputeBackend.GPU_METAL] / [ComputeBackend.GPU_VULKAN] / [ComputeBackend.GPU_OPENCL] run on the
 *   [ImageUpscalerOptions.gpuDevice]-th device of that kind. [BackendConfig.gpuLayers] `= 0` keeps the weights in host
 *   memory and streams them to the GPU per graph; any other value keeps them on the GPU. A Metal device whose working
 *   set cannot hold the weights plus a 256 MiB compute reserve is treated as unavailable.
 * - [ComputeBackend.NPU_COREML] is not supported by stable-diffusion.cpp.
 * - [ComputeBackend.AUTO] picks the first available of Metal, OpenCL, Vulkan, CPU, except that on Android it never
 *   picks OpenCL (as for diffusion, ggml's OpenCL backend lacks kernels some stable-diffusion.cpp graphs need).
 * - An unavailable backend falls back along [ComputeBackend.fallback] (to the CPU) with the reason in
 *   [ImageUpscaler.backendFallbackReason], or fails with [com.donfuldauer.kggml.core.BackendUnavailableException] when
 *   [ImageUpscalerOptions.allowBackendFallback] is `false`.
 *
 * [BackendConfig.cpuThreads] sets the CPU threads ([BackendConfig.AUTO_THREADS] = performance cores).
 * [BackendConfig.useFlashAttention] and [BackendConfig.useMmap] are ignored (ESRGAN has no attention, and the loader
 * converts the weights to F16 in memory), and so is [BackendConfig.useDeviceProfile]: Kggml has no measured upscaler
 * profiles yet.
 *
 * Experimental: new in 0.5.0.
 *
 * @throws com.donfuldauer.kggml.core.ModelLoadException if the file is missing, empty, a directory or not an ESRGAN
 *   model.
 * @throws com.donfuldauer.kggml.core.BackendUnavailableException if the backend is unavailable and fallback is off.
 * @throws com.donfuldauer.kggml.core.OutOfMemoryException if the weights cannot be allocated.
 * @throws com.donfuldauer.kggml.core.NativeFailureException if the native libraries cannot be loaded.
 */
@ExperimentalKggmlApi
public suspend fun ImageUpscaler(
    modelPath: String,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    options: ImageUpscalerOptions = ImageUpscalerOptions(),
): ImageUpscaler = ImageUpscaler.open(
    modelPath = modelPath,
    backendConfig = backendConfig,
    options = options,
    bridges = UpscalerBridgeHolder.platform,
    availableBackends = { platformAvailableBackends() },
    dispatcherFactory = SerialDispatcherFactory.Default,
    autoExcludedBackends = platformUpscalerAutoExcludedBackends(),
    diagnostics = BackendDiagnostics.Runtime,
)

/** Backends stable-diffusion.cpp's upscaler can use on this device: the runtime's GPU backends (no Core ML path). */
internal fun platformAvailableBackends(): Set<ComputeBackend> = KggmlRuntime.availableBackends() - ComputeBackend.NPU_COREML

/**
 * Backends [ComputeBackend.AUTO] never picks for the upscaler on this platform (explicit requests are not affected):
 * [ComputeBackend.GPU_OPENCL] on Android, none elsewhere.
 */
internal expect fun platformUpscalerAutoExcludedBackends(): Set<ComputeBackend>

/**
 * Where an [ImageUpscaler] load picks its backend: the backends [available] on this device, the ones [autoExcluded]
 * from [ComputeBackend.AUTO] and the [diagnostics] that explain a fallback.
 */
internal class UpscalerBackendSource(
    val available: () -> Set<ComputeBackend>,
    val autoExcluded: Set<ComputeBackend>,
    val diagnostics: BackendDiagnostics,
)

/**
 * ESRGAN image upscaler (stable-diffusion.cpp's `upscaler_ctx_t`) with tiled progress and cooperative cancellation.
 *
 * Create instances with the [ImageUpscaler] factory function. Upscalers are ordinary objects — never singletons — and
 * any number of them (and of other engines) can coexist and work concurrently: each owns its native upscaler
 * (weights + backend) and a dedicated single-threaded dispatcher ([SerialExecutor]) that serializes loading, every
 * upscale and the native release in [close].
 *
 * The model decides the factor: [scale] (1, 2 or 4) is read from its tensors, and the output is always
 * `width * scale x height * scale`. The input must be RGB ([UpscalerImage]); drop an alpha channel first.
 *
 * **Memory:** stable-diffusion.cpp holds the input and the output as F32 tensors while it runs, i.e. about
 * `(input pixels + output pixels) * 3 * 4` bytes, plus one tile's compute buffer, plus the output `ByteArray`: a
 * 1024 x 1024 input at x4 needs about 213 MB of tensors and a 48 MB result. Tiling bounds only the compute buffer.
 *
 * **Cancellation** is cooperative at tile granularity: cancelling the collector of [upscale] (or [abortActiveUpscale]
 * / [close]) latches the native abort flag, and the upscaler stops after the tile that is computing. An image that
 * fits one tile (or [ImageUpscalerOptions.NO_TILING]) is one graph and runs to its end. No native image buffer
 * outlives a call, and the upscaler stays usable afterwards.
 *
 * Experimental: new in 0.5.0.
 */
@ExperimentalKggmlApi
@Suppress("TooManyFunctions") // The InferenceEngine surface plus one function per upscaler-thread step.
public class ImageUpscaler internal constructor(
    /** The model file this upscaler was loaded from. */
    public val modelPath: String,
    /** The backend configuration this upscaler was loaded with. */
    override val backendConfig: BackendConfig,
    /** Upscaler-specific construction options. */
    public val options: ImageUpscalerOptions,
    private val bridges: UpscalerBridgeHolder,
    private val backends: UpscalerBackendSource,
    dispatcherFactory: SerialDispatcherFactory,
) : InferenceEngine {

    private class Loaded(
        val backend: ComputeBackend,
        val usesGpu: Boolean,
        val scale: Int,
        val threads: Int,
        val fallbackReason: String?,
        val deviceName: String?,
    )

    private val executor = SerialExecutor("kggml-upscaler-${nextInstanceId.addAndFetch(1)}", dispatcherFactory)
    private val loaded = AtomicReference<Loaded?>(null)
    private val closed = AtomicBoolean(false)
    private val abortGate = AbortGate()

    /** [upscale] collections between entering and leaving the upscaler thread (see [close]). */
    private val activeUpscales = AtomicInt(0)

    /** Native upscaler handle: only touched on the executor thread. */
    private var handle: Long = 0L

    private fun loadedState(): Loaded = loaded.load() ?: error("ImageUpscaler is not loaded")

    /** Why [activeBackend] is not the requested backend, or `null` (see [InferenceEngine.backendFallbackReason]). */
    @ExperimentalKggmlApi
    override val backendFallbackReason: String?
        get() = loadedState().fallbackReason

    /** The GPU the upscaler runs on, or `null` on the CPU (see [InferenceEngine.activeDeviceName]). */
    override val activeDeviceName: String?
        get() = loadedState().deviceName

    /** The backend the upscaler actually runs on (never [ComputeBackend.AUTO]). */
    override val activeBackend: ComputeBackend
        get() = loadedState().backend

    /** `true` if a GPU device was handed to stable-diffusion.cpp; always `false` for [ComputeBackend.CPU_ONLY]. */
    public val usesGpu: Boolean
        get() = loadedState().usesGpu

    /** The model's factor (1, 2 or 4), detected from its tensors: [upscale] returns `width * scale x height * scale`. */
    public val scale: Int
        get() = loadedState().scale

    /** CPU threads the upscaler uses. */
    public val threads: Int
        get() = loadedState().threads

    /** `true` once [close] has been called. */
    override val isClosed: Boolean
        get() = closed.load()

    /** `true` while an upscale is executing native code on this upscaler. */
    public val isUpscaling: Boolean
        get() = abortGate.isArmed

    /**
     * Upscales [image] as a cold `Flow` of [UpscaleEvent]s. Each collection runs one upscale on the upscaler thread
     * (collections on the same upscaler are serialized). The pixel array is passed to native code without a copy: do
     * not modify it until the flow has completed.
     *
     * Events, in order:
     * - [UpscaleEvent.Progress] — for a tiled upscale only: `tile = 0` when the first tile starts, then one per
     *   completed tile. Progress is buffered, so a slow collector never stalls the upscaler.
     * - [UpscaleEvent.Completed] — the last event, with the RGB [UpscalerImage] of `width * scale x height * scale`.
     * - [UpscaleEvent.Error] — a typed [InferenceException] (native failure, out of memory, [abortActiveUpscale], or
     *   [close] of the upscaler, reported as [InferenceCancelledException]). It is terminal: no event follows it and
     *   the flow then **completes normally**.
     *
     * Cancelling the collector aborts the running upscale at its next tile boundary and throws `CancellationException`
     * as usual.
     *
     * @throws IllegalStateException immediately if the upscaler is closed.
     * @throws IllegalArgumentException immediately if the output would exceed [MAX_OUTPUT_DIMENSION] pixels per side,
     *   before any native work.
     */
    public fun upscale(image: UpscalerImage): Flow<UpscaleEvent> {
        check(!isClosed) { "ImageUpscaler is closed" }
        val factor = scale
        require(image.width.toLong() * factor <= MAX_OUTPUT_DIMENSION && image.height.toLong() * factor <= MAX_OUTPUT_DIMENSION) {
            "the output ${image.width.toLong() * factor}x${image.height.toLong() * factor} would exceed " +
                "$MAX_OUTPUT_DIMENSION pixels per side (input ${image.width}x${image.height} x scale $factor)"
        }
        val outputBytes = image.width.toLong() * factor * image.height.toLong() * factor * UpscalerImage.CHANNELS
        require(outputBytes <= Int.MAX_VALUE) { "the output would need $outputBytes bytes (more than a ByteArray holds)" }
        val input = RawImageInput.of(image)
        return channelFlow {
            // The final send() may suspend on the upscaler thread while the collector is slow. close() must not shut
            // that thread down underneath it, so the last upscale to leave shuts the executor down instead.
            activeUpscales += 1
            try {
                serial { runUpscale(input, factor, this@channelFlow) }
            } finally {
                if (activeUpscales.addAndFetch(-1) == 0 && isClosed) shutDownExecutor()
            }
        }.buffer(Channel.UNLIMITED)
    }

    /**
     * Runs [upscale] to completion and returns the image. [onProgress] (optional) receives every
     * [UpscaleEvent.Progress] on the calling coroutine.
     *
     * @throws InferenceException for the failure an [UpscaleEvent.Error] would report.
     * @throws IllegalStateException if the upscaler is closed.
     * @throws IllegalArgumentException if the output would be too large (see [upscale]), before any native work.
     */
    public suspend fun upscaleImage(image: UpscalerImage, onProgress: ((UpscaleEvent.Progress) -> Unit)? = null): UpscalerImage {
        var result: UpscalerImage? = null
        upscale(image).collect { event ->
            when (event) {
                is UpscaleEvent.Progress -> onProgress?.invoke(event)
                is UpscaleEvent.Completed -> result = event.image
                is UpscaleEvent.Error -> throw event.exception
            }
        }
        return result ?: error("upscale ended without an image")
    }

    /**
     * Requests the native abort of the upscale currently executing, if any; its [upscale] flow then ends with a
     * terminal [UpscaleEvent.Error] ([InferenceCancelledException]) at the next tile boundary. Safe from any thread.
     * Queued upscales are not affected.
     *
     * @return `true` if a running upscale was signalled.
     */
    @IgnorableReturnValue
    public fun abortActiveUpscale(): Boolean = abortGate.fire { bridges.get().requestAbort(it) }

    /**
     * Closes the upscaler: aborts a running upscale, rejects queued and future calls with [IllegalStateException],
     * frees the native upscaler on its thread, and stops that thread. Idempotent and safe from any thread.
     */
    override fun close() {
        if (!closed.compareAndSet(expectedValue = false, newValue = true)) return
        abortActiveUpscale()
        if (activeUpscales.load() == 0) shutDownExecutor()
    }

    /**
     * [close]s the upscaler and suspends until its native memory has been freed on its thread (after a running call
     * has been aborted and left native code). Idempotent; cancelling the caller stops the wait, not the release. See
     * [InferenceEngine.closeAndAwait].
     */
    override suspend fun closeAndAwait() {
        close()
        executor.awaitReleased()
    }

    /** Frees the native upscaler on its thread after queued work, then stops it. Idempotent. */
    private fun shutDownExecutor() = executor.close(release = ::freeAll)

    /**
     * Runs [block] on the upscaler thread, serialized with every other call. Calls still queued when the upscaler
     * closes fail with [IllegalStateException] instead of touching native state that is about to be released.
     */
    private suspend fun <T> serial(block: suspend () -> T): T = executor.execute {
        check(!isClosed) { "ImageUpscaler is closed" }
        block()
    }

    // ------------------------------------------------------------------------------------------------------
    // Executor-thread internals
    // ------------------------------------------------------------------------------------------------------

    internal suspend fun start() {
        try {
            executor.execute { load() }
        } catch (
            @Suppress("TooGenericExceptionCaught") failure: Throwable, // Close the half-opened upscaler, then rethrow.
        ) {
            close()
            throw failure
        }
    }

    private fun load() {
        val bridge = bridges.get()
        val available = backends.available()
        val auto = backendConfig.backend == ComputeBackend.AUTO
        val candidates = if (auto) available - backends.autoExcluded else available
        var backend = ComputeBackend.resolve(backendConfig.backend, candidates, options.allowBackendFallback)
        val fallback = BackendFallbackTracker(backendConfig.backend, backends.diagnostics)
        fallback.resolved(backend, available, if (auto) autoPolicyReason(backends.autoExcluded) else null)
        while (true) {
            val result = bridge.create(params(backend))
            if (result.status == UpscalerStatus.OK) {
                adopt(bridge, result.handle, backend, fallback)
                return
            }
            val next = backend.fallback
            if (result.status != UpscalerStatus.BACKEND_UNAVAILABLE || !options.allowBackendFallback || next == null) {
                throw bridge.nativeError(result.status, "kggml_upscaler_create", backend)
            }
            fallback.failed(backend, bridge::lastError) // the thread-local message of the failed create
            backend = next
        }
    }

    internal fun params(backend: ComputeBackend): RawUpscalerParams = RawUpscalerParams(
        modelPath = modelPath,
        backend = UpscalerBackendKind.of(backend),
        gpuDevice = options.gpuDevice,
        threads = if (backendConfig.cpuThreads == BackendConfig.AUTO_THREADS) 0 else backendConfig.cpuThreads,
        tileSize = options.tileSize,
        offloadParamsToCpu = backend != ComputeBackend.CPU_ONLY && backendConfig.effectiveGpuLayers(backend) == 0,
    )

    private fun adopt(bridge: NativeUpscalerBridge, created: Long, requested: ComputeBackend, fallback: BackendFallbackTracker) {
        handle = created
        try {
            val raw = bridge.info(created)
            bridge.check(raw.status, "kggml_upscaler_get_info", requested)
            if (raw.scale !in SUPPORTED_SCALES) {
                // A supported model never reports this; guards against an upstream change.
                throw ModelLoadException("unexpected ESRGAN scale ${raw.scale}")
            }
            val backend = UpscalerBackendKind.toComputeBackend(raw.backend) ?: requested
            loaded.store(
                Loaded(
                    backend = backend,
                    usesGpu = raw.usesGpu,
                    scale = raw.scale,
                    threads = raw.threads,
                    fallbackReason = fallback.finish(backend),
                    deviceName = BackendFallbackTracker.activeDeviceName(backend, options.gpuDevice, backends.diagnostics),
                ),
            )
        } catch (
            @Suppress("TooGenericExceptionCaught") failure: Throwable, // Free the native upscaler, then rethrow.
        ) {
            freeAll()
            throw failure
        }
    }

    private fun freeAll() {
        // No abort may reach an upscaler once it is freed.
        abortGate.disarm()
        val bridge = runCatching { bridges.get() }.getOrNull() ?: return
        if (handle != 0L) bridge.free(handle)
        handle = 0L
    }

    private suspend fun runUpscale(input: RawImageInput, factor: Int, out: ProducerScope<UpscaleEvent>) {
        val bridge = bridges.get()
        try {
            var lastTile = -1
            var lastTotal = -1
            // Runs inside the blocking native call: never suspends and never throws into native code. The flow's
            // channel is unbounded, so trySend only fails once the collector is gone.
            val listener = UpscaleProgressListener { tile, totalTiles, secondsPerTile ->
                try {
                    val total = totalTiles.coerceAtLeast(0)
                    val clamped = tile.coerceIn(0, total)
                    if (clamped != lastTile || total != lastTotal) {
                        lastTile = clamped
                        lastTotal = total
                        val seconds = if (secondsPerTile.isFinite() && secondsPerTile >= 0f) secondsPerTile else 0f
                        out.trySend(UpscaleEvent.Progress(clamped, total, seconds))
                    }
                } catch (_: Throwable) {
                    // A progress event is never worth failing an upscale for.
                }
            }
            val upscaler = handle
            val result = abortable(bridge, upscaler) { bridge.upscale(upscaler, input, listener) }
            throwOnFailure(bridge, result.status, "kggml_upscaler_upscale")
            val expectedWidth = input.width * factor
            val expectedHeight = input.height * factor
            if (result.width != expectedWidth || result.height != expectedHeight || result.channels != UpscalerImage.CHANNELS) {
                throw NativeFailureException(
                    message = "kggml_upscaler_upscale returned ${result.width}x${result.height}x${result.channels}, " +
                        "expected ${expectedWidth}x${expectedHeight}x${UpscalerImage.CHANNELS} (scale $factor)",
                )
            }
            val image = try {
                UpscalerImage(result.width, result.height, result.pixels)
            } catch (e: IllegalArgumentException) {
                throw NativeFailureException(message = "kggml_upscaler_upscale returned an invalid image: ${e.message}", cause = e)
            }
            out.send(UpscaleEvent.Completed(image))
        } catch (e: InferenceException) {
            out.send(UpscaleEvent.Error(e))
        }
    }

    /**
     * Runs [call] on upscaler [upscaler] with the native abort wired to the calling coroutine's job: cancelling it (or
     * [abortActiveUpscale] / [close]) latches the upscaler's abort flag, which the native tile loop observes at its next
     * tile boundary. The latch is cleared once on entry, so an abort aimed at an earlier upscale is not inherited.
     */
    private suspend inline fun <T> abortable(bridge: NativeUpscalerBridge, upscaler: Long, call: () -> T): T {
        val job = currentCoroutineContext().job
        bridge.clearAbort(upscaler)
        val arming = abortGate.arm(upscaler)
        // close() sets the flag before it fires the gate: a close() that fired while the gate was not armed yet (or
        // whose request clearAbort just erased) is seen here, so the call is cancelled rather than run.
        if (isClosed) bridge.requestAbort(upscaler)
        // onCancelling = true: the handler must run while this thread is still blocked in native code.
        // Fires at this call's arming only: a handler still running after dispose() must not abort the next call.
        @OptIn(InternalCoroutinesApi::class)
        val registration = job.invokeOnCompletion(onCancelling = true, invokeImmediately = true) { cause ->
            if (cause != null) abortGate.fire(arming) { bridge.requestAbort(it) }
        }
        try {
            return call()
        } finally {
            registration.dispose()
            abortGate.disarm()
        }
    }

    /** Throws the right exception for a non-OK [status]. Must run right after the native call. */
    private suspend fun throwOnFailure(bridge: NativeUpscalerBridge, status: Int, operation: String) {
        if (status == UpscalerStatus.OK) return
        val error = bridge.nativeError(status, operation, activeBackend)
        if (status == UpscalerStatus.CANCELLED) {
            currentCoroutineContext().ensureActive() // caller cancelled -> CancellationException
            if (isClosed) throw InferenceCancelledException("ImageUpscaler was closed during an upscale", error)
        }
        throw error
    }

    /** Constants and factory functions of [ImageUpscaler]. */
    public companion object {
        /** Largest output width / height in pixels (input size times [scale]). */
        public const val MAX_OUTPUT_DIMENSION: Int = 16384

        private val nextInstanceId = AtomicInt(0)

        /** The factors stable-diffusion.cpp's ESRGAN loader detects (`get_upscale_factor()`). */
        private val SUPPORTED_SCALES = setOf(1, 2, 4)

        /** Version information of the loaded native upscaler library. */
        public fun nativeInfo(): UpscalerNativeInfo = nativeInfo(UpscalerBridgeHolder.platform.get())

        internal fun nativeInfo(bridge: NativeUpscalerBridge): UpscalerNativeInfo = UpscalerNativeInfo(
            moduleVersion = bridge.moduleVersion(),
            stableDiffusionCppVersion = bridge.upstreamVersion(),
            stableDiffusionCppCommit = bridge.upstreamCommit(),
        )

        /** `backendFallbackReason` of an [ComputeBackend.AUTO] that skipped the [excluded] backends. */
        internal fun autoPolicyReason(excluded: Set<ComputeBackend>): String? =
            if (excluded.isEmpty()) {
                null
            } else {
                "AUTO skips ${excluded.sorted().joinToString()} for the upscaler on this platform (missing kernels, #238)"
            }

        @Suppress("LongParameterList") // Every collaborator is injectable for the tests; the public factory has three.
        internal suspend fun open(
            modelPath: String,
            backendConfig: BackendConfig,
            options: ImageUpscalerOptions,
            bridges: UpscalerBridgeHolder,
            availableBackends: () -> Set<ComputeBackend>,
            dispatcherFactory: SerialDispatcherFactory,
            autoExcludedBackends: Set<ComputeBackend> = emptySet(),
            diagnostics: BackendDiagnostics = BackendDiagnostics.Runtime,
        ): ImageUpscaler {
            val source = UpscalerBackendSource(availableBackends, autoExcludedBackends, diagnostics)
            val upscaler = ImageUpscaler(modelPath, backendConfig, options, bridges, source, dispatcherFactory)
            upscaler.start()
            return upscaler
        }
    }
}
