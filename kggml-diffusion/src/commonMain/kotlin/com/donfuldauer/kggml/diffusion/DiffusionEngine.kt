package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.AbortGate
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceEngine
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.SerialExecutor
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import com.donfuldauer.kggml.runtime.BackendFallbackTracker
import com.donfuldauer.kggml.runtime.DeviceProfiles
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
import kotlinx.coroutines.flow.emitAll
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.mapNotNull
import kotlinx.coroutines.job

/**
 * Loads a full Stable Diffusion checkpoint (`.gguf`, `.safetensors` or `.ckpt`) with stable-diffusion.cpp and returns
 * a ready [DiffusionEngine]. Same as the [DiffusionModelFiles] overload with `DiffusionModelFiles(modelPath)`.
 */
public suspend fun DiffusionEngine(
    modelPath: String,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    options: DiffusionEngineOptions = DiffusionEngineOptions(),
): DiffusionEngine = DiffusionEngine(DiffusionModelFiles(modelPath = modelPath), backendConfig, options)

/**
 * Loads [model] with stable-diffusion.cpp and returns a ready [DiffusionEngine].
 *
 * The weights are loaded on the new engine's own dedicated thread. [backendConfig] is enforced at load time:
 *
 * - [ComputeBackend.CPU_ONLY] pins every stable-diffusion.cpp module to the ggml CPU device, so no GPU backend is
 *   ever created (Accelerate / NEON on Apple, legal in the iOS background).
 * - [ComputeBackend.GPU_METAL] / [ComputeBackend.GPU_VULKAN] run on the [DiffusionEngineOptions.gpuDevice]-th device
 *   of that kind. [BackendConfig.gpuLayers] `= 0` keeps the weights in host memory and streams them to the GPU per
 *   graph (stable-diffusion.cpp `offload_params_to_cpu`); any other value keeps them on the GPU.
 * - [ComputeBackend.NPU_COREML] is not supported by stable-diffusion.cpp; with
 *   [DiffusionEngineOptions.allowBackendFallback] it falls back to Metal / CPU, otherwise loading fails with
 *   [com.donfuldauer.kggml.core.BackendUnavailableException].
 * - [ComputeBackend.AUTO] picks the first available of Metal, OpenCL, Vulkan, CPU, except that on Android it never
 *   picks OpenCL: ggml's OpenCL backend has no kernels for some of the diffusion graphs' ops (e.g. `GET_ROWS` on a
 *   Q8_0 text-encoder embedding), so it resolves to Vulkan or the CPU there. An explicit
 *   [ComputeBackend.GPU_OPENCL] request still uses OpenCL; a graph with an op it cannot run then fails the generation
 *   with [com.donfuldauer.kggml.core.NativeFailureException] instead of aborting the process. On the iOS simulator
 *   Metal is unavailable (its Metal device aborts on ggml's buffer allocations), so `AUTO` resolves to the CPU there
 *   and an explicit `GPU_METAL` falls back to it, or fails when [DiffusionEngineOptions.allowBackendFallback] is
 *   `false`.
 * - A GPU failure while the weights load is handled like an unavailable backend: SD 2.x models (SD 2.1, SD-Turbo) run
 *   a small UNet pass during the load, so a GPU driver that cannot build a compute pipeline (Vulkan on an Adreno 730)
 *   makes the engine fall back along [ComputeBackend.fallback] (to the CPU), with the driver error in
 *   [backendFallbackReason], or fail with [com.donfuldauer.kggml.core.BackendUnavailableException] when
 *   [DiffusionEngineOptions.allowBackendFallback] is `false`. Other model families compute nothing during the load:
 *   on such a GPU they load on it and the first generation fails with
 *   [com.donfuldauer.kggml.core.NativeFailureException]; reload with [ComputeBackend.CPU_ONLY].
 *
 * [BackendConfig.cpuThreads] sets the CPU threads ([BackendConfig.AUTO_THREADS] = performance cores),
 * [BackendConfig.useFlashAttention] flash attention in every module (off when `null`), and [BackendConfig.useMmap] whether the weight
 * files are memory-mapped.
 *
 * With [BackendConfig.useDeviceProfile] (the default), the settings left on automatic are first filled from Kggml's
 * measured profile for this device, when one exists; the engine's `backendConfig` shows the result.
 *
 * Experimental: the component-file set follows stable-diffusion.cpp's per-architecture loader, which still changes
 * (Flux, SD 3.5, new VAEs). The single-file `DiffusionEngine(modelPath)` factory is stable.
 *
 * @throws com.donfuldauer.kggml.core.ModelLoadException if a file is missing or not a loadable diffusion model.
 * @throws com.donfuldauer.kggml.core.BackendUnavailableException if the backend is unavailable and fallback is off.
 * @throws com.donfuldauer.kggml.core.OutOfMemoryException if the weights cannot be allocated.
 * @throws com.donfuldauer.kggml.core.NativeFailureException if the native libraries cannot be loaded.
 */
@ExperimentalKggmlApi
public suspend fun DiffusionEngine(
    model: DiffusionModelFiles,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    options: DiffusionEngineOptions = DiffusionEngineOptions(),
): DiffusionEngine = DiffusionEngine.open(
    model = model,
    backendConfig = DeviceProfiles.apply(DeviceProfiles.DIFFUSION, backendConfig),
    options = options,
    bridges = DiffusionBridgeHolder.platform,
    availableBackends = { platformAvailableBackends() },
    dispatcherFactory = SerialDispatcherFactory.Default,
    autoExcludedBackends = platformDiffusionAutoExcludedBackends(),
    diagnostics = BackendDiagnostics.Runtime,
)

/** Backends stable-diffusion.cpp can use on this device: the runtime's GPU backends (no Core ML path). */
internal fun platformAvailableBackends(): Set<ComputeBackend> = KggmlRuntime.availableBackends() - ComputeBackend.NPU_COREML

/**
 * Backends [ComputeBackend.AUTO] never picks for diffusion on this platform (explicit requests are not affected):
 * [ComputeBackend.GPU_OPENCL] on Android, where ggml's OpenCL backend lacks kernels the diffusion graphs need (#238);
 * none elsewhere.
 */
internal expect fun platformDiffusionAutoExcludedBackends(): Set<ComputeBackend>

/**
 * Where a [DiffusionEngine] load picks its backend: the backends [available] on this device, the ones [autoExcluded]
 * from [ComputeBackend.AUTO] ([platformDiffusionAutoExcludedBackends]) and the [diagnostics] that explain a fallback.
 */
internal class DiffusionBackendSource(
    val available: () -> Set<ComputeBackend>,
    val autoExcluded: Set<ComputeBackend>,
    val diagnostics: BackendDiagnostics,
)

/**
 * stable-diffusion.cpp text-to-image (and image-to-image) engine with streamed progress and cooperative cancellation.
 *
 * Create instances with the [DiffusionEngine] factory functions. Engines are ordinary objects — never singletons —
 * and any number of them can coexist and generate concurrently: each owns its native context (weights + backends)
 * and a dedicated single-threaded dispatcher ([SerialExecutor]) that serializes loading, every generation and the
 * native release in [close].
 *
 * **Cancellation** is cooperative at step granularity: cancelling the collector of [generate] (or
 * [abortActiveGeneration] / [close]) latches the native abort flag, and stable-diffusion.cpp stops at its next
 * progress point — after the denoising step (or VAE tile) that is computing finishes. No native image buffer
 * outlives a call, and the engine stays usable afterwards.
 */
public class DiffusionEngine internal constructor(
    /** The model files this engine was loaded from. Experimental: see [DiffusionModelFiles]. */
    @property:ExperimentalKggmlApi
    public val model: DiffusionModelFiles,
    /** The backend configuration this engine was loaded with. */
    override val backendConfig: BackendConfig,
    /** Diffusion-specific construction options. */
    public val options: DiffusionEngineOptions,
    private val bridges: DiffusionBridgeHolder,
    private val backends: DiffusionBackendSource,
    dispatcherFactory: SerialDispatcherFactory,
) : InferenceEngine {

    private class Loaded(
        val backend: ComputeBackend,
        val usesGpu: Boolean,
        val info: DiffusionModelInfo,
        val fallbackReason: String?,
        val deviceName: String?,
    )

    private val executor = SerialExecutor("kggml-diffusion-${nextInstanceId.addAndFetch(1)}", dispatcherFactory)
    private val loaded = AtomicReference<Loaded?>(null)
    private val closed = AtomicBoolean(false)
    private val abortGate = AbortGate()

    /** [generate] collections between entering and leaving the engine thread (see [close]). */
    private val activeGenerations = AtomicInt(0)

    /** Native context handle: only touched on the executor thread. */
    private var context: Long = 0L

    private fun loadedState(): Loaded = loaded.load() ?: error("DiffusionEngine is not loaded")

    /**
     * Why [activeBackend] is not the requested backend, or `null` (see [InferenceEngine.backendFallbackReason]).
     *
     * Experimental: a free-text diagnostic that is likely to become a structured type before 1.0.
     */
    @ExperimentalKggmlApi
    override val backendFallbackReason: String?
        get() = loadedState().fallbackReason

    /** The GPU stable-diffusion.cpp runs on, or `null` on the CPU (see [InferenceEngine.activeDeviceName]). */
    override val activeDeviceName: String?
        get() = loadedState().deviceName

    /** The backend stable-diffusion.cpp actually runs on (never [ComputeBackend.AUTO]). */
    override val activeBackend: ComputeBackend
        get() = loadedState().backend

    /** `true` if a GPU device was handed to stable-diffusion.cpp; always `false` for [ComputeBackend.CPU_ONLY]. */
    public val usesGpu: Boolean
        get() = loadedState().usesGpu

    /** Static properties of the loaded model. */
    public val modelInfo: DiffusionModelInfo
        get() = loadedState().info

    /** `true` once [close] has been called. */
    override val isClosed: Boolean
        get() = closed.load()

    /** `true` while a generation is executing native code on this engine. */
    public val isGenerating: Boolean
        get() = abortGate.isArmed

    /**
     * Generates one image, or [DiffusionGenerationParams.count] of them, from [params] as a cold `Flow` of
     * [DiffusionEvent]s. Each collection runs one generation on the engine thread (collections on the same engine are
     * serialized).
     *
     * Events, in order:
     * - [DiffusionEvent.Progress] — `step = 0` when sampling starts, then one per completed denoising step
     *   ([DiffusionPhase.DENOISING]); with [DiffusionGenerationParams.vaeTiling] the VAE tiles follow
     *   ([DiffusionPhase.VAE_TILES]). Progress is buffered, so a slow collector never stalls the sampler.
     * - [DiffusionEvent.Preview] — only with [DiffusionGenerationParams.preview]: the picture forming, every
     *   [DiffusionPreview.everySteps] denoising steps, emitted before that step's progress. A collector slower than
     *   the previews gets only the newest one (older ones are dropped, never queued), so they never stall the sampler
     *   or pile up in memory; the frame it then receives may be of a later step than the progress events around it
     *   ([DiffusionEvent.Preview.step] names the step it shows).
     * - [DiffusionEvent.ImageReady] — only with a [DiffusionGenerationParams.count] above 1: each image, as soon as it is
     *   decoded. The progress of every image comes one after the other ([DiffusionEvent.Progress.imageIndex]).
     * - [DiffusionEvent.Completed] — the last event, with the RGB8 [DiffusionImage] (all of them in
     *   [DiffusionEvent.Completed.images]).
     * - [DiffusionEvent.Error] — a typed [InferenceException] (native failure, out of memory, a LoRA that cannot be
     *   used, reported as [com.donfuldauer.kggml.core.InvalidInputException] naming the file ([DiffusionLora]),
     *   [abortActiveGeneration], or [close] of the engine, reported as [InferenceCancelledException]). It is terminal:
     *   no event follows it and the flow then **completes normally**.
     *
     * With [DiffusionGenerationParams.loras] the LoRAs are checked, then applied as
     * [DiffusionEngineOptions.loraApplyMode] says, before sampling starts: the first generation that uses a LoRA file
     * loads it (and, with [DiffusionLoraApplyMode.MERGE], changing the LoRA set re-applies the weights), so it takes
     * longer before its first [DiffusionEvent.Progress]. That work cannot be cancelled midway; cancellation takes
     * effect at the next step boundary after it.
     *
     * Cancelling the collector aborts the running generation at its next step boundary and throws
     * `CancellationException` as usual.
     *
     * @throws IllegalStateException immediately if the engine is closed.
     * @throws IllegalArgumentException immediately if [DiffusionGenerationParams.width] or
     *   [DiffusionGenerationParams.height] is not a multiple of the loaded model's [DiffusionModelInfo.dimensionMultiple]
     *   (64 for SD 1.x / 2.x / XL), before any native work.
     * @throws InvalidInputException immediately if [DiffusionGenerationParams.preview] asks for
     *   [DiffusionPreviewMode.TAESD] previews and the engine was loaded without [DiffusionModelFiles.taesdPath], or
     *   [DiffusionGenerationParams.control] is set and it was loaded without [DiffusionModelFiles.controlNetPath], or
     *   the model or the sampler does not support the [DiffusionGenerationParams.cache]
     *   ([DiffusionModelInfo.supportedCacheModes]).
     */
    public fun generate(params: DiffusionGenerationParams): Flow<DiffusionEvent> {
        checkGenerate(params)
        return generationFlow(params, imageToImage = null)
    }

    /**
     * Image-to-image (and, with [DiffusionImageToImageParams.mask], inpainting): starts from
     * [DiffusionImageToImageParams.initImage] instead of pure noise. Otherwise like [generate]: the same events, the
     * same cancellation and the same size check. With [DiffusionGenerationParams.vaeTiling] the tiles of the VAE encode
     * come first ([DiffusionPhase.VAE_ENCODE_TILES]); a non-tiled encode is one graph and cannot be cancelled midway.
     * [DiffusionPhase.DENOISING] reports the steps the sampler runs: `floor(sampleSteps * strength) + 1` for a
     * strength below 1, `sampleSteps` at 1. The same seed, inputs, model and backend reproduce the same image.
     *
     * With a [DiffusionGenerationParams.count] above 1 the init image is encoded once for the batch. The VAE of SD 1.x /
     * 2.x / XL draws a random sample for that, from the first image's seed, so image `i > 0` can differ slightly from a
     * single image-to-image generation with `seed + i`.
     *
     * Experimental: new in 0.5.0.
     *
     * @throws IllegalStateException immediately if the engine is closed, or was not loaded with
     *   [DiffusionEngineOptions.imageToImage] = `true` (the VAE encoder is not loaded).
     * @throws IllegalArgumentException immediately if the init image is not exactly [DiffusionGenerationParams.width] x
     *   [DiffusionGenerationParams.height], or the size is not a multiple of [DiffusionModelInfo.dimensionMultiple].
     * @throws InvalidInputException immediately for [DiffusionPreviewMode.TAESD] previews without a
     *   [DiffusionModelFiles.taesdPath], or a [DiffusionGenerationParams.control] without a
     *   [DiffusionModelFiles.controlNetPath], or a [DiffusionGenerationParams.cache] the model or the sampler does not
     *   support (see [generate]).
     */
    @ExperimentalKggmlApi
    public fun generate(params: DiffusionGenerationParams, imageToImage: DiffusionImageToImageParams): Flow<DiffusionEvent> {
        checkGenerate(params)
        check(options.imageToImage) {
            "image-to-image needs the VAE encoder: load the engine with DiffusionEngineOptions(imageToImage = true)"
        }
        val init = imageToImage.initImage
        require(init.width == params.width && init.height == params.height) {
            "initImage must be exactly ${params.width}x${params.height} (DiffusionGenerationParams width x height), " +
                "was ${init.width}x${init.height}"
        }
        return generationFlow(params, imageToImage)
    }

    /** The checks every [generate] runs before any native work. */
    private fun checkGenerate(params: DiffusionGenerationParams) {
        check(!isClosed) { "DiffusionEngine is closed" }
        val multiple = modelInfo.dimensionMultiple
        require(params.width % multiple == 0 && params.height % multiple == 0) {
            "width and height must be multiples of $multiple for this model (DiffusionModelInfo.dimensionMultiple), " +
                "got ${params.width}x${params.height}"
        }
        if (params.preview?.mode == DiffusionPreviewMode.TAESD && model.taesdPath.isNullOrEmpty()) {
            throw InvalidInputException(
                "DiffusionPreviewMode.TAESD previews need a TAESD model: load the engine with DiffusionModelFiles(taesdPath = ...)",
            )
        }
        if (params.control != null && model.controlNetPath.isNullOrEmpty()) {
            throw InvalidInputException(
                "a control image needs a ControlNet: load the engine with DiffusionModelFiles(controlNetPath = ...)",
            )
        }
        params.cache?.let { checkCache(it.mode, params.sampler) }
    }

    /** stable-diffusion.cpp would silently generate without a cache it does not support (#423). */
    private fun checkCache(mode: DiffusionCacheMode, sampler: DiffusionSampler) {
        val supported = modelInfo.supportedCacheModes
        if (mode !in supported) {
            throw InvalidInputException("the step cache $mode does not support this model, which supports $supported")
        }
        val cfgPlusPlus = sampler == DiffusionSampler.EULER_CFG_PP || sampler == DiffusionSampler.EULER_A_CFG_PP
        if (mode == DiffusionCacheMode.SPECTRUM && cfgPlusPlus) {
            throw InvalidInputException("the step cache SPECTRUM does not support the sampler $sampler")
        }
    }

    private fun generationFlow(params: DiffusionGenerationParams, imageToImage: DiffusionImageToImageParams?): Flow<DiffusionEvent> =
        flow {
            // Live previews (#410) bypass the unbounded event buffer: the newest one waits in `previews` and a `null`
            // in the channel marks that one is ready, so a slow collector holds at most one preview, never a backlog.
            val previews = LatestPreview()
            val events = channelFlow<DiffusionEvent?> {
                // The final send() may suspend on the engine thread while the collector is slow. close() must not shut
                // that thread down underneath it (on Kotlin/Native the terminated worker would never resume the
                // producer), so the last generation to leave shuts the executor down instead (see close()).
                activeGenerations += 1
                try {
                    serial { runGeneration(params.toRaw(imageToImage), params, this@channelFlow, previews) }
                } finally {
                    if (activeGenerations.addAndFetch(-1) == 0 && isClosed) shutDownExecutor()
                }
            }.buffer(Channel.UNLIMITED)
            emitAll(events.mapNotNull { it ?: previews.take() })
        }

    /**
     * Runs [generate] to completion and returns the image. [onProgress] (optional) receives every
     * [DiffusionEvent.Progress] on the calling coroutine. Always makes one image, whatever
     * [DiffusionGenerationParams.count] says; [generateImages] returns a batch.
     *
     * @throws InferenceException for the failure a [DiffusionEvent.Error] would report.
     * @throws IllegalStateException if the engine is closed.
     * @throws IllegalArgumentException if the size is not a multiple of [DiffusionModelInfo.dimensionMultiple] (see
     *   [generate]), before any native work.
     */
    public suspend fun generateImage(
        params: DiffusionGenerationParams,
        onProgress: ((DiffusionEvent.Progress) -> Unit)? = null,
    ): DiffusionImage = collectImages(generate(params.single()), onProgress).first()

    /**
     * Runs the image-to-image [generate] to completion and returns the image. [onProgress] (optional) receives every
     * [DiffusionEvent.Progress] on the calling coroutine. Always makes one image, whatever
     * [DiffusionGenerationParams.count] says; [generateImages] returns a batch.
     *
     * Experimental: new in 0.5.0.
     *
     * @throws InferenceException for the failure a [DiffusionEvent.Error] would report.
     * @throws IllegalStateException if the engine is closed or was not loaded with
     *   [DiffusionEngineOptions.imageToImage] = `true`.
     * @throws IllegalArgumentException if the init image or the size does not fit (see [generate]), before any native
     *   work.
     */
    @ExperimentalKggmlApi
    public suspend fun generateImage(
        params: DiffusionGenerationParams,
        imageToImage: DiffusionImageToImageParams,
        onProgress: ((DiffusionEvent.Progress) -> Unit)? = null,
    ): DiffusionImage = collectImages(generate(params.single(), imageToImage), onProgress).first()

    /**
     * Runs [generate] to completion and returns its [DiffusionGenerationParams.count] images in order: image `i` was made
     * with `seed + i`. [onProgress] (optional) receives every [DiffusionEvent.Progress] on the calling coroutine. Collect
     * [generate] instead to show each image as soon as it is ready ([DiffusionEvent.ImageReady]) or to learn a random seed.
     *
     * Experimental: new in 0.7.0.
     *
     * @throws InferenceException for the failure a [DiffusionEvent.Error] would report; no image is returned then.
     * @throws IllegalStateException if the engine is closed.
     * @throws IllegalArgumentException if the size is not a multiple of [DiffusionModelInfo.dimensionMultiple] (see
     *   [generate]), before any native work.
     */
    @ExperimentalKggmlApi
    public suspend fun generateImages(
        params: DiffusionGenerationParams,
        onProgress: ((DiffusionEvent.Progress) -> Unit)? = null,
    ): List<DiffusionImage> = collectImages(generate(params), onProgress)

    /**
     * Runs the image-to-image [generate] to completion and returns its [DiffusionGenerationParams.count] images in order.
     * [onProgress] (optional) receives every [DiffusionEvent.Progress] on the calling coroutine.
     *
     * Experimental: new in 0.7.0.
     *
     * @throws InferenceException for the failure a [DiffusionEvent.Error] would report; no image is returned then.
     * @throws IllegalStateException if the engine is closed or was not loaded with
     *   [DiffusionEngineOptions.imageToImage] = `true`.
     * @throws IllegalArgumentException if the init image or the size does not fit (see [generate]), before any native
     *   work.
     */
    @ExperimentalKggmlApi
    public suspend fun generateImages(
        params: DiffusionGenerationParams,
        imageToImage: DiffusionImageToImageParams,
        onProgress: ((DiffusionEvent.Progress) -> Unit)? = null,
    ): List<DiffusionImage> = collectImages(generate(params, imageToImage), onProgress)

    private fun DiffusionGenerationParams.single(): DiffusionGenerationParams = if (count == 1) this else copy(count = 1)

    private suspend fun collectImages(
        flow: Flow<DiffusionEvent>,
        onProgress: ((DiffusionEvent.Progress) -> Unit)?,
    ): List<DiffusionImage> {
        var images: List<DiffusionImage> = emptyList()
        flow.collect { event ->
            when (event) {
                is DiffusionEvent.Progress -> onProgress?.invoke(event)
                is DiffusionEvent.Preview -> Unit // only emitted when requested; generate() delivers them
                is DiffusionEvent.ImageReady -> Unit // Completed has them all
                is DiffusionEvent.Completed -> images = event.images
                is DiffusionEvent.Error -> throw event.exception
            }
        }
        check(images.isNotEmpty()) { "generation ended without an image" }
        return images
    }

    /**
     * Requests the native abort of the generation currently executing, if any; its [generate] flow then ends with a
     * terminal [DiffusionEvent.Error] ([InferenceCancelledException]) at the next step boundary. Safe from any
     * thread. Queued generations are not affected.
     *
     * @return `true` if a running generation was signalled.
     */
    @IgnorableReturnValue
    public fun abortActiveGeneration(): Boolean = abortGate.fire { bridges.get().requestAbort(it) }

    /**
     * Closes the engine: aborts a running generation, rejects queued and future calls with [IllegalStateException],
     * frees the native context on the engine thread, and stops that thread. Idempotent and safe from any thread.
     */
    override fun close() {
        if (!closed.compareAndSet(expectedValue = false, newValue = true)) return
        abortActiveGeneration()
        // With a generation in flight, its collector shuts the executor down when the generation leaves the engine
        // thread.
        if (activeGenerations.load() == 0) shutDownExecutor()
    }

    /**
     * [close]s the engine and suspends until its native memory has been freed on the engine thread (after a running
     * call has been aborted and left native code). Idempotent; cancelling the caller stops the wait, not the release.
     * See [InferenceEngine.closeAndAwait].
     */
    override suspend fun closeAndAwait() {
        close()
        executor.awaitReleased()
    }

    /** Frees the native context on the engine thread after queued work, then stops it. Idempotent. */
    private fun shutDownExecutor() = executor.close(release = ::freeAll)

    /**
     * Runs [block] on the engine thread, serialized with every other call. Calls still queued when the engine closes
     * fail with [IllegalStateException] instead of touching native state that is about to be released.
     */
    private suspend fun <T> serial(block: suspend () -> T): T = executor.execute {
        check(!isClosed) { "DiffusionEngine is closed" }
        block()
    }

    // ------------------------------------------------------------------------------------------------------
    // Executor-thread internals
    // ------------------------------------------------------------------------------------------------------

    internal suspend fun start() {
        try {
            executor.execute { load() }
        } catch (failure: Throwable) {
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
            val result = bridge.contextCreate(contextParams(backend))
            if (result.status == DiffusionStatus.OK) {
                adopt(bridge, result.handle, backend, fallback)
                return
            }
            val next = backend.fallback
            if (result.status != DiffusionStatus.BACKEND_UNAVAILABLE || !options.allowBackendFallback || next == null) {
                throw bridge.nativeError(result.status, "kggml_diffusion_context_create", backend)
            }
            fallback.failed(backend, bridge::lastError) // the thread-local message of the failed create
            backend = next
        }
    }

    internal fun contextParams(backend: ComputeBackend): RawContextParams = RawContextParams(
        paths = model.toRaw(),
        backend = DiffusionBackendKind.of(backend),
        gpuDevice = options.gpuDevice,
        threads = if (backendConfig.cpuThreads == BackendConfig.AUTO_THREADS) 0 else backendConfig.cpuThreads,
        useMmap = backendConfig.useMmap,
        flashAttention = backendConfig.resolveFlashAttention(engineDefault = false),
        offloadParamsToCpu = backend != ComputeBackend.CPU_ONLY && backendConfig.effectiveGpuLayers(backend) == 0,
        keepClipOnCpu = options.keepTextEncoderOnCpu,
        keepVaeOnCpu = options.keepVaeOnCpu,
        vaeDecodeOnly = !options.imageToImage,
        weightType = options.weightType,
        loraApplyMode = options.loraApplyMode.nativeValue,
        taePreviewOnly = options.previewTaesdOnly && !model.taesdPath.isNullOrEmpty(),
        keepControlNetOnCpu = options.keepControlNetOnCpu,
    )

    private fun adopt(bridge: NativeDiffusionBridge, handle: Long, requested: ComputeBackend, fallback: BackendFallbackTracker) {
        context = handle
        try {
            val raw = bridge.contextInfo(handle)
            bridge.check(raw.status, "kggml_diffusion_context_get_info", requested)
            val info = modelInfoOf(raw)
            val backend = DiffusionBackendKind.toComputeBackend(raw.backend) ?: requested
            loaded.store(
                Loaded(
                    backend = backend,
                    usesGpu = raw.usesGpu,
                    info = info,
                    fallbackReason = fallback.finish(backend),
                    deviceName = BackendFallbackTracker.activeDeviceName(backend, options.gpuDevice, backends.diagnostics),
                ),
            )
        } catch (failure: Throwable) {
            freeAll()
            throw failure
        }
    }

    /** The [DiffusionModelInfo] of a loaded context; fails the load for a model or a native answer it cannot use. */
    private fun modelInfoOf(raw: RawContextInfo): DiffusionModelInfo {
        if (!raw.supportsImageGeneration) throw ModelLoadException("model cannot generate images (txt2img)")
        val multiple = raw.spatialMultiple
        if (multiple <= 0 || multiple % DiffusionGenerationParams.DIMENSION_MULTIPLE != 0) {
            // A supported model never reports this; guards against an upstream change (#304).
            throw ModelLoadException("unexpected spatial multiple $multiple")
        }
        return DiffusionModelInfo(
            supportsImageGeneration = true,
            defaultSampler = DiffusionSampler.fromNative(raw.defaultSampleMethod) ?: DiffusionSampler.MODEL_DEFAULT,
            threads = raw.threads,
            dimensionMultiple = multiple,
            supportsImageToImage = raw.vaeEncoder,
            supportedCacheModes = DiffusionCacheMode.fromMask(raw.cacheModes),
        )
    }

    private fun freeAll() {
        // No abort may reach a context once it is freed.
        abortGate.disarm()
        val bridge = runCatching { bridges.get() }.getOrNull() ?: return
        if (context != 0L) bridge.contextFree(context)
        context = 0L
    }

    private suspend fun runGeneration(
        raw: RawGenerateParams,
        params: DiffusionGenerationParams,
        out: ProducerScope<DiffusionEvent?>,
        previews: LatestPreview,
    ) {
        val bridge = bridges.get()
        try {
            val tracker = DiffusionProgressTracker()
            val batch = mutableListOf<DiffusionImage>() // #422: only touched on this thread, during the native call
            // Runs inside the blocking native call: never suspends and never throws into native code. The flow's
            // channel is unbounded, so trySend only fails once the collector is gone.
            var invalidImage: NativeFailureException? = null
            val listener = object : DiffusionProgressListener {
                override fun onProgress(phase: Int, step: Int, totalSteps: Int, secondsPerStep: Float, imageIndex: Int) {
                    try {
                        tracker.onProgress(phase, step, totalSteps, secondsPerStep, imageIndex)?.let { out.trySend(it) }
                    } catch (_: Throwable) {
                        // A progress event is never worth failing a generation for.
                    }
                }

                override fun onPreview(step: Int, totalSteps: Int, width: Int, height: Int, pixels: ByteArray, imageIndex: Int) {
                    try {
                        val image = DiffusionImage(width, height, RGB_CHANNELS, pixels)
                        val total = totalSteps.coerceAtLeast(0)
                        val preview = DiffusionEvent.Preview(step.coerceAtLeast(0), total, image, imageIndex.coerceAtLeast(0))
                        if (previews.offer(preview)) out.trySend(null) // the marker of a newly filled slot
                    } catch (_: Throwable) {
                        // Neither is a preview (a malformed frame is dropped).
                    }
                }

                // A malformed image throws: the bridge then stops the generation, and it is reported below.
                override fun onImage(index: Int, seed: Long, width: Int, height: Int, pixels: ByteArray) {
                    val image = try {
                        checkedImage(params, width, height, RGB_CHANNELS, pixels)
                    } catch (e: NativeFailureException) {
                        invalidImage = e
                        throw e
                    }
                    batch += image
                    out.trySend(DiffusionEvent.ImageReady(index, seed, image))
                }
            }
            val ctx = context
            val result = abortable(bridge, ctx) { bridge.generate(ctx, raw, listener) }
            invalidImage?.let { throw it }
            throwOnFailure(bridge, result.status, "kggml_diffusion_generate")
            val images = if (params.count == 1) {
                listOf(checkedImage(params, result.width, result.height, result.channels, result.pixels))
            } else {
                batch.toList()
            }
            if (images.size != params.count) {
                throw NativeFailureException(message = "kggml_diffusion_generate returned ${images.size} of ${params.count} images")
            }
            out.send(DiffusionEvent.Completed(images.first(), images, result.cachedSteps))
        } catch (e: InferenceException) {
            out.send(DiffusionEvent.Error(e))
        }
    }

    /** The [DiffusionImage] of native output for [params]; throws [NativeFailureException] when it is not the requested one. */
    private fun checkedImage(params: DiffusionGenerationParams, width: Int, height: Int, channels: Int, pixels: ByteArray): DiffusionImage {
        val image = try {
            DiffusionImage(width, height, channels, pixels)
        } catch (e: IllegalArgumentException) {
            throw NativeFailureException(message = "kggml_diffusion_generate returned an invalid image: ${e.message}", cause = e)
        }
        if (image.width != params.width || image.height != params.height || image.channels != RGB_CHANNELS) {
            throw NativeFailureException(
                message = "kggml_diffusion_generate returned ${image.width}x${image.height}x${image.channels}, " +
                    "expected ${params.width}x${params.height}x$RGB_CHANNELS (sizes must be multiples of " +
                    "DiffusionModelInfo.dimensionMultiple = ${loadedState().info.dimensionMultiple})",
            )
        }
        return image
    }

    /**
     * Runs [call] on context [ctx] with the native abort wired to the calling coroutine's job: cancelling it (or
     * [abortActiveGeneration] / [close]) latches the context's abort flag, which stable-diffusion.cpp observes at its
     * next step boundary. The latch is cleared once on entry, so an abort aimed at an earlier generation is not
     * inherited.
     */
    private suspend inline fun <T> abortable(bridge: NativeDiffusionBridge, ctx: Long, call: () -> T): T {
        val job = currentCoroutineContext().job
        bridge.clearAbort(ctx)
        val arming = abortGate.arm(ctx)
        // close() sets the flag before it fires the gate: a close() that fired while the gate was not armed yet (or
        // whose request clearAbort just erased) is seen here, so the call is cancelled rather than run (#387).
        if (isClosed) bridge.requestAbort(ctx)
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
    private suspend fun throwOnFailure(bridge: NativeDiffusionBridge, status: Int, operation: String) {
        if (status == DiffusionStatus.OK) return
        val error = bridge.nativeError(status, operation, activeBackend)
        if (status == DiffusionStatus.CANCELLED) {
            currentCoroutineContext().ensureActive() // caller cancelled -> CancellationException
            if (isClosed) throw InferenceCancelledException("DiffusionEngine was closed during generation", error)
        }
        throw error
    }

    /** Constants and factory functions of [DiffusionEngine]. */
    public companion object {
        private const val RGB_CHANNELS = 3
        private val nextInstanceId = AtomicInt(0)

        /** Version information of the loaded native diffusion library. */
        public fun nativeInfo(): DiffusionNativeInfo = nativeInfo(DiffusionBridgeHolder.platform.get())

        internal fun nativeInfo(bridge: NativeDiffusionBridge): DiffusionNativeInfo = DiffusionNativeInfo(
            moduleVersion = bridge.moduleVersion(),
            stableDiffusionCppVersion = bridge.upstreamVersion(),
            stableDiffusionCppCommit = bridge.upstreamCommit(),
            systemInfo = bridge.systemInfo(),
        )

        /** `backendFallbackReason` of an [ComputeBackend.AUTO] that skipped the [excluded] backends for the CPU. */
        internal fun autoPolicyReason(excluded: Set<ComputeBackend>): String? =
            if (excluded.isEmpty()) {
                null
            } else {
                "AUTO skips ${excluded.sorted().joinToString()} for diffusion on this platform (missing kernels, #238)"
            }

        internal suspend fun open(
            model: DiffusionModelFiles,
            backendConfig: BackendConfig,
            options: DiffusionEngineOptions,
            bridges: DiffusionBridgeHolder,
            availableBackends: () -> Set<ComputeBackend>,
            dispatcherFactory: SerialDispatcherFactory,
            autoExcludedBackends: Set<ComputeBackend> = emptySet(),
            diagnostics: BackendDiagnostics = BackendDiagnostics.Runtime,
        ): DiffusionEngine {
            val source = DiffusionBackendSource(availableBackends, autoExcludedBackends, diagnostics)
            val engine = DiffusionEngine(model, backendConfig, options, bridges, source, dispatcherFactory)
            engine.start()
            return engine
        }
    }
}

/**
 * The newest live preview (#410) of one [DiffusionEngine.generate] collection that the collector has not taken yet. The
 * engine thread [offer]s each preview, replacing an untaken one (newest wins); the collector [take]s it when it reaches
 * the marker [offer] asked for. Thread-safe.
 */
internal class LatestPreview {
    private val slot = AtomicReference<DiffusionEvent.Preview?>(null)

    /** Stores [preview]; `true` when the slot was empty, i.e. the caller must queue a marker for it. */
    fun offer(preview: DiffusionEvent.Preview): Boolean = slot.exchange(preview) == null

    /** The newest untaken preview, or `null` when a newer marker's preview was already taken. */
    fun take(): DiffusionEvent.Preview? = slot.exchange(null)
}

/**
 * The raw request; with [imageToImage] its init image / mask are passed on as the caller's arrays (no copy, rule 4).
 */
internal fun DiffusionGenerationParams.toRaw(imageToImage: DiffusionImageToImageParams? = null): RawGenerateParams = RawGenerateParams(
    prompt = prompt,
    negativePrompt = negativePrompt,
    width = width,
    height = height,
    sampleSteps = sampleSteps,
    cfgScale = cfgScale,
    distilledGuidance = distilledGuidance,
    sampleMethod = sampler.nativeValue,
    scheduler = scheduler.nativeValue,
    seed = if (seed < 0) DiffusionGenerationParams.RANDOM_SEED else seed,
    clipSkip = clipSkip,
    vaeTiling = vaeTiling,
    initImage = imageToImage?.let { RawImageInput.of(it.initImage) },
    mask = imageToImage?.mask?.let(RawImageInput::of),
    strength = imageToImage?.strength ?: DiffusionImageToImageParams.DEFAULT_STRENGTH,
    loras = loras.map { RawLora(it.path, it.weight) },
    previewMode = preview?.mode?.nativeValue ?: RawGenerateParams.PREVIEW_NONE,
    previewInterval = preview?.everySteps ?: 1,
    previewNoisy = preview?.denoised == false,
    count = count,
    controlImage = control?.let { RawImageInput.of(it.image) },
    controlStrength = control?.strength ?: DiffusionControl.DEFAULT_STRENGTH,
    cache = cache?.toRaw(),
)
