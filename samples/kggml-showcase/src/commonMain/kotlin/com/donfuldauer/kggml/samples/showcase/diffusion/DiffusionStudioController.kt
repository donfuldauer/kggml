package com.donfuldauer.kggml.samples.showcase.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.diffusion.DiffusionControl
import com.donfuldauer.kggml.diffusion.DiffusionEvent
import com.donfuldauer.kggml.diffusion.DiffusionGenerationParams
import com.donfuldauer.kggml.diffusion.DiffusionImage
import com.donfuldauer.kggml.diffusion.DiffusionLora
import com.donfuldauer.kggml.diffusion.DiffusionPhase
import com.donfuldauer.kggml.diffusion.DiffusionPreview
import com.donfuldauer.kggml.diffusion.DiffusionPreviewMode
import com.donfuldauer.kggml.samples.showcase.describe
import com.donfuldauer.kggml.samples.showcase.formatBytes
import com.donfuldauer.kggml.samples.showcase.models.DiffusionPreset
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import kotlin.random.Random
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class DiffusionActivity(val label: String) {
    IDLE("Idle"),
    LOADING_MODEL("Loading model…"),
    GENERATING("Generating…"),
    UPSCALING("Upscaling…"),
    EXPORTING("Exporting PNG…"),
    FINDING_EDGES("Finding edges…"),
}

/** Progress of the running generation. */
data class GenerationProgress(val phase: DiffusionPhase, val step: Int, val totalSteps: Int, val secondsPerStep: Float) {
    val fraction: Float get() = if (totalSteps <= 0) 0f else step.toFloat() / totalSteps
    val label: String
        @OptIn(ExperimentalKggmlApi::class)
        get() = when (phase) {
            DiffusionPhase.DENOISING -> "Denoising step $step / $totalSteps"
            DiffusionPhase.VAE_TILES -> "Decoding VAE tile $step / $totalSteps"
            DiffusionPhase.VAE_ENCODE_TILES -> "Encoding VAE tile $step / $totalSteps"
        }
}

/** A live preview frame ([image], scaled to the requested size) of denoising step [step] of [totalSteps]. */
data class LivePreview(val image: DiffusionImage, val step: Int, val totalSteps: Int)

/** Progress of the running upscale (`UpscaleEvent.Progress`: one event per finished tile). */
data class UpscaleProgress(val tile: Int, val totalTiles: Int, val secondsPerTile: Float) {
    val fraction: Float get() = if (totalTiles <= 0) 0f else tile.toFloat() / totalTiles
    val label: String get() = "Upscaling tile $tile / $totalTiles"
}

/**
 * A finished image with the seed and settings that reproduce it; [refinedWithStrength] is the strength of the
 * image-to-image "Refine" that produced it (`null` for text-to-image), [upscaledBy] the factor it was upscaled by
 * after generation (`null`: not upscaled).
 */
data class GeneratedImage(
    val image: DiffusionImage,
    val seed: Long,
    val prompt: String,
    val steps: Int,
    val cfgScale: Float,
    val refinedWithStrength: Float? = null,
    val upscaledBy: Int? = null,
)

data class DiffusionStudioState(
    val modelPath: String = "",
    val backend: ComputeBackend = ComputeBackend.AUTO,
    val prompt: String = "a watercolor painting of a lighthouse at sunset",
    val negativePrompt: String = "blurry, low quality",
    val steps: Int = DiffusionGenerationParams.DEFAULT_SAMPLE_STEPS,
    val cfgScale: Float = DiffusionGenerationParams.DEFAULT_CFG_SCALE,
    val width: Int = 512,
    val height: Int = 512,
    /** `BackendConfig.useDeviceProfile` of the next load. */
    val useDeviceProfile: Boolean = true,
    val seedText: String = "42",
    /** Pick a new random seed for every generation (the chosen seed is shown so the image can be reproduced). */
    val randomSeed: Boolean = false,
    /** Image-to-image strength of "Refine" (how far the current result is noised), `0.05..1`. */
    val refineStrength: Float = DiffusionStudioController.DEFAULT_REFINE_STRENGTH,
    /** Optional LoRA file (`.safetensors` / `.gguf`) applied to every generation (#411); blank: none. */
    val loraPath: String = "",
    /** Strength of [loraPath] (`DiffusionLora.weight`), `-2..2` in steps of 0.05; 0 leaves the model unchanged. */
    val loraWeight: Float = 1f,
    /** Optional ControlNet file for the model (#419); blank: none, the sketch and the edges are then not used. */
    val controlNetPath: String = "",
    /** The lines drawn on the sketch pad: the control image while there are no [edges]. */
    val sketch: List<List<SketchPoint>> = emptyList(),
    /** The edges of a result ("Use its edges"): the control image instead of the [sketch]. */
    val edges: DiffusionImage? = null,
    /** How strongly the control image steers the picture (`DiffusionControl.strength`), `0..2` in steps of 0.05. */
    val controlStrength: Float = DiffusionStudioController.DEFAULT_CONTROL_STRENGTH,
    val loadedBackend: ComputeBackend? = null,
    val usesGpu: Boolean = false,
    /** The configuration the last load asked for, and what the engine runs with (device profile applied). */
    val requestedConfig: BackendConfig? = null,
    val appliedConfig: BackendConfig? = null,
    /** Why [loadedBackend] is not the requested backend, e.g. a GPU that failed while the model loaded. */
    val fallbackReason: String? = null,
    val deviceName: String? = null,
    /** The size multiple of the loaded model (`DiffusionModelInfo.dimensionMultiple`), `null` before it loads. */
    val dimensionMultiple: Int? = null,
    val activity: DiffusionActivity = DiffusionActivity.IDLE,
    val progress: GenerationProgress? = null,
    /** Show live previews while denoising (`DiffusionGenerationParams.preview`, latent projection: almost free). */
    val livePreview: Boolean = true,
    /** The newest live preview of the running generation (`DiffusionEvent.Preview`), `null` outside one. */
    val preview: LivePreview? = null,
    /** The installed upscaler model "Upscale" uses (`null`: none installed, the action is hidden). */
    val upscalerPath: String? = null,
    /** The factor of the loaded [upscalerPath] model (`ImageUpscaler.scale`), `null` before it has loaded. */
    val upscalerScale: Int? = null,
    val upscaleProgress: UpscaleProgress? = null,
    val result: GeneratedImage? = null,
    val exportPath: String = "",
    val status: String? = null,
    val error: String? = null,
) {
    val isBusy: Boolean get() = activity != DiffusionActivity.IDLE
    val seed: Long? get() = seedText.trim().toLongOrNull()?.takeIf { it >= 0 }
    val canGenerate: Boolean
        get() = !isBusy && modelPath.isNotBlank() && prompt.isNotBlank() && (randomSeed || seed != null) && sizeProblem == null

    /** The square size, or `null` when width and height differ. */
    val size: Int? get() = if (width == height) width else null

    /** The multiple width and height must have: the loaded model's, or every model's minimum before one has loaded. */
    val sizeMultiple: Int get() = dimensionMultiple ?: DiffusionGenerationParams.DIMENSION_MULTIPLE

    /** Why [width] × [height] cannot be generated, or `null`. */
    val sizeProblem: String?
        get() = when {
            width !in sizeMultiple..DiffusionStudioController.MAX_SIZE || height !in sizeMultiple..DiffusionStudioController.MAX_SIZE ->
                "Width and height must be between $sizeMultiple and ${DiffusionStudioController.MAX_SIZE}"
            width % sizeMultiple != 0 || height % sizeMultiple != 0 -> if (dimensionMultiple != null) {
                "This model needs width and height in multiples of $dimensionMultiple (DiffusionModelInfo.dimensionMultiple)"
            } else {
                "Width and height must be multiples of $sizeMultiple"
            }
            else -> null
        }

    /** "Refine" starts from the current result, so it needs one of the requested size. */
    val canRefine: Boolean
        get() = canGenerate && result != null && result.image.width == width && result.image.height == height &&
            result.image.channels == DiffusionStudioController.RGB_CHANNELS

    /** "Use its edges" makes a control image from the result, which takes a ControlNet to use. */
    val canUseEdges: Boolean
        get() = !isBusy && controlNetPath.isNotBlank() && result?.image?.channels == DiffusionStudioController.RGB_CHANNELS

    /** The factor "Upscale" applies: the loaded model's, or before it loads the one its file name says (`x4`, `4x`). */
    val upscaleFactor: Int? get() = upscalerScale ?: upscalerPath?.let { DiffusionStudioController.upscaleFactorFromName(it) }

    /** "Upscale" needs an upscaler model and an RGB result of at most [DiffusionStudioController.MAX_UPSCALE_INPUT]. */
    val canUpscale: Boolean
        get() = !isBusy && upscalerPath != null && result != null &&
            result.image.channels == DiffusionStudioController.RGB_CHANNELS &&
            result.image.width <= DiffusionStudioController.MAX_UPSCALE_INPUT &&
            result.image.height <= DiffusionStudioController.MAX_UPSCALE_INPUT
    val canCancel: Boolean
        get() = activity == DiffusionActivity.GENERATING || activity == DiffusionActivity.UPSCALING ||
            activity == DiffusionActivity.LOADING_MODEL
    val canExport: Boolean get() = !isBusy && result != null && exportPath.isNotBlank()
}

/**
 * State holder of the Diffusion Image Studio. All public methods must be called on [scope]'s thread (the UI
 * thread); model loading and PNG export run on [ioDispatcher]. The engine (and the upscaler) is leased from
 * [residents] for each generation (upscale), so it can be evicted on low memory while idle.
 *
 * @param upscalerFactory opens the upscaler of the "Upscale" action (`null`: the action is never offered).
 * @param writeFile writes the exported PNG (in the app: the local file system).
 * @param exportDirectory default directory of exported images.
 */
class DiffusionStudioController(
    private val scope: CoroutineScope,
    private val factory: ImageGeneratorFactory,
    private val residents: ResidentModels,
    private val ioDispatcher: CoroutineDispatcher,
    private val writeFile: (String, ByteArray) -> Unit,
    private val exportDirectory: String,
    initialModelPath: String = "",
    private val random: Random = Random.Default,
    initialBackend: ComputeBackend = ComputeBackend.AUTO,
    private val upscalerFactory: ResultUpscalerFactory? = null,
) : AutoCloseable {
    private val mutableState = MutableStateFlow(DiffusionStudioState(modelPath = initialModelPath, backend = initialBackend))
    val state: StateFlow<DiffusionStudioState> = mutableState.asStateFlow()

    private var job: Job? = null
    private var loadedKey: String? = null
    private var loadedUpscalerKey: String? = null
    private var closed = false

    /** A different model may need another size multiple: it is known again once that model has loaded. */
    fun setModelPath(path: String) = mutableState.update {
        if (path == it.modelPath) it else it.copy(modelPath = path, dimensionMultiple = null)
    }

    /**
     * Selects a model file (from the Model Manager or the model picker); a [preset] (the settings the model is made
     * for, e.g. 4 steps and CFG 1 for SD-Turbo) replaces the steps, CFG scale and size. Without one they are kept.
     */
    fun useModel(path: String, preset: DiffusionPreset? = null) = mutableState.update {
        val multiple = if (path == it.modelPath) it.dimensionMultiple else null
        if (preset == null) {
            it.copy(modelPath = path, dimensionMultiple = multiple)
        } else {
            it.copy(
                modelPath = path,
                dimensionMultiple = multiple,
                steps = preset.steps.coerceIn(1, MAX_STEPS),
                cfgScale = preset.cfgScale.coerceIn(1f, MAX_CFG),
                width = preset.size,
                height = preset.size,
                status = "Settings for this model: ${preset.label}",
            )
        }
    }
    fun setBackend(backend: ComputeBackend) = mutableState.update { it.copy(backend = backend) }
    fun setPrompt(text: String) = mutableState.update { it.copy(prompt = text) }
    fun setNegativePrompt(text: String) = mutableState.update { it.copy(negativePrompt = text) }
    fun setSteps(steps: Int) = mutableState.update { it.copy(steps = steps.coerceIn(1, MAX_STEPS)) }

    /** CFG scale, rounded to 0.5 and clamped to `1..20`. */
    fun setCfgScale(scale: Float) = mutableState.update { it.copy(cfgScale = normalizeCfgScale(scale)) }

    /** Sets a square size. */
    fun setSize(size: Int) = mutableState.update { it.copy(width = size, height = size) }
    fun setWidth(width: Int) = mutableState.update { it.copy(width = width) }
    fun setHeight(height: Int) = mutableState.update { it.copy(height = height) }

    /** Sets `BackendConfig.useDeviceProfile`; the engine is reloaded with it on the next generation. */
    fun setUseDeviceProfile(enabled: Boolean) = mutableState.update { it.copy(useDeviceProfile = enabled) }

    /** Rounds width and height to the nearest valid size for the loaded model ([DiffusionStudioState.sizeMultiple]). */
    fun snapSize() = mutableState.update {
        it.copy(width = snapToMultiple(it.width, it.sizeMultiple), height = snapToMultiple(it.height, it.sizeMultiple))
    }
    fun setSeedText(text: String) = mutableState.update { it.copy(seedText = text.filter { c -> c.isDigit() }.take(10)) }
    fun setRandomSeed(enabled: Boolean) = mutableState.update { it.copy(randomSeed = enabled) }

    /** Shows (or hides) live previews of the next generations. */
    fun setLivePreview(enabled: Boolean) = mutableState.update { it.copy(livePreview = enabled) }

    /** Image-to-image strength of "Refine", rounded to 0.05 and clamped to `0.05..1`. */
    fun setRefineStrength(strength: Float) = mutableState.update { it.copy(refineStrength = normalizeStrength(strength)) }

    /** The LoRA file of the next generations (blank: none). */
    fun setLoraPath(path: String) = mutableState.update { it.copy(loraPath = path) }

    /** LoRA strength, rounded to 0.05 and clamped to `-2..2`. */
    fun setLoraWeight(weight: Float) = mutableState.update { it.copy(loraWeight = normalizeLoraWeight(weight)) }

    /** The ControlNet of the next generations (blank: none); the engine is reloaded with it. */
    fun setControlNetPath(path: String) = mutableState.update { it.copy(controlNetPath = path) }

    /** Control strength, rounded to 0.05 and clamped to `0..2`. */
    fun setControlStrength(strength: Float) = mutableState.update { it.copy(controlStrength = normalizeControlStrength(strength)) }

    /** Adds a line to the sketch, which replaces the edges as the control image. */
    fun addSketchStroke(stroke: List<SketchPoint>) = mutableState.update {
        if (stroke.isEmpty()) it else it.copy(sketch = it.sketch + listOf(stroke), edges = null)
    }

    /** Removes the control image (sketch or edges): the next generations are free of it. */
    fun clearControl() = mutableState.update { it.copy(sketch = emptyList(), edges = null) }

    /** Makes the edges of the current result the control image (`DiffusionImages.cannyEdges`), e.g. to restyle it. */
    fun useResultEdges() {
        val current = mutableState.value
        val source = current.result?.image
        if (!current.canUseEdges || closed || source == null) return
        mutableState.update { it.copy(activity = DiffusionActivity.FINDING_EDGES, error = null) }
        scope.launch {
            try {
                val edges = withContext(ioDispatcher) { factory.edgesOf(source.shrunkTowards(current.width, current.height)) }
                mutableState.update { it.copy(edges = edges, sketch = emptyList(), status = "The result's edges steer the next image") }
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                mutableState.update { it.copy(error = "Finding edges failed: ${t.describe()}") }
            } finally {
                mutableState.update { it.copy(activity = DiffusionActivity.IDLE) }
            }
        }
    }

    fun setExportPath(path: String) = mutableState.update { it.copy(exportPath = path) }

    /** Rolls a new seed into the seed field. */
    fun randomizeSeed() = mutableState.update { it.copy(seedText = nextSeed().toString()) }

    /** Generates an image with the current settings, streaming step progress. */
    fun generate() = generate(refine = false)

    /**
     * Image-to-image: generates a new image from the current result (no picker, no file I/O) with the same prompt,
     * seed and step controls, noised by [DiffusionStudioState.refineStrength].
     */
    fun refine() = generate(refine = true)

    /** One generation request: the parameters, its seed, and the init image and strength of a "Refine". */
    private class Request(val params: DiffusionGenerationParams, val seed: Long, val init: DiffusionImage?, val strength: Float)

    private fun generate(refine: Boolean) {
        val current = mutableState.value
        val request = requestOf(current, refine) ?: return
        mutableState.update { it.copy(seedText = request.seed.toString()) }
        launchWork(errorPrefix = "") { run(current, request) }
    }

    /**
     * Runs [work] (a generation or an upscale) as the studio's one job: [cancel] stops it, the status then names the
     * step or tile it stopped at, and a failure is shown as the error (after [errorPrefix]).
     */
    private fun launchWork(errorPrefix: String, work: suspend () -> Unit) {
        mutableState.update {
            it.copy(
                activity = DiffusionActivity.LOADING_MODEL,
                progress = null,
                preview = null,
                upscaleProgress = null,
                error = null,
                status = null,
            )
        }
        job = scope.launch {
            try {
                work()
            } catch (e: CancellationException) {
                val stoppedAt = mutableState.value.let { it.progress?.label ?: it.upscaleProgress?.label }
                val at = stoppedAt?.let { " at ${it.lowercase()}" }.orEmpty()
                mutableState.update { it.copy(status = "Cancelled$at") }
                throw e
            } catch (t: Throwable) {
                mutableState.update { it.copy(error = errorPrefix + t.describe()) }
            } finally {
                mutableState.update { it.copy(activity = DiffusionActivity.IDLE, preview = null) }
            }
        }
    }

    /** The request of the current settings, or `null` when nothing can run (an invalid setting is shown as an error). */
    @OptIn(ExperimentalKggmlApi::class)
    private fun requestOf(current: DiffusionStudioState, refine: Boolean): Request? {
        val allowed = if (refine) current.canRefine else current.canGenerate
        val init = if (refine) current.result?.image else null
        val seed = if (current.randomSeed) nextSeed() else current.seed
        // canRefine implies a result, so a refine always has its init image here.
        if (!allowed || closed || seed == null) return null
        return try {
            val params = DiffusionGenerationParams(
                prompt = current.prompt.trim(),
                negativePrompt = current.negativePrompt.trim(),
                width = current.width,
                height = current.height,
                sampleSteps = current.steps,
                cfgScale = current.cfgScale,
                seed = seed,
                loras = loraOf(current),
                preview = livePreviewOf(current),
                control = controlOf(current),
            )
            Request(params, seed, init, current.refineStrength)
        } catch (e: IllegalArgumentException) {
            mutableState.update { it.copy(error = "Invalid parameters: ${e.message}") }
            null
        }
    }

    /** Latent-projection previews of every step when [DiffusionStudioState.livePreview] is on (`null`: none). */
    @OptIn(ExperimentalKggmlApi::class)
    private fun livePreviewOf(current: DiffusionStudioState): DiffusionPreview? =
        if (current.livePreview) DiffusionPreview(mode = DiffusionPreviewMode.PROJECTION, everySteps = 1) else null

    /** Loads (or reuses) the engine for [current]'s model and configuration and runs [request] on it. */
    private suspend fun run(current: DiffusionStudioState, request: Request) {
        val config = BackendConfig(
            backend = current.backend,
            gpuLayers = if (current.backend == ComputeBackend.CPU_ONLY) 0 else BackendConfig.ALL_GPU_LAYERS,
            useDeviceProfile = current.useDeviceProfile,
        )
        val path = current.modelPath.trim()
        val controlNet = current.controlNetPath.trim().ifEmpty { null }
        val key = "sd:${path.length}:$path|${config.backend}" + (if (config.useDeviceProfile) "" else "|no-profile") +
            controlNet?.let { "|control:$it" }.orEmpty()
        // A different model or configuration: free the old engine's native memory before the new one loads.
        loadedKey?.takeIf { it != key }?.let { residents.removeAndAwait(it) }
        val lease = residents.lease(key) { open({ factory.open(path, config, controlNet) }, ImageGenerator::estimatedBytes) }
        loadedKey = key
        try {
            val generator = lease.resource
            mutableState.update {
                it.copy(
                    activity = DiffusionActivity.GENERATING,
                    loadedBackend = generator.activeBackend,
                    usesGpu = generator.usesGpu,
                    requestedConfig = config,
                    appliedConfig = generator.config,
                    fallbackReason = generator.backendFallbackReason,
                    deviceName = generator.activeDeviceName,
                    // Another model may have been chosen while this one loaded: its multiple is not this one's.
                    dimensionMultiple = if (it.modelPath.trim() == path) generator.dimensionMultiple else it.dimensionMultiple,
                )
            }
            val init = request.init
            val events = if (init != null) generator.refine(request.params, init, request.strength) else generator.generate(request.params)
            events.collect { event -> onEvent(event, request) }
        } finally {
            lease.close()
            // close() cannot remove an engine this work still leased: it is removed here.
            if (closed) residents.remove(key) else residents.refresh()
        }
    }

    /**
     * Opens an engine with [load] on the I/O dispatcher and returns it with its [estimatedBytes]; closes it again when
     * the studio closed or the load was cancelled.
     */
    private suspend fun <T : AutoCloseable> open(load: suspend () -> T, estimatedBytes: (T) -> Long): Pair<T, Long> {
        var opened: T? = null
        val engine = try {
            withContext(ioDispatcher) { load().also { opened = it } }
        } catch (e: CancellationException) {
            opened?.close()
            throw e
        }
        if (closed) {
            engine.close()
            throw CancellationException("Diffusion Studio closed")
        }
        return engine to estimatedBytes(engine)
    }

    /**
     * The installed upscaler models (from the Model Manager): keeps the chosen one while it is still installed, else
     * picks the first; none hides "Upscale". Ignored without an upscaler factory.
     */
    fun setUpscalerChoices(paths: List<String>) {
        if (upscalerFactory == null) return
        mutableState.update { state ->
            val path = state.upscalerPath?.takeIf { it in paths } ?: paths.firstOrNull()
            if (path == state.upscalerPath) state else state.copy(upscalerPath = path, upscalerScale = null)
        }
    }

    /** Uses the upscaler model at [path] for "Upscale" (the Model Manager's "Use for upscaling"). */
    fun useUpscaler(path: String) {
        if (upscalerFactory == null) return
        mutableState.update { if (it.upscalerPath == path) it else it.copy(upscalerPath = path, upscalerScale = null) }
    }

    /**
     * Upscales the current result with the upscaler model (`kggml-upscaler`, tile progress, cancellable with
     * [cancel]); the upscaled image replaces the result, so [export] saves it. The pixels are handed over without a
     * copy.
     */
    fun upscale() {
        val current = mutableState.value
        val upscalers = upscalerFactory
        if (!current.canUpscale || closed || upscalers == null) return
        // canUpscale implies a result and an upscaler model.
        val source = checkNotNull(current.result)
        val path = checkNotNull(current.upscalerPath)
        launchWork(errorPrefix = "Upscale failed: ") { runUpscale(upscalers, path, current.backend, source) }
    }

    /** Loads (or reuses) the upscaler at [path] on [backend] and upscales [source] with it. */
    private suspend fun runUpscale(upscalers: ResultUpscalerFactory, path: String, backend: ComputeBackend, source: GeneratedImage) {
        val config = BackendConfig(
            backend = backend,
            gpuLayers = if (backend == ComputeBackend.CPU_ONLY) 0 else BackendConfig.ALL_GPU_LAYERS,
        )
        val key = "esrgan:$path|${config.backend}"
        loadedUpscalerKey?.takeIf { it != key }?.let { residents.removeAndAwait(it) }
        val lease = residents.lease(key) { open({ upscalers.open(path, config) }, ResultUpscaler::estimatedBytes) }
        loadedUpscalerKey = key
        try {
            val upscaler = lease.resource
            val scale = upscaler.scale
            mutableState.update {
                it.copy(
                    activity = DiffusionActivity.UPSCALING,
                    upscalerScale = if (it.upscalerPath == path) scale else it.upscalerScale,
                )
            }
            upscaler.upscale(source.image).collect { step ->
                when (step) {
                    is UpscaleStep.Tile -> mutableState.update {
                        it.copy(upscaleProgress = UpscaleProgress(step.tile, step.totalTiles, step.secondsPerTile))
                    }

                    is UpscaleStep.Done -> onUpscaled(source, step.image, scale)
                }
            }
        } finally {
            lease.close()
            // close() cannot remove an engine this work still leased: it is removed here.
            if (closed) residents.remove(key) else residents.refresh()
        }
    }

    private fun onUpscaled(source: GeneratedImage, image: DiffusionImage, scale: Int) {
        val factor = (source.upscaledBy ?: 1) * scale
        mutableState.update {
            it.copy(
                result = source.copy(image = image, upscaledBy = factor),
                exportPath = joinExportPath(exportDirectory, "kggml-diffusion-${source.seed}-x$factor.png"),
                status = "Upscaled to ${image.width}x${image.height} (x$scale)",
            )
        }
    }

    @OptIn(ExperimentalKggmlApi::class)
    private fun onEvent(event: DiffusionEvent, request: Request) {
        when (event) {
            is DiffusionEvent.Progress -> mutableState.update {
                it.copy(progress = GenerationProgress(event.phase, event.step, event.totalSteps, event.secondsPerStep))
            }

            is DiffusionEvent.Preview -> mutableState.update {
                it.copy(preview = LivePreview(event.image, event.step, event.totalSteps))
            }

            is DiffusionEvent.ImageReady -> Unit // only for DiffusionGenerationParams.count > 1, which the studio never asks for

            is DiffusionEvent.Completed -> {
                val refined = request.init != null
                val seed = request.seed
                mutableState.update {
                    it.copy(
                        preview = null,
                        result = GeneratedImage(
                            event.image,
                            seed,
                            request.params.prompt,
                            request.params.sampleSteps,
                            request.params.cfgScale,
                            refinedWithStrength = if (refined) request.strength else null,
                        ),
                        exportPath = joinExportPath(exportDirectory, "kggml-diffusion-$seed.png"),
                        status = (if (refined) "Refined" else "Generated") +
                            " ${event.image.width}x${event.image.height} image (seed $seed)",
                    )
                }
            }

            is DiffusionEvent.Error -> throw event.exception
        }
    }

    /** Cancels the running generation or upscale (stable-diffusion.cpp stops after the current step or tile). */
    fun cancel() {
        job?.cancel()
    }

    /** Encodes the current image as PNG and writes it to [DiffusionStudioState.exportPath]. */
    fun export() {
        val current = mutableState.value
        val result = current.result ?: return
        if (!current.canExport) return
        val path = current.exportPath.trim()
        mutableState.update { it.copy(activity = DiffusionActivity.EXPORTING, error = null) }
        scope.launch {
            try {
                val size = withContext(ioDispatcher) {
                    val png = result.image.toPng()
                    writeFile(path, png)
                    png.size
                }
                mutableState.update { it.copy(status = "Exported PNG (${formatBytes(size.toLong())}) to $path") }
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                mutableState.update { it.copy(error = "Export failed: ${t.describe()}") }
            } finally {
                mutableState.update { it.copy(activity = DiffusionActivity.IDLE) }
            }
        }
    }

    override fun close() {
        if (closed) return
        closed = true
        job?.cancel()
        loadedKey?.let { residents.remove(it) }
        loadedUpscalerKey?.let { residents.remove(it) }
    }

    /** The studio's LoRA as `DiffusionGenerationParams.loras` (empty without one). */
    @OptIn(ExperimentalKggmlApi::class)
    private fun loraOf(state: DiffusionStudioState): List<DiffusionLora> =
        state.loraPath.trim().takeIf { it.isNotEmpty() }?.let { listOf(DiffusionLora(it, state.loraWeight)) }.orEmpty()

    /** The control image of the next generation: the edges, else the sketch at the requested size (`null`: none). */
    @OptIn(ExperimentalKggmlApi::class)
    private fun controlOf(state: DiffusionStudioState): DiffusionControl? {
        if (state.controlNetPath.isBlank()) return null
        val image = state.edges
            ?: state.sketch.takeIf { it.isNotEmpty() }?.let { rasterizeSketch(it, state.width, state.height) }
        return image?.let { DiffusionControl(it, state.controlStrength) }
    }

    private fun nextSeed(): Long = random.nextLong(0, MAX_SEED + 1)

    companion object {
        const val MAX_STEPS: Int = 50

        /** Width / height stepper increment: the smallest multiple every SD 1.x / 2.x / XL model accepts. */
        const val SIZE_STEP: Int = 64
        const val MAX_CFG: Float = 20f
        const val MAX_SEED: Long = 4_294_967_295L
        val SIZES: List<Int> = listOf(256, 384, 512)

        /** The largest width / height the studio offers. */
        const val MAX_SIZE: Int = 1024

        /** [value] rounded to the nearest multiple of [multiple], within `multiple..`[MAX_SIZE]. */
        fun snapToMultiple(value: Int, multiple: Int): Int {
            val rounded = ((value + multiple / 2) / multiple) * multiple
            return rounded.coerceIn(multiple, MAX_SIZE / multiple * multiple)
        }

        /** The largest result width / height "Upscale" takes (a x4 model then makes at most 4096 x 4096). */
        const val MAX_UPSCALE_INPUT: Int = MAX_SIZE

        private val FACTOR_IN_NAME = Regex("""(?i)(?:^|[^a-z0-9])(?:x([1-8])(?![0-9])|([1-8])x(?![a-z0-9]))""")

        /**
         * The upscale factor an ESRGAN file name states (`RealESRGAN_x4plus.pth`, `4x-UltraSharp.pth`), or `null`;
         * only a hint until the model has loaded (`ImageUpscaler.scale` decides).
         */
        fun upscaleFactorFromName(path: String): Int? {
            val name = path.substringAfterLast('/').substringAfterLast('\\')
            val match = FACTOR_IN_NAME.find(name) ?: return null
            return (match.groups[1] ?: match.groups[2])?.value?.toIntOrNull()
        }

        /** Channels of the RGB images the engine produces and "Refine" starts from. */
        const val RGB_CHANNELS: Int = 3

        /** Default image-to-image strength of "Refine". */
        const val DEFAULT_REFINE_STRENGTH: Float = 0.5f

        /** Smallest "Refine" strength the studio offers. */
        const val MIN_REFINE_STRENGTH: Float = 0.05f

        /** Rounds a "Refine" strength to 0.05 and clamps it to `0.05..1`. */
        fun normalizeStrength(strength: Float): Float =
            (kotlin.math.round(strength * STRENGTH_STEPS) / STRENGTH_STEPS).coerceIn(MIN_REFINE_STRENGTH, 1f)

        /** "Refine" strengths are multiples of `1 / STRENGTH_STEPS` (0.05). */
        private const val STRENGTH_STEPS: Float = 20f

        /** The largest LoRA strength (either sign) the studio offers. */
        const val MAX_LORA_WEIGHT: Float = 2f

        /** Rounds a LoRA strength to 0.05 and clamps it to `-2..2`. */
        fun normalizeLoraWeight(weight: Float): Float =
            (kotlin.math.round(weight * STRENGTH_STEPS) / STRENGTH_STEPS).coerceIn(-MAX_LORA_WEIGHT, MAX_LORA_WEIGHT)

        /** Default strength of the control image (stable-diffusion.cpp's). */
        const val DEFAULT_CONTROL_STRENGTH: Float = 0.9f

        /** The largest control strength the studio offers. */
        const val MAX_CONTROL_STRENGTH: Float = 2f

        /** Rounds a control strength to 0.05 and clamps it to `0..2`. */
        fun normalizeControlStrength(strength: Float): Float =
            (kotlin.math.round(strength * STRENGTH_STEPS) / STRENGTH_STEPS).coerceIn(0f, MAX_CONTROL_STRENGTH)

        /** Rounds CFG scale to 0.5 and clamps to `1..20`. */
        fun normalizeCfgScale(scale: Float): Float = (kotlin.math.round(scale * 2) / 2f).coerceIn(1f, MAX_CFG)
    }
}

/** PNG bytes of a generated image (RGB, RGBA or gray). */
fun DiffusionImage.toPng(): ByteArray = PngEncoder.encode(width, height, channels, pixels)

private fun joinExportPath(directory: String, name: String): String =
    if (directory.isEmpty()) {
        name
    } else if (directory.endsWith("/") || directory.endsWith("\\")) {
        directory + name
    } else {
        "$directory/$name"
    }
