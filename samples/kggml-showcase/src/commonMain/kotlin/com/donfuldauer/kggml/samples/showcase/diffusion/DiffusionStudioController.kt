package com.donfuldauer.kggml.samples.showcase.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.diffusion.DiffusionEvent
import com.donfuldauer.kggml.diffusion.DiffusionGenerationParams
import com.donfuldauer.kggml.diffusion.DiffusionImage
import com.donfuldauer.kggml.diffusion.DiffusionPhase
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
    EXPORTING("Exporting PNG…"),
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

/**
 * A finished image with the seed and settings that reproduce it; [refinedWithStrength] is the strength of the
 * image-to-image "Refine" that produced it (`null` for text-to-image).
 */
data class GeneratedImage(
    val image: DiffusionImage,
    val seed: Long,
    val prompt: String,
    val steps: Int,
    val cfgScale: Float,
    val refinedWithStrength: Float? = null,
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
    val canCancel: Boolean get() = activity == DiffusionActivity.GENERATING || activity == DiffusionActivity.LOADING_MODEL
    val canExport: Boolean get() = !isBusy && result != null && exportPath.isNotBlank()
}

/**
 * State holder of the Diffusion Image Studio. All public methods must be called on [scope]'s thread (the UI
 * thread); model loading and PNG export run on [ioDispatcher]. The engine is leased from [residents] for each
 * generation, so it can be evicted on low memory while idle.
 *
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
) : AutoCloseable {
    private val mutableState = MutableStateFlow(DiffusionStudioState(modelPath = initialModelPath, backend = initialBackend))
    val state: StateFlow<DiffusionStudioState> = mutableState.asStateFlow()

    private var job: Job? = null
    private var loadedKey: String? = null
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

    /** Image-to-image strength of "Refine", rounded to 0.05 and clamped to `0.05..1`. */
    fun setRefineStrength(strength: Float) = mutableState.update { it.copy(refineStrength = normalizeStrength(strength)) }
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
        mutableState.update {
            it.copy(
                seedText = request.seed.toString(),
                activity = DiffusionActivity.LOADING_MODEL,
                progress = null,
                error = null,
                status = null,
            )
        }
        job = scope.launch {
            try {
                run(current, request)
            } catch (e: CancellationException) {
                val at = mutableState.value.progress?.let { " at ${it.label.lowercase()}" }.orEmpty()
                mutableState.update { it.copy(status = "Cancelled$at") }
                throw e
            } catch (t: Throwable) {
                mutableState.update { it.copy(error = t.describe()) }
            } finally {
                mutableState.update { it.copy(activity = DiffusionActivity.IDLE) }
            }
        }
    }

    /** The request of the current settings, or `null` when nothing can run (an invalid setting is shown as an error). */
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
            )
            Request(params, seed, init, current.refineStrength)
        } catch (e: IllegalArgumentException) {
            mutableState.update { it.copy(error = "Invalid parameters: ${e.message}") }
            null
        }
    }

    /** Loads (or reuses) the engine for [current]'s model and configuration and runs [request] on it. */
    private suspend fun run(current: DiffusionStudioState, request: Request) {
        val config = BackendConfig(
            backend = current.backend,
            gpuLayers = if (current.backend == ComputeBackend.CPU_ONLY) 0 else BackendConfig.ALL_GPU_LAYERS,
            useDeviceProfile = current.useDeviceProfile,
        )
        val path = current.modelPath.trim()
        val key = "sd:$path|${config.backend}" + if (config.useDeviceProfile) "" else "|no-profile"
        // A different model or configuration: free the old engine's native memory before the new one loads.
        loadedKey?.takeIf { it != key }?.let { residents.removeAndAwait(it) }
        val lease = residents.lease(key) { open(path, config) }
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
            residents.refresh()
        }
    }

    /** Opens the engine on the I/O dispatcher; closes it again when the studio closed or the load was cancelled. */
    private suspend fun open(path: String, config: BackendConfig): Pair<ImageGenerator, Long> {
        var opened: ImageGenerator? = null
        val generator = try {
            withContext(ioDispatcher) { factory.open(path, config).also { opened = it } }
        } catch (e: CancellationException) {
            opened?.close()
            throw e
        }
        if (closed) {
            generator.close()
            throw CancellationException("Diffusion Studio closed")
        }
        return generator to generator.estimatedBytes
    }

    private fun onEvent(event: DiffusionEvent, request: Request) {
        when (event) {
            is DiffusionEvent.Progress -> mutableState.update {
                it.copy(progress = GenerationProgress(event.phase, event.step, event.totalSteps, event.secondsPerStep))
            }

            is DiffusionEvent.Completed -> {
                val refined = request.init != null
                val seed = request.seed
                mutableState.update {
                    it.copy(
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

    /** Cancels the running generation (stable-diffusion.cpp stops after the current step). */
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
