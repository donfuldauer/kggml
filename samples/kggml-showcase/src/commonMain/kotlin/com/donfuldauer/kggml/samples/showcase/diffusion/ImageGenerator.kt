package com.donfuldauer.kggml.samples.showcase.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.diffusion.DiffusionEngine
import com.donfuldauer.kggml.diffusion.DiffusionEngineOptions
import com.donfuldauer.kggml.diffusion.DiffusionEvent
import com.donfuldauer.kggml.diffusion.DiffusionGenerationParams
import com.donfuldauer.kggml.diffusion.DiffusionImage
import com.donfuldauer.kggml.diffusion.DiffusionImageToImageParams
import com.donfuldauer.kggml.diffusion.DiffusionImages
import com.donfuldauer.kggml.diffusion.DiffusionModelFiles
import com.donfuldauer.kggml.diffusion.tokenizer.mistral.MistralTokenizer
import com.donfuldauer.kggml.diffusion.tokenizer.qwen.QwenTokenizer
import com.donfuldauer.kggml.diffusion.tokenizer.t5.T5Tokenizer
import com.donfuldauer.kggml.diffusion.tokenizer.umt5.Umt5Tokenizer
import com.donfuldauer.kggml.models.ModelInspector
import com.donfuldauer.kggml.models.defaultModelFileSystem
import com.donfuldauer.kggml.samples.showcase.models.ReleasableEngine
import kotlinx.coroutines.flow.Flow

/** A loaded text-to-image model used by the Diffusion Image Studio ([DiffusionImageGenerator] in the app). */
interface ImageGenerator : ReleasableEngine {
    val modelPath: String

    /** What the engine runs with (`InferenceEngine.backendConfig`: the requested one, device profile applied). */
    val config: BackendConfig

    /** The backend the model actually runs on (never [ComputeBackend.AUTO]). */
    val activeBackend: ComputeBackend
    val usesGpu: Boolean

    /** Why [activeBackend] is not the requested backend, or `null` (`InferenceEngine.backendFallbackReason`). */
    val backendFallbackReason: String? get() = null

    /** The GPU the model runs on, or `null` on the CPU (`InferenceEngine.activeDeviceName`). */
    val activeDeviceName: String? get() = null

    /**
     * The multiple the loaded model needs for the image width and height (`DiffusionModelInfo.dimensionMultiple`: 64
     * for SD 1.x / 2.x / XL, 8 or 16 for Flux, SD3 and other DiT models).
     */
    val dimensionMultiple: Int

    /** Estimated resident bytes (header-based estimate for GGUF, otherwise the file size). */
    val estimatedBytes: Long

    /**
     * One generation as progress events followed by the image (see `DiffusionEngine.generate`).
     *
     * @throws IllegalArgumentException at once, before any native work, when the size is not a multiple of
     *   [dimensionMultiple].
     */
    fun generate(params: DiffusionGenerationParams): Flow<DiffusionEvent>

    /**
     * Image-to-image: one generation that starts from [initImage] (exactly the requested size, RGB) noised by
     * [strength] in `(0, 1]` (see `DiffusionEngine.generate(params, imageToImage)`).
     */
    fun refine(params: DiffusionGenerationParams, initImage: DiffusionImage, strength: Float): Flow<DiffusionEvent>
}

/** Opens [ImageGenerator]s; may block on native model loading (called on the I/O dispatcher). */
fun interface ImageGeneratorFactory {
    /** [controlNetPath] (`null`: none) is the ControlNet `DiffusionGenerationParams.control` needs (#419). */
    suspend fun open(modelPath: String, config: BackendConfig, controlNetPath: String?): ImageGenerator

    /** The edges of [image], white on black, for a Canny ControlNet; CPU work, needs no model. */
    @OptIn(ExperimentalKggmlApi::class)
    fun edgesOf(image: DiffusionImage): DiffusionImage = DiffusionImages.cannyEdges(image)
}

/** Production [ImageGeneratorFactory] backed by `:kggml-diffusion`. */
object DiffusionImageGeneratorFactory : ImageGeneratorFactory {
    @OptIn(ExperimentalKggmlApi::class)
    override suspend fun open(modelPath: String, config: BackendConfig, controlNetPath: String?): ImageGenerator {
        // imageToImage loads the VAE encoder too, for the studio's "Refine" action.
        val options = DiffusionEngineOptions(imageToImage = true)
        installTokenizers()
        val engine = DiffusionEngine(DiffusionModelFiles(modelPath, controlNetPath = controlNetPath), config, options)
        val files = defaultModelFileSystem()
        val model = runCatching { ModelInspector.inspectFile(modelPath).estimatedPeakRam.totalBytes }
            .getOrElse { files.size(modelPath).coerceAtLeast(0) }
        val estimate = model + (controlNetPath?.let { files.size(it).coerceAtLeast(0) } ?: 0)
        return DiffusionImageGenerator(engine, modelPath, estimate)
    }
}

/**
 * The showcase opens any model file the user picks, so it ships every tokenizer add-on (#450): SD3 / FLUX.1 / Chroma
 * (T5), Wan (UMT5), Qwen-Image / Z-Image (Qwen2), FLUX.2 (Mistral). An app for SD 1.x / 2.x / XL needs none of them.
 * Idempotent.
 */
@OptIn(ExperimentalKggmlApi::class)
private fun installTokenizers() {
    T5Tokenizer.install()
    Umt5Tokenizer.install()
    QwenTokenizer.install()
    MistralTokenizer.install()
}

/** [ImageGenerator] over a [DiffusionEngine]. */
class DiffusionImageGenerator(
    private val engine: DiffusionEngine,
    override val modelPath: String,
    override val estimatedBytes: Long,
) : ImageGenerator {
    override val config: BackendConfig get() = engine.backendConfig
    override val activeBackend: ComputeBackend get() = engine.activeBackend
    override val usesGpu: Boolean get() = engine.usesGpu

    @OptIn(ExperimentalKggmlApi::class)
    override val backendFallbackReason: String? get() = engine.backendFallbackReason
    override val activeDeviceName: String? get() = engine.activeDeviceName
    override val dimensionMultiple: Int get() = engine.modelInfo.dimensionMultiple

    override fun generate(params: DiffusionGenerationParams): Flow<DiffusionEvent> = engine.generate(params)

    @OptIn(ExperimentalKggmlApi::class)
    override fun refine(params: DiffusionGenerationParams, initImage: DiffusionImage, strength: Float): Flow<DiffusionEvent> =
        engine.generate(params, DiffusionImageToImageParams(initImage, strength = strength))

    override suspend fun closeAndAwait() = engine.closeAndAwait()

    override fun close() = engine.close()
}
