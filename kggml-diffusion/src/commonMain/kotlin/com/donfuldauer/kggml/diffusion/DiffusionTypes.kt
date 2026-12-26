package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceException

/**
 * The model files of a [DiffusionEngine] (UTF-8 paths to `.gguf`, `.safetensors` or `.ckpt` files).
 *
 * Exactly one of [modelPath] (a full checkpoint, e.g. Stable Diffusion 1.x / 2.x / XL) and [diffusionModelPath] (a
 * standalone diffusion model such as Flux, SD 3.5 or Z-Image, which needs its component files below) is required.
 * No path may contain a NUL character (native code reads them as C strings).
 *
 * @property modelPath full checkpoint containing the diffusion model, VAE and text encoders.
 * @property diffusionModelPath standalone diffusion model; pair it with the component files below.
 * @property vaePath optional VAE override.
 * @property taesdPath optional tiny autoencoder (faster, lower-quality decode).
 * @property clipLPath optional CLIP-L text encoder (SD 3 / Flux).
 * @property clipGPath optional CLIP-G text encoder (SD 3).
 * @property t5xxlPath optional T5-XXL text encoder (SD 3 / Flux).
 * @property llmPath optional LLM text encoder (Qwen-Image, Z-Image, ...).
 * @property controlNetPath optional ControlNet, which [DiffusionGenerationParams.control] needs: a file in the original
 *   (ldm / ControlNet 1.x) layout made for the loaded model, i.e. an SD 1.x ControlNet for an SD 1.x model, 2.x for 2.x
 *   and XL for XL. Files in the diffusers layout, other architectures and control LoRAs are not supported. Loading an
 *   unusable or mismatching file fails with a [com.donfuldauer.kggml.core.ModelLoadException]. New in 0.7.0.
 *
 * Experimental: the component-file set follows stable-diffusion.cpp's per-architecture loader, which still changes
 * (Flux, SD 3.5, new VAEs). The single-file `DiffusionEngine(modelPath)` factory is stable.
 *
 * @throws IllegalArgumentException when neither or both of [modelPath] and [diffusionModelPath] are set, or a path
 *   contains a NUL character.
 */
@ExperimentalKggmlApi
public data class DiffusionModelFiles(
    val modelPath: String? = null,
    val diffusionModelPath: String? = null,
    val vaePath: String? = null,
    val taesdPath: String? = null,
    val clipLPath: String? = null,
    val clipGPath: String? = null,
    val t5xxlPath: String? = null,
    val llmPath: String? = null,
    @IntroducedAt("0.7.0")
    val controlNetPath: String? = null,
) {
    init {
        require(!modelPath.isNullOrEmpty() || !diffusionModelPath.isNullOrEmpty()) {
            "modelPath or diffusionModelPath is required"
        }
        require(modelPath.isNullOrEmpty() || diffusionModelPath.isNullOrEmpty()) {
            "set either modelPath (full checkpoint) or diffusionModelPath (standalone diffusion model), not both"
        }
        // Native code reads the paths as C strings: an embedded NUL would cut one short and load its prefix's file.
        require(toRaw().none { it != null && '\u0000' in it }) { "model file paths must not contain NUL characters" }
    }

    /** The paths in `kggml_diffusion_context_params` order (`null` = unused). */
    internal fun toRaw(): List<String?> =
        listOf(modelPath, diffusionModelPath, vaePath, taesdPath, clipLPath, clipGPath, t5xxlPath, llmPath, controlNetPath)
            .map { it?.takeIf(String::isNotEmpty) }
}

/**
 * Diffusion-specific construction options of a [DiffusionEngine].
 *
 * @property gpuDevice index among the GPU devices of the selected kind (Metal / Vulkan).
 * @property allowBackendFallback when the requested backend is unavailable, fall back along
 *   [com.donfuldauer.kggml.core.ComputeBackend.fallback] (eventually CPU) instead of failing.
 * @property keepTextEncoderOnCpu run the text encoders on the CPU even with a GPU backend (saves GPU memory).
 * @property keepVaeOnCpu run the VAE on the CPU even with a GPU backend (saves GPU memory, slower decode).
 * @property weightType stable-diffusion.cpp `sd_type_t` (= `ggml_type`) to convert the weights to at load time;
 *   [WEIGHT_TYPE_AS_STORED] keeps them as stored.
 * @property imageToImage also load the VAE encoder, which image-to-image and inpainting
 *   ([DiffusionEngine.generate] with [DiffusionImageToImageParams]) need. It costs the encoder's weights in memory
 *   (about 34M parameters, roughly 70 MB in f16, for SD 1.x); the default `false` loads the decoder only (txt2img).
 *   Experimental (passing it uses experimental API): image-to-image is new in 0.5.0.
 * @property loraApplyMode how generations apply their LoRAs ([DiffusionGenerationParams.loras]):
 *   [DiffusionLoraApplyMode.AUTO] (the default) merges them into unquantized models and applies them at run time on
 *   quantized ones. Experimental (passing it uses experimental API): LoRAs are new in 0.6.0 (#411).
 * @property previewTaesdOnly with [DiffusionModelFiles.taesdPath] set, load the TAESD only for
 *   [DiffusionPreviewMode.TAESD] live previews ([DiffusionGenerationParams.preview]) while the final image keeps the
 *   full VAE (stable-diffusion.cpp `tae_preview_only`). The default `false` makes a `taesdPath` the decoder of the final
 *   image too (faster, lower quality). Ignored without a `taesdPath`. Experimental (passing it uses experimental API):
 *   live previews are new in 0.6.0.
 * @property keepControlNetOnCpu run the ControlNet ([DiffusionModelFiles.controlNetPath]) on the CPU even with a GPU
 *   backend: saves its weights in GPU memory (about 360M parameters, roughly 700 MB in f16, for SD 1.x), but every
 *   denoising step of a controlled generation then waits for the CPU. Ignored without a `controlNetPath`. Experimental
 *   (passing it uses experimental API): new in 0.7.0.
 */
public data class DiffusionEngineOptions(
    val gpuDevice: Int = 0,
    val allowBackendFallback: Boolean = true,
    val keepTextEncoderOnCpu: Boolean = false,
    val keepVaeOnCpu: Boolean = false,
    val weightType: Int = WEIGHT_TYPE_AS_STORED,
    @property:ExperimentalKggmlApi
    @IntroducedAt("0.5.0")
    val imageToImage: Boolean = false,
    @property:ExperimentalKggmlApi
    @IntroducedAt("0.6.0")
    val loraApplyMode: DiffusionLoraApplyMode = DiffusionLoraApplyMode.AUTO,
    @property:ExperimentalKggmlApi
    @IntroducedAt("0.6.0")
    val previewTaesdOnly: Boolean = false,
    @property:ExperimentalKggmlApi
    @IntroducedAt("0.7.0")
    val keepControlNetOnCpu: Boolean = false,
) {
    init {
        require(gpuDevice >= 0) { "gpuDevice must be >= 0, was $gpuDevice" }
        require(weightType >= WEIGHT_TYPE_AS_STORED) { "weightType must be >= $WEIGHT_TYPE_AS_STORED, was $weightType" }
    }

    /** Constants and factory functions of [DiffusionEngineOptions]. */
    public companion object {
        /** [weightType] sentinel: keep the weight types stored in the model files. */
        public const val WEIGHT_TYPE_AS_STORED: Int = -1
    }
}

/**
 * How a [DiffusionEngine] applies the LoRAs of a generation ([DiffusionGenerationParams.loras], #411). Chosen when the
 * engine loads ([DiffusionEngineOptions.loraApplyMode]).
 */
public enum class DiffusionLoraApplyMode(internal val nativeValue: Int) {
    /**
     * [MERGE] when every weight of the model is unquantized (F32 / F16 / BF16), [RUNTIME] as soon as one is quantized
     * (stable-diffusion.cpp's own choice). Experimental: new in 0.6.0.
     */
    @ExperimentalKggmlApi
    AUTO(0),

    /**
     * Merges each LoRA's delta into the model's weights before sampling: no extra cost per denoising step. A generation
     * whose LoRA set or weights differ from the previous generation's first subtracts the old deltas and adds the new
     * ones, one pass over every weight a changed LoRA patches (about as long as loading the LoRA again); an unchanged
     * set costs nothing. Memory-mapped weights ([com.donfuldauer.kggml.core.BackendConfig.useMmap]) that a LoRA
     * patches become private copies, so resident memory grows by the size of the patched weights. On quantized weights
     * every change re-quantizes them, and the rounding accumulates over changes: prefer [RUNTIME] (or [AUTO]) there.
     * A weight type the backend cannot quantize to fails with a [com.donfuldauer.kggml.core.InvalidInputException].
     * Experimental: new in 0.6.0.
     */
    @ExperimentalKggmlApi
    MERGE(1),

    /**
     * Leaves the weights untouched and adds each LoRA's contribution in every forward pass: the LoRA tensors stay in
     * memory (on the engine's backend) while generations use them, and each denoising step does extra work in
     * proportion to the LoRAs' rank and the number of patched layers. Exact with
     * quantized weights, and changing LoRAs between generations costs only loading them. Experimental: new in 0.6.0.
     */
    @ExperimentalKggmlApi
    RUNTIME(2),
}

/**
 * A LoRA adapter applied by one generation ([DiffusionGenerationParams.loras], #411): a `.safetensors`, `.ckpt` or
 * `.gguf` file in one of the layouts stable-diffusion.cpp converts on load (kohya / sd-scripts, diffusers / PEFT,
 * ComfyUI; LoRA, LoHa, LoKr and full-difference tensors), trained for the loaded model's architecture. Styles,
 * characters and concepts as well as speed-ups such as LCM-LoRA, Hyper-SD and Lightning are LoRAs.
 *
 * [DiffusionEngine.generate] checks every file before sampling and reports a
 * [com.donfuldauer.kggml.core.InvalidInputException] naming the file when it does not exist, is not a regular file,
 * cannot be read, is empty or is larger than [MAX_FILE_BYTES]. The first generation that uses a file also loads it
 * once on the CPU and checks it against the model (also an `InvalidInputException`, before any weight is touched) when
 * it is not a LoRA stable-diffusion.cpp can read, none of its tensors applies to the model (a LoRA for another
 * architecture), or a delta does not have the shape of the weight it patches (e.g. an SDXL LoRA on an SD 1.5 model).
 * Tensors that match no weight (e.g. text-encoder parts of a LoRA for a model loaded without that encoder) are
 * ignored. How the LoRA is applied, and what that costs, is [DiffusionEngineOptions.loraApplyMode].
 *
 * Experimental: marked on its constructor and properties, not the class, because the stable
 * [DiffusionGenerationParams] constructor names it (#293). New in 0.6.0.
 *
 * @property path the LoRA file; must not be empty or contain NUL characters.
 * @property weight how strongly it applies (the multiplier of its delta): `1` as trained, `0` no effect (the image is
 *   exactly the one without it, except after a [DiffusionLoraApplyMode.MERGE] into quantized weights, which
 *   re-quantizes them), negative values subtract it. Must be finite.
 */
public data class DiffusionLora @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi val path: String,
    @property:ExperimentalKggmlApi val weight: Float = 1f,
) {
    init {
        require(path.isNotEmpty()) { "path must not be empty" }
        require('\u0000' !in path) { "path must not contain NUL characters" }
        require(weight.isFinite()) { "weight must be finite, was $weight" }
    }

    /** Constants of [DiffusionLora]. */
    public companion object {
        /** Largest LoRA file a generation accepts, in bytes (8 GiB). Experimental: new in 0.6.0. */
        @ExperimentalKggmlApi
        public const val MAX_FILE_BYTES: Long = 8L * 1024 * 1024 * 1024
    }
}

/** stable-diffusion.cpp sampling method (`sample_method_t`). */
public enum class DiffusionSampler(internal val nativeValue: Int) {
    /** The model's own default (stable-diffusion.cpp picks per model, e.g. Euler A for SD 1.x). */
    MODEL_DEFAULT(-1),
    EULER(0),
    EULER_A(1),
    HEUN(2),
    DPM2(3),
    DPMPP_2S_A(4),
    DPMPP_2M(5),
    DPMPP_2M_V2(6),
    IPNDM(7),
    IPNDM_V(8),
    LCM(9),
    DDIM_TRAILING(10),
    TCD(11),
    RES_MULTISTEP(12),
    RES_2S(13),
    ER_SDE(14),
    EULER_CFG_PP(15),
    EULER_A_CFG_PP(16),
    ;

    internal companion object {
        fun fromNative(value: Int): DiffusionSampler? = entries.firstOrNull { it.nativeValue == value }
    }
}

/** stable-diffusion.cpp noise schedule (`scheduler_t`). */
public enum class DiffusionScheduler(internal val nativeValue: Int) {
    /** The model's own default. */
    MODEL_DEFAULT(-1),
    DISCRETE(0),
    KARRAS(1),
    EXPONENTIAL(2),
    AYS(3),
    GITS(4),
    SGM_UNIFORM(5),
    SIMPLE(6),
    SMOOTHSTEP(7),
    KL_OPTIMAL(8),
    LCM(9),
    BONG_TANGENT(10),
}

/**
 * One txt2img request. Validated on construction (including via [copy]); invalid values throw
 * [IllegalArgumentException] before any native call.
 *
 * @property prompt what to draw; must not be blank or contain NUL (U+0000).
 * @property negativePrompt what to steer away from (only used when [cfgScale] != 1); must not contain NUL.
 * @property width image width in pixels: a positive multiple of 8, at most [MAX_DIMENSION]. The loaded model may need
 *   a larger multiple ([DiffusionModelInfo.dimensionMultiple], 64 for SD 1.x / 2.x / XL), which
 *   [DiffusionEngine.generate] checks.
 * @property height image height in pixels: like [width].
 * @property sampleSteps denoising steps, `1..`[MAX_SAMPLE_STEPS]. Cancellation takes effect between steps.
 * @property cfgScale classifier-free guidance scale (finite, `>= 0`; `1` disables CFG and the negative prompt).
 * @property distilledGuidance guidance of distilled-guidance models such as Flux (finite, `>= 0`).
 * @property seed RNG seed; any negative value ([RANDOM_SEED]) picks a random one. The same seed, parameters,
 *   model and backend reproduce the same image.
 * @property sampler sampling method.
 * @property scheduler noise schedule.
 * @property clipSkip CLIP layers to skip, [CLIP_SKIP_MODEL_DEFAULT] (`-1`) = the model's default.
 * @property vaeTiling run the VAE in tiles (lower peak memory for large images): the decode (reported as
 *   [DiffusionPhase.VAE_TILES] progress) and, for image-to-image, the encode of the init image too (reported as
 *   [DiffusionPhase.VAE_ENCODE_TILES]). Recommended above about 768x768 on phones, where a non-tiled encode or decode
 *   of a large image has a high memory peak.
 * @property loras LoRA adapters to apply ([DiffusionLora]), at most [MAX_LORAS], each file at most once; empty (the
 *   default) generates with the model alone. Experimental (passing it uses experimental API): new in 0.6.0 (#411).
 * @property preview live previews of the picture forming while it denoises ([DiffusionEvent.Preview]), or `null` for
 *   none (the default). Experimental (reading it needs the opt-in; passing it to the constructor or to `copy` uses
 *   experimental API): live previews are new in 0.6.0.
 * @property count how many images one generation makes, `1..`[MAX_COUNT] (default 1). Image `i` uses the seed `seed + i`
 *   (a random [seed] is picked once, for the first image), and each arrives as a [DiffusionEvent.ImageReady]. The prompt
 *   is encoded and the [loras] are applied once for all of them. Every finished image stays in memory until the
 *   generation completes (`width * height * 3` bytes each, e.g. 3 MB at 1024x1024); the native peak is that of a single
 *   image plus one small latent per image, because the images are sampled and decoded one after the other. Without an
 *   init image, image `i` is the same as a single generation with `seed + i`; for image-to-image see
 *   [DiffusionEngine.generate]. Experimental (passing it uses experimental API): new in 0.7.0.
 * @property control a control image that steers the structure of the picture ([DiffusionControl]), or `null` for none
 *   (the default). Needs an engine loaded with [DiffusionModelFiles.controlNetPath]. Works for txt2img, image-to-image
 *   and batches. Experimental (passing it uses experimental API): new in 0.7.0.
 * @property cache a step cache that skips model runs to make the generation faster ([DiffusionCache]), or `null` for none
 *   (the default: every step runs the model). Experimental (passing it uses experimental API): new in 0.7.0.
 */
public data class DiffusionGenerationParams(
    val prompt: String,
    val negativePrompt: String = "",
    val width: Int = DEFAULT_SIZE,
    val height: Int = DEFAULT_SIZE,
    val sampleSteps: Int = DEFAULT_SAMPLE_STEPS,
    val cfgScale: Float = DEFAULT_CFG_SCALE,
    val distilledGuidance: Float = DEFAULT_DISTILLED_GUIDANCE,
    val seed: Long = RANDOM_SEED,
    val sampler: DiffusionSampler = DiffusionSampler.MODEL_DEFAULT,
    val scheduler: DiffusionScheduler = DiffusionScheduler.MODEL_DEFAULT,
    val clipSkip: Int = CLIP_SKIP_MODEL_DEFAULT,
    val vaeTiling: Boolean = false,
    @property:ExperimentalKggmlApi
    @IntroducedAt("0.6.0")
    val loras: List<DiffusionLora> = emptyList(),
    @property:ExperimentalKggmlApi
    @IntroducedAt("0.6.0")
    val preview: DiffusionPreview? = null,
    @property:ExperimentalKggmlApi
    @IntroducedAt("0.7.0")
    val count: Int = 1,
    @property:ExperimentalKggmlApi
    @IntroducedAt("0.7.0")
    val control: DiffusionControl? = null,
    @property:ExperimentalKggmlApi
    @IntroducedAt("0.7.0")
    val cache: DiffusionCache? = null,
) {
    init {
        require(prompt.isNotBlank()) { "prompt must not be blank" }
        // The native side reads C strings: a NUL would silently cut the prompt there (#387).
        require('\u0000' !in prompt) { "prompt must not contain NUL (U+0000)" }
        require('\u0000' !in negativePrompt) { "negativePrompt must not contain NUL (U+0000)" }
        requireDimension("width", width)
        requireDimension("height", height)
        require(sampleSteps in 1..MAX_SAMPLE_STEPS) { "sampleSteps must be in 1..$MAX_SAMPLE_STEPS, was $sampleSteps" }
        require(cfgScale.isFinite() && cfgScale >= 0f) { "cfgScale must be finite and >= 0, was $cfgScale" }
        require(distilledGuidance.isFinite() && distilledGuidance >= 0f) {
            "distilledGuidance must be finite and >= 0, was $distilledGuidance"
        }
        require(clipSkip == CLIP_SKIP_MODEL_DEFAULT || clipSkip >= 1) {
            "clipSkip must be $CLIP_SKIP_MODEL_DEFAULT (model default) or >= 1, was $clipSkip"
        }
        require(loras.size <= MAX_LORAS) { "at most $MAX_LORAS LoRAs per generation, got ${loras.size}" }
        val duplicate = loras.groupBy { it.path }.entries.firstOrNull { it.value.size > 1 }?.key
        require(duplicate == null) { "LoRA '$duplicate' is given more than once" }
        require(count in 1..MAX_COUNT) { "count must be in 1..$MAX_COUNT, was $count" }
        require(seed <= Long.MAX_VALUE - (count - 1)) { "seed $seed is too large for $count images (image i uses seed + i)" }
    }

    /** Constants and factory functions of [DiffusionGenerationParams]. */
    public companion object {
        /** Default [width] and [height] in pixels. */
        public const val DEFAULT_SIZE: Int = 512

        /** Default [sampleSteps]. */
        public const val DEFAULT_SAMPLE_STEPS: Int = 20

        /** Default [cfgScale]. */
        public const val DEFAULT_CFG_SCALE: Float = 7.0f

        /** Default [distilledGuidance] (used by guidance-distilled models such as Flux). */
        public const val DEFAULT_DISTILLED_GUIDANCE: Float = 3.5f

        /** [seed] sentinel: random seed. */
        public const val RANDOM_SEED: Long = -1L

        /** [clipSkip] sentinel: the model's default. */
        public const val CLIP_SKIP_MODEL_DEFAULT: Int = -1

        /** Largest accepted [width] / [height] (the native wrapper's limit). */
        public const val MAX_DIMENSION: Int = 16384

        /** Largest accepted [sampleSteps] (the native wrapper's limit). */
        public const val MAX_SAMPLE_STEPS: Int = 10000

        /** Most [loras] one generation accepts (the native wrapper's limit). Experimental: new in 0.6.0. */
        @ExperimentalKggmlApi
        public const val MAX_LORAS: Int = 16

        /** Largest accepted [count] (the native wrapper's limit). Experimental: new in 0.7.0. */
        @ExperimentalKggmlApi
        public const val MAX_COUNT: Int = 16

        /**
         * [width] and [height] must be multiples of this, for every model; the loaded model may need a larger multiple
         * ([DiffusionModelInfo.dimensionMultiple]).
         */
        public const val DIMENSION_MULTIPLE: Int = 8

        private fun requireDimension(name: String, value: Int) {
            require(value in DIMENSION_MULTIPLE..MAX_DIMENSION && value % DIMENSION_MULTIPLE == 0) {
                "$name must be a positive multiple of $DIMENSION_MULTIPLE, at most $MAX_DIMENSION, was $value"
            }
        }
    }
}

/**
 * An 8-bit image: packed bytes, row-major, no row padding, `width * height * channels` bytes.
 *
 * [DiffusionEngine] produces RGB images ([channels] = 3), copied out of the native buffer, which is already freed;
 * this object owns plain heap memory. It is also the input of image-to-image ([DiffusionImageToImageParams]): an RGB
 * init image and a 1-channel (grayscale) inpainting mask.
 *
 * @property width image width in pixels.
 * @property height image height in pixels.
 * @property channels bytes per pixel (3 for the RGB images [DiffusionEngine] produces, 1 for a mask).
 * @property pixels `width * height * channels` bytes, row-major, top row first.
 */
public class DiffusionImage(
    public val width: Int,
    public val height: Int,
    public val channels: Int,
    public val pixels: ByteArray,
) {
    init {
        require(width > 0 && height > 0) { "width / height must be > 0, was ${width}x$height" }
        require(channels in 1..4) { "channels must be in 1..4, was $channels" }
        require(pixels.size.toLong() == width.toLong() * height * channels) {
            "pixels has ${pixels.size} bytes, expected ${width.toLong() * height * channels} (${width}x${height}x$channels)"
        }
    }

    /** Byte offset of pixel ([x], [y]) in [pixels]. */
    public fun offsetOf(x: Int, y: Int): Int {
        require(x in 0 until width && y in 0 until height) { "($x, $y) is outside ${width}x$height" }
        return (y * width + x) * channels
    }

    /** Images are equal when their dimensions, channel count and pixel bytes are equal. */
    override fun equals(other: Any?): Boolean = other is DiffusionImage && width == other.width &&
        height == other.height && channels == other.channels && pixels.contentEquals(other.pixels)

    /** Hash of the dimensions, channel count and pixel bytes, consistent with [equals]. */
    override fun hashCode(): Int = ((width * 31 + height) * 31 + channels) * 31 + pixels.contentHashCode()

    /** The dimensions and channel count, without the pixel bytes. */
    override fun toString(): String = "DiffusionImage(${width}x${height}x$channels)"
}

/** How a live preview ([DiffusionPreview]) turns the sampler's latent into a picture. */
public enum class DiffusionPreviewMode {
    /**
     * A fixed linear latent-to-RGB projection: nearly free, blurry and color-approximate, computed at latent resolution
     * (1/8 of the image size) and scaled up. Needs no extra weights; models without a known projection send no previews.
     * Experimental: new in 0.6.0.
     */
    @ExperimentalKggmlApi
    PROJECTION,

    /**
     * A decode with the tiny autoencoder of [DiffusionModelFiles.taesdPath] (TAESD): close to the final picture at a
     * fraction of a VAE decode's cost. Requires a `taesdPath`; see [DiffusionEngineOptions.previewTaesdOnly].
     * Experimental: new in 0.6.0.
     */
    @ExperimentalKggmlApi
    TAESD,

    /**
     * A full VAE decode: the most faithful preview, about as slow as the final decode, once per preview. Experimental:
     * new in 0.6.0.
     */
    @ExperimentalKggmlApi
    VAE,
    ;

    /** `KGGML_DIFFUSION_PREVIEW_*` (stable-diffusion.cpp `preview_t`): the entries in their order, from 1. */
    internal val nativeValue: Int get() = ordinal + 1
}

/**
 * Live previews of a generation ([DiffusionGenerationParams.preview]): every [everySteps] denoising steps the engine
 * emits a [DiffusionEvent.Preview] with the picture forming, so an app can show it and let the user cancel a bad seed
 * early. Previews never stall the sampler: a collector that is slower than the previews only gets the newest one.
 *
 * Experimental: new in 0.6.0; video frames and more preview sources may reshape it.
 *
 * @property mode how the preview is computed; [DiffusionPreviewMode.PROJECTION] (the default) is nearly free, the
 *   decodes cost time on every preview.
 * @property everySteps a preview after every this many denoising steps (`1..`[DiffusionGenerationParams.MAX_SAMPLE_STEPS]):
 *   steps `everySteps`, `2 * everySteps`, ...
 * @property denoised `true` (the default) previews the sampler's estimate of the final image after each step; `false`
 *   previews the noisy input of the step instead (mostly noise until the last steps).
 * @throws IllegalArgumentException when [everySteps] is out of range.
 */
public class DiffusionPreview @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi
    public val mode: DiffusionPreviewMode = DiffusionPreviewMode.PROJECTION,
    @property:ExperimentalKggmlApi
    public val everySteps: Int = 1,
    @property:ExperimentalKggmlApi
    public val denoised: Boolean = true,
) {
    init {
        require(everySteps in 1..DiffusionGenerationParams.MAX_SAMPLE_STEPS) {
            "everySteps must be in 1..${DiffusionGenerationParams.MAX_SAMPLE_STEPS}, was $everySteps"
        }
    }

    /** Previews are equal when their mode, interval and denoised choice are equal. */
    override fun equals(other: Any?): Boolean = other is DiffusionPreview && mode == other.mode &&
        everySteps == other.everySteps && denoised == other.denoised

    /** Hash of the mode, interval and denoised choice, consistent with [equals]. */
    override fun hashCode(): Int = (mode.hashCode() * 31 + everySteps) * 31 + denoised.hashCode()

    /** The mode, interval and denoised choice. */
    override fun toString(): String = "DiffusionPreview(mode=$mode, everySteps=$everySteps, denoised=$denoised)"
}

/**
 * The ControlNet input of a generation ([DiffusionGenerationParams.control]): an image whose structure (edges, depth,
 * pose, a scribble, ...) the generated picture follows. What the image must show is defined by the ControlNet loaded as
 * [DiffusionModelFiles.controlNetPath]; for a Canny ControlNet [DiffusionImages.cannyEdges] makes it from any picture.
 *
 * The pixel array is passed to native code as it is, without a copy: do not modify it until the generation has finished.
 *
 * Experimental: new in 0.7.0; several ControlNets or a step range may reshape it.
 *
 * @property image the control image: RGB (3 channels), at most [DiffusionGenerationParams.MAX_DIMENSION] pixels per side.
 *   An image of another size than the request is stretched to [DiffusionGenerationParams.width] x
 *   [DiffusionGenerationParams.height] with nearest-neighbour sampling: it is not cropped, so another aspect ratio
 *   distorts it, and thin lines can break up. Best give it at the size of the request.
 * @property strength how strongly the control image steers every denoising step: finite and `>= 0`. `0` generates exactly
 *   the picture without it, `1` applies the ControlNet as trained.
 * @throws IllegalArgumentException when [image] is not RGB or too large, or [strength] is negative or not finite.
 */
public class DiffusionControl @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi
    public val image: DiffusionImage,
    @property:ExperimentalKggmlApi
    public val strength: Float = DEFAULT_STRENGTH,
) {
    init {
        requireRgb("control image", image)
        require(strength.isFinite() && strength >= 0f) { "strength must be finite and >= 0, was $strength" }
    }

    /** Controls are equal when their images (by content) and strengths are equal. */
    override fun equals(other: Any?): Boolean =
        other is DiffusionControl && strength == other.strength && image == other.image

    /** Hash of the image and the strength, consistent with [equals]. */
    // Adding 0 turns -0 into 0: they are equal, but their hashes differ.
    override fun hashCode(): Int = image.hashCode() * 31 + (strength + 0f).hashCode()

    /** The image's dimensions and the strength, never the pixel bytes. */
    override fun toString(): String = "DiffusionControl(image=$image, strength=$strength)"

    /** Constants of [DiffusionControl]. */
    public companion object {
        /** Default [strength] (stable-diffusion.cpp's default). Experimental: new in 0.7.0. */
        @ExperimentalKggmlApi
        public const val DEFAULT_STRENGTH: Float = 0.9f
    }
}

/** Requires the 3 channels and the size limit the native layer accepts of an input image. */
internal fun requireRgb(name: String, image: DiffusionImage) {
    require(image.channels == RGB_CHANNELS) {
        "$name must have $RGB_CHANNELS channels (RGB), was ${image.channels}; drop the alpha channel first"
    }
    val max = DiffusionGenerationParams.MAX_DIMENSION
    require(image.width <= max && image.height <= max) {
        "$name must be at most $max pixels per side, was ${image.width}x${image.height}"
    }
}

private const val RGB_CHANNELS = 3

/** Which part of a generation a [DiffusionEvent.Progress] belongs to. */
public enum class DiffusionPhase {
    /**
     * Denoising steps of the sampler. `totalSteps` = [DiffusionGenerationParams.sampleSteps] for most samplers; for
     * image-to-image it is what the sampler runs, `floor(sampleSteps * strength) + 1` for a strength below 1 (e.g. 16
     * of 20 at 0.75) and `sampleSteps` at 1.
     */
    DENOISING,

    /** Tiles of a tiled VAE decode ([DiffusionGenerationParams.vaeTiling]), reported after the denoising steps. */
    VAE_TILES,

    /**
     * Tiles of a tiled VAE encode ([DiffusionGenerationParams.vaeTiling]) of an image-to-image request, reported before
     * [DENOISING], once per encoded image (twice for dedicated inpainting checkpoints, which also encode the masked
     * image). Experimental: new in 0.5.0 with image-to-image.
     */
    @ExperimentalKggmlApi
    VAE_ENCODE_TILES,
}

/**
 * The init image (and optional inpainting mask) of an image-to-image generation
 * ([DiffusionEngine.generate] with an engine loaded with [DiffusionEngineOptions.imageToImage]). Validated on
 * construction; invalid values throw [IllegalArgumentException].
 *
 * The pixel arrays are passed to native code as they are, without a copy: do not modify them until the generation
 * has finished (its flow completed, or [DiffusionEngine.generateImage] returned).
 *
 * @property initImage the start image: RGB (3 channels), exactly [DiffusionGenerationParams.width] x
 *   [DiffusionGenerationParams.height]. Drop an alpha channel yourself; the VAE encoder needs 3 channels.
 * @property mask optional inpainting mask: 1 channel, the [initImage]'s size. A byte `>=` [MASK_THRESHOLD] (white)
 *   is repainted, `<` [MASK_THRESHOLD] (black) keeps the init image. `null` denoises the whole image.
 * @property strength how far the init image is noised, in `(0, 1]`: low values stay close to it, `1` ignores it
 *   (except the kept region of a [mask]). The sampler runs `floor(sampleSteps * strength) + 1` steps below 1.
 *
 * Experimental: new in 0.5.0; edit-model reference images, ControlNet and other inputs may reshape it.
 */
@ExperimentalKggmlApi
public class DiffusionImageToImageParams(
    public val initImage: DiffusionImage,
    public val mask: DiffusionImage? = null,
    public val strength: Float = DEFAULT_STRENGTH,
) {
    init {
        require(initImage.channels == RGB_CHANNELS) {
            "initImage must have $RGB_CHANNELS channels (RGB), was ${initImage.channels}; drop the alpha channel first"
        }
        if (mask != null) {
            require(mask.channels == 1) { "mask must have 1 channel, was ${mask.channels}" }
            require(mask.width == initImage.width && mask.height == initImage.height) {
                "mask must be the initImage's size ${initImage.width}x${initImage.height}, was ${mask.width}x${mask.height}"
            }
        }
        require(strength.isFinite() && strength > 0f && strength <= 1f) { "strength must be in (0, 1], was $strength" }
    }

    /** The dimensions and the strength, never the pixel bytes. */
    override fun toString(): String =
        "DiffusionImageToImageParams(initImage=$initImage, mask=${mask ?: "none"}, strength=$strength)"

    /** Constants of [DiffusionImageToImageParams]. */
    public companion object {
        /** Default [strength] (stable-diffusion.cpp's default). */
        public const val DEFAULT_STRENGTH: Float = 0.75f

        /** Mask bytes at or above this value are repainted, below it kept. */
        public const val MASK_THRESHOLD: Int = 128

        private const val RGB_CHANNELS = 3
    }
}

/** Events of one [DiffusionEngine.generate] collection. */
public sealed interface DiffusionEvent {
    /**
     * Progress of the running generation. [step] is `0` when a phase starts, then `1..`[totalSteps] after each
     * completed step. Cancellation takes effect at these step boundaries.
     *
     * @property phase the part of the generation being reported.
     * @property step completed steps of [phase], `0..`[totalSteps].
     * @property totalSteps number of steps of [phase].
     * @property secondsPerStep stable-diffusion.cpp's timing estimate (`0` when unknown).
     * @property imageIndex the image being worked on, `0 until `[DiffusionGenerationParams.count]. Every image of a batch
     *   is denoised first, then they are decoded in the same order, so with [DiffusionPhase.VAE_TILES] progress the index
     *   starts again at 0. Always 0 for a single image. Experimental: new in 0.7.0.
     */
    public data class Progress(
        val phase: DiffusionPhase,
        val step: Int,
        val totalSteps: Int,
        val secondsPerStep: Float,
        @property:ExperimentalKggmlApi
        @IntroducedAt("0.7.0")
        val imageIndex: Int = 0,
    ) : DiffusionEvent {
        init {
            require(totalSteps >= 0) { "totalSteps must be >= 0, was $totalSteps" }
            require(step in 0..maxOf(totalSteps, 0)) { "step must be in 0..$totalSteps, was $step" }
        }
    }

    /**
     * A live preview of the picture forming ([DiffusionGenerationParams.preview]), emitted only when previews were
     * requested. It is emitted before the [Progress] of the same denoising step. When the collector lags, older
     * previews are dropped and only the newest one is delivered, in the place of the oldest undelivered one: its [step]
     * may then be ahead of the [Progress] events around it, so pair a preview with a step by [step], not by order.
     * No preview follows [Completed] or [Error].
     *
     * Experimental: new in 0.6.0. A `when` over [DiffusionEvent] needs a branch for it (or `else`).
     *
     * @property step the denoising step the preview shows, `1..`[totalSteps].
     * @property totalSteps the denoising steps of the generation (as in [Progress] of [DiffusionPhase.DENOISING]).
     * @property image the RGB preview, [DiffusionGenerationParams.width] x [DiffusionGenerationParams.height] (a
     *   [DiffusionPreviewMode.PROJECTION] preview is scaled up from latent resolution). The engine copied it out of
     *   native memory; it is the collector's to keep.
     * @property imageIndex the image of the batch the preview shows, `0 until `[DiffusionGenerationParams.count].
     */
    @ExperimentalKggmlApi
    public data class Preview(
        val step: Int,
        val totalSteps: Int,
        val image: DiffusionImage,
        @IntroducedAt("0.7.0")
        val imageIndex: Int = 0,
    ) : DiffusionEvent {
        init {
            require(step >= 0) { "step must be >= 0, was $step" }
            require(totalSteps >= 0) { "totalSteps must be >= 0, was $totalSteps" }
        }
    }

    /**
     * One finished image of a batch, emitted as soon as its VAE decode is done; only when
     * [DiffusionGenerationParams.count] is greater than 1 (a single image arrives with [Completed] alone). stable-diffusion.cpp
     * denoises every image before it decodes the first, so the first [ImageReady] follows the denoising steps of the whole
     * batch. Images received before an [Error] or a cancellation are complete and can be kept.
     *
     * Experimental: new in 0.7.0. A `when` over [DiffusionEvent] needs a branch for it (or `else`).
     *
     * @property index position in the batch, `0 until `[DiffusionGenerationParams.count], in order.
     * @property seed the seed of this image: a generation with it and a `count` of 1 makes the same image (image-to-image:
     *   see [DiffusionEngine.generate]). With a random [DiffusionGenerationParams.seed] it is the one that was picked.
     * @property image the RGB image, also in [Completed.images] later.
     */
    @ExperimentalKggmlApi
    public data class ImageReady(
        val index: Int,
        val seed: Long,
        val image: DiffusionImage,
    ) : DiffusionEvent

    /**
     * The generation finished. This is the last event.
     *
     * @property image the generated image; the first one of a batch.
     * @property images every generated image, in order ([DiffusionGenerationParams.count] of them; the same instances
     *   [ImageReady] delivered). Experimental: new in 0.7.0.
     * @property cachedSteps how many denoising steps reused or predicted the model's output instead of running the model
     *   ([DiffusionGenerationParams.cache]), summed over the images of a batch; 0 without a cache. A sampler that runs the
     *   model twice per step can count a step twice with [DiffusionCacheMode.SPECTRUM]. Experimental: new in 0.7.0.
     */
    public data class Completed(
        val image: DiffusionImage,
        @property:ExperimentalKggmlApi
        @IntroducedAt("0.7.0")
        val images: List<DiffusionImage> = listOf(image),
        @property:ExperimentalKggmlApi
        @IntroducedAt("0.7.0")
        val cachedSteps: Int = 0,
    ) : DiffusionEvent

    /**
     * A typed failure. It is terminal: no event follows it and the flow then completes normally.
     *
     * @property exception the typed failure.
     */
    public data class Error(val exception: InferenceException) : DiffusionEvent
}

/** Static properties of a loaded diffusion model. */
public data class DiffusionModelInfo(
    /** `true` if the model can generate images (txt2img). */
    val supportsImageGeneration: Boolean,
    /** stable-diffusion.cpp's default sampler for this model ([DiffusionSampler.MODEL_DEFAULT] if unknown). */
    val defaultSampler: DiffusionSampler,
    /** CPU threads stable-diffusion.cpp uses. */
    val threads: Int,
    /**
     * [DiffusionGenerationParams.width] and [DiffusionGenerationParams.height] must be multiples of this for the
     * loaded model: 64 for SD 1.x / 2.x / XL, 8 or 16 for Flux, SD3 and other DiT models. [DiffusionEngine.generate]
     * rejects other sizes with an [IllegalArgumentException] before any native work; fit a size with
     * `maxOf(dimensionMultiple, size / dimensionMultiple * dimensionMultiple)` (520 -> 512, and 32 -> 64 rather than
     * 0). Always a positive multiple of [DiffusionGenerationParams.DIMENSION_MULTIPLE].
     */
    @IntroducedAt("0.3.0") val dimensionMultiple: Int = DiffusionGenerationParams.DIMENSION_MULTIPLE,
    /**
     * `true` when the engine loaded the VAE encoder ([DiffusionEngineOptions.imageToImage]), so image-to-image and
     * inpainting are available. Experimental: new in 0.5.0 with image-to-image.
     */
    @property:ExperimentalKggmlApi
    @IntroducedAt("0.5.0")
    val supportsImageToImage: Boolean = false,
    /**
     * The step caches this model supports ([DiffusionGenerationParams.cache]): [DiffusionCacheMode.UCACHE] and
     * [DiffusionCacheMode.SPECTRUM] for UNets (SD 1.x / 2.x / XL), [DiffusionCacheMode.EASYCACHE],
     * [DiffusionCacheMode.DBCACHE] and [DiffusionCacheMode.SPECTRUM] for DiT models. Experimental: new in 0.7.0.
     */
    @property:ExperimentalKggmlApi
    @IntroducedAt("0.7.0")
    val supportedCacheModes: Set<DiffusionCacheMode> = emptySet(),
)

/**
 * Version information of the native diffusion library.
 *
 * @property moduleVersion version of the Kggml diffusion wrapper (`kggml_diffusion`).
 * @property stableDiffusionCppVersion version string reported by stable-diffusion.cpp.
 * @property stableDiffusionCppCommit upstream stable-diffusion.cpp commit the library is pinned to (see `NOTICE`).
 * @property systemInfo stable-diffusion.cpp / ggml CPU feature summary (`sd_get_system_info()`).
 */
public data class DiffusionNativeInfo(
    val moduleVersion: String,
    val stableDiffusionCppVersion: String,
    val stableDiffusionCppCommit: String,
    val systemInfo: String,
)
