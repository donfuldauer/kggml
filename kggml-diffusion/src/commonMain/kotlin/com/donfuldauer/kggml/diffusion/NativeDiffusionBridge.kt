package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.NativeFailureException
import kotlin.concurrent.atomics.AtomicReference

/**
 * Raw, 1:1 view of the `kggml_diffusion.h` C ABI.
 *
 * Implemented by the JNI bridge (Android, JVM Desktop), the Kotlin/Native cinterop bridge (iOS), and by fakes in
 * tests. Methods return raw native values (status codes, opaque `Long` handles); translation into Kotlin types and
 * typed exceptions happens once, in [DiffusionEngine].
 *
 * [generate] copies the RGB8 result into a `ByteArray` and **always** releases the native buffer with
 * `kggml_diffusion_image_free()` before returning, on every path. Text crosses as UTF-8.
 *
 * Contract: [lastError] must be called on the same thread, immediately after the failing call (the native
 * diagnostic message is thread-local). Every method taking a handle except [requestAbort] and [abortRequested]
 * must be called from the owning engine's serial dispatcher.
 */
internal interface NativeDiffusionBridge {
    fun moduleVersion(): String

    fun upstreamVersion(): String

    fun upstreamCommit(): String

    fun systemInfo(): String

    fun statusName(status: Int): String

    fun lastError(): String

    fun contextCreate(params: RawContextParams): RawHandleResult

    fun contextFree(context: Long)

    fun contextInfo(context: Long): RawContextInfo

    /** Lock-free, any thread. */
    fun requestAbort(context: Long)

    fun clearAbort(context: Long)

    /** Lock-free, any thread. */
    fun abortRequested(context: Long): Boolean

    /**
     * `kggml_diffusion_register_vocab()` (#450): [address] is the `const kggml_diffusion_vocab_data *` a tokenizer
     * add-on's library returned; process-wide, any thread. Returns the status.
     */
    fun registerVocab(address: Long): Int

    /** `kggml_diffusion_vocab_registered()`: whether a vocabulary of [kind] (`kggml_diffusion_vocab_kind`) is registered. */
    fun vocabRegistered(kind: Int): Boolean

    /**
     * `kggml_diffusion_generate()` (txt2img, or image-to-image with [RawGenerateParams.initImage]). The init / mask
     * pixels are the caller's arrays: the bridge passes them to native code without a Kotlin-side copy. [listener]
     * receives every progress point on the calling thread while the call runs, and every live preview the request
     * asks for ([RawGenerateParams.previewMode], #410; none without a listener). The images of a batch
     * ([RawGenerateParams.count] > 1, #422) go to the listener's `onImage`, and the result then carries only the status;
     * a batch without a listener is INVALID_ARGUMENT. Abort is driven by the context's
     * latched abort flag ([requestAbort]); no abort callback is used.
     */
    fun generate(context: Long, params: RawGenerateParams, listener: DiffusionProgressListener?): RawImageResult

    /**
     * `kggml_diffusion_canny_edges()` (#419) of the RGB [image] into [out] (the size of its pixels). Needs no context;
     * any thread. Returns the status.
     */
    fun cannyEdges(image: RawImageInput, params: RawCannyParams, out: ByteArray): Int
}

/**
 * Receives `kggml_diffusion_progress_callback` notifications on the thread running [NativeDiffusionBridge.generate],
 * with the `kggml_diffusion_progress_phase()` of each point ([DiffusionNativePhase]), and the requested live previews
 * (`kggml_diffusion_preview_callback`, #410) and images of a batch (`kggml_diffusion_image_callback`, #422).
 * `imageIndex` is `kggml_diffusion_progress_image_index()`. Implementations must not throw; a throwable is treated as an abort
 * request by the bridges.
 *
 * The JNI bridge invokes [onProgress] (signature `(IIIFI)V`), [onPreview] (`(IIII[BI)V`) and [onImage] (`(IJII[B)V`) by
 * name; keep them stable.
 */
internal fun interface DiffusionProgressListener {
    fun onProgress(phase: Int, step: Int, totalSteps: Int, secondsPerStep: Float, imageIndex: Int)

    /**
     * A live preview of denoising [step] of [totalSteps]: [pixels] is a `width * height * 3` RGB8 copy the listener
     * owns. Default: ignored.
     */
    @Suppress("LongParameterList") // Called by name from JNI, so it takes plain values instead of a frame object.
    fun onPreview(step: Int, totalSteps: Int, width: Int, height: Int, pixels: ByteArray, imageIndex: Int) {}

    /**
     * Image [index] of a batch, just decoded; it was sampled with [seed]. [pixels] is a `width * height * 3` RGB8 copy
     * the listener owns. Only called for [RawGenerateParams.count] > 1. Default: ignored.
     */
    fun onImage(index: Int, seed: Long, width: Int, height: Int, pixels: ByteArray) {}
}

/** `KGGML_DIFFUSION_PHASE_*` values of `kggml_diffusion_progress_phase()`. */
internal object DiffusionNativePhase {
    const val NONE: Int = -1
    const val DENOISING: Int = 0
    const val VAE_DECODE: Int = 1
    const val VAE_ENCODE: Int = 2
}

/** `kggml_diffusion_context_params`. [paths] holds the 9 model paths in C struct order (`null` = unused). */
internal data class RawContextParams(
    val paths: List<String?>,
    val backend: Int,
    val gpuDevice: Int,
    val threads: Int,
    val useMmap: Boolean,
    val flashAttention: Boolean,
    val offloadParamsToCpu: Boolean,
    val keepClipOnCpu: Boolean,
    val keepVaeOnCpu: Boolean,
    val vaeDecodeOnly: Boolean,
    val weightType: Int,
    /** `lora_apply_mode` (#411, `KGGML_DIFFUSION_LORA_APPLY_*`). */
    val loraApplyMode: Int = 0,
    /** `tae_preview_only` (#410): the TAESD only decodes previews, the final image keeps the VAE. */
    val taePreviewOnly: Boolean = false,
    /** `keep_control_net_on_cpu` (#419): the ControlNet runs on the CPU of a GPU context. */
    val keepControlNetOnCpu: Boolean = false,
) {
    init {
        require(paths.size == PATH_COUNT) { "expected $PATH_COUNT paths, got ${paths.size}" }
    }

    companion object {
        const val PATH_COUNT: Int = 9
    }
}

/** `kggml_diffusion_context_info`. */
internal data class RawContextInfo(
    val status: Int,
    val backend: Int = 0,
    val usesGpu: Boolean = false,
    val threads: Int = 0,
    val supportsImageGeneration: Boolean = false,
    val defaultSampleMethod: Int = -1,
    /** `spatial_multiple`: width / height must be multiples of this for the loaded model (#304). */
    val spatialMultiple: Int = 0,
    /** `vae_encoder`: the context loaded the VAE encoder and accepts init images (#291). */
    val vaeEncoder: Boolean = false,
    /** `cache_modes` (#423): bit mask of `1 << KGGML_DIFFUSION_CACHE_*`. */
    val cacheModes: Int = 0,
)

/** `kggml_diffusion_generate_params`. */
internal data class RawGenerateParams(
    val prompt: String,
    val negativePrompt: String,
    val width: Int,
    val height: Int,
    val sampleSteps: Int,
    val cfgScale: Float,
    val distilledGuidance: Float,
    val sampleMethod: Int,
    val scheduler: Int,
    val seed: Long,
    val clipSkip: Int,
    val vaeTiling: Boolean,
    /** `init_image` (#291), `null` = txt2img. */
    val initImage: RawImageInput? = null,
    /** `mask_image` (#291), `null` = no mask. */
    val mask: RawImageInput? = null,
    /** `strength`, only read with [initImage]. */
    val strength: Float = DiffusionImageToImageParams.DEFAULT_STRENGTH,
    /** `loras` / `lora_count` (#411), empty = none. */
    val loras: List<RawLora> = emptyList(),
    /** `preview_mode` (#410, `KGGML_DIFFUSION_PREVIEW_*`), [PREVIEW_NONE] = no previews. */
    val previewMode: Int = PREVIEW_NONE,
    /** `preview_interval`: a preview every this many denoising steps. */
    val previewInterval: Int = 1,
    /** `preview_noisy`: preview the noisy input of a step instead of its denoised estimate. */
    val previewNoisy: Boolean = false,
    /** `batch_count` (#422): with more than one image they go to [DiffusionProgressListener.onImage]. */
    val count: Int = 1,
    /** `control_image` (#419), `null` = none; any size, native code stretches it to the request. */
    val controlImage: RawImageInput? = null,
    /** `control_strength`, only read with [controlImage]. */
    val controlStrength: Float = DiffusionControl.DEFAULT_STRENGTH,
    /** `cache` (#423), `null` = `KGGML_DIFFUSION_CACHE_NONE`. */
    val cache: RawStepCache? = null,
) {
    companion object {
        /** `KGGML_DIFFUSION_PREVIEW_NONE`. */
        const val PREVIEW_NONE: Int = 0
    }
}

/** `kggml_diffusion_cache_params` (#423). */
internal data class RawStepCache(
    val mode: Int,
    val threshold: Float,
    val startFraction: Float,
    val endFraction: Float,
    val errorDecay: Float,
    val relativeThreshold: Boolean,
    val resetErrorOnCompute: Boolean,
    val spectrumBlend: Float,
    val spectrumDegree: Int,
    val spectrumRegularization: Float,
    val spectrumWindow: Int,
    val spectrumWindowGrowth: Float,
    val spectrumWarmupSteps: Int,
) {
    companion object {
        /** `threshold` / `end_fraction`: the default of the mode. */
        const val MODE_DEFAULT: Float = -1f
    }
}

/** The settings of `kggml_diffusion_canny_edges()` (#419). */
internal data class RawCannyParams(
    val highThreshold: Float,
    val lowThreshold: Float,
    val weak: Float,
    val strong: Float,
    val inverse: Boolean,
)

/** A `kggml_diffusion_lora` (#411). */
internal data class RawLora(val path: String, val weight: Float)

/**
 * A `kggml_diffusion_image_view`: [pixels] is the caller's [DiffusionImage.pixels] **instance**, never a copy (rule 4).
 * The JNI bridge copies it natively before the call; the Kotlin/Native bridge pins it for the call.
 */
internal class RawImageInput(val width: Int, val height: Int, val channels: Int, val pixels: ByteArray) {
    companion object {
        fun of(image: DiffusionImage): RawImageInput =
            RawImageInput(image.width, image.height, image.channels, image.pixels)
    }
}

/** A status code plus an opaque handle (`0` unless [status] is OK). */
internal data class RawHandleResult(val status: Int, val handle: Long)

/**
 * A status code plus the copied RGB8 image (empty unless [status] is OK, and for a batch, #422). [cachedSteps] is
 * `kggml_diffusion_cached_steps()` after the call (#423), for a batch too.
 */
internal class RawImageResult(
    val status: Int,
    val width: Int = 0,
    val height: Int = 0,
    val channels: Int = 0,
    val pixels: ByteArray = ByteArray(0),
    val cachedSteps: Int = 0,
)

/** `kggml_status` values used by the diffusion ABI. Codes 0..6 equal `NativeErrorCode`. */
internal object DiffusionStatus {
    const val OK: Int = 0
    const val MODEL_LOAD_FAILED: Int = 1
    const val INVALID_ARGUMENT: Int = 2
    const val BACKEND_UNAVAILABLE: Int = 3
    const val OUT_OF_MEMORY: Int = 4
    const val CANCELLED: Int = 5
    const val NATIVE_FAILURE: Int = 6
}

/** `kggml_backend_kind` values, as consumed by `kggml_diffusion_context_params.backend`. */
internal object DiffusionBackendKind {
    const val CPU: Int = 0
    const val METAL: Int = 1
    const val VULKAN: Int = 2
    const val COREML: Int = 3
    const val OPENCL: Int = 4

    fun of(backend: ComputeBackend): Int = when (backend) {
        ComputeBackend.CPU_ONLY -> CPU
        ComputeBackend.GPU_METAL -> METAL
        ComputeBackend.GPU_VULKAN -> VULKAN
        ComputeBackend.NPU_COREML -> COREML
        ComputeBackend.GPU_OPENCL -> OPENCL
        ComputeBackend.AUTO -> error("AUTO must be resolved before reaching native code")
    }

    fun toComputeBackend(kind: Int): ComputeBackend? = when (kind) {
        CPU -> ComputeBackend.CPU_ONLY
        METAL -> ComputeBackend.GPU_METAL
        VULKAN -> ComputeBackend.GPU_VULKAN
        COREML -> ComputeBackend.NPU_COREML
        OPENCL -> ComputeBackend.GPU_OPENCL
        else -> null
    }
}

/**
 * Creates the platform bridge, loading the native libraries if needed.
 *
 * @throws Throwable (typically `UnsatisfiedLinkError`) if the native library cannot be loaded.
 */
internal expect fun createPlatformDiffusionBridge(): NativeDiffusionBridge

/** Lazily creates the platform bridge once and translates load failures into [NativeFailureException]. */
internal class DiffusionBridgeHolder(private val factory: () -> NativeDiffusionBridge) {
    private val ref = AtomicReference<NativeDiffusionBridge?>(null)

    fun get(): NativeDiffusionBridge {
        ref.load()?.let { return it }
        val created = try {
            factory()
        } catch (e: InferenceException) {
            throw e
        } catch (t: Throwable) {
            throw NativeFailureException(
                message = "Failed to load the Kggml diffusion native library: ${t.message ?: t::class.simpleName}",
                cause = t,
            )
        }
        // Racing first calls may both create a bridge; they are stateless views of the same native library.
        return if (ref.compareAndSet(null, created)) created else ref.load() ?: created
    }

    companion object {
        val platform: DiffusionBridgeHolder = DiffusionBridgeHolder(::createPlatformDiffusionBridge)
    }
}

/** Builds the typed exception for a non-OK native [status], with status name and native diagnostic attached. */
internal fun NativeDiffusionBridge.nativeError(
    status: Int,
    operation: String,
    backend: ComputeBackend? = null,
): InferenceException {
    val detail = runCatching { lastError() }.getOrDefault("")
    val name = runCatching { statusName(status) }.getOrDefault("KGGML_STATUS_$status")
    val message = buildString {
        append(operation).append(" failed: ").append(name).append(" (").append(status).append(')')
        if (detail.isNotEmpty()) append(": ").append(detail)
    }
    return InferenceException.fromNativeError(status, message, backend)
}

/** Throws [nativeError] unless [status] is OK. Must be called right after the native call. */
internal fun NativeDiffusionBridge.check(status: Int, operation: String, backend: ComputeBackend? = null) {
    if (status != DiffusionStatus.OK) throw nativeError(status, operation, backend)
}
