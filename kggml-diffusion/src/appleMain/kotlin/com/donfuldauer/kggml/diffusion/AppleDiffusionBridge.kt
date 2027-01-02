package com.donfuldauer.kggml.diffusion

import cnames.structs.kggml_diffusion_context
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_abort_requested
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_cache_params
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_cached_steps
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_canny_edges
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_clear_abort
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_clear_last_error
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_context_create
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_context_default_params
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_context_free
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_context_get_info
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_context_info
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_context_params
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_generate
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_generate_default_params
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_generate_params
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_image
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_image_free
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_image_view
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_last_error
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_lora
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_progress_image_index
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_progress_phase
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_register_vocab
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_request_abort
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_system_info
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_upstream_commit
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_upstream_version
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_version
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_vocab_data
import com.donfuldauer.kggml.diffusion.cinterop.kggml_diffusion_vocab_registered
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.MemScope
import kotlinx.cinterop.Pinned
import kotlinx.cinterop.StableRef
import kotlinx.cinterop.UByteVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.asStableRef
import kotlinx.cinterop.convert
import kotlinx.cinterop.cstr
import kotlinx.cinterop.get
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.pointed
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.staticCFunction
import kotlinx.cinterop.toCPointer
import kotlinx.cinterop.toKString
import kotlinx.cinterop.toLong
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value

/**
 * [NativeDiffusionBridge] calling the `kggml_diffusion.h` C ABI directly through Kotlin/Native cinterop.
 *
 * The generated RGB8 image is copied into a `ByteArray` and its native buffer is released with
 * `kggml_diffusion_image_free()` in a `finally`, so it never outlives the call. Progress reaches the
 * [DiffusionProgressListener] through a [StableRef] passed as `user_data` (disposed on every path), and so do live
 * previews (#410) and the images of a batch (#422), each copied once into a `ByteArray`. Every C entry
 * point catches C++ exceptions and returns a status code, so nothing can unwind into Kotlin/Native frames. The init /
 * mask pixels of an image-to-image request and a control image (#419) are pinned (`usePinned`, which does not block
 * the GC) for the call and read in place, never copied. The library is linked statically through the klibs (#285): the
 * prelinked `libkggml_diffusion.a` is embedded in this module's cinterop klib and its ggml resolves against
 * `:kggml-runtime`'s `libkggml_runtime.a` at the app's final link, so there is nothing to load at runtime.
 */
@OptIn(ExperimentalForeignApi::class)
internal object AppleDiffusionBridge : NativeDiffusionBridge {
    override fun moduleVersion(): String = kggml_diffusion_version()?.toKString().orEmpty()

    override fun upstreamVersion(): String = kggml_diffusion_upstream_version()?.toKString().orEmpty()

    override fun upstreamCommit(): String = kggml_diffusion_upstream_commit()?.toKString().orEmpty()

    override fun systemInfo(): String = kggml_diffusion_system_info()?.toKString().orEmpty()

    override fun statusName(status: Int): String = STATUS_NAMES[status] ?: "KGGML_STATUS_$status"

    override fun lastError(): String = kggml_diffusion_last_error()?.toKString().orEmpty()

    override fun contextCreate(params: RawContextParams): RawHandleResult = memScoped {
        val p = alloc<kggml_diffusion_context_params>()
        val defaults = kggml_diffusion_context_default_params(p.ptr).toInt()
        if (defaults != DiffusionStatus.OK) return@memScoped RawHandleResult(defaults, 0L)
        val paths = params.paths.map { it?.cstr?.ptr }
        p.model_path = paths[0]
        p.diffusion_model_path = paths[1]
        p.vae_path = paths[2]
        p.taesd_path = paths[3]
        p.clip_l_path = paths[4]
        p.clip_g_path = paths[5]
        p.t5xxl_path = paths[6]
        p.llm_path = paths[7]
        p.control_net_path = paths[CONTROL_NET_PATH_INDEX]
        p.backend = params.backend
        p.gpu_device = params.gpuDevice
        p.n_threads = params.threads
        p.use_mmap = params.useMmap.toInt()
        p.flash_attn = params.flashAttention.toInt()
        p.offload_params_to_cpu = params.offloadParamsToCpu.toInt()
        p.keep_clip_on_cpu = params.keepClipOnCpu.toInt()
        p.keep_vae_on_cpu = params.keepVaeOnCpu.toInt()
        p.vae_decode_only = params.vaeDecodeOnly.toInt()
        p.weight_type = params.weightType
        p.lora_apply_mode = params.loraApplyMode
        p.tae_preview_only = params.taePreviewOnly.toInt()
        p.keep_control_net_on_cpu = params.keepControlNetOnCpu.toInt()
        val out = alloc<CPointerVar<kggml_diffusion_context>>()
        val status = kggml_diffusion_context_create(p.ptr, out.ptr).toInt()
        RawHandleResult(status, if (status == DiffusionStatus.OK) out.value.toLong() else 0L)
    }

    override fun contextFree(context: Long) = kggml_diffusion_context_free(contextPtr(context))

    override fun contextInfo(context: Long): RawContextInfo = memScoped {
        val info = alloc<kggml_diffusion_context_info>()
        val status = kggml_diffusion_context_get_info(contextPtr(context), info.ptr).toInt()
        if (status != DiffusionStatus.OK) return@memScoped RawContextInfo(status)
        RawContextInfo(
            status = status,
            backend = info.backend,
            usesGpu = info.uses_gpu != 0,
            threads = info.n_threads,
            supportsImageGeneration = info.supports_image_generation != 0,
            defaultSampleMethod = info.default_sample_method,
            spatialMultiple = info.spatial_multiple,
            vaeEncoder = info.vae_encoder != 0,
            cacheModes = info.cache_modes,
        )
    }

    override fun requestAbort(context: Long) = kggml_diffusion_request_abort(contextPtr(context))

    override fun clearAbort(context: Long) = kggml_diffusion_clear_abort(contextPtr(context))

    override fun abortRequested(context: Long): Boolean = kggml_diffusion_abort_requested(contextPtr(context)) != 0

    override fun registerVocab(address: Long): Int =
        kggml_diffusion_register_vocab(address.toCPointer<kggml_diffusion_vocab_data>()).toInt()

    override fun vocabRegistered(kind: Int): Boolean = kggml_diffusion_vocab_registered(kind) != 0

    override fun generate(context: Long, params: RawGenerateParams, listener: DiffusionProgressListener?): RawImageResult =
        memScoped {
            val p = alloc<kggml_diffusion_generate_params>()
            val defaults = kggml_diffusion_generate_default_params(p.ptr).toInt()
            if (defaults != DiffusionStatus.OK) return@memScoped RawImageResult(defaults)
            p.prompt = params.prompt.cstr.ptr
            p.negative_prompt = params.negativePrompt.cstr.ptr
            p.width = params.width
            p.height = params.height
            p.sample_steps = params.sampleSteps
            p.cfg_scale = params.cfgScale
            p.distilled_guidance = params.distilledGuidance
            p.sample_method = params.sampleMethod
            p.scheduler = params.scheduler
            p.seed = params.seed
            p.clip_skip = params.clipSkip
            p.vae_tiling = params.vaeTiling.toInt()
            p.strength = params.strength
            if (params.loras.isNotEmpty()) p.setLoras(params.loras, this)
            p.preview_mode = params.previewMode
            p.preview_interval = params.previewInterval
            p.preview_noisy = params.previewNoisy.toInt()
            p.batch_count = params.count
            p.control_strength = params.controlStrength
            params.cache?.let { p.cache.set(it) } // else the default, no cache (#423)
            val image = alloc<kggml_diffusion_image>()
            // The listener reaches the C callback as a StableRef; disposed on every path once the call returns.
            val forward = listener?.let { ProgressForward(context, it) }
            val ref = forward?.let { StableRef.create(it) }
            if (ref != null) p.setCallbacks(params)
            try {
                val status = withPinned(params.initImage) { init ->
                    withPinned(params.mask) { mask ->
                        withPinned(params.controlImage) { control ->
                            init?.let { p.init_image.describe(params.initImage, it) }
                            mask?.let { p.mask_image.describe(params.mask, it) }
                            control?.let { p.control_image.describe(params.controlImage, it) }
                            kggml_diffusion_generate(
                                contextPtr(context),
                                p.ptr,
                                if (ref != null) progressCallback else null,
                                null,
                                ref?.asCPointer(),
                                image.ptr,
                            ).toInt()
                        }
                    }
                }
                val cachedSteps = kggml_diffusion_cached_steps(contextPtr(context))
                if (params.count > 1) batchResult(status, forward, cachedSteps) else singleResult(status, image, cachedSteps)
            } finally {
                ref?.dispose()
                kggml_diffusion_image_free(image.ptr) // no-op for a zeroed (failed) image
            }
        }

    override fun cannyEdges(image: RawImageInput, params: RawCannyParams, out: ByteArray): Int = memScoped {
        val view = alloc<kggml_diffusion_image_view>()
        image.pixels.usePinned { pixels ->
            out.usePinned { target ->
                view.describe(image, pixels)
                kggml_diffusion_canny_edges(
                    view.ptr,
                    params.highThreshold,
                    params.lowThreshold,
                    params.weak,
                    params.strong,
                    params.inverse.toInt(),
                    target.addressOf(0).reinterpret(),
                    out.size.convert(),
                ).toInt()
            }
        }
    }

    /** The result of a batch (#422), whose images [imageCallback] has already handed over. */
    private fun batchResult(status: Int, forward: ProgressForward?, cachedSteps: Int): RawImageResult {
        if (forward?.outOfMemory != true) {
            return if (status == DiffusionStatus.OK) RawImageResult(status, cachedSteps = cachedSteps) else RawImageResult(status)
        }
        kggml_diffusion_clear_last_error() // the message of the abort that stopped the generation
        return RawImageResult(DiffusionStatus.OUT_OF_MEMORY)
    }

    private fun singleResult(status: Int, image: kggml_diffusion_image, cachedSteps: Int): RawImageResult =
        if (status == DiffusionStatus.OK) copyImage(image, cachedSteps) else RawImageResult(status)

    /** Copies the RGB8 pixels of [image] into a `ByteArray` (the caller frees the native buffer). */
    private fun copyImage(image: kggml_diffusion_image, cachedSteps: Int): RawImageResult {
        val width = image.width.toInt()
        val height = image.height.toInt()
        val channels = image.channels.toInt()
        val size = width.toLong() * height * channels
        val data = image.data
        if (data == null || size <= 0L || size > Int.MAX_VALUE) return RawImageResult(DiffusionStatus.NATIVE_FAILURE)
        val pixels = data.reinterpret<ByteVar>().readBytes(size.toInt())
        return RawImageResult(DiffusionStatus.OK, width, height, channels, pixels, cachedSteps)
    }

    /**
     * The images of a batch (#422) and live previews (#410) reach the progress listener through the same StableRef. Without a
     * listener there are no previews, and kggml_diffusion_generate() rejects a batch.
     */
    private fun kggml_diffusion_generate_params.setCallbacks(params: RawGenerateParams) {
        if (params.count > 1) image_cb = imageCallback
        if (params.previewMode != RawGenerateParams.PREVIEW_NONE) preview_cb = previewCallback
    }

    /** Sets the LoRAs (#411): their paths are UTF-8 C strings in [scope], which must live for the whole call. */
    private fun kggml_diffusion_generate_params.setLoras(requested: List<RawLora>, scope: MemScope) {
        val array = scope.allocArray<kggml_diffusion_lora>(requested.size)
        requested.forEachIndexed { i, lora ->
            array[i].path = lora.path.cstr.getPointer(scope)
            array[i].weight = lora.weight
        }
        loras = array
        lora_count = requested.size.toUInt()
    }

    /** Copies the settings of the step cache [cache] (#423). */
    private fun kggml_diffusion_cache_params.set(cache: RawStepCache) {
        mode = cache.mode
        threshold = cache.threshold
        start_fraction = cache.startFraction
        end_fraction = cache.endFraction
        error_decay = cache.errorDecay
        relative_threshold = cache.relativeThreshold.toInt()
        reset_error_on_compute = cache.resetErrorOnCompute.toInt()
        spectrum_blend = cache.spectrumBlend
        spectrum_degree = cache.spectrumDegree
        spectrum_regularization = cache.spectrumRegularization
        spectrum_window = cache.spectrumWindow
        spectrum_window_growth = cache.spectrumWindowGrowth
        spectrum_warmup_steps = cache.spectrumWarmupSteps
    }

    /** Runs [block] with [input]'s pixels pinned (or `null` without an input). */
    private inline fun <T> withPinned(input: RawImageInput?, block: (Pinned<ByteArray>?) -> T): T =
        if (input == null) block(null) else input.pixels.usePinned { block(it) }

    /** Points the view at the pinned caller's pixels of [input] (no copy). */
    private fun kggml_diffusion_image_view.describe(input: RawImageInput?, pinned: Pinned<ByteArray>) {
        if (input == null) return
        data = pinned.addressOf(0).reinterpret<UByteVar>()
        width = input.width.toUInt()
        height = input.height.toUInt()
        channels = input.channels.toUInt()
    }

    private fun contextPtr(handle: Long): CPointer<kggml_diffusion_context>? = handle.toCPointer()

    private fun Boolean.toInt(): Int = if (this) 1 else 0

    // kggml_status_name() is bound by :kggml-runtime's cinterop, not this one.
    private val STATUS_NAMES: Map<Int, String> = mapOf(
        0 to "KGGML_STATUS_OK",
        1 to "KGGML_STATUS_MODEL_LOAD_FAILED",
        2 to "KGGML_STATUS_INVALID_ARGUMENT",
        3 to "KGGML_STATUS_BACKEND_UNAVAILABLE",
        4 to "KGGML_STATUS_OUT_OF_MEMORY",
        5 to "KGGML_STATUS_CANCELLED",
        6 to "KGGML_STATUS_NATIVE_FAILURE",
        100 to "KGGML_STATUS_NOT_INITIALIZED",
        101 to "KGGML_STATUS_BUFFER_TOO_SMALL",
        102 to "KGGML_STATUS_UNKNOWN",
    )
}

/** `user_data` of the callbacks: the listener plus the context to abort if it throws. */
private class ProgressForward(val context: Long, val listener: DiffusionProgressListener) {
    /** An image of a batch could not be copied (#422): the generation fails with OUT_OF_MEMORY. */
    var outOfMemory: Boolean = false
}

/**
 * `kggml_diffusion_progress_callback` forwarding to the [DiffusionProgressListener] passed as a [StableRef] in
 * `user_data`. Runs on the thread inside `kggml_diffusion_generate()`; a Kotlin exception must never unwind into
 * C++, so a throwing listener latches an abort instead (the generation stops at its next step boundary).
 */
@OptIn(ExperimentalForeignApi::class)
private val progressCallback = staticCFunction { step: Int, total: Int, secondsPerStep: Float, userData: COpaquePointer? ->
    val forward = userData?.asStableRef<ProgressForward>()?.get()
    if (forward != null) {
        try {
            forward.listener.onProgress(
                kggml_diffusion_progress_phase(),
                step,
                total,
                secondsPerStep,
                kggml_diffusion_progress_image_index(),
            )
        } catch (_: Throwable) {
            kggml_diffusion_request_abort(forward.context.toCPointer<kggml_diffusion_context>())
        }
    }
}

/**
 * `kggml_diffusion_preview_callback` (#410) forwarding a copy of the borrowed frame to the [DiffusionProgressListener]
 * passed as a [StableRef] in `user_data`. Like [progressCallback], a throwing listener latches an abort instead of
 * unwinding into C++; a frame that cannot be copied is skipped.
 */
@OptIn(ExperimentalForeignApi::class)
private val previewCallback = staticCFunction {
        step: Int,
        total: Int,
        frame: CPointer<kggml_diffusion_image_view>?,
        _: Int,
        userData: COpaquePointer?,
    ->
    val forward = userData?.asStableRef<ProgressForward>()?.get()
    val view = frame?.pointed?.takeIf { it.channels.toInt() == PREVIEW_CHANNELS }
    // A frame that cannot be copied (e.g. no memory for it) is skipped; only a throwing listener aborts.
    val pixels = view?.let { runCatching { copyPixels(it) }.getOrNull() }
    if (forward != null && view != null && pixels != null) {
        try {
            val imageIndex = kggml_diffusion_progress_image_index()
            forward.listener.onPreview(step, total, view.width.toInt(), view.height.toInt(), pixels, imageIndex)
        } catch (_: Throwable) {
            kggml_diffusion_request_abort(forward.context.toCPointer<kggml_diffusion_context>())
        }
    }
}

/**
 * `kggml_diffusion_image_callback` (#422) forwarding a copy of a finished image of a batch to the
 * [DiffusionProgressListener] passed as a [StableRef] in `user_data`. A throwing listener latches an abort, like in
 * [progressCallback]; unlike a preview, an image that cannot be copied fails the generation.
 */
@OptIn(ExperimentalForeignApi::class)
private val imageCallback = staticCFunction {
        index: Int,
        seed: Long,
        image: CPointer<kggml_diffusion_image_view>?,
        userData: COpaquePointer?,
    ->
    val forward = userData?.asStableRef<ProgressForward>()?.get()
    val view = image?.pointed
    if (forward != null && view != null) {
        try {
            val pixels = runCatching { copyPixels(view) }.getOrNull()
            if (pixels != null) {
                forward.listener.onImage(index, seed, view.width.toInt(), view.height.toInt(), pixels)
            } else {
                forward.outOfMemory = true
                kggml_diffusion_request_abort(forward.context.toCPointer<kggml_diffusion_context>())
            }
        } catch (_: Throwable) {
            kggml_diffusion_request_abort(forward.context.toCPointer<kggml_diffusion_context>())
        }
    }
}

/** A copy of the RGB8 pixels of a borrowed frame or image, or `null` when it has none or is too large for a `ByteArray`. */
@OptIn(ExperimentalForeignApi::class)
private fun copyPixels(view: kggml_diffusion_image_view): ByteArray? {
    val data = view.data ?: return null
    val size = view.width.toLong() * view.height.toLong() * PREVIEW_CHANNELS
    return if (size in 1..Int.MAX_VALUE) data.reinterpret<ByteVar>().readBytes(size.toInt()) else null
}

/** Channels of a preview frame (RGB8). */
private const val PREVIEW_CHANNELS = 3

/** Position of the ControlNet in [RawContextParams.paths]. */
private const val CONTROL_NET_PATH_INDEX = 8

internal actual fun createPlatformDiffusionBridge(): NativeDiffusionBridge = AppleDiffusionBridge
