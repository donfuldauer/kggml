package com.donfuldauer.kggml.diffusion

/**
 * `external` declarations implemented by `kggml-diffusion/native/jni/kggml_diffusion_jni.cpp`
 * (`Java_com_donfuldauer_kggml_diffusion_KggmlDiffusionJni_*`).
 *
 * Members are deliberately public inside this internal object: Kotlin mangles the JVM names of `internal`
 * members, which would break the JNI symbol names. Text crosses as UTF-8 `ByteArray`s.
 */
internal object KggmlDiffusionJni {
    const val VERSION_MODULE: Int = 0
    const val VERSION_UPSTREAM: Int = 1
    const val VERSION_UPSTREAM_COMMIT: Int = 2
    const val VERSION_SYSTEM_INFO: Int = 3

    /** model, diffusion_model, vae, taesd, clip_l, clip_g, t5xxl, llm, control_net. */
    const val MODEL_PATH_COUNT: Int = 9

    /**
     * backend, gpu_device, n_threads, use_mmap, flash_attn, offload_params_to_cpu, keep_clip_on_cpu, keep_vae_on_cpu,
     * vae_decode_only, weight_type, lora_apply_mode, tae_preview_only, keep_control_net_on_cpu.
     */
    const val CONTEXT_PARAM_COUNT: Int = 13

    /**
     * backend, uses_gpu, n_threads, supports_image_generation, default_sample_method, spatial_multiple, vae_encoder,
     * cache_modes.
     */
    const val CONTEXT_INFO_COUNT: Int = 8

    /**
     * width, height, sample_steps, sample_method, scheduler, clip_skip, vae_tiling, init width / height / channels,
     * mask width / height / channels, preview_mode, preview_interval, preview_noisy, batch_count,
     * control width / height / channels, cache mode, relative_threshold, reset_error_on_compute, spectrum_degree,
     * spectrum_window, spectrum_warmup_steps.
     */
    const val GENERATE_INT_COUNT: Int = 26

    /**
     * cfg_scale, distilled_guidance, strength, control_strength, cache threshold, start_fraction, end_fraction, error_decay,
     * spectrum_blend, spectrum_regularization, spectrum_window_growth.
     */
    const val GENERATE_FLOAT_COUNT: Int = 11

    /** high_threshold, low_threshold, weak, strong. */
    const val CANNY_FLOAT_COUNT: Int = 4

    /** width, height, channels, `kggml_diffusion_cached_steps()` (#423). */
    const val IMAGE_DIMS_COUNT: Int = 4

    @JvmStatic external fun nativeVersionString(which: Int): String?

    @JvmStatic external fun nativeStatusName(status: Int): String?

    @JvmStatic external fun nativeLastError(): String?

    @JvmStatic external fun nativeContextCreate(paths: Array<ByteArray?>, ints: IntArray, outHandle: LongArray): Int

    @JvmStatic external fun nativeContextFree(handle: Long)

    @JvmStatic external fun nativeContextInfo(handle: Long, out: IntArray): Int

    @JvmStatic external fun nativeRequestAbort(handle: Long)

    @JvmStatic external fun nativeClearAbort(handle: Long)

    @JvmStatic external fun nativeAbortRequested(handle: Long): Int

    /** `kggml_diffusion_register_vocab()`; [address] is a tokenizer add-on's `kggml_diffusion_vocab_data` (#450). */
    @JvmStatic external fun nativeRegisterVocab(address: Long): Int

    /** `kggml_diffusion_vocab_registered()`. */
    @JvmStatic external fun nativeVocabRegistered(kind: Int): Int

    /**
     * txt2img, or image-to-image with [initPixels] (+ inpainting with [maskPixels]), steered by
     * the ControlNet with [controlPixels] (#419); their dimensions travel in [ints].
     * The native side copies them before the call (nothing is pinned during inference). [loraPaths] (UTF-8) and
     * [loraWeights] are the request's LoRAs (#411), both null or of the same length. [listener] (may be null) is
     * called back on this thread for every progress point and every requested live preview (#410). On OK [outDims]
     * holds width, height, channels and `outPixels[0]` the RGB8 pixels; the native image buffer is always freed before
     * returning. The images of a batch (batch_count > 1, #422) go to [listener] instead, one new array each.
     */
    @JvmStatic external fun nativeGenerate(
        handle: Long,
        promptUtf8: ByteArray,
        negativePromptUtf8: ByteArray?,
        ints: IntArray,
        floats: FloatArray,
        seed: Long,
        initPixels: ByteArray?,
        maskPixels: ByteArray?,
        controlPixels: ByteArray?,
        loraPaths: Array<ByteArray>?,
        loraWeights: FloatArray?,
        listener: DiffusionProgressListener?,
        outDims: IntArray,
        outPixels: Array<ByteArray?>,
    ): Int

    /**
     * `kggml_diffusion_canny_edges()` (#419) of the [width] x [height] x [channels] image [pixels] into [out] (same
     * size). [floats]: [CANNY_FLOAT_COUNT] values. The pixels are copied in and out, nothing is pinned.
     */
    @JvmStatic external fun nativeCannyEdges(
        pixels: ByteArray,
        width: Int,
        height: Int,
        channels: Int,
        floats: FloatArray,
        inverse: Boolean,
        out: ByteArray,
    ): Int

    /** `true` only in builds with `KGGML_DIFFUSION_TEST_HOOKS` (never in release libraries). */
    @JvmStatic external fun nativeTestHooksAvailable(): Boolean

    /** Test hook: live native diffusion contexts in this process, or -1 when unavailable. */
    @JvmStatic external fun nativeTestLiveObjects(): Long

    /** Test hook: creates a model-less stub context (abort flag + simulated generation only). */
    @JvmStatic external fun nativeTestContextCreateStub(outHandle: LongArray): Int

    /** Test hook: a context whose [nativeGenerate] runs stable-diffusion.cpp's `generate_image()` on a fake model (#422). */
    @JvmStatic external fun nativeTestContextCreateImageModel(outHandle: LongArray): Int

    /** Test hook: writes a tiny ControlNet (#419) of `KGGML_DIFFUSION_TEST_CONTROL_NET_*` [variant] to [pathUtf8]. */
    @JvmStatic external fun nativeTestWriteControlNet(pathUtf8: ByteArray, variant: Int): Int

    /**
     * Test hook: loads the ControlNet [pathUtf8] into a context of [nativeTestContextCreateImageModel] as if its model
     * were `KGGML_DIFFUSION_TEST_MODEL_*` [model] (#419).
     */
    @JvmStatic external fun nativeTestLoadControlNet(handle: Long, pathUtf8: ByteArray, model: Int): Int

    /** Test hook: makes a stub context accept (`1`) or reject (`0`) init images (#291). */
    @JvmStatic external fun nativeTestSetVaeEncoder(handle: Long, vaeEncoder: Int): Int

    /**
     * Test hook: the real generation machinery with [encodeTiles] VAE encode tiles, [steps] simulated steps and
     * [decodeTiles] VAE decode tiles (0 = no such phase), and a deterministic RGB8 gradient. [preview] = preview_mode,
     * preview_interval, preview_noisy (#410; `null` = none): the simulated steps then emit latent-resolution frames with
     * pixel (x, y) = {step, x, y} through the real preview dispatch, scaled up to [width] x [height]. [batchCount] images
     * (#422), the blue channel of image i raised by i.
     */
    @JvmStatic external fun nativeTestSimulateGenerate(
        handle: Long,
        encodeTiles: Int,
        steps: Int,
        decodeTiles: Int,
        width: Int,
        height: Int,
        batchCount: Int,
        preview: IntArray?,
        listener: DiffusionProgressListener?,
        outDims: IntArray,
        outPixels: Array<ByteArray?>,
    ): Int
}
