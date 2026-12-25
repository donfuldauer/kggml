package com.donfuldauer.kggml.diffusion

/**
 * [NativeDiffusionBridge] over the `kggml_diffusion_jni` JNI library (Android + JVM Desktop).
 *
 * The native side copies the generated RGB8 pixels into a new `ByteArray` and releases the native image buffer
 * (`kggml_diffusion_image_free`) on every path. Init / mask images are copied into native memory before the call, so
 * nothing is pinned during inference (#218). Progress, live previews (#410) and the images of a batch (#422), each frame
 * and image copied once into a new `ByteArray`, reach the [DiffusionProgressListener] on the generating thread.
 *
 * @param loadLibraries loads `kggml_diffusion_jni` and its dependencies; invoked once, before any native call.
 */
internal class JniDiffusionBridge(loadLibraries: () -> Unit) : NativeDiffusionBridge {
    init {
        loadLibraries()
    }

    override fun moduleVersion(): String = version(KggmlDiffusionJni.VERSION_MODULE)

    override fun upstreamVersion(): String = version(KggmlDiffusionJni.VERSION_UPSTREAM)

    override fun upstreamCommit(): String = version(KggmlDiffusionJni.VERSION_UPSTREAM_COMMIT)

    override fun systemInfo(): String = version(KggmlDiffusionJni.VERSION_SYSTEM_INFO)

    override fun statusName(status: Int): String = KggmlDiffusionJni.nativeStatusName(status) ?: "KGGML_STATUS_$status"

    override fun lastError(): String = KggmlDiffusionJni.nativeLastError().orEmpty()

    override fun contextCreate(params: RawContextParams): RawHandleResult {
        val paths = arrayOfNulls<ByteArray>(KggmlDiffusionJni.MODEL_PATH_COUNT)
        params.paths.forEachIndexed { i, path -> paths[i] = path?.encodeToByteArray() }
        // In kggml_diffusion_jni.cpp's order (CONTEXT_PARAM_COUNT values).
        val ints = intArrayOf(
            params.backend,
            params.gpuDevice,
            params.threads,
            params.useMmap.toInt(),
            params.flashAttention.toInt(),
            params.offloadParamsToCpu.toInt(),
            params.keepClipOnCpu.toInt(),
            params.keepVaeOnCpu.toInt(),
            params.vaeDecodeOnly.toInt(),
            params.weightType,
            params.loraApplyMode,
            params.taePreviewOnly.toInt(),
            params.keepControlNetOnCpu.toInt(),
        )
        check(ints.size == KggmlDiffusionJni.CONTEXT_PARAM_COUNT) { "context params out of sync with the JNI layer" }
        val out = LongArray(1)
        val status = KggmlDiffusionJni.nativeContextCreate(paths, ints, out)
        return RawHandleResult(status, if (status == DiffusionStatus.OK) out[0] else 0L)
    }

    override fun contextFree(context: Long) = KggmlDiffusionJni.nativeContextFree(context)

    override fun contextInfo(context: Long): RawContextInfo {
        val out = IntArray(KggmlDiffusionJni.CONTEXT_INFO_COUNT)
        val status = KggmlDiffusionJni.nativeContextInfo(context, out)
        if (status != DiffusionStatus.OK) return RawContextInfo(status)
        return RawContextInfo(
            status = status,
            backend = out[0],
            usesGpu = out[1] != 0,
            threads = out[2],
            supportsImageGeneration = out[3] != 0,
            defaultSampleMethod = out[4],
            spatialMultiple = out[5],
            vaeEncoder = out[6] != 0,
            cacheModes = out[7],
        )
    }

    override fun requestAbort(context: Long) = KggmlDiffusionJni.nativeRequestAbort(context)

    override fun clearAbort(context: Long) = KggmlDiffusionJni.nativeClearAbort(context)

    override fun abortRequested(context: Long): Boolean = KggmlDiffusionJni.nativeAbortRequested(context) != 0

    override fun registerVocab(address: Long): Int = KggmlDiffusionJni.nativeRegisterVocab(address)

    override fun vocabRegistered(kind: Int): Boolean = KggmlDiffusionJni.nativeVocabRegistered(kind) != 0

    override fun generate(context: Long, params: RawGenerateParams, listener: DiffusionProgressListener?): RawImageResult {
        val ints = IntArray(KggmlDiffusionJni.GENERATE_INT_COUNT)
        ints[0] = params.width
        ints[1] = params.height
        ints[2] = params.sampleSteps
        ints[3] = params.sampleMethod
        ints[4] = params.scheduler
        ints[5] = params.clipSkip
        ints[6] = params.vaeTiling.toInt()
        params.initImage?.copyDimensionsInto(ints, INIT_DIMS_OFFSET)
        params.mask?.copyDimensionsInto(ints, MASK_DIMS_OFFSET)
        ints[PREVIEW_OFFSET] = params.previewMode
        ints[PREVIEW_OFFSET + 1] = params.previewInterval
        ints[PREVIEW_OFFSET + 2] = params.previewNoisy.toInt()
        ints[COUNT_OFFSET] = params.count
        params.controlImage?.copyDimensionsInto(ints, CONTROL_DIMS_OFFSET)
        val floats = FloatArray(KggmlDiffusionJni.GENERATE_FLOAT_COUNT)
        floats[0] = params.cfgScale
        floats[1] = params.distilledGuidance
        floats[2] = params.strength
        floats[3] = params.controlStrength
        params.cache?.copyInto(ints, floats) // else zeros: KGGML_DIFFUSION_CACHE_NONE, whose settings are not read
        val loraPaths = params.loras.takeIf { it.isNotEmpty() }?.map { it.path.encodeToByteArray() }?.toTypedArray()
        val loraWeights = params.loras.takeIf { it.isNotEmpty() }?.map { it.weight }?.toFloatArray()
        return imageResult { dims, pixels ->
            // The caller's pixel arrays as they are: the native side copies them (GetByteArrayRegion) before the call.
            KggmlDiffusionJni.nativeGenerate(
                context, params.prompt.encodeToByteArray(), params.negativePrompt.encodeToByteArray(), ints, floats,
                params.seed, params.initImage?.pixels, params.mask?.pixels, params.controlImage?.pixels, loraPaths, loraWeights,
                listener, dims, pixels,
            )
        }
    }

    override fun cannyEdges(image: RawImageInput, params: RawCannyParams, out: ByteArray): Int {
        val floats = floatArrayOf(params.highThreshold, params.lowThreshold, params.weak, params.strong)
        return KggmlDiffusionJni.nativeCannyEdges(
            image.pixels,
            image.width,
            image.height,
            image.channels,
            floats,
            params.inverse,
            out,
        )
    }

    private fun version(which: Int): String = KggmlDiffusionJni.nativeVersionString(which).orEmpty()

    private fun Boolean.toInt(): Int = if (this) 1 else 0

    /** The settings of the step cache (#423), in kggml_diffusion_jni.cpp's order. */
    private fun RawStepCache.copyInto(ints: IntArray, floats: FloatArray) {
        intArrayOf(
            mode,
            relativeThreshold.toInt(),
            resetErrorOnCompute.toInt(),
            spectrumDegree,
            spectrumWindow,
            spectrumWarmupSteps,
        ).copyInto(ints, CACHE_INTS_OFFSET)
        floatArrayOf(
            threshold,
            startFraction,
            endFraction,
            errorDecay,
            spectrumBlend,
            spectrumRegularization,
            spectrumWindowGrowth,
        ).copyInto(floats, CACHE_FLOATS_OFFSET)
    }

    private fun RawImageInput.copyDimensionsInto(ints: IntArray, offset: Int) {
        ints[offset] = width
        ints[offset + 1] = height
        ints[offset + 2] = channels
    }

    internal companion object {
        /** Index of the init image's width / height / channels in the generate ints (`KggmlDiffusionJni`). */
        private const val INIT_DIMS_OFFSET = 7

        /** Index of the mask's width / height / channels in the generate ints. */
        private const val MASK_DIMS_OFFSET = 10

        /** Index of preview_mode / preview_interval / preview_noisy in the generate ints (#410). */
        private const val PREVIEW_OFFSET = 13

        /** Index of batch_count in the generate ints (#422). */
        private const val COUNT_OFFSET = 16

        /** Index of the control image's width / height / channels in the generate ints (#419). */
        private const val CONTROL_DIMS_OFFSET = 17

        /** Index of the step cache's first value in the generate ints (#423). */
        private const val CACHE_INTS_OFFSET = 20

        /** Index of the step cache's first value in the generate floats (#423). */
        private const val CACHE_FLOATS_OFFSET = 4

        /** Index of `kggml_diffusion_cached_steps()` in the image dims (#423). */
        const val CACHED_STEPS_INDEX = 3

        /** Runs a JNI call that fills (dims, pixels) and wraps the outcome. */
        inline fun imageResult(call: (IntArray, Array<ByteArray?>) -> Int): RawImageResult {
            val dims = IntArray(KggmlDiffusionJni.IMAGE_DIMS_COUNT)
            val pixels = arrayOfNulls<ByteArray>(1)
            val status = call(dims, pixels)
            if (status != DiffusionStatus.OK) return RawImageResult(status)
            return RawImageResult(status, dims[0], dims[1], dims[2], pixels[0] ?: ByteArray(0), dims[CACHED_STEPS_INDEX])
        }
    }
}
