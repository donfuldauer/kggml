package com.donfuldauer.kggml.upscaler

/**
 * [NativeUpscalerBridge] over the `kggml_upscaler_jni` JNI library (Android + JVM Desktop).
 *
 * The native side copies the input into native memory before the call (nothing is pinned during inference, #218),
 * copies the upscaled RGB8 pixels into a new `ByteArray` and releases the native image buffer
 * (`kggml_upscaler_image_free`) on every path. Progress reaches the [UpscaleProgressListener] on the upscaling thread.
 *
 * @param loadLibraries loads `kggml_upscaler_jni` and its dependencies; invoked once, before any native call.
 */
@Suppress("TooManyFunctions") // One function per C ABI entry point.
internal class JniUpscalerBridge(loadLibraries: () -> Unit) : NativeUpscalerBridge {
    init {
        loadLibraries()
    }

    override fun moduleVersion(): String = version(KggmlUpscalerJni.VERSION_MODULE)

    override fun upstreamVersion(): String = version(KggmlUpscalerJni.VERSION_UPSTREAM)

    override fun upstreamCommit(): String = version(KggmlUpscalerJni.VERSION_UPSTREAM_COMMIT)

    override fun statusName(status: Int): String = KggmlUpscalerJni.nativeStatusName(status) ?: "KGGML_STATUS_$status"

    override fun lastError(): String = KggmlUpscalerJni.nativeLastError().orEmpty()

    override fun create(params: RawUpscalerParams): RawHandleResult {
        // backend, gpu_device, n_threads, tile_size, offload_params_to_cpu (KggmlUpscalerJni.PARAM_COUNT).
        val ints = intArrayOf(
            params.backend,
            params.gpuDevice,
            params.threads,
            params.tileSize,
            if (params.offloadParamsToCpu) 1 else 0,
        )
        check(ints.size == KggmlUpscalerJni.PARAM_COUNT)
        val out = LongArray(1)
        val status = KggmlUpscalerJni.nativeCreate(params.modelPath.encodeToByteArray(), ints, out)
        return RawHandleResult(status, if (status == UpscalerStatus.OK) out[0] else 0L)
    }

    override fun free(upscaler: Long) = KggmlUpscalerJni.nativeFree(upscaler)

    override fun info(upscaler: Long): RawUpscalerInfo {
        val out = IntArray(KggmlUpscalerJni.INFO_COUNT)
        val status = KggmlUpscalerJni.nativeInfo(upscaler, out)
        if (status != UpscalerStatus.OK) return RawUpscalerInfo(status)
        return RawUpscalerInfo(
            status = status,
            backend = out[0],
            usesGpu = out[1] != 0,
            threads = out[2],
            scale = out[3],
            tileSize = out[4],
        )
    }

    override fun requestAbort(upscaler: Long) = KggmlUpscalerJni.nativeRequestAbort(upscaler)

    override fun clearAbort(upscaler: Long) = KggmlUpscalerJni.nativeClearAbort(upscaler)

    override fun abortRequested(upscaler: Long): Boolean = KggmlUpscalerJni.nativeAbortRequested(upscaler) != 0

    override fun upscale(upscaler: Long, input: RawImageInput, listener: UpscaleProgressListener?): RawImageResult =
        imageResult { dims, pixels ->
            // The caller's pixel array as it is: the native side copies it (GetByteArrayRegion) before the call.
            KggmlUpscalerJni.nativeUpscale(upscaler, input.pixels, input.dimensions(), listener, dims, pixels)
        }

    private fun version(which: Int): String = KggmlUpscalerJni.nativeVersionString(which).orEmpty()

    internal companion object {
        /** width, height, channels of [RawImageInput] for the JNI calls. */
        fun RawImageInput.dimensions(): IntArray = intArrayOf(width, height, channels)

        /** Runs a JNI call that fills (dims, pixels) and wraps the outcome. */
        inline fun imageResult(call: (IntArray, Array<ByteArray?>) -> Int): RawImageResult {
            val dims = IntArray(KggmlUpscalerJni.IMAGE_DIMS_COUNT)
            val pixels = arrayOfNulls<ByteArray>(1)
            val status = call(dims, pixels)
            if (status != UpscalerStatus.OK) return RawImageResult(status)
            return RawImageResult(status, dims[0], dims[1], dims[2], pixels[0] ?: ByteArray(0))
        }
    }
}
