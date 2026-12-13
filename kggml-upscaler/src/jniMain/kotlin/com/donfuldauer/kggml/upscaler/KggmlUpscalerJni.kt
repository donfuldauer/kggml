package com.donfuldauer.kggml.upscaler

/**
 * `external` declarations implemented by `kggml-upscaler/native/jni/kggml_upscaler_jni.cpp`
 * (`Java_com_donfuldauer_kggml_upscaler_KggmlUpscalerJni_*`).
 *
 * Members are deliberately public inside this internal object: Kotlin mangles the JVM names of `internal`
 * members, which would break the JNI symbol names. The model path crosses as a UTF-8 `ByteArray`.
 */
@Suppress("TooManyFunctions") // One external function per JNI entry point.
internal object KggmlUpscalerJni {
    const val VERSION_MODULE: Int = 0
    const val VERSION_UPSTREAM: Int = 1
    const val VERSION_UPSTREAM_COMMIT: Int = 2

    /** backend, gpu_device, n_threads, tile_size, offload_params_to_cpu. */
    const val PARAM_COUNT: Int = 5

    /** backend, uses_gpu, n_threads, scale, tile_size. */
    const val INFO_COUNT: Int = 5

    /** width, height, channels. */
    const val IMAGE_DIMS_COUNT: Int = 3

    @JvmStatic external fun nativeVersionString(which: Int): String?

    @JvmStatic external fun nativeStatusName(status: Int): String?

    @JvmStatic external fun nativeLastError(): String?

    @JvmStatic external fun nativeCreate(pathUtf8: ByteArray, ints: IntArray, outHandle: LongArray): Int

    @JvmStatic external fun nativeFree(handle: Long)

    @JvmStatic external fun nativeInfo(handle: Long, out: IntArray): Int

    @JvmStatic external fun nativeRequestAbort(handle: Long)

    @JvmStatic external fun nativeClearAbort(handle: Long)

    @JvmStatic external fun nativeAbortRequested(handle: Long): Int

    /**
     * Upscales [pixels] ([dims]: width, height, channels); the native side copies them before the call (nothing is
     * pinned during inference). [listener] (may be null) is called back on this thread for every tile. On OK
     * [outDims] holds width, height, channels and `outPixels[0]` the RGB8 pixels; the native image buffer is always
     * freed before returning.
     */
    @JvmStatic external fun nativeUpscale(
        handle: Long,
        pixels: ByteArray,
        dims: IntArray,
        listener: UpscaleProgressListener?,
        outDims: IntArray,
        outPixels: Array<ByteArray?>,
    ): Int

    /** `true` only in builds with `KGGML_UPSCALER_TEST_HOOKS` (never in release libraries). */
    @JvmStatic external fun nativeTestHooksAvailable(): Boolean

    /** Test hook: live native upscalers in this process, or -1 when unavailable. */
    @JvmStatic external fun nativeTestLiveObjects(): Long

    /** Test hook: creates a model-less stub upscaler of the given [scale] (abort flag + simulated upscale only). */
    @JvmStatic external fun nativeTestCreateStub(scale: Int, outHandle: LongArray): Int

    /**
     * Test hook: the real upscale machinery with [tiles] simulated tiles (0 = none) and a nearest-neighbour copy of
     * [pixels] times the stub's scale.
     */
    @JvmStatic external fun nativeTestSimulateUpscale(
        handle: Long,
        pixels: ByteArray,
        dims: IntArray,
        tiles: Int,
        listener: UpscaleProgressListener?,
        outDims: IntArray,
        outPixels: Array<ByteArray?>,
    ): Int
}
