package com.donfuldauer.kggml.llama.multimodal

/**
 * JNI entry points of `libkggml_llama_mtmd_jni` (native/jni/kggml_llama_mtmd_jni.cpp in `kggml-llama`), the bridge to
 * the multimodal add-on's C ABI (`kggml_llama_mtmd.h`). Status codes are `kggml_status`; failure details come from
 * [nativeLastError]. Model and context handles are `kggml-llama`'s.
 */
internal object KggmlLlamaMtmdJni {
    /** backend, n_threads, flash_attn, image_min_tokens, image_max_tokens, warmup. */
    const val MTMD_PARAM_COUNT: Int = 6

    /** vision, audio, audio_sample_rate. */
    const val MTMD_CAPS_COUNT: Int = 3

    /** Per media item in `nativeMtmdTokenize(meta)`: kind, width, height, sample rate, channels. */
    const val MEDIA_META_STRIDE: Int = 5

    /** n_tokens, n_pos, n_media. */
    const val CHUNKS_INFO_COUNT: Int = 3

    @JvmStatic external fun nativeVersion(): String?

    @JvmStatic external fun nativeCheckEngine(): Int

    @JvmStatic external fun nativeLastError(): String?

    @JvmStatic external fun nativeMtmdInit(model: Long, pathUtf8: ByteArray, ints: IntArray, outHandle: LongArray): Int

    @JvmStatic external fun nativeMtmdFree(handle: Long)

    @JvmStatic external fun nativeMtmdCaps(handle: Long, out: IntArray): Int

    @JvmStatic external fun nativeMtmdDefaultMarker(): String?

    /**
     * `kggml_llama_mtmd_tokenize_media`. [media] holds one `ByteArray` / `FloatArray` / `ShortArray` per item (as its
     * kind in [meta] says), each copied natively (`Get<Type>ArrayRegion`) for the duration of the call, never pinned.
     */
    @JvmStatic external fun nativeMtmdTokenize(
        mtmd: Long,
        promptUtf8: ByteArray,
        media: Array<Any>,
        meta: IntArray,
        addSpecial: Int,
        parseSpecial: Int,
        outHandle: LongArray,
    ): Int

    @JvmStatic external fun nativeMtmdChunksFree(handle: Long)

    @JvmStatic external fun nativeMtmdChunksInfo(handle: Long, out: IntArray): Int

    @JvmStatic external fun nativeMtmdEvalChunks(
        mtmd: Long,
        context: Long,
        chunks: Long,
        nPast: Int,
        seqId: Int,
        logitsLast: Int,
        out: IntArray,
    ): Int

    /** Test hook: live projectors / chunks of the add-on, or -1 for a library built without test hooks. */
    @JvmStatic external fun nativeTestLiveObjects(): Long
}
