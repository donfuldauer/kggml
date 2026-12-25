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

    /** Per media item in `nativeMtmdTokenize(meta)`: kind, width, height, sample rate, channels, fps (float bits). */
    const val MEDIA_META_STRIDE: Int = 6

    /** n_tokens, n_pos, n_media. */
    const val CHUNKS_INFO_COUNT: Int = 3

    /** backend, gpu_layers, n_threads, flash_attn, use_mmap. */
    const val TTS_PARAM_COUNT: Int = 5

    /** sample_rate, n_voices, speaker_reference. */
    const val TTS_INFO_COUNT: Int = 3

    /** status, done. */
    const val TTS_NEXT_COUNT: Int = 2

    @JvmStatic external fun nativeVersion(): String?

    @JvmStatic external fun nativeCheckEngine(): Int

    @JvmStatic external fun nativeLastError(): String?

    @JvmStatic external fun nativeMtmdInit(model: Long, pathUtf8: ByteArray, ints: IntArray, outHandle: LongArray): Int

    @JvmStatic external fun nativeMtmdFree(handle: Long)

    @JvmStatic external fun nativeMtmdCaps(handle: Long, out: IntArray): Int

    @JvmStatic external fun nativeMtmdDefaultMarker(): String?

    /**
     * `kggml_llama_mtmd_tokenize_media`. [media] holds one `ByteArray` / `FloatArray` / `ShortArray` /
     * `Array<ByteArray>` (video frames) per item (as its kind in [meta] says), each copied natively
     * (`Get<Type>ArrayRegion`) for the duration of the call, never pinned.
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

    @JvmStatic external fun nativeTtsLoad(modelUtf8: ByteArray, projectorUtf8: ByteArray, ints: IntArray, outHandle: LongArray): Int

    @JvmStatic external fun nativeTtsFree(handle: Long)

    @JvmStatic external fun nativeTtsInfo(handle: Long, out: IntArray): Int

    @JvmStatic external fun nativeTtsVoiceName(handle: Long, index: Int): ByteArray?

    /** `kggml_llama_mtmd_tts_begin`. [speaker] (mono, `null` = none) is copied natively, never pinned. */
    @JvmStatic external fun nativeTtsBegin(
        handle: Long,
        textUtf8: ByteArray,
        voiceUtf8: ByteArray?,
        speaker: FloatArray?,
        speakerRate: Int,
        languageUtf8: ByteArray?,
        seed: Int,
    ): Int

    /** `kggml_llama_mtmd_tts_next`: the new samples (`null` = none), with [TTS_NEXT_COUNT] values in [out]. */
    @JvmStatic external fun nativeTtsNext(handle: Long, out: IntArray): FloatArray?

    @JvmStatic external fun nativeTtsRequestAbort(handle: Long)

    @JvmStatic external fun nativeTtsClearAbort(handle: Long)

    /** Test hook: live projectors / chunks of the add-on, or -1 for a library built without test hooks. */
    @JvmStatic external fun nativeTestLiveObjects(): Long
}
