package com.donfuldauer.kggml.transcribe

/**
 * `external` declarations implemented by `kggml-transcribe/native/jni/kggml_transcribe_jni.cpp`
 * (`Java_com_donfuldauer_kggml_transcribe_KggmlTranscribeJni_*`).
 *
 * Members are deliberately public inside this internal object: Kotlin mangles the JVM names of `internal` members,
 * which would break the JNI symbol names. Strings in (model path, language) cross as UTF-8 `ByteArray`s, native text
 * out as UTF-8 `ByteArray`s in `Array<ByteArray?>` out-parameters. Audio is copied natively (`GetFloatArrayRegion`)
 * before inference: nothing is pinned while native code decodes.
 */
@Suppress("TooManyFunctions") // One external function per JNI entry point.
internal object KggmlTranscribeJni {
    const val VERSION_MODULE: Int = 0
    const val VERSION_UPSTREAM: Int = 1
    const val VERSION_UPSTREAM_COMMIT: Int = 2
    const val VERSION_FAMILIES: Int = 3

    /** backend, n_threads, use_mmap. */
    const val PARAM_COUNT: Int = 3

    /** language_count, detects_language, supports_streaming. */
    const val MODEL_INT_COUNT: Int = 3

    /** family, variant, backend_name. */
    const val MODEL_TEXT_COUNT: Int = 3

    /** truncated, segment_count. */
    const val RESULT_INT_COUNT: Int = 2

    /** text, detected_language. */
    const val RESULT_TEXT_COUNT: Int = 2

    /** committed, tentative. */
    const val STREAM_TEXT_COUNT: Int = 2

    @JvmStatic external fun nativeVersionString(which: Int): String?

    @JvmStatic external fun nativeStatusName(status: Int): String?

    @JvmStatic external fun nativeLastError(): String?

    @JvmStatic external fun nativeRuntimeLastError(): String?

    @JvmStatic external fun nativeInit(pathUtf8: ByteArray, ints: IntArray, outHandle: LongArray): Int

    @JvmStatic external fun nativeFree(handle: Long)

    @JvmStatic external fun nativeModelInfo(handle: Long, outInts: IntArray, outText: Array<ByteArray?>): Int

    @JvmStatic external fun nativeLanguage(handle: Long, index: Int, outText: Array<ByteArray?>): Int

    @JvmStatic external fun nativeRun(handle: Long, samples: FloatArray, count: Int, languageUtf8: ByteArray?): Int

    @JvmStatic external fun nativeResult(handle: Long, outInts: IntArray, outText: Array<ByteArray?>): Int

    @JvmStatic external fun nativeSegment(handle: Long, index: Int, outSpan: LongArray, outText: Array<ByteArray?>): Int

    @JvmStatic external fun nativeStreamBegin(handle: Long, languageUtf8: ByteArray?, minDecodeIntervalMs: Int, chunkMs: Int): Int

    @JvmStatic external fun nativeStreamChunkCount(handle: Long, outCount: IntArray): Int

    @JvmStatic external fun nativeStreamChunkMs(handle: Long, index: Int, outMs: IntArray): Int

    @JvmStatic external fun nativeStreamFeed(
        handle: Long,
        samples: FloatArray,
        offset: Int,
        count: Int,
        outChanged: IntArray,
    ): Int

    @JvmStatic external fun nativeStreamFinalize(handle: Long): Int

    @JvmStatic external fun nativeStreamReset(handle: Long): Int

    @JvmStatic external fun nativeStreamActive(handle: Long, outActive: IntArray): Int

    @JvmStatic external fun nativeStreamText(handle: Long, outText: Array<ByteArray?>): Int

    @JvmStatic external fun nativeRequestAbort(handle: Long)

    @JvmStatic external fun nativeClearAbort(handle: Long)

    @JvmStatic external fun nativeAbortRequested(handle: Long): Int

    @JvmStatic external fun nativePcmResampledLength(frames: Long, sampleRate: Int): Long

    @JvmStatic external fun nativePcmConvert(
        input: FloatArray,
        frames: Int,
        channels: Int,
        sampleRate: Int,
        output: FloatArray,
        outFrames: IntArray,
    ): Int

    @JvmStatic external fun nativeResamplerCreate(sampleRate: Int, channels: Int, outHandle: LongArray): Int

    @JvmStatic external fun nativeResamplerFree(handle: Long)

    @JvmStatic external fun nativeResamplerMaxOutput(handle: Long, frames: Long): Long

    @JvmStatic external fun nativeResamplerProcess(
        handle: Long,
        input: FloatArray,
        frames: Int,
        channels: Int,
        output: FloatArray,
        outFrames: IntArray,
    ): Int

    @JvmStatic external fun nativeResamplerFlush(handle: Long, output: FloatArray, outFrames: IntArray): Int

    /** `true` only in builds with `KGGML_TRANSCRIBE_TEST_HOOKS` (never in release libraries). */
    @JvmStatic external fun nativeTestHooksAvailable(): Boolean

    /** Test hook: live native contexts in this process, or -1 when unavailable. */
    @JvmStatic external fun nativeTestLiveContexts(): Long

    /** Test hook: latches the context's abort request after [polls] more abort polls (0 disables). */
    @JvmStatic external fun nativeTestAbortAfterPolls(handle: Long, polls: Long)
}
