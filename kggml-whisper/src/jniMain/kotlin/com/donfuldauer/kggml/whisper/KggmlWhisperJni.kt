package com.donfuldauer.kggml.whisper

/**
 * `external` declarations implemented by `kggml-whisper/native/jni/kggml_whisper_jni.cpp`
 * (`Java_com_donfuldauer_kggml_whisper_KggmlWhisperJni_*`).
 *
 * Members are deliberately public inside this internal object: Kotlin mangles the JVM names of `internal`
 * members, which would break the JNI symbol names.
 */
internal object KggmlWhisperJni {
    const val VERSION_MODULE: Int = 0
    const val VERSION_UPSTREAM: Int = 1
    const val VERSION_UPSTREAM_COMMIT: Int = 2
    const val VERSION_SYSTEM_INFO: Int = 3

    /**
     * Number of ints in the `ints` argument of [nativeTranscribe]: threads, translate, no_context, single_segment,
     * no_timestamps, max_tokens, decoding, best_of, beam_size, suppress_blank, suppress_nst, token_timestamps, max_len,
     * split_on_word, audio_ctx, then the VAD's min_speech_ms, min_silence_ms, max_speech_s, speech_pad_ms, overlap_ms
     * (#302).
     */
    const val TRANSCRIBE_INT_COUNT: Int = 20

    /**
     * Number of floats in the `floats` argument of [nativeTranscribe]: temperature, temperature_inc, no_speech_thold,
     * entropy_thold, logprob_thold, thold_pt, thold_ptsum, vad threshold.
     */
    const val TRANSCRIBE_FLOAT_COUNT: Int = 8

    /** Slots of the `out` argument of [nativeGetSegmentTokenData]: ids, flags, times, probs, texts. */
    const val TOKEN_DATA_SLOTS: Int = 5

    @JvmStatic external fun nativeVersionString(which: Int): String?

    @JvmStatic external fun nativeHasCoreml(): Int

    @JvmStatic external fun nativeStatusName(status: Int): String?

    @JvmStatic external fun nativeLastError(): String?

    /** [modelPathUtf8]: the path as UTF-8 (`encodeToByteArray()`); an embedded NUL is `INVALID_ARGUMENT`. */
    @JvmStatic external fun nativeInitFromFile(
        modelPathUtf8: ByteArray,
        backend: Int,
        gpuDevice: Int,
        flashAttn: Int,
        alignmentHeads: Int,
        outHandle: LongArray,
    ): Int

    @JvmStatic external fun nativeInitFromFd(
        fd: Int,
        offset: Long,
        length: Long,
        backend: Int,
        gpuDevice: Int,
        flashAttn: Int,
        alignmentHeads: Int,
        outHandle: LongArray,
    ): Int

    @JvmStatic external fun nativeInitFromBytes(
        model: ByteArray,
        backend: Int,
        gpuDevice: Int,
        flashAttn: Int,
        alignmentHeads: Int,
        outHandle: LongArray,
    ): Int

    @JvmStatic external fun nativeDupFd(fd: Int, outFd: IntArray): Int

    @JvmStatic external fun nativeCloseFd(fd: Int)

    @JvmStatic external fun nativeFree(handle: Long)

    @JvmStatic external fun nativeGetBackend(handle: Long, out: IntArray): Int

    @JvmStatic external fun nativeUsesGpu(handle: Long, out: IntArray): Int

    @JvmStatic external fun nativeRequestAbort(handle: Long)

    @JvmStatic external fun nativeClearAbort(handle: Long)

    @JvmStatic external fun nativeAbortRequested(handle: Long): Int

    /** `ints` / `floats` in [TRANSCRIBE_INT_COUNT] / [TRANSCRIBE_FLOAT_COUNT] order; [vad] a VAD handle or 0. */
    @JvmStatic external fun nativeTranscribe(
        handle: Long,
        samples: FloatArray,
        count: Int,
        languageUtf8: ByteArray?,
        initialPromptUtf8: ByteArray?,
        ints: IntArray,
        floats: FloatArray,
        vad: Long,
    ): Int

    /**
     * [nativeTranscribe] through `kggml_whisper_transcribe_with_callbacks()` (#409): [listener] (a
     * [WhisperTranscriptionListener]) is called back on this thread through `onNewSegments(II)I` and `onProgress(I)I`.
     */
    @JvmStatic external fun nativeTranscribeWithCallbacks(
        handle: Long,
        samples: FloatArray,
        count: Int,
        languageUtf8: ByteArray?,
        initialPromptUtf8: ByteArray?,
        ints: IntArray,
        floats: FloatArray,
        vad: Long,
        listener: WhisperTranscriptionListener,
    ): Int

    @JvmStatic external fun nativeSegmentCount(handle: Long, out: IntArray): Int

    /** `times` = t0_ms, t1_ms; `probs[0]` = no-speech probability; `text[0]` = raw UTF-8 bytes. */
    @JvmStatic external fun nativeGetSegment(
        handle: Long,
        index: Int,
        times: LongArray,
        probs: FloatArray,
        text: Array<ByteArray?>,
    ): Int

    /**
     * `out` (5 slots) receives ids (`IntArray`), flags (`IntArray`), times (`LongArray`: t0, t1, dtw t0, dtw t1 per token),
     * probs (`FloatArray`: p, plog per token) and the raw token bytes (`Array<ByteArray>`).
     */
    @JvmStatic external fun nativeGetSegmentTokenData(handle: Long, index: Int, out: Array<Any?>): Int

    @JvmStatic external fun nativeIsMultilingual(handle: Long, out: IntArray): Int

    @JvmStatic external fun nativeLangTableSize(): Int

    @JvmStatic external fun nativeLangCount(handle: Long, out: IntArray): Int

    /** Code ([name] = 0) or English name ([name] = 1) of language [id]; null for an invalid id. */
    @JvmStatic external fun nativeLangString(id: Int, name: Int): String?

    /** [probs] receives one probability per supported language; `out` = count, top id. */
    @JvmStatic external fun nativeDetectLanguage(
        handle: Long,
        samples: FloatArray,
        count: Int,
        threads: Int,
        probs: FloatArray,
        out: IntArray,
    ): Int

    /** Language of the last transcription on [handle] ([state] = 0) or on [state]: `outId[0]`, `outProb[0]`. */
    @JvmStatic external fun nativeResultLanguage(handle: Long, state: Long, outId: IntArray, outProb: FloatArray): Int

    @JvmStatic external fun nativeTimings(handle: Long, state: Long, outMs: DoubleArray, outCounts: IntArray): Int

    @JvmStatic external fun nativeStateCreate(handle: Long, outHandle: LongArray): Int

    @JvmStatic external fun nativeStateFree(state: Long)

    @JvmStatic external fun nativeMaxPromptTokens(handle: Long, out: IntArray): Int

    /** `kggml_whisper_n_audio_ctx()` into `out[0]` (#399). */
    @JvmStatic external fun nativeAudioContextSize(handle: Long, out: IntArray): Int

    /**
     * `ints` and `floats` as for [nativeTranscribe]. [listener] (a [WhisperSegmentListener], may be null) is called back on this
     * thread through `onNewSegments(II)I`.
     */
    @JvmStatic external fun nativeTranscribeWithState(
        handle: Long,
        state: Long,
        samples: FloatArray,
        count: Int,
        languageUtf8: ByteArray?,
        initialPromptUtf8: ByteArray?,
        ints: IntArray,
        floats: FloatArray,
        vad: Long,
        promptTokens: IntArray,
        promptCount: Int,
        listener: Any?,
    ): Int

    /** [modelPathUtf8]: the path as UTF-8; `outHandle[0]` receives the VAD handle (#302). */
    @JvmStatic external fun nativeVadInit(modelPathUtf8: ByteArray, threads: Int, outHandle: LongArray): Int

    @JvmStatic external fun nativeVadFree(vad: Long)

    @JvmStatic external fun nativeVadWindowSamples(vad: Long, out: IntArray): Int

    @JvmStatic external fun nativeVadReset(vad: Long): Int

    @JvmStatic external fun nativeVadRequestAbort(vad: Long)

    @JvmStatic external fun nativeVadClearAbort(vad: Long)

    /** Probabilities of `samples[offset, offset + count)` into [probs]; `outCount[0]` = their number. */
    @JvmStatic external fun nativeVadProbabilities(
        vad: Long,
        samples: FloatArray,
        offset: Int,
        count: Int,
        probs: FloatArray,
        outCount: IntArray,
    ): Int

    /**
     * Speech regions of the first [count] samples; `ints` = min_speech_ms, min_silence_ms, max_speech_s, speech_pad_ms,
     * overlap_ms. `out[0]` receives a `LongArray` of start, end pairs.
     */
    @JvmStatic external fun nativeVadDetectSpeech(
        vad: Long,
        samples: FloatArray,
        count: Int,
        ints: IntArray,
        threshold: Float,
        out: Array<Any?>,
    ): Int

    /** Speech regions of the last transcription on [handle] ([state] = 0) or [state]: `out[0]` = start, end pairs. */
    @JvmStatic external fun nativeSpeechRegions(handle: Long, state: Long, out: Array<Any?>): Int

    @JvmStatic external fun nativeStateSegmentCount(state: Long, out: IntArray): Int

    /** Same out-arrays as [nativeGetSegment]. */
    @JvmStatic external fun nativeStateGetSegment(
        state: Long,
        index: Int,
        times: LongArray,
        probs: FloatArray,
        text: Array<ByteArray?>,
    ): Int

    /** `out[0]` receives the text token ids of the segment. */
    @JvmStatic external fun nativeStateSegmentTokens(state: Long, index: Int, out: Array<IntArray?>): Int

    /** Same out-slots as [nativeGetSegmentTokenData]. */
    @JvmStatic external fun nativeStateGetSegmentTokenData(state: Long, index: Int, out: Array<Any?>): Int

    @JvmStatic external fun nativeResamplerCreate(
        inRate: Int,
        channels: Int,
        format: Int,
        quality: Int,
        outHandle: LongArray,
    ): Int

    @JvmStatic external fun nativeResamplerFree(handle: Long)

    @JvmStatic external fun nativeResamplerMaxOutput(handle: Long, frames: Long): Long

    @JvmStatic external fun nativeResamplerProcessF32(
        handle: Long,
        input: FloatArray,
        frames: Int,
        channels: Int,
        output: FloatArray,
        outFrames: IntArray,
    ): Int

    @JvmStatic external fun nativeResamplerProcessS16(
        handle: Long,
        input: ShortArray,
        frames: Int,
        channels: Int,
        output: FloatArray,
        outFrames: IntArray,
    ): Int

    @JvmStatic external fun nativeResamplerFlush(handle: Long, output: FloatArray, outFrames: IntArray): Int

    @JvmStatic external fun nativeResampledLength(frames: Long, sampleRate: Int): Long

    @JvmStatic external fun nativePcmF32ToWhisper(
        input: FloatArray,
        frames: Int,
        channels: Int,
        sampleRate: Int,
        quality: Int,
        output: FloatArray,
        outFrames: IntArray,
    ): Int

    @JvmStatic external fun nativePcmS16ToWhisper(
        input: ShortArray,
        frames: Int,
        channels: Int,
        sampleRate: Int,
        quality: Int,
        output: FloatArray,
        outFrames: IntArray,
    ): Int

    /** `true` only in builds with `KGGML_WHISPER_TEST_HOOKS` (never in release libraries). */
    @JvmStatic external fun nativeTestHooksAvailable(): Boolean

    /** Test hook: `out` = use_gpu, coreml_allowed that init would pass for `backend`. */
    @JvmStatic external fun nativeTestResolveUseGpu(backend: Int, out: IntArray): Int

    /** Test hook: abort-callback polls during the last transcription, or -1 when unavailable. */
    @JvmStatic external fun nativeTestAbortPollCount(handle: Long): Long

    /**
     * Test hook: the next [count] weight-buffer allocations of whisper.cpp's model loader fail (#274); 0 disarms.
     * Returns `false` when test hooks are unavailable.
     */
    @JvmStatic external fun nativeTestFailWeightAllocs(count: Int): Boolean

    /**
     * Test hook: the next transcription on [handle] treats [rc] as whisper.cpp's `whisper_full_with_state` return code
     * instead of running it (#300). Returns `false` when test hooks are unavailable.
     */
    @JvmStatic external fun nativeTestForceFullRc(handle: Long, rc: Int): Boolean

    /** Test hook: `flash_attn` context [handle] was loaded with (0/1, #303), or -1 when unavailable. */
    @JvmStatic external fun nativeTestFlashAttn(handle: Long): Int

    /**
     * Test hook: encoder window (0 = full) of the last decode on [state] (`0L`: the context's own state) of [handle]
     * (#399), or -1 when unavailable.
     */
    @JvmStatic external fun nativeTestAudioCtx(handle: Long, state: Long): Int

    /** Test hook: live native streaming states in this process, or -1 when unavailable. */
    @JvmStatic external fun nativeTestLiveStateCount(): Long

    /** Test hook: live native VAD handles in this process (#302), or -1 when unavailable. */
    @JvmStatic external fun nativeTestLiveVadCount(): Long

    /** Test hook: whisper_full_with_state() calls in this process (#302), or -1 when unavailable. */
    @JvmStatic external fun nativeTestFullCallCount(): Long

    /** Test hook: prompt tokens the last decode on [state] handed to whisper.cpp, or null when unavailable. */
    @JvmStatic external fun nativeTestStateLastPrompt(state: Long): IntArray?
}
