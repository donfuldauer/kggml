package com.donfuldauer.kggml.transcribe

/**
 * [NativeTranscribeBridge] over the `kggml_transcribe_jni` JNI library (Android + JVM Desktop).
 *
 * Audio arrays are handed to JNI as they are: the native side copies the samples it reads (`GetFloatArrayRegion`)
 * before the call, so nothing is pinned during inference (#218); only the bounded PCM conversion pins its buffers.
 *
 * @param loadLibraries loads `kggml_transcribe_jni` and its dependencies; invoked once, before any native call.
 */
@Suppress("TooManyFunctions") // One function per C ABI entry point.
internal class JniTranscribeBridge(loadLibraries: () -> Unit) : NativeTranscribeBridge {
    init {
        loadLibraries()
    }

    override fun moduleVersion(): String = version(KggmlTranscribeJni.VERSION_MODULE)

    override fun upstreamVersion(): String = version(KggmlTranscribeJni.VERSION_UPSTREAM)

    override fun upstreamCommit(): String = version(KggmlTranscribeJni.VERSION_UPSTREAM_COMMIT)

    override fun families(): String = version(KggmlTranscribeJni.VERSION_FAMILIES)

    override fun statusName(status: Int): String =
        KggmlTranscribeJni.nativeStatusName(status) ?: "KGGML_STATUS_$status"

    override fun lastError(): String = KggmlTranscribeJni.nativeLastError().orEmpty()

    override fun runtimeLastError(): String = KggmlTranscribeJni.nativeRuntimeLastError().orEmpty()

    override fun init(params: RawContextParams): RawHandleResult {
        // backend, n_threads, use_mmap (KggmlTranscribeJni.PARAM_COUNT).
        val ints = intArrayOf(params.backend, params.threads, if (params.useMmap) 1 else 0)
        check(ints.size == KggmlTranscribeJni.PARAM_COUNT)
        val out = LongArray(1)
        val status = KggmlTranscribeJni.nativeInit(params.modelPath.encodeToByteArray(), ints, out)
        return RawHandleResult(status, if (status == TranscribeStatus.OK) out[0] else 0L)
    }

    override fun free(context: Long) = KggmlTranscribeJni.nativeFree(context)

    override fun modelInfo(context: Long): RawModelInfo {
        val ints = IntArray(KggmlTranscribeJni.MODEL_INT_COUNT)
        val text = arrayOfNulls<ByteArray>(KggmlTranscribeJni.MODEL_TEXT_COUNT)
        val status = KggmlTranscribeJni.nativeModelInfo(context, ints, text)
        if (status != TranscribeStatus.OK) return RawModelInfo(status)
        return RawModelInfo(
            status = status,
            family = text[0] ?: ByteArray(0),
            variant = text[1] ?: ByteArray(0),
            backendName = text[2] ?: ByteArray(0),
            languageCount = ints[0],
            detectsLanguage = ints[1] != 0,
            supportsStreaming = ints[2] != 0,
        )
    }

    override fun language(context: Long, index: Int): RawTextResult {
        val text = arrayOfNulls<ByteArray>(1)
        val status = KggmlTranscribeJni.nativeLanguage(context, index, text)
        return RawTextResult(status, if (status == TranscribeStatus.OK) text[0] ?: ByteArray(0) else null)
    }

    override fun run(context: Long, samples: FloatArray, count: Int, language: String?): Int =
        KggmlTranscribeJni.nativeRun(context, samples, count, language?.encodeToByteArray())

    override fun result(context: Long): RawRunResult {
        val ints = IntArray(KggmlTranscribeJni.RESULT_INT_COUNT)
        val text = arrayOfNulls<ByteArray>(KggmlTranscribeJni.RESULT_TEXT_COUNT)
        val status = KggmlTranscribeJni.nativeResult(context, ints, text)
        if (status != TranscribeStatus.OK) return RawRunResult(status)
        return RawRunResult(
            status = status,
            text = text[0] ?: ByteArray(0),
            language = text[1] ?: ByteArray(0),
            truncated = ints[0] != 0,
            segmentCount = ints[1],
        )
    }

    override fun segment(context: Long, index: Int): RawSegment {
        val span = LongArray(2)
        val text = arrayOfNulls<ByteArray>(1)
        val status = KggmlTranscribeJni.nativeSegment(context, index, span, text)
        if (status != TranscribeStatus.OK) return RawSegment(status)
        return RawSegment(status, text[0] ?: ByteArray(0), span[0], span[1])
    }

    override fun streamBegin(context: Long, language: String?, minDecodeIntervalMs: Int, chunkMs: Int): Int =
        KggmlTranscribeJni.nativeStreamBegin(context, language?.encodeToByteArray(), minDecodeIntervalMs, chunkMs)

    override fun streamChunkCount(context: Long): RawIntResult {
        val out = IntArray(1)
        val status = KggmlTranscribeJni.nativeStreamChunkCount(context, out)
        return RawIntResult(status, if (status == TranscribeStatus.OK) out[0] else 0)
    }

    override fun streamChunkMs(context: Long, index: Int): RawIntResult {
        val out = IntArray(1)
        val status = KggmlTranscribeJni.nativeStreamChunkMs(context, index, out)
        return RawIntResult(status, if (status == TranscribeStatus.OK) out[0] else 0)
    }

    override fun streamFeed(context: Long, samples: FloatArray, offset: Int, count: Int): RawFeedResult {
        val changed = IntArray(1)
        val status = KggmlTranscribeJni.nativeStreamFeed(context, samples, offset, count, changed)
        return RawFeedResult(status, status == TranscribeStatus.OK && changed[0] != 0)
    }

    override fun streamFinalize(context: Long): Int = KggmlTranscribeJni.nativeStreamFinalize(context)

    override fun streamReset(context: Long): Int = KggmlTranscribeJni.nativeStreamReset(context)

    override fun streamText(context: Long): RawStreamText {
        val text = arrayOfNulls<ByteArray>(KggmlTranscribeJni.STREAM_TEXT_COUNT)
        val status = KggmlTranscribeJni.nativeStreamText(context, text)
        if (status != TranscribeStatus.OK) return RawStreamText(status)
        return RawStreamText(status, text[0] ?: ByteArray(0), text[1] ?: ByteArray(0))
    }

    override fun requestAbort(context: Long) = KggmlTranscribeJni.nativeRequestAbort(context)

    override fun clearAbort(context: Long) = KggmlTranscribeJni.nativeClearAbort(context)

    override fun abortRequested(context: Long): Boolean = KggmlTranscribeJni.nativeAbortRequested(context) != 0

    override fun pcmResampledLength(frames: Long, sampleRate: Int): Long =
        KggmlTranscribeJni.nativePcmResampledLength(frames, sampleRate)

    override fun pcmConvert(input: FloatArray, frames: Int, channels: Int, sampleRate: Int, output: FloatArray): RawIntResult =
        intResult { out -> KggmlTranscribeJni.nativePcmConvert(input, frames, channels, sampleRate, output, out) }

    override fun resamplerCreate(sampleRate: Int, channels: Int): RawHandleResult {
        val out = LongArray(1)
        val status = KggmlTranscribeJni.nativeResamplerCreate(sampleRate, channels, out)
        return RawHandleResult(status, if (status == TranscribeStatus.OK) out[0] else 0L)
    }

    override fun resamplerFree(resampler: Long) = KggmlTranscribeJni.nativeResamplerFree(resampler)

    override fun resamplerMaxOutput(resampler: Long, frames: Int): Long =
        KggmlTranscribeJni.nativeResamplerMaxOutput(resampler, frames.toLong())

    override fun resamplerProcess(
        resampler: Long,
        input: FloatArray,
        frames: Int,
        channels: Int,
        output: FloatArray,
    ): RawIntResult = intResult { out ->
        KggmlTranscribeJni.nativeResamplerProcess(resampler, input, frames, channels, output, out)
    }

    override fun resamplerFlush(resampler: Long, output: FloatArray): RawIntResult =
        intResult { out -> KggmlTranscribeJni.nativeResamplerFlush(resampler, output, out) }

    private fun version(which: Int): String = KggmlTranscribeJni.nativeVersionString(which).orEmpty()

    private inline fun intResult(call: (IntArray) -> Int): RawIntResult {
        val out = IntArray(1)
        val status = call(out)
        return RawIntResult(status, if (status == TranscribeStatus.OK) out[0] else 0)
    }
}
