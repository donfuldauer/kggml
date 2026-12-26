package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.ModelSource
/**
 * [NativeWhisperBridge] over the `kggml_whisper_jni` JNI library (Android + JVM Desktop).
 *
 * PCM arrays are passed by reference, never copied on the Kotlin side. Inference (`transcribe`, streaming decodes)
 * reads a native copy of the samples, so no JNI critical region is held while whisper.cpp runs; a critical region
 * (`kggml::jni::PinnedArray`, released on every path) only covers short, bounded work such as resampling and format
 * conversion (AGENTS.md rule 4, #218).
 *
 * @param loadLibraries loads `kggml_whisper_jni` and its dependencies; invoked once, before any native call.
 */
internal class JniWhisperBridge(loadLibraries: () -> Unit) : NativeWhisperBridge {
    init {
        loadLibraries()
    }

    override fun hasCoreMl(): Boolean = KggmlWhisperJni.nativeHasCoreml() != 0

    override fun moduleVersion(): String = version(KggmlWhisperJni.VERSION_MODULE)

    override fun upstreamVersion(): String = version(KggmlWhisperJni.VERSION_UPSTREAM)

    override fun upstreamCommit(): String = version(KggmlWhisperJni.VERSION_UPSTREAM_COMMIT)

    override fun systemInfo(): String = version(KggmlWhisperJni.VERSION_SYSTEM_INFO)

    override fun initModel(
        source: ModelSource,
        backendKind: Int,
        gpuDevice: Int,
        flashAttention: Boolean,
        alignmentHeads: Int,
    ): RawHandleResult {
        val out = LongArray(1)
        val flash = flashAttention.toInt()
        val status = when (source) {
            is ModelSource.Path -> KggmlWhisperJni.nativeInitFromFile(
                source.path.encodeToByteArray(),
                backendKind,
                gpuDevice,
                flash,
                alignmentHeads,
                out,
            )
            is ModelSource.FileDescriptor -> KggmlWhisperJni.nativeInitFromFd(
                source.fd,
                source.offset,
                source.length,
                backendKind,
                gpuDevice,
                flash,
                alignmentHeads,
                out,
            )
            is ModelSource.Bytes ->
                KggmlWhisperJni.nativeInitFromBytes(source.bytes, backendKind, gpuDevice, flash, alignmentHeads, out)
        }
        return RawHandleResult(status, if (status == WhisperStatus.OK) out[0] else 0L)
    }

    override fun dupFd(fd: Int): RawIntResult = intResult { KggmlWhisperJni.nativeDupFd(fd, it) }

    override fun closeFd(fd: Int) = KggmlWhisperJni.nativeCloseFd(fd)

    override fun free(handle: Long) = KggmlWhisperJni.nativeFree(handle)

    override fun effectiveBackend(handle: Long): RawIntResult = intResult { KggmlWhisperJni.nativeGetBackend(handle, it) }

    override fun usesGpu(handle: Long): RawIntResult = intResult { KggmlWhisperJni.nativeUsesGpu(handle, it) }

    override fun requestAbort(handle: Long) = KggmlWhisperJni.nativeRequestAbort(handle)

    override fun clearAbort(handle: Long) = KggmlWhisperJni.nativeClearAbort(handle)

    override fun abortRequested(handle: Long): Boolean = KggmlWhisperJni.nativeAbortRequested(handle) != 0

    override fun transcribe(handle: Long, samples: FloatArray, count: Int, params: RawTranscribeParams): Int =
        KggmlWhisperJni.nativeTranscribe(
            handle,
            samples,
            count,
            params.language?.encodeToByteArray(),
            params.initialPrompt?.encodeToByteArray(),
            transcribeInts(params),
            transcribeFloats(params),
            params.vadHandle,
        )

    override fun transcribeWithCallbacks(
        handle: Long,
        samples: FloatArray,
        count: Int,
        params: RawTranscribeParams,
        listener: WhisperTranscriptionListener,
    ): Int = KggmlWhisperJni.nativeTranscribeWithCallbacks(
        handle,
        samples,
        count,
        params.language?.encodeToByteArray(),
        params.initialPrompt?.encodeToByteArray(),
        transcribeInts(params),
        transcribeFloats(params),
        params.vadHandle,
        listener,
    )

    /** The `ints` argument of [KggmlWhisperJni.nativeTranscribe], in [KggmlWhisperJni.TRANSCRIBE_INT_COUNT] order. */
    private fun transcribeInts(params: RawTranscribeParams): IntArray = intArrayOf(
        params.threads,
        params.translate.toInt(),
        params.noContext.toInt(),
        params.singleSegment.toInt(),
        params.noTimestamps.toInt(),
        params.maxTokens,
        params.decoding,
        params.bestOf,
        params.beamSize,
        params.suppressBlank.toInt(),
        params.suppressNonSpeechTokens.toInt(),
        params.tokenTimestamps.toInt(),
        params.maxSegmentChars,
        params.splitOnWord.toInt(),
        params.audioContext,
        params.vad.minSpeechMs,
        params.vad.minSilenceMs,
        params.vad.maxSpeechSeconds,
        params.vad.speechPadMs,
        params.vad.overlapMs,
    )

    /** The `floats` argument of [KggmlWhisperJni.nativeTranscribe], in [KggmlWhisperJni.TRANSCRIBE_FLOAT_COUNT] order. */
    private fun transcribeFloats(params: RawTranscribeParams): FloatArray = floatArrayOf(
        params.temperature,
        params.temperatureIncrement,
        params.noSpeechThreshold,
        params.entropyThreshold,
        params.logProbThreshold,
        params.timestampTokenThreshold,
        params.timestampTokenSumThreshold,
        params.vad.threshold,
    )

    override fun segmentCount(handle: Long): RawIntResult = intResult { KggmlWhisperJni.nativeSegmentCount(handle, it) }

    override fun segment(handle: Long, index: Int): RawSegmentResult {
        val times = LongArray(2)
        val probs = FloatArray(1)
        val text = arrayOfNulls<ByteArray>(1)
        val status = KggmlWhisperJni.nativeGetSegment(handle, index, times, probs, text)
        if (status != WhisperStatus.OK) return RawSegmentResult(status)
        return RawSegmentResult(status, times[0], times[1], probs[0], text[0] ?: ByteArray(0))
    }

    override fun segmentTokenData(handle: Long, index: Int): RawTokenDataResult =
        tokenData { KggmlWhisperJni.nativeGetSegmentTokenData(handle, index, it) }

    override fun isMultilingual(handle: Long): RawIntResult = intResult { KggmlWhisperJni.nativeIsMultilingual(handle, it) }

    override fun langTableSize(): Int = KggmlWhisperJni.nativeLangTableSize()

    override fun langCount(handle: Long): RawIntResult = intResult { KggmlWhisperJni.nativeLangCount(handle, it) }

    override fun langCode(id: Int): String? = KggmlWhisperJni.nativeLangString(id, 0)

    override fun langName(id: Int): String? = KggmlWhisperJni.nativeLangString(id, 1)

    override fun detectLanguage(handle: Long, samples: FloatArray, count: Int, threads: Int, capacity: Int): RawDetectionResult {
        val probs = FloatArray(capacity.coerceAtLeast(0))
        val out = IntArray(2)
        val status = KggmlWhisperJni.nativeDetectLanguage(handle, samples, count, threads, probs, out)
        if (status != WhisperStatus.OK) return RawDetectionResult(status, count = out[0])
        return RawDetectionResult(status, probs.copyOf(out[0].coerceIn(0, probs.size)), out[1], out[0])
    }

    override fun resultLanguage(handle: Long): RawLanguageResult = languageResult(handle, 0L)

    override fun stateResultLanguage(state: Long): RawLanguageResult = languageResult(0L, state)

    override fun timings(handle: Long): RawTimings = timings(handle, 0L)

    override fun stateTimings(state: Long): RawTimings = timings(0L, state)

    private fun timings(handle: Long, state: Long): RawTimings {
        val ms = DoubleArray(TIMING_VALUES)
        val counts = IntArray(TIMING_COUNTS)
        val status = KggmlWhisperJni.nativeTimings(handle, state, ms, counts)
        if (status != WhisperStatus.OK) return RawTimings(status)
        return RawTimings(status, ms[0], ms[1], ms[2], ms[3], counts[0], counts[1])
    }

    private fun languageResult(handle: Long, state: Long): RawLanguageResult {
        val id = IntArray(1)
        val probability = FloatArray(1)
        val status = KggmlWhisperJni.nativeResultLanguage(handle, state, id, probability)
        return RawLanguageResult(status, id[0], probability[0])
    }

    override fun stateCreate(handle: Long): RawHandleResult {
        val out = LongArray(1)
        val status = KggmlWhisperJni.nativeStateCreate(handle, out)
        return RawHandleResult(status, if (status == WhisperStatus.OK) out[0] else 0L)
    }

    override fun stateFree(state: Long) = KggmlWhisperJni.nativeStateFree(state)

    override fun maxPromptTokens(handle: Long): RawIntResult = intResult { KggmlWhisperJni.nativeMaxPromptTokens(handle, it) }

    override fun audioContextSize(handle: Long): RawIntResult =
        intResult { KggmlWhisperJni.nativeAudioContextSize(handle, it) }

    override fun transcribeWithState(
        handle: Long,
        state: Long,
        samples: FloatArray,
        count: Int,
        params: RawTranscribeParams,
        promptTokens: IntArray,
        promptCount: Int,
        listener: WhisperSegmentListener?,
    ): Int = KggmlWhisperJni.nativeTranscribeWithState(
        handle, state, samples, count, params.language?.encodeToByteArray(), params.initialPrompt?.encodeToByteArray(),
        transcribeInts(params),
        transcribeFloats(params), params.vadHandle, promptTokens, promptCount, listener,
    )

    override fun vadInit(modelPath: String, threads: Int): RawHandleResult {
        val out = LongArray(1)
        val status = KggmlWhisperJni.nativeVadInit(modelPath.encodeToByteArray(), threads, out)
        return RawHandleResult(status, if (status == WhisperStatus.OK) out[0] else 0L)
    }

    override fun vadFree(vad: Long) = KggmlWhisperJni.nativeVadFree(vad)

    override fun vadWindowSamples(vad: Long): RawIntResult = intResult { KggmlWhisperJni.nativeVadWindowSamples(vad, it) }

    override fun vadReset(vad: Long): Int = KggmlWhisperJni.nativeVadReset(vad)

    override fun vadRequestAbort(vad: Long) = KggmlWhisperJni.nativeVadRequestAbort(vad)

    override fun vadClearAbort(vad: Long) = KggmlWhisperJni.nativeVadClearAbort(vad)

    override fun vadProbabilities(vad: Long, samples: FloatArray, offset: Int, count: Int): RawFloatsResult {
        val window = vadWindowSamples(vad)
        val probs = FloatArray(
            if (window.status ==
                WhisperStatus.OK
            ) {
                ((count.toLong() + window.value - 1) / window.value).toInt().coerceAtLeast(0)
            } else {
                0
            },
        )
        val n = IntArray(1)
        val status = if (window.status == WhisperStatus.OK) {
            KggmlWhisperJni.nativeVadProbabilities(vad, samples, offset, count, probs, n)
        } else {
            window.status
        }
        return when {
            status != WhisperStatus.OK -> RawFloatsResult(status)
            n[0] == probs.size -> RawFloatsResult(status, probs)
            else -> RawFloatsResult(status, probs.copyOf(n[0].coerceIn(0, probs.size)))
        }
    }

    override fun vadDetectSpeech(vad: Long, samples: FloatArray, count: Int, params: RawVadParams): RawRegionsResult {
        val out = arrayOfNulls<Any>(1)
        val ints = intArrayOf(params.minSpeechMs, params.minSilenceMs, params.maxSpeechSeconds, params.speechPadMs, params.overlapMs)
        val status = KggmlWhisperJni.nativeVadDetectSpeech(vad, samples, count, ints, params.threshold, out)
        return regions(status, out)
    }

    override fun speechRegions(handle: Long): RawRegionsResult {
        val out = arrayOfNulls<Any>(1)
        return regions(KggmlWhisperJni.nativeSpeechRegions(handle, 0L, out), out)
    }

    override fun stateSpeechRegions(state: Long): RawRegionsResult {
        val out = arrayOfNulls<Any>(1)
        return regions(KggmlWhisperJni.nativeSpeechRegions(0L, state, out), out)
    }

    private fun regions(status: Int, out: Array<Any?>): RawRegionsResult =
        if (status != WhisperStatus.OK) RawRegionsResult(status) else RawRegionsResult(status, out[0] as? LongArray ?: LongArray(0))

    override fun stateSegmentCount(state: Long): RawIntResult = intResult { KggmlWhisperJni.nativeStateSegmentCount(state, it) }

    override fun stateSegment(state: Long, index: Int): RawSegmentResult {
        val times = LongArray(2)
        val probs = FloatArray(1)
        val text = arrayOfNulls<ByteArray>(1)
        val status = KggmlWhisperJni.nativeStateGetSegment(state, index, times, probs, text)
        if (status != WhisperStatus.OK) return RawSegmentResult(status)
        return RawSegmentResult(status, times[0], times[1], probs[0], text[0] ?: ByteArray(0))
    }

    override fun stateSegmentTokens(state: Long, index: Int): RawTokensResult {
        val out = arrayOfNulls<IntArray>(1)
        val status = KggmlWhisperJni.nativeStateSegmentTokens(state, index, out)
        return RawTokensResult(status, if (status == WhisperStatus.OK) out[0] ?: IntArray(0) else IntArray(0))
    }

    override fun stateSegmentTokenData(state: Long, index: Int): RawTokenDataResult =
        tokenData { KggmlWhisperJni.nativeStateGetSegmentTokenData(state, index, it) }

    override fun resamplerCreate(inputRate: Int, channels: Int, format: Int): RawHandleResult {
        val out = LongArray(1)
        val status = KggmlWhisperJni.nativeResamplerCreate(inputRate, channels, format, RESAMPLE_SINC, out)
        return RawHandleResult(status, if (status == WhisperStatus.OK) out[0] else 0L)
    }

    override fun resamplerFree(resampler: Long) = KggmlWhisperJni.nativeResamplerFree(resampler)

    override fun resamplerMaxOutput(resampler: Long, frames: Int): Long =
        KggmlWhisperJni.nativeResamplerMaxOutput(resampler, frames.toLong())

    override fun resamplerProcessF32(
        resampler: Long,
        input: FloatArray,
        frames: Int,
        channels: Int,
        output: FloatArray,
    ): RawIntResult = intResult { KggmlWhisperJni.nativeResamplerProcessF32(resampler, input, frames, channels, output, it) }

    override fun resamplerProcessS16(
        resampler: Long,
        input: ShortArray,
        frames: Int,
        channels: Int,
        output: FloatArray,
    ): RawIntResult = intResult { KggmlWhisperJni.nativeResamplerProcessS16(resampler, input, frames, channels, output, it) }

    override fun resamplerFlush(resampler: Long, output: FloatArray): RawIntResult =
        intResult { KggmlWhisperJni.nativeResamplerFlush(resampler, output, it) }

    override fun resampledLength(frames: Int, sampleRate: Int): Long =
        KggmlWhisperJni.nativeResampledLength(frames.toLong(), sampleRate)

    override fun convertF32(
        input: FloatArray,
        frames: Int,
        channels: Int,
        sampleRate: Int,
        output: FloatArray,
    ): RawIntResult = intResult {
        KggmlWhisperJni.nativePcmF32ToWhisper(input, frames, channels, sampleRate, RESAMPLE_SINC, output, it)
    }

    override fun convertS16(
        input: ShortArray,
        frames: Int,
        channels: Int,
        sampleRate: Int,
        output: FloatArray,
    ): RawIntResult = intResult {
        KggmlWhisperJni.nativePcmS16ToWhisper(input, frames, channels, sampleRate, RESAMPLE_SINC, output, it)
    }

    override fun statusName(status: Int): String = KggmlWhisperJni.nativeStatusName(status) ?: "KGGML_STATUS_$status"

    override fun lastError(): String = KggmlWhisperJni.nativeLastError().orEmpty()

    private fun version(which: Int): String = KggmlWhisperJni.nativeVersionString(which).orEmpty()

    /** Reads the out-slots of `nativeGetSegmentTokenData` (ids, flags, times, probs, texts). */
    private inline fun tokenData(call: (Array<Any?>) -> Int): RawTokenDataResult {
        val out = arrayOfNulls<Any?>(KggmlWhisperJni.TOKEN_DATA_SLOTS)
        val status = call(out)
        if (status != WhisperStatus.OK) return RawTokenDataResult(status)
        val texts = out[4] as Array<*>
        return RawTokenDataResult(
            status = status,
            ids = out[0] as IntArray,
            flags = out[1] as IntArray,
            times = out[2] as LongArray,
            probs = out[3] as FloatArray,
            texts = Array(texts.size) { texts[it] as ByteArray },
        )
    }

    private inline fun intResult(call: (IntArray) -> Int): RawIntResult {
        val out = IntArray(1)
        val status = call(out)
        return RawIntResult(status, out[0])
    }

    private fun Boolean.toInt(): Int = if (this) 1 else 0

    private companion object {
        /** `KGGML_RESAMPLE_SINC`. */
        const val RESAMPLE_SINC: Int = 1

        /** `kggml_whisper_timings`' millisecond values and counts (#413). */
        const val TIMING_VALUES: Int = 4
        const val TIMING_COUNTS: Int = 2
    }
}
