package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.whisper.streaming.VadDetector
import kotlin.concurrent.atomics.AtomicReference
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

// Helpers of WhisperEngine that need none of its private state: input checks, native conversion, failure mapping and
// streaming segment reads.

/** Aborts a context's native call (the default of `WhisperEngine.abortable`). */
internal val CONTEXT_ABORT: (NativeWhisperBridge, Long) -> Unit = { bridge, handle -> bridge.requestAbort(handle) }

/** Aborts a VAD's native call (#302). */
internal val VAD_ABORT: (NativeWhisperBridge, Long) -> Unit = { bridge, handle -> bridge.vadRequestAbort(handle) }

internal const val MS_PER_SECOND = 1_000L

/**
 * [options] with its language normalized and checked against a model with [languageCount] languages. An English-only
 * model ([multilingual] `false`) also rejects [TranscriptionOptions.translate]: whisper.cpp only emits the translate
 * task token for multilingual models, so it would silently return an English transcript instead (#400).
 */
internal fun checkedLanguage(
    options: TranscriptionOptions,
    multilingual: Boolean,
    languageCount: Int,
    modelPath: String,
): TranscriptionOptions {
    if (options.translate && !multilingual) {
        throw InvalidInputException(
            "cannot translate: the model ($modelPath) is English-only; translation needs a multilingual model",
        )
    }
    val normalized = WhisperLanguages.normalize(options.language, languageCount)
    return if (normalized == options.language) options else options.copy(language = normalized)
}

internal inline fun convert(
    bridge: NativeWhisperBridge,
    frames: Int,
    sampleRate: Int,
    call: (NativeWhisperBridge, FloatArray) -> RawIntResult,
): Pair<FloatArray, Int> {
    val length = bridge.resampledLength(frames, sampleRate)
    if (length < 0 || length > Int.MAX_VALUE) {
        throw InvalidInputException("Cannot resample $frames frames at $sampleRate Hz to ${WhisperEngine.SAMPLE_RATE} Hz")
    }
    val out = FloatArray(length.toInt())
    val result = call(bridge, out)
    bridge.check(result.status, "kggml_whisper_pcm_to_whisper")
    return out to result.value.coerceIn(0, out.size)
}

/** Maps a non-OK transcription [status] to the right exception. Must run right after the native call. */
internal suspend fun WhisperEngine.throwOnFailure(bridge: NativeWhisperBridge, status: Int, operation: String) {
    if (status == WhisperStatus.OK) return
    val error = bridge.nativeError(status, operation, activeBackend)
    if (status == WhisperStatus.CANCELLED) {
        currentCoroutineContext().ensureActive() // caller cancelled -> CancellationException
        if (isClosed) throw InferenceCancelledException("WhisperEngine was closed during transcription", error)
    }
    throw error
}

internal fun readStreamSegment(
    bridge: NativeWhisperBridge,
    stateHandle: Long,
    index: Int,
    timestamps: TimestampOptions?,
): StreamedSegment {
    val raw = bridge.stateSegment(stateHandle, index)
    bridge.check(raw.status, "kggml_whisper_state_get_segment")
    val tokens = bridge.stateSegmentTokens(stateHandle, index)
    bridge.check(tokens.status, "kggml_whisper_state_get_segment_tokens")
    val start = raw.startMs.coerceAtLeast(0)
    val end = raw.endMs.coerceAtLeast(start)
    val words = if (timestamps?.words == true) {
        // Streams carry words only (#303): no WhisperToken list on CommittedSegment.
        val data = bridge.stateSegmentTokenData(stateHandle, index)
        bridge.check(data.status, "kggml_whisper_state_get_segment_token_data")
        WordAssembler.assemble(data.textTokens(), start, end)
    } else {
        emptyList()
    }
    return StreamedSegment(raw.text.decodeToString(), start, end, tokens.tokens, words)
}

/** Replaces the value with [transform] of it, retrying on contention. */
internal inline fun <T> AtomicReference<T>.update(transform: (T) -> T) {
    while (true) {
        val current = load()
        if (compareAndSet(current, transform(current))) return
    }
}

/** Rejects an explicit `useFlashAttention = true` together with DTW alignment heads (#303); returns [config]. */
internal fun checkDtw(config: BackendConfig, options: WhisperEngineOptions): BackendConfig {
    require(options.alignmentHeads == WhisperAlignmentHeads.NONE || config.useFlashAttention != true) {
        "WhisperEngineOptions.alignmentHeads (${options.alignmentHeads}) needs flash attention off: " +
            "leave BackendConfig.useFlashAttention null or set it to false"
    }
    return config
}

/** `<model>-encoder.mlmodelc`, the Core ML encoder whisper.cpp looks for next to [modelPath]. */
internal fun coreMlEncoderOf(modelPath: String): String =
    modelPath.substringAfterLast('/').substringBeforeLast(".bin") + "-encoder.mlmodelc"

/** Rejects a channel count or sample rate outside the accepted ranges. */
internal fun validateFormat(sampleRate: Int, channels: Int) {
    if (channels !in 1..WhisperEngine.MAX_CHANNELS) {
        throw InvalidInputException("channels must be in 1..${WhisperEngine.MAX_CHANNELS}, was $channels")
    }
    if (sampleRate !in WhisperEngine.MIN_SAMPLE_RATE..WhisperEngine.MAX_SAMPLE_RATE) {
        throw InvalidInputException(
            "sampleRate must be in ${WhisperEngine.MIN_SAMPLE_RATE}..${WhisperEngine.MAX_SAMPLE_RATE}, was $sampleRate",
        )
    }
}

/** The frame count of [size] interleaved samples, after checking the format. */
internal fun validateShape(size: Int, sampleRate: Int, channels: Int): Int {
    validateFormat(sampleRate, channels)
    if (size % channels != 0) {
        throw InvalidInputException("sample count $size is not a multiple of channels ($channels)")
    }
    return size / channels
}

/** [TranscriptionOptions.vad] needs [WhisperEngineOptions.vadModelPath] (#302). */
internal fun WhisperEngine.checkVadAvailable(options: TranscriptionOptions) {
    require(options.vad == null || hasVadModel) {
        "TranscriptionOptions.vad needs a VAD model: create the engine with WhisperEngineOptions(vadModelPath = ...)"
    }
}

/** A stream takes no offline VAD, and [VadDetector.Silero] needs [WhisperEngineOptions.vadModelPath] (#302). */
internal fun WhisperEngine.checkStreamVad(options: StreamingOptions) {
    require(options.transcription.vad == null) {
        "StreamingOptions.transcription.vad is not supported: a stream detects speech with VadConfig.detector " +
            "(e.g. VadDetector.Silero())"
    }
    require(options.vad.detector !is VadDetector.Silero || hasVadModel) {
        "VadDetector.Silero needs a VAD model: create the engine with WhisperEngineOptions(vadModelPath = ...)"
    }
}

/** [WhisperEngine.detectSpeech] needs [WhisperEngineOptions.vadModelPath] (#302); returns the frame count. */
internal fun WhisperEngine.checkSpeechDetectable(size: Int, sampleRate: Int, channels: Int): Int {
    require(hasVadModel) {
        "detectSpeech needs a VAD model: create the engine with WhisperEngineOptions(vadModelPath = ...)"
    }
    check(!isClosed) { "WhisperEngine is closed" }
    return validateShape(size, sampleRate, channels)
}

/** Unwinds a stream classification out of the VAD state machine after a failed native call (#302). */
internal class VadCallFailed : RuntimeException()
