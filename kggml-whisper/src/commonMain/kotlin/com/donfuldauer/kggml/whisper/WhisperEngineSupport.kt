package com.donfuldauer.kggml.whisper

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

/**
 * [frames] frames of these samples at [sampleRate] Hz and [channels] channels as 16 kHz mono float, and their count: in
 * place if they are that already, converted natively otherwise.
 */
internal fun PcmSamples.toWhisperPcm(
    bridge: NativeWhisperBridge,
    frames: Int,
    sampleRate: Int,
    channels: Int,
): Pair<FloatArray, Int> {
    if (this is PcmSamples.F32 && sampleRate == WhisperEngine.SAMPLE_RATE && channels == 1) return samples to frames
    val length = bridge.resampledLength(frames, sampleRate)
    if (length < 0 || length > Int.MAX_VALUE) {
        throw InvalidInputException("Cannot resample $frames frames at $sampleRate Hz to ${WhisperEngine.SAMPLE_RATE} Hz")
    }
    val out = FloatArray(length.toInt())
    val result = when (this) {
        is PcmSamples.F32 -> bridge.convertF32(samples, frames, channels, sampleRate, out)
        is PcmSamples.S16 -> bridge.convertS16(samples, frames, channels, sampleRate, out)
    }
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

/**
 * Segment [index] of the last transcription on context [handle] for input lasting [audioDurationMs], with the words and
 * tokens [timestamps] asks for.
 */
internal fun readSegment(
    bridge: NativeWhisperBridge,
    handle: Long,
    index: Int,
    audioDurationMs: Long,
    timestamps: TimestampOptions?,
): WhisperSegment {
    val raw = bridge.segment(handle, index)
    bridge.check(raw.status, "kggml_whisper_get_segment")
    // The native layer clamps to the audio length rounded up, audioDurationMs is rounded down: clamp again so no time is
    // past the reported duration (a short zero-padded input can decode a segment into the padding).
    val start = raw.startMs.coerceIn(0, audioDurationMs)
    val end = raw.endMs.coerceIn(start, audioDurationMs)
    val split = SplitCharacters.of(raw.text, index, { bridge.segmentCount(handle) }) { bridge.segment(handle, it) }
    val timing = if (timestamps == null || (!timestamps.words && !timestamps.tokens)) {
        SegmentTiming.NONE
    } else {
        val data = bridge.segmentTokenData(handle, index)
        bridge.check(data.status, "kggml_whisper_get_segment_token_data")
        SegmentTiming.of(split.tokens(data.textTokens()), start, end, timestamps)
    }
    return WhisperSegment(
        index = index,
        text = split.text.decodeToString(),
        startMs = start,
        endMs = end,
        noSpeechProbability = raw.noSpeechProbability,
        words = timing.words,
        tokens = timing.tokens,
    )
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
    val split = SplitCharacters.of(raw.text, index, { bridge.stateSegmentCount(stateHandle) }) {
        bridge.stateSegment(stateHandle, it)
    }
    val words = if (timestamps?.words == true) {
        // Streams carry words only (#303): no WhisperToken list on CommittedSegment.
        val data = bridge.stateSegmentTokenData(stateHandle, index)
        bridge.check(data.status, "kggml_whisper_state_get_segment_token_data")
        WordAssembler.assemble(split.tokens(data.textTokens()), start, end)
    } else {
        emptyList()
    }
    return StreamedSegment(split.text.decodeToString(), start, end, tokens.tokens, words, cut = split.dropped > 0)
}

/**
 * How many of the first [existing] segments of a running decode can be read: all but a last one that [endsIncomplete].
 * Whether its last bytes belong to it or to the next segment ([SplitCharacters]) is only known once that one exists.
 */
internal inline fun readableSegments(existing: Int, endsIncomplete: (index: Int) -> Boolean): Int =
    if (existing > 0 && endsIncomplete(existing - 1)) existing - 1 else existing

/**
 * A segment's [text] with the UTF-8 characters whisper.cpp cut at its boundaries put back together: it splits segments
 * (`max_len` without `split_on_word`) between any two tokens, also when both hold bytes of one character. Such a
 * character belongs to the later segment.
 *
 * @property text the segment's bytes, starting with [prefix] and without the last [dropped] bytes of the native text.
 */
internal class SplitCharacters private constructor(val text: ByteArray, private val prefix: ByteArray, val dropped: Int) {
    /** The segment's text [tokens] with the same bytes moved, so words and tokens match [text]. */
    fun tokens(tokens: List<TimedToken>): List<TimedToken> {
        if (tokens.isEmpty() || (prefix.isEmpty() && dropped == 0)) return tokens
        val bytes = tokens.mapTo(ArrayList(tokens.size)) { it.bytes }
        var left = dropped
        for (i in bytes.indices.reversed()) {
            val n = minOf(left, bytes[i].size)
            bytes[i] = bytes[i].copyOf(bytes[i].size - n)
            left -= n
        }
        bytes[0] = prefix + bytes[0]
        return tokens.mapIndexed { i, t ->
            TimedToken(t.id, bytes[i], t.startMs, t.endMs, t.probability, t.logProbability)
        }
    }

    companion object {
        private val NOTHING = ByteArray(0)

        /**
         * Segment [index] with native text [raw]. Its neighbours are read with [segment] only when [raw] starts or ends
         * inside a character, the next one only if there is one ([count]): a running decode reads [readableSegments] only.
         */
        fun of(raw: ByteArray, index: Int, count: () -> RawIntResult, segment: (Int) -> RawSegmentResult): SplitCharacters {
            val previous = if (index > 0 && raw.isNotEmpty() && Utf8.isContinuation(raw[0])) segment(index - 1).text else NOTHING
            val prefix = Utf8.splitCharacterBytes(previous, raw).let { previous.copyOfRange(previous.size - it, previous.size) }
            val next = if (Utf8.endsIncomplete(raw) && index + 1 < count().value) segment(index + 1).text else NOTHING
            val dropped = Utf8.splitCharacterBytes(raw, next)
            return SplitCharacters(prefix + raw.copyOf(raw.size - dropped), prefix, dropped)
        }
    }
}

/** Replaces the value with [transform] of it, retrying on contention. */
internal inline fun <T> AtomicReference<T>.update(transform: (T) -> T) {
    while (true) {
        val current = load()
        if (compareAndSet(current, transform(current))) return
    }
}

/** The frame count of [size] interleaved samples, after checking the format. */
internal fun validateShape(size: Int, sampleRate: Int, channels: Int): Int {
    WhisperEngine.validateFormat(sampleRate, channels)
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
