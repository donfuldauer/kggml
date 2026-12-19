package com.donfuldauer.kggml.core

import kotlinx.coroutines.flow.Flow

/**
 * A speech-to-text engine, whatever model family it runs (#402): Whisper through `WhisperEngine.asSpeechToTextEngine()`,
 * and natively streaming families (Moonshine streaming, FastConformer) through their own engines. Code written against
 * this interface switches models by changing only how the engine is created.
 *
 * Only engine-neutral options are here ([SpeechOptions], [SpeechStreamOptions]); each engine keeps its richer API
 * (Whisper's `TranscriptionOptions`, word timestamps, language detection, …) on its own class. Like every
 * [InferenceEngine], an implementation serializes its native work on its own thread, and [close] releases the model.
 *
 * Experimental: the engine-neutral speech-to-text API is new and may change.
 */
@ExperimentalKggmlApi
public interface SpeechToTextEngine : InferenceEngine {
    /**
     * Codes of the languages the loaded model transcribes (ISO 639-1 where one exists, e.g. `"en"`, `"de"`), in the
     * engine's order. An English-only model reports `["en"]`. Any of them is a valid [SpeechOptions.language].
     */
    public val supportedLanguages: List<String>

    /** `true` when the loaded model transcribes more than one language ([supportedLanguages] has more than one entry). */
    public val isMultilingual: Boolean

    /** `true` while a [transcribe] call or a [transcribeStream] decode is executing native code. */
    public val isTranscribing: Boolean

    /**
     * Transcribes interleaved float PCM in `[-1, 1]` in one call. Audio that is not 16 kHz mono is downmixed and
     * resampled first.
     *
     * @param samples interleaved samples; `samples.size` must be a multiple of [channels].
     * @param sampleRate input sample rate in Hz (at least `1000..384000` is accepted by every engine).
     * @param channels interleaved channel count (at least `1..8` is accepted by every engine).
     * @param options engine-neutral decoding options.
     * @return the transcript with its segments.
     * @throws InvalidInputException for malformed audio or a [SpeechOptions.language] the model does not support.
     * @throws IllegalStateException if the engine is closed.
     * @throws InferenceCancelledException if [close] or [abortActiveTranscription] interrupted the call.
     * @throws kotlinx.coroutines.CancellationException if the calling coroutine was cancelled.
     */
    public suspend fun transcribe(
        samples: FloatArray,
        sampleRate: Int = SAMPLE_RATE,
        channels: Int = 1,
        options: SpeechOptions = SpeechOptions.DEFAULT,
    ): SpeechResult

    /**
     * Transcribes a live stream of interleaved float PCM chunks in `[-1, 1]` (e.g. a microphone) into a cold `Flow`
     * of [TranscriptionEvent]s. Nothing is written to disk.
     *
     * Events, in order: [TranscriptionEvent.PartialHypothesis] for text that is not final yet (at most one per
     * [SpeechStreamOptions.partialIntervalMs]), [TranscriptionEvent.CommittedSegment] for text that will not change
     * (indices increase from 0, times are ms from the start of the stream), and [TranscriptionEvent.Completed] once
     * [audioFlow] completed and the last text was committed. A failure, [abortActiveTranscription] or [close] ends the
     * flow with a terminal [TranscriptionEvent.Error]; the flow then completes normally. An [InferenceException]
     * thrown by [audioFlow] is reported the same way (a terminal [TranscriptionEvent.Error] carrying it); any other
     * exception thrown by [audioFlow] propagates to the collector unchanged. Cancelling the collector aborts a running
     * decode.
     *
     * @param audioFlow interleaved chunks; every chunk's size must be a multiple of [channels].
     * @param sampleRate input sample rate in Hz (at least `1000..384000` is accepted by every engine).
     * @param channels interleaved channel count (at least `1..8` is accepted by every engine).
     * @param options engine-neutral streaming options.
     * @throws InvalidInputException immediately for an unsupported format or a [SpeechOptions.language] the model
     *   does not support, before any audio is collected.
     * @throws IllegalStateException immediately if the engine is closed.
     */
    public fun transcribeStream(
        audioFlow: Flow<FloatArray>,
        sampleRate: Int = SAMPLE_RATE,
        channels: Int = 1,
        options: SpeechStreamOptions = SpeechStreamOptions.DEFAULT,
    ): Flow<TranscriptionEvent>

    /**
     * Requests the native abort of the transcription currently executing, if any: a [transcribe] call then fails with
     * [InferenceCancelledException], and a [transcribeStream] decode ends its stream with a terminal
     * [TranscriptionEvent.Error]. Safe from any thread. Queued calls are not affected.
     *
     * @return `true` if a running transcription was signalled.
     */
    @IgnorableReturnValue
    public fun abortActiveTranscription(): Boolean

    /** Constants of [SpeechToTextEngine]. */
    public companion object {
        /** The sample rate every speech-to-text model runs at, in Hz; other input rates are resampled to it. */
        public const val SAMPLE_RATE: Int = 16_000
    }
}

/**
 * Engine-neutral options of [SpeechToTextEngine.transcribe]. Engine-specific settings (Whisper's beam search,
 * temperature fallback, prompts, …) live in each engine's own options class.
 *
 * Experimental: the engine-neutral speech-to-text API is new and may change.
 *
 * @property language code of the spoken language (one of [SpeechToTextEngine.supportedLanguages]), or `null` to let
 *   the engine decide: a multilingual model detects it, a single-language model uses its own.
 */
@ExperimentalKggmlApi
public data class SpeechOptions(val language: String? = null) {
    init {
        require(language == null || language.isNotBlank()) { "language must be null or non-blank" }
        // Native code reads it as a C string: an embedded NUL would silently cut it short.
        require(language == null || '\u0000' !in language) { "language must not contain NUL characters" }
    }

    /** Constants of [SpeechOptions]. */
    public companion object {
        /** The engine decides the language. */
        public val DEFAULT: SpeechOptions = SpeechOptions()
    }
}

/**
 * Engine-neutral options of [SpeechToTextEngine.transcribeStream].
 *
 * Experimental: the engine-neutral speech-to-text API is new and may change.
 *
 * @property transcription decoding options for every decode of the stream.
 * @property vad the voice-activity gate that cuts the stream into speech turns, or `null` for the engine's default.
 *   Engines that decode fixed windows (Whisper) always segment the stream into turns and use their default gate when
 *   this is `null`. Natively streaming engines (Moonshine streaming) run one continuous stream when it is `null`; when
 *   it is set, each turn end finalizes the text so far and starts a new stream, which bounds the latency that grows
 *   with the length of the transcript.
 * @property partialIntervalMs the shortest interval between two [TranscriptionEvent.PartialHypothesis] events, in ms
 *   of audio; `0` disables partial hypotheses. Whisper re-decodes the turn in progress at this step; natively
 *   streaming engines throttle their partial decodes to it. `0` or in
 *   [MIN_PARTIAL_INTERVAL_MS]..[MAX_PARTIAL_INTERVAL_MS].
 */
@ExperimentalKggmlApi
public data class SpeechStreamOptions(
    val transcription: SpeechOptions = SpeechOptions.DEFAULT,
    val vad: SpeechVadConfig? = null,
    val partialIntervalMs: Int = DEFAULT_PARTIAL_INTERVAL_MS,
) {
    init {
        require(partialIntervalMs == 0 || partialIntervalMs in MIN_PARTIAL_INTERVAL_MS..MAX_PARTIAL_INTERVAL_MS) {
            "partialIntervalMs must be 0 or in $MIN_PARTIAL_INTERVAL_MS..$MAX_PARTIAL_INTERVAL_MS, was $partialIntervalMs"
        }
    }

    /** Constants of [SpeechStreamOptions]. */
    public companion object {
        /** Default [partialIntervalMs]. */
        public const val DEFAULT_PARTIAL_INTERVAL_MS: Int = 300

        /** Smallest non-zero [partialIntervalMs]. */
        public const val MIN_PARTIAL_INTERVAL_MS: Int = 100

        /** Largest [partialIntervalMs]. */
        public const val MAX_PARTIAL_INTERVAL_MS: Int = 30_000

        /** The engine's default language, gate and a partial hypothesis at most every 300 ms. */
        public val DEFAULT: SpeechStreamOptions = SpeechStreamOptions()
    }
}

/**
 * Parameters of the energy-based voice-activity gate that cuts a [SpeechToTextEngine.transcribeStream] into speech
 * turns ([SpeechStreamOptions.vad]). Audio is analysed in frames of [frameMs]; a frame is speech when its RMS is at
 * least [speechThreshold]. All durations are ms of 16 kHz audio.
 *
 * Experimental: the engine-neutral speech-to-text API is new and may change.
 *
 * @property frameMs analysis frame length, `10..100`.
 * @property speechThreshold RMS (linear, full scale = 1.0) at or above which a frame is speech; finite and `> 0`.
 * @property minSpeechMs consecutive speech needed to start a turn (shorter blips are ignored), `0..10000`.
 * @property trailingSilenceMs consecutive silence after speech that ends the turn, `0..60000`.
 * @property preRollMs audio before the speech onset that is prepended to a turn (soft word starts), `0..10000`.
 * @property maxTurnMs longest turn before it is split, `1000..300000`. Engines with a fixed window split at the
 *   smaller of this and their window (Whisper: 30,000 ms). [preRollMs] + [minSpeechMs] rounded up to whole frames
 *   (at least one) + one more frame must fit in it.
 */
@ExperimentalKggmlApi
public data class SpeechVadConfig(
    val frameMs: Int = 30,
    val speechThreshold: Float = 0.015f,
    val minSpeechMs: Int = 90,
    val trailingSilenceMs: Int = 600,
    val preRollMs: Int = 300,
    val maxTurnMs: Int = 30_000,
) {
    init {
        require(frameMs in MIN_FRAME_MS..MAX_FRAME_MS) { "frameMs must be in $MIN_FRAME_MS..$MAX_FRAME_MS, was $frameMs" }
        require(speechThreshold > 0f && speechThreshold.isFinite()) {
            "speechThreshold must be finite and > 0, was $speechThreshold"
        }
        require(minSpeechMs in 0..MAX_ONSET_MS) { "minSpeechMs must be in 0..$MAX_ONSET_MS, was $minSpeechMs" }
        require(trailingSilenceMs in 0..MAX_TRAILING_SILENCE_MS) {
            "trailingSilenceMs must be in 0..$MAX_TRAILING_SILENCE_MS, was $trailingSilenceMs"
        }
        require(preRollMs in 0..MAX_ONSET_MS) { "preRollMs must be in 0..$MAX_ONSET_MS, was $preRollMs" }
        require(maxTurnMs in MIN_TURN_MS..MAX_TURN_MS) { "maxTurnMs must be in $MIN_TURN_MS..$MAX_TURN_MS, was $maxTurnMs" }
        // The onset the gate buffers: minSpeechMs rounded up to whole frames (at least one).
        val onsetMs = maxOf(1, (minSpeechMs + frameMs - 1) / frameMs) * frameMs
        require(preRollMs + onsetMs + frameMs <= maxTurnMs) {
            "preRollMs + minSpeechMs rounded up to whole frames ($onsetMs ms) + one frame ($frameMs ms) must fit in " +
                "maxTurnMs ($maxTurnMs ms)"
        }
    }

    /** Limits of [SpeechVadConfig]. */
    public companion object {
        /** Smallest [frameMs]. */
        public const val MIN_FRAME_MS: Int = 10

        /** Largest [frameMs]. */
        public const val MAX_FRAME_MS: Int = 100

        /** Largest [minSpeechMs] and [preRollMs]. */
        public const val MAX_ONSET_MS: Int = 10_000

        /** Largest [trailingSilenceMs]. */
        public const val MAX_TRAILING_SILENCE_MS: Int = 60_000

        /** Smallest [maxTurnMs]. */
        public const val MIN_TURN_MS: Int = 1_000

        /** Largest [maxTurnMs] (5 minutes). */
        public const val MAX_TURN_MS: Int = 300_000
    }
}

/**
 * One segment of a [SpeechResult].
 *
 * Experimental: the engine-neutral speech-to-text API is new and may change.
 *
 * @property text the segment's text as the engine decoded it (it may start with a space).
 * @property startMs start, in ms from the start of the transcribed audio; `>= 0`.
 * @property endMs end (`>= startMs`).
 */
@ExperimentalKggmlApi
public data class TranscriptionSegment(val text: String, val startMs: Long, val endMs: Long) {
    init {
        require(startMs >= 0) { "startMs must be >= 0, was $startMs" }
        require(endMs >= startMs) { "endMs ($endMs) must be >= startMs ($startMs)" }
    }
}

/**
 * Result of one [SpeechToTextEngine.transcribe] call.
 *
 * Experimental: the engine-neutral speech-to-text API is new and may change.
 *
 * @property text the whole transcript, trimmed.
 * @property segments the transcript's segments, in order (empty when no speech was recognized).
 * @property language code of the language the audio was transcribed as (requested, detected, or the model's only
 *   language), or `null` when the engine does not report it.
 * @property audioDurationMs duration of the input audio; `>= 0`.
 */
@ExperimentalKggmlApi
public data class SpeechResult(
    val text: String,
    val segments: List<TranscriptionSegment>,
    val language: String?,
    val audioDurationMs: Long,
) {
    init {
        require(audioDurationMs >= 0) { "audioDurationMs must be >= 0, was $audioDurationMs" }
    }
}
