package com.donfuldauer.kggml.core

/** Events emitted by a streaming speech-to-text engine (e.g. `Flow<TranscriptionEvent>`). */
public sealed interface TranscriptionEvent {

    /**
     * An unstable hypothesis for audio that has not yet been committed. Later events may revise it.
     *
     * @property text hypothesized text.
     * @property startMs start of the hypothesized span, in milliseconds from the start of the stream.
     * @property endMs end of the hypothesized span (`>= startMs`).
     */
    public data class PartialHypothesis(val text: String, val startMs: Long, val endMs: Long) : TranscriptionEvent {
        init {
            requireValidSpan(startMs, endMs)
        }
    }

    /**
     * A finalized segment. Committed segments are never revised.
     *
     * @property index zero-based, monotonically increasing segment index.
     * @property text segment text.
     * @property startMs segment start, in milliseconds from the start of the stream.
     * @property endMs segment end (`>= startMs`).
     * @property words the segment's words with their times (within [startMs]..[endMs], from the start of the stream)
     *   when the engine was asked for word timestamps (e.g. Whisper's `TranscriptionOptions.timestamps`), otherwise
     *   empty. Experimental: word timing and its data model may change (#303). Reading it requires
     *   `@OptIn(ExperimentalKggmlApi::class)`; passing it to the constructor or to `copy` uses experimental API too.
     */
    public data class CommittedSegment(
        val index: Int,
        val text: String,
        val startMs: Long,
        val endMs: Long,
        @IntroducedAt("0.4.0") @property:ExperimentalKggmlApi val words: List<TranscriptionWord> = emptyList(),
    ) : TranscriptionEvent {
        init {
            require(index >= 0) { "index must be >= 0, was $index" }
            requireValidSpan(startMs, endMs)
        }
    }

    /**
     * Progress of a long offline transcription (#409, e.g. Whisper's `WhisperEngine.transcribeEvents`), for a progress
     * bar. Within one transcription [percent] strictly increases and the last report before [Completed] is `100`; a
     * transcription may skip values (Whisper reports once per 30 s decoder window).
     *
     * Experimental: progress reporting may change. Live streams (`transcribeStream`) do not emit it, so code written
     * before it existed keeps working there; an exhaustive `when` over [TranscriptionEvent] needs a branch for it.
     *
     * @property percent share of the input decoded so far, `0..100`.
     * @property processedMs the audio decoded so far, in milliseconds from the start of the input: the input's duration
     *   times [percent] / 100 (with voice activity detection, the share of the detected speech applied to the whole
     *   input, so an estimate).
     */
    @ExperimentalKggmlApi
    public data class Progress(val percent: Int, val processedMs: Long) : TranscriptionEvent {
        init {
            require(percent in 0..MAX_PERCENT) { "percent must be in 0..$MAX_PERCENT, was $percent" }
            require(processedMs >= 0) { "processedMs must be >= 0, was $processedMs" }
        }

        private companion object {
            const val MAX_PERCENT = 100
        }
    }

    /**
     * The stream finished successfully. This is the last event emitted.
     *
     * @property segmentCount number of [CommittedSegment]s emitted.
     * @property audioDurationMs total duration of the audio processed.
     * @property timings how long the transcription took (encoder and decoder time, real-time factor) when the engine
     *   measured it (#413), otherwise `null`. Experimental: reading it requires `@OptIn(ExperimentalKggmlApi::class)`;
     *   passing it to the constructor or to `copy` uses experimental API.
     */
    public data class Completed(
        val segmentCount: Int,
        val audioDurationMs: Long,
        @IntroducedAt("0.6.0") @property:ExperimentalKggmlApi val timings: InferenceTimings? = null,
    ) : TranscriptionEvent {
        init {
            require(segmentCount >= 0) { "segmentCount must be >= 0, was $segmentCount" }
            require(audioDurationMs >= 0) { "audioDurationMs must be >= 0, was $audioDurationMs" }
        }
    }

    /**
     * A non-fatal or terminal error reported in-band. If terminal, no further events follow.
     *
     * @property exception the typed failure.
     */
    public data class Error(val exception: InferenceException) : TranscriptionEvent
}

/**
 * One word of a transcription with its timing (#303), e.g. for caption highlighting or search in audio.
 *
 * Experimental: word timing and its data model may change. The constructor and the properties are marked
 * `@ExperimentalKggmlApi` (not the class, which the stable [TranscriptionEvent.CommittedSegment] constructor names).
 *
 * @property text the word without its leading space; punctuation is attached to the word it belongs to (opening
 *   quotes and brackets to the next word, closing punctuation to the previous one).
 * @property startMs start, in milliseconds from the start of the transcribed buffer (or of the stream, for a
 *   streaming transcription); `>= 0`.
 * @property endMs end (`>= startMs`).
 * @property probability the mean probability of the word's tokens, in `0..1`.
 */
public data class TranscriptionWord @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi val text: String,
    @property:ExperimentalKggmlApi val startMs: Long,
    @property:ExperimentalKggmlApi val endMs: Long,
    @property:ExperimentalKggmlApi val probability: Float,
) {
    init {
        requireValidSpan(startMs, endMs)
        require(probability in 0f..1f) { "probability must be in 0..1, was $probability" }
    }
}

/** Events emitted by a streaming text-generation engine (e.g. `Flow<TokenEvent>`). */
public sealed interface TokenEvent {

    /**
     * A generated token.
     *
     * @property index zero-based position of this token within the generation.
     * @property tokenId vocabulary id of the token.
     * @property text detokenized text piece (may be empty for partial UTF-8 sequences).
     * @property logprobs log-probabilities of this token and its most likely alternatives when the engine was asked
     *   for them (e.g. llama's `SamplerOptions.topLogprobs > 0`), otherwise `null`. Experimental (#298): reading it
     *   requires `@OptIn(ExperimentalKggmlApi::class)`; passing it to the constructor or `copy` uses experimental API.
     */
    public data class Token(
        val index: Int,
        val tokenId: Int,
        val text: String,
        @IntroducedAt("0.4.0") @property:ExperimentalKggmlApi val logprobs: TokenLogprobs? = null,
    ) : TokenEvent {
        init {
            require(index >= 0) { "index must be >= 0, was $index" }
        }
    }

    /**
     * Generation finished. This is the last event emitted.
     *
     * @property tokenCount number of [Token]s emitted.
     * @property stopReason why generation stopped.
     * @property timings how long the generation took (prompt and generation speed, time to first token) when the
     *   engine measured it (#413), otherwise `null`. Experimental: reading it requires
     *   `@OptIn(ExperimentalKggmlApi::class)`; passing it to the constructor or to `copy` uses experimental API.
     */
    public data class Completed(
        val tokenCount: Int,
        val stopReason: StopReason,
        @IntroducedAt("0.6.0") @property:ExperimentalKggmlApi val timings: InferenceTimings? = null,
    ) : TokenEvent {
        init {
            require(tokenCount >= 0) { "tokenCount must be >= 0, was $tokenCount" }
        }
    }

    /**
     * An error reported in-band. If terminal, no further events follow.
     *
     * @property exception the typed failure.
     */
    public data class Error(val exception: InferenceException) : TokenEvent
}

/**
 * Log-probabilities of a generated token (#298): natural-log probabilities under the model's raw next-token
 * distribution (the log-softmax of the logits, before any grammar, bias, penalty or temperature), so they score the
 * text independently of the sampling settings. A token forced by a grammar or a bias may have a very low [logprob],
 * and a banned token may still appear among the [top] alternatives.
 *
 * Experimental: the constructor and the properties are marked `@ExperimentalKggmlApi` (not the class, which the
 * stable [TokenEvent.Token] constructor names).
 *
 * @property logprob the log-probability of the generated token (`<= 0`).
 * @property top the most likely tokens with their log-probabilities, most likely first (equal logits: lower id first).
 *   It may or may not contain the generated token.
 */
public data class TokenLogprobs @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi val logprob: Float,
    @property:ExperimentalKggmlApi val top: List<TokenAlternative>,
)

/**
 * One alternative of [TokenLogprobs.top] (#298).
 *
 * @property tokenId vocabulary id.
 * @property text the token's piece decoded as UTF-8 (leniently: a piece holding part of a multi-byte character decodes
 *   to U+FFFD).
 * @property logprob its log-probability under the model's raw distribution (`<= 0`).
 */
@ExperimentalKggmlApi
public data class TokenAlternative(val tokenId: Int, val text: String, val logprob: Float)

/** Why text generation stopped. Cancellation is reported through coroutine cancellation, not here. */
public enum class StopReason {
    /** The model emitted an end-of-generation token. */
    END_OF_GENERATION,

    /** The configured maximum token count was reached. */
    MAX_TOKENS,

    /** A configured stop sequence was produced. */
    STOP_SEQUENCE,

    /**
     * The context window is full, or, for an engine asked to shift the context when it fills (llama's
     * `ContextShift`), the model cannot shift (llama's `supportsContextShift`) or the session holds images.
     */
    CONTEXT_FULL,
}

private fun requireValidSpan(startMs: Long, endMs: Long) {
    require(startMs >= 0) { "startMs must be >= 0, was $startMs" }
    require(endMs >= startMs) { "endMs ($endMs) must be >= startMs ($startMs)" }
}
