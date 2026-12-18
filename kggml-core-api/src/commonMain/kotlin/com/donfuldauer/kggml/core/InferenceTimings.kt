package com.donfuldauer.kggml.core

/**
 * How long one inference call took (#413), for showing tokens per second, time to first token or the real-time factor
 * and for logging them. Times are measured on the engine's own thread while it works on the call, so they exclude the
 * time the call waited for the engine (another call running) and the time the engine waited for a slow collector of a
 * streaming flow.
 *
 * Text generation (llama's `TokenEvent.Completed.timings`, `GenerationResult.timings`) fills [promptTokens],
 * [promptMs], [generatedTokens], [generationMs] and [timeToFirstTokenMs]; speech-to-text (Whisper's
 * `TranscriptionResult.timings`, `TranscriptionEvent.Completed.timings`) fills [encodeMs], [decodeMs] and
 * [audioDurationMs] and leaves the token fields at `0`. Both fill [totalMs].
 *
 * Experimental: the constructor and the properties are marked `@ExperimentalKggmlApi` (not the class, which the
 * stable event and result constructors name).
 *
 * @property promptTokens prompt tokens evaluated by this call (a prompt prefix reused from the session's KV cache is
 *   not evaluated again and not counted; for a multimodal prompt, the KV-cache positions of its text and media).
 * @property promptMs time spent preparing and evaluating the prompt (tokenization, chat template, prompt decode).
 * @property generatedTokens tokens generated (the `TokenEvent.Token`s emitted).
 * @property generationMs time spent generating them (sampling, decoding, detokenizing), from the end of the prompt
 *   evaluation to the end of the call.
 * @property timeToFirstTokenMs time from the start of the call's work to the first generated token, `null` when
 *   nothing was generated.
 * @property encodeMs time spent in the speech encoder (including language detection), `null` for text generation.
 * @property decodeMs time spent in the speech decoder (prompt, single-token and batched decoder passes), `null` for
 *   text generation.
 * @property totalMs the call's whole time on the engine thread.
 * @property audioDurationMs the duration of the transcribed audio, `null` for text generation.
 */
public data class InferenceTimings @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi val promptTokens: Int = 0,
    @property:ExperimentalKggmlApi val promptMs: Double = 0.0,
    @property:ExperimentalKggmlApi val generatedTokens: Int = 0,
    @property:ExperimentalKggmlApi val generationMs: Double = 0.0,
    @property:ExperimentalKggmlApi val timeToFirstTokenMs: Double? = null,
    @property:ExperimentalKggmlApi val encodeMs: Double? = null,
    @property:ExperimentalKggmlApi val decodeMs: Double? = null,
    @property:ExperimentalKggmlApi val totalMs: Double = 0.0,
    @property:ExperimentalKggmlApi val audioDurationMs: Long? = null,
) {
    init {
        require(promptTokens >= 0) { "promptTokens must be >= 0, was $promptTokens" }
        require(generatedTokens >= 0) { "generatedTokens must be >= 0, was $generatedTokens" }
        requireDuration("promptMs", promptMs)
        requireDuration("generationMs", generationMs)
        requireDuration("totalMs", totalMs)
        timeToFirstTokenMs?.let { requireDuration("timeToFirstTokenMs", it) }
        encodeMs?.let { requireDuration("encodeMs", it) }
        decodeMs?.let { requireDuration("decodeMs", it) }
        audioDurationMs?.let { require(it >= 0) { "audioDurationMs must be >= 0, was $it" } }
    }

    /** Prompt evaluation speed, [promptTokens] per second of [promptMs]; `null` without prompt tokens or time. */
    @ExperimentalKggmlApi
    public val promptTokensPerSecond: Double?
        get() = perSecond(promptTokens, promptMs)

    /** Generation speed, [generatedTokens] per second of [generationMs]; `null` without generated tokens or time. */
    @ExperimentalKggmlApi
    public val generationTokensPerSecond: Double?
        get() = perSecond(generatedTokens, generationMs)

    /**
     * Real-time factor of a transcription, [totalMs] divided by [audioDurationMs]: below 1 is faster than real time.
     * `null` for text generation and for empty audio.
     */
    @ExperimentalKggmlApi
    public val realTimeFactor: Double?
        get() = audioDurationMs?.takeIf { it > 0 }?.let { totalMs / it }

    private companion object {
        const val MS_PER_SECOND = 1_000.0

        fun perSecond(count: Int, ms: Double): Double? = if (count > 0 && ms > 0.0) count * MS_PER_SECOND / ms else null

        fun requireDuration(name: String, value: Double) {
            require(value >= 0.0 && value.isFinite()) { "$name must be a finite value >= 0, was $value" }
        }
    }
}
