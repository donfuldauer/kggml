package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InferenceTimings
import com.donfuldauer.kggml.core.TokenEvent
import kotlin.time.Duration
import kotlin.time.DurationUnit
import kotlin.time.TimeSource

/**
 * The [InferenceTimings] of one generation (#413), measured on the engine thread from the start of the call's work.
 * Time the generation spends suspended in `send` (a slow collector) is excluded through [waiting]. Engine thread only.
 */
internal class GenerationClock(timeSource: TimeSource) {
    private val start = timeSource.markNow()
    private val source = timeSource
    private var waited = Duration.ZERO
    private var promptEnd: Duration? = null
    private var firstToken: Duration? = null
    private var promptTokens = 0

    /** The call's working time so far: elapsed time minus the time spent [waiting]. */
    private fun working(): Duration = start.elapsedNow() - waited

    /** The prompt ([tokens] newly evaluated tokens) is in the KV cache: generation starts now. */
    fun promptEvaluated(tokens: Int) {
        promptTokens = tokens
        promptEnd = working()
    }

    /** A token is about to be emitted; the first one fixes the time to first token. */
    fun tokenEmitted() {
        if (firstToken == null) firstToken = working()
    }

    /** Runs [block] (a suspension waiting for the collector), excluding its time from every measurement. */
    suspend fun <T> waiting(block: suspend () -> T): T {
        val mark = source.markNow()
        try {
            return block()
        } finally {
            waited += mark.elapsedNow()
        }
    }

    /** [event] with its [timings] as of now if it is the [TokenEvent.Completed] event, else [event] itself. */
    fun complete(event: TokenEvent): TokenEvent =
        if (event is TokenEvent.Completed) event.copy(timings = timings(event.tokenCount)) else event

    /** The timings of a generation that emitted [generatedTokens] tokens, as of now. */
    fun timings(generatedTokens: Int): InferenceTimings {
        val total = working().ms()
        val prompt = (promptEnd ?: Duration.ZERO).ms().coerceAtMost(total)
        return InferenceTimings(
            promptTokens = promptTokens,
            promptMs = prompt,
            generatedTokens = generatedTokens,
            generationMs = total - prompt,
            timeToFirstTokenMs = firstToken?.ms(),
            totalMs = total,
        )
    }

    private fun Duration.ms(): Double = toDouble(DurationUnit.MILLISECONDS).coerceAtLeast(0.0)
}
