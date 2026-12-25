package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InferenceTimings
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.core.TokenLogprobs
import kotlinx.coroutines.flow.Flow

/** Builds the [GenerationResult] of one generation from its events, with the log-probabilities its options asked for. */
private class ResultCollector(options: GenerationOptions) {
    private val text = StringBuilder()
    private val tokens = ArrayList<Int>()
    private val logprobs = if (options.sampler.topLogprobs > 0) ArrayList<TokenLogprobs>() else null
    private var reason: StopReason? = null
    private var timings: InferenceTimings? = null

    /** Records [event]; a [TokenEvent.Error] is thrown. */
    fun add(event: TokenEvent) {
        when (event) {
            is TokenEvent.Token -> {
                text.append(event.text)
                tokens += event.tokenId
                if (logprobs != null) logprobs += event.logprobs ?: error("token ${event.index} has no log-probabilities")
            }
            is TokenEvent.Completed -> {
                reason = event.stopReason
                timings = event.timings
            }
            is TokenEvent.Error -> throw event.exception
        }
    }

    fun result(): GenerationResult = GenerationResult(
        text.toString(),
        tokens.toIntArray(),
        reason ?: error("generation ended without completion"),
        logprobs,
        timings,
    )
}

/** Collects a generation flow into its [GenerationResult]; a [TokenEvent.Error] is thrown. */
internal suspend fun Flow<TokenEvent>.collectResult(options: GenerationOptions): GenerationResult {
    val collector = ResultCollector(options)
    collect { collector.add(it) }
    return collector.result()
}

/** Collects the flow of a batch of [count] sequences into their results, in order; the first [TokenEvent.Error] is thrown. */
internal suspend fun Flow<BatchTokenEvent>.collectResults(count: Int, options: GenerationOptions): List<GenerationResult> {
    val collectors = List(count) { ResultCollector(options) }
    collect { collectors[it.sequence].add(it.event) }
    return collectors.map { it.result() }
}
