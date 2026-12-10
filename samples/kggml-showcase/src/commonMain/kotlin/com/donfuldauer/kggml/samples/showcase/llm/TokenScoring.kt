package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.samples.showcase.formatDecimal
import kotlin.math.exp

/** A token ([id], its text [text]) the model found likely at a position, with its natural-log probability. */
data class TokenAlternative(val id: Int, val text: String, val logProbability: Float)

/**
 * One scored token of the text: how likely the model found it after everything before it, and the tokens it found
 * most likely there instead.
 */
data class ScoredToken(val id: Int, val text: String, val logProbability: Float, val alternatives: List<TokenAlternative>) {
    /** The probability, `0..1`. */
    val probability: Double get() = exp(logProbability.toDouble())

    /**
     * The model's most likely token here was this one. Ids are compared, not texts: distinct byte tokens can decode to
     * the same replacement character.
     */
    val isTopChoice: Boolean get() = alternatives.firstOrNull()?.id == id
}

/**
 * The outcome of scoring a text after a context (`LlamaEngine.score`, teacher-forced: one pass, no sampling).
 *
 * @property contextTokens tokens of the context (including a BOS token the vocabulary adds); they are not scored.
 *   With none, the text's first token has nothing to be predicted from and is not scored either.
 * @property tokens the scored tokens of the text, in order.
 */
data class TextScore(val contextTokens: Int, val tokens: List<ScoredToken>) {
    /** The mean log-probability per token, `null` without tokens. */
    val meanLogProbability: Double?
        get() = if (tokens.isEmpty()) null else tokens.sumOf { it.logProbability.toDouble() } / tokens.size

    /** Perplexity of the text, `exp(-mean log-probability)`: 1 is a certain prediction, higher is more surprising. */
    val perplexity: Double? get() = meanLogProbability?.let { exp(-it) }

    /** `5 token(s) after 6 context token(s) · mean log-prob -1.23 · perplexity 3.42 · 3 top-1`. */
    val summary: String
        get() = buildList {
            add("${tokens.size} token(s) after $contextTokens context token(s)")
            if (contextTokens == 0) add("first token not scored (no context)")
            meanLogProbability?.let { add("mean log-prob ${formatDecimal(it, 2)}") }
            perplexity?.let { add("perplexity ${formatDecimal(it, 2)}") }
            add("${tokens.count { it.isTopChoice }} top-1")
        }.joinToString(" · ")
}

/**
 * The [ScoredToken]s of a `LlamaEngine.score` result over [tokens] whose rows start at [firstScored]: row `r` is the
 * distribution after `tokens[0, firstScored + r)`, so it scores `tokens[firstScored + r]`; the last row predicts the
 * token after the sequence and is left out. [topTokens] / [topLogProbabilities] give a row's alternatives, [piece] a
 * token's text.
 */
fun scoredTokens(
    tokens: IntArray,
    firstScored: Int,
    logProbabilities: FloatArray,
    topTokens: (Int) -> IntArray,
    topLogProbabilities: (Int) -> FloatArray,
    piece: (Int) -> String,
): List<ScoredToken> {
    require(firstScored in 1..tokens.size) { "firstScored $firstScored is not in 1..${tokens.size}" }
    require(logProbabilities.size == tokens.size - firstScored + 1) {
        "expected ${tokens.size - firstScored + 1} rows, got ${logProbabilities.size}"
    }
    return (0 until logProbabilities.size - 1).map { row ->
        val ids = topTokens(row)
        val logProbs = topLogProbabilities(row)
        ScoredToken(
            id = tokens[firstScored + row],
            text = piece(tokens[firstScored + row]),
            logProbability = logProbabilities[row],
            alternatives = ids.indices.map { TokenAlternative(ids[it], piece(ids[it]), logProbs[it]) },
        )
    }
}
