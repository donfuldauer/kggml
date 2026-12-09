package com.donfuldauer.kggml.benchmark

import kotlin.math.exp
import kotlin.math.ln

/**
 * The KL divergence KL(P || Q) in nats of a candidate's next-token distribution Q from the reference's P, from P's top
 * tokens only (#347): [referenceLogProbabilities] are P's log-probabilities of its top tokens and
 * [candidateLogProbabilities] Q's of the same tokens. The tokens outside P's top count as one more outcome, with P's and
 * Q's remaining probability mass, so the result never exceeds the exact divergence (log-sum inequality) and equals it
 * when the top tokens hold all of P's mass. Zero for identical distributions. A NaN log-probability (a broken kernel's
 * NaN logits) counts as a ruled-out token, so the result stays finite and large instead of NaN.
 */
fun klDivergence(referenceLogProbabilities: FloatArray, candidateLogProbabilities: FloatArray): Double {
    require(referenceLogProbabilities.size == candidateLogProbabilities.size) {
        "${candidateLogProbabilities.size} candidate log-probabilities for ${referenceLogProbabilities.size} tokens"
    }
    var divergence = 0.0
    var referenceMass = 0.0
    var candidateMass = 0.0
    for (i in referenceLogProbabilities.indices) {
        val lp = floored(referenceLogProbabilities[i].toDouble())
        val lq = floored(candidateLogProbabilities[i].toDouble())
        val p = exp(lp)
        if (p > 0.0) divergence += p * (lp - lq)
        referenceMass += p
        candidateMass += exp(lq)
    }
    val referenceTail = (1.0 - referenceMass).coerceAtLeast(0.0)
    val candidateTail = (1.0 - candidateMass).coerceAtLeast(MIN_PROBABILITY)
    if (referenceTail > MIN_PROBABILITY) divergence += referenceTail * ln(referenceTail / candidateTail)
    return divergence.coerceAtLeast(0.0)
}

/**
 * Perplexity of a sequence whose tokens have the natural-log probabilities [logProbabilities]; `null` when empty. A
 * token ruled out (log-probability -inf or NaN, or below [MIN_LOG_PROBABILITY]) counts at that floor, so the perplexity
 * stays finite (huge) and a report can carry it: a non-finite value would be written as JSON `null`, which reads as
 * "not measured".
 */
fun perplexity(logProbabilities: List<Double>): Double? =
    if (logProbabilities.isEmpty()) null else exp(-logProbabilities.map(::floored).average())

/** [logProbability] floored at [MIN_LOG_PROBABILITY]; NaN counts as the floor too. */
private fun floored(logProbability: Double): Double =
    if (logProbability.isNaN()) MIN_LOG_PROBABILITY else maxOf(logProbability, MIN_LOG_PROBABILITY)

/** A floor for log-probabilities (a token the candidate rules out costs a large but finite divergence). */
private const val MIN_LOG_PROBABILITY: Double = -100.0

/** Probability mass below which a tail is treated as empty (float rounding of a full top-k). */
private const val MIN_PROBABILITY: Double = 1e-9
