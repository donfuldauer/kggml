package com.donfuldauer.kggml.benchmark

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln

/** Word error rate of [hypothesis] against [reference] (word-level Levenshtein distance / reference words). */
fun wordErrorRate(reference: String, hypothesis: String): Double {
    val ref = normalizeWords(reference)
    val hyp = normalizeWords(hypothesis)
    if (ref.isEmpty()) return if (hyp.isEmpty()) 0.0 else 1.0
    var previous = IntArray(hyp.size + 1) { it }
    for (i in 1..ref.size) {
        val current = IntArray(hyp.size + 1)
        current[0] = i
        for (j in 1..hyp.size) {
            val substitution = previous[j - 1] + if (ref[i - 1] == hyp[j - 1]) 0 else 1
            current[j] = minOf(previous[j] + 1, current[j - 1] + 1, substitution)
        }
        previous = current
    }
    return previous[hyp.size].toDouble() / ref.size
}

/** Lowercase words without punctuation. */
internal fun normalizeWords(text: String): List<String> =
    text.lowercase().map { if (it.isLetterOrDigit() || it == '\'') it else ' ' }.joinToString("")
        .split(' ').filter(String::isNotEmpty)

/** Length of the common prefix of two token sequences. */
fun commonPrefixLength(a: IntArray, b: IntArray): Int {
    var i = 0
    while (i < a.size && i < b.size && a[i] == b[i]) i++
    return i
}

/**
 * How a configuration's output compares with the CPU reference.
 *
 * Only [OK] configurations may become a device default; [DRIFT] is kept in the report but never wins; [MISMATCH] is
 * wrong output.
 *
 * llama is judged by teacher forcing (#344) on the reference's greedy tokens, scored with [LlamaEngine.score][com.donfuldauer.kggml.llama.LlamaEngine.score]
 * (#347): at every step the candidate's next-token distribution is compared with the reference's by the KL divergence
 * (top-k approximation, [klDivergence]) and the perplexity of the reference's tokens, besides top-1 agreement. Backends
 * round differently, so a free-running greedy generation splits from the reference at the first near-tie (a 0.04-logit
 * tie at step 2 for Qwen2.5-0.5B, #339) even when its output distribution is as close as another CPU kernel's; a
 * near-tie costs one disagreeing step but barely moves the KL divergence, while a confident wrong token moves it a
 * lot. A broken kernel (#343) still predicts the wrong token at most steps.
 */
enum class Verdict {
    /**
     * Same output as the reference (llama: a mean teacher-forced KL divergence of at most [LLAMA_OK_KL], a perplexity
     * within [LLAMA_OK_PERPLEXITY_CHANGE] of the reference's, and repetitions that agree with each other; whisper:
     * WER <= 10 %).
     */
    OK,

    /**
     * Close but not the same (llama: KL divergence up to [LLAMA_DRIFT_KL], perplexity within
     * [LLAMA_DRIFT_PERPLEXITY_CHANGE]; whisper: WER <= 25 %).
     */
    DRIFT,

    /**
     * Different output (llama: more than that, or less than [LLAMA_DRIFT_AGREEMENT] top-1 agreement, a #343-class
     * kernel bug; whisper: WER > 25 %).
     */
    MISMATCH,
}

/**
 * Leading greedy tokens two free-running generations must share for [Verdict.OK] ([llamaVerdict]): the check of a
 * configuration's repetitions against each other, and of reports without teacher forcing.
 */
const val LLAMA_OK_TOKENS: Int = 32

/** Leading greedy tokens two free-running generations must share for [Verdict.DRIFT] (fewer is [Verdict.MISMATCH]). */
const val LLAMA_DRIFT_TOKENS: Int = 8

/**
 * Smallest teacher-forced top-1 agreement with the CPU reference for [Verdict.OK], for reports without the distribution
 * measures of #347 (older reports: [TeacherForcing.klDivergences] empty). Swapping CPU kernels alone, or the correct
 * OpenCL backend, agrees at about 97 % on a Galaxy S22+ (#344): one near-tie in 32 steps.
 */
const val LLAMA_OK_AGREEMENT: Double = 0.9

/**
 * Smallest teacher-forced top-1 agreement with the CPU reference for [Verdict.DRIFT] (less is [Verdict.MISMATCH]),
 * whatever the KL divergence: a #343-class kernel bug predicts the wrong token at most steps.
 */
const val LLAMA_DRIFT_AGREEMENT: Double = 0.7

/**
 * Largest mean teacher-forced KL divergence (nats per step, [klDivergence]) from the CPU reference for [Verdict.OK]
 * (#347). CPU kernel swaps measure about 0.002 over a whole text and the correct OpenCL backend 0.0036 (#339, Galaxy
 * S22+). On the benchmark's own greedy continuations the CPU with flash attention off measured 0.0006-0.0019 against
 * the CPU reference with it on (five models, Linux x86_64; `kggml-benchmark/README.md`). 0.02 leaves about 10x room for
 * a GPU's coarser rounding.
 */
const val LLAMA_OK_KL: Double = 0.02

/** Largest mean teacher-forced KL divergence for [Verdict.DRIFT] (more is [Verdict.MISMATCH]). */
const val LLAMA_DRIFT_KL: Double = 0.1

/**
 * Largest relative change of the perplexity of the reference's tokens (candidate / reference - 1, either direction)
 * for [Verdict.OK] (#347). The CPU-vs-CPU calibration of [LLAMA_OK_KL] changed it by at most 1.2 %.
 */
const val LLAMA_OK_PERPLEXITY_CHANGE: Double = 0.05

/** Largest relative perplexity change for [Verdict.DRIFT] (more is [Verdict.MISMATCH]). */
const val LLAMA_DRIFT_PERPLEXITY_CHANGE: Double = 0.25

/** Most likely tokens of the reference's distribution recorded per teacher-forced step for [klDivergence] (#347). */
const val LLAMA_SCORE_TOP_K: Int = 40

/**
 * Teacher-forced steps that must be scored for a teacher-forced verdict (all of them when there are fewer); with fewer
 * the free-running prefix check ([llamaVerdict]) decides.
 */
const val LLAMA_MIN_SCORED_STEPS: Int = LLAMA_DRIFT_TOKENS

/** The "token" of a teacher-forced step at which generation ends (the reference stopped before its token limit). */
const val END_OF_GENERATION: Int = -1

/** Highest word error rate against the CPU reference transcript for [Verdict.OK]. */
const val WHISPER_OK_WER: Double = 0.1

/** Highest word error rate against the CPU reference transcript for [Verdict.DRIFT]. */
const val WHISPER_DRIFT_WER: Double = 0.25

/**
 * The verdict of a free-running llama generation whose greedy output of [candidateSize] tokens shares [matchingPrefix] leading tokens with
 * a reference of [referenceSize] tokens. A reference shorter than [LLAMA_OK_TOKENS] ended early (end of generation), so
 * it only counts as matched when the candidate also stopped there: same tokens, same length.
 */
fun llamaVerdict(matchingPrefix: Int, referenceSize: Int, candidateSize: Int): Verdict = when {
    matchingPrefix >= minOf(LLAMA_OK_TOKENS, referenceSize) &&
        (referenceSize >= LLAMA_OK_TOKENS || candidateSize == referenceSize) -> Verdict.OK
    matchingPrefix >= minOf(LLAMA_DRIFT_TOKENS, referenceSize) -> Verdict.DRIFT
    else -> Verdict.MISMATCH
}

/**
 * A candidate's teacher-forced predictions against the reference (#344), and how its distribution compares (#347).
 *
 * @property steps the steps: one per reference token, plus one expecting [END_OF_GENERATION] when the reference
 *   stopped before its token limit.
 * @property scored the steps that could be checked (a step whose context does not tokenize back to the reference's
 *   tokens is skipped; with [LlamaEngine.score][com.donfuldauer.kggml.llama.LlamaEngine.score] every step is).
 * @property agreed the scored steps at which the candidate predicted the reference's token.
 * @property disagreements the positions of the scored steps at which it did not.
 * @property missedEnd the reference stopped before its token limit and the candidate did not stop there, or that step
 *   could not be scored (nothing then shows that the candidate stopped).
 * @property klDivergences per step, the KL divergence of the candidate's next-token distribution from the reference's
 *   ([klDivergence]); empty without distribution measures.
 * @property referencePerplexity the reference's perplexity of its own tokens over the steps, `null` without
 *   distribution measures.
 * @property perplexity the candidate's perplexity of the reference's tokens over the steps, `null` without
 *   distribution measures.
 */
data class TeacherForcing(
    val steps: Int,
    val scored: Int,
    val agreed: Int,
    val disagreements: List<Int>,
    val missedEnd: Boolean = false,
    val klDivergences: List<Double> = emptyList(),
    val referencePerplexity: Double? = null,
    val perplexity: Double? = null,
) {
    /** [agreed] / [scored], `null` when no step was scored. */
    val agreement: Double? get() = if (scored == 0) null else agreed.toDouble() / scored

    /** The mean of [klDivergences], `null` without them. */
    val meanKlDivergence: Double? get() = if (klDivergences.isEmpty()) null else klDivergences.average()

    /** The largest of [klDivergences], `null` without them. */
    val maxKlDivergence: Double? get() = klDivergences.maxOrNull()

    /** The step with the largest KL divergence, `null` without them. */
    val maxKlDivergenceStep: Int? get() = if (klDivergences.isEmpty()) null else klDivergences.indexOf(klDivergences.max())

    /** [perplexity] / [referencePerplexity] - 1, `null` without both. */
    val perplexityChange: Double?
        get() {
            val reference = referencePerplexity ?: return null
            val candidate = perplexity ?: return null
            return candidate / reference - 1
        }
}

/**
 * Scores [predicted] (the candidate's token at each step, [END_OF_GENERATION] when it stopped, `null` for a step that
 * could not be checked) against [expected] (the reference's).
 */
fun teacherForcing(expected: IntArray, predicted: List<Int?>): TeacherForcing {
    require(predicted.size == expected.size) { "${predicted.size} predictions for ${expected.size} steps" }
    val disagreements = mutableListOf<Int>()
    var scored = 0
    predicted.forEachIndexed { i, token ->
        if (token != null) {
            scored++
            if (token != expected[i]) disagreements += i
        }
    }
    // An end step that could not be scored cannot show that the candidate stopped: it counts as missed.
    val missedEnd = expected.lastOrNull() == END_OF_GENERATION &&
        (predicted.last() == null || disagreements.lastOrNull() == expected.lastIndex)
    return TeacherForcing(expected.size, scored, scored - disagreements.size, disagreements, missedEnd)
}

/**
 * The KL divergence KL(P || Q) in nats of a candidate's next-token distribution Q from the reference's P, from P's top
 * tokens only (#347): [referenceLogProbabilities] are P's log-probabilities of its top tokens and
 * [candidateLogProbabilities] Q's of the same tokens. The tokens outside P's top count as one more outcome, with P's and
 * Q's remaining probability mass, so the result never exceeds the exact divergence (log-sum inequality) and equals it
 * when the top tokens hold all of P's mass. Zero for identical distributions.
 */
fun klDivergence(referenceLogProbabilities: FloatArray, candidateLogProbabilities: FloatArray): Double {
    require(referenceLogProbabilities.size == candidateLogProbabilities.size) {
        "${candidateLogProbabilities.size} candidate log-probabilities for ${referenceLogProbabilities.size} tokens"
    }
    var divergence = 0.0
    var referenceMass = 0.0
    var candidateMass = 0.0
    for (i in referenceLogProbabilities.indices) {
        val lp = referenceLogProbabilities[i].toDouble()
        val lq = candidateLogProbabilities[i].toDouble()
        val p = exp(lp)
        if (p > 0.0) divergence += p * (lp - maxOf(lq, MIN_LOG_PROBABILITY))
        referenceMass += p
        candidateMass += exp(lq)
    }
    val referenceTail = (1.0 - referenceMass).coerceAtLeast(0.0)
    val candidateTail = (1.0 - candidateMass).coerceAtLeast(MIN_PROBABILITY)
    if (referenceTail > MIN_PROBABILITY) divergence += referenceTail * ln(referenceTail / candidateTail)
    return divergence.coerceAtLeast(0.0)
}

/** Perplexity of a sequence whose tokens have the natural-log probabilities [logProbabilities]; `null` when empty. */
fun perplexity(logProbabilities: List<Double>): Double? =
    if (logProbabilities.isEmpty()) null else exp(-logProbabilities.average())

/** A floor for log-probabilities (a token the candidate rules out costs a large but finite divergence). */
private const val MIN_LOG_PROBABILITY: Double = -100.0

/** Probability mass below which a tail is treated as empty (float rounding of a full top-k). */
private const val MIN_PROBABILITY: Double = 1e-9

/**
 * The verdict of [result], or `null` when too few steps were scored to judge ([LLAMA_MIN_SCORED_STEPS]); a candidate
 * with no steps at all (an empty reference that stopped at its limit) agrees. With distribution measures (#347) the
 * KL divergence and perplexity change decide, and top-1 agreement below [LLAMA_DRIFT_AGREEMENT] is a
 * [Verdict.MISMATCH]; without them (older reports) top-1 agreement decides ([LLAMA_OK_AGREEMENT]). A candidate that
 * keeps going where the reference stopped ([TeacherForcing.missedEnd]) is never [Verdict.OK], however well it agrees
 * otherwise.
 */
fun teacherForcedVerdict(result: TeacherForcing): Verdict? {
    val agreement = result.agreement
    val kl = result.meanKlDivergence
    val change = result.perplexityChange?.let(::abs)
    return when {
        result.steps == 0 -> Verdict.OK
        agreement == null || result.scored < minOf(LLAMA_MIN_SCORED_STEPS, result.steps) -> null
        agreement < LLAMA_DRIFT_AGREEMENT -> Verdict.MISMATCH
        kl == null -> if (agreement >= LLAMA_OK_AGREEMENT && !result.missedEnd) Verdict.OK else Verdict.DRIFT
        kl > LLAMA_DRIFT_KL || (change != null && change > LLAMA_DRIFT_PERPLEXITY_CHANGE) -> Verdict.MISMATCH
        kl <= LLAMA_OK_KL && (change == null || change <= LLAMA_OK_PERPLEXITY_CHANGE) && !result.missedEnd -> Verdict.OK
        else -> Verdict.DRIFT
    }
}

/**
 * The verdict of a llama configuration: the worst of its teacher-forced verdict and its [repetitions] check (its timed
 * generations against its own first one: an intermittently wrong output fails). Without a teacher-forced verdict, its
 * worst free-running generation against the reference ([freeRun]) decides instead of teacher forcing. A scored
 * teacher-forced step at which the candidate kept going where the reference stopped ([missedEnd]) caps it at
 * [Verdict.DRIFT] either way.
 */
fun llamaRunVerdict(teacherForced: Verdict?, repetitions: Verdict, freeRun: Verdict, missedEnd: Boolean = false): Verdict =
    worst(listOf(teacherForced ?: freeRun, repetitions, if (missedEnd) Verdict.DRIFT else Verdict.OK)) ?: repetitions

/** The worst of [verdicts] ([Verdict.MISMATCH] over [Verdict.DRIFT] over [Verdict.OK]); `null` when empty. */
fun worst(verdicts: Iterable<Verdict>): Verdict? = verdicts.maxByOrNull { it.ordinal }

/** The verdict of a whisper run whose transcript has [wordErrorRate] against the reference transcript. */
fun whisperVerdict(wordErrorRate: Double): Verdict = when {
    wordErrorRate <= WHISPER_OK_WER -> Verdict.OK
    wordErrorRate <= WHISPER_DRIFT_WER -> Verdict.DRIFT
    else -> Verdict.MISMATCH
}

/**
 * The check of one generated output against the reference.
 *
 * @property index the output's position among the outputs checked.
 * @property matchingPrefix the tokens it shares with the reference from the start.
 * @property verdict its [llamaVerdict].
 */
data class LlamaCheck(val index: Int, val matchingPrefix: Int, val verdict: Verdict)

/** The worst of [outputs] checked against [reference] (every timed repetition counts), or `null` without outputs. */
fun worstLlamaCheck(reference: IntArray, outputs: List<IntArray>): LlamaCheck? = outputs.mapIndexed { i, tokens ->
    val prefix = commonPrefixLength(reference, tokens)
    LlamaCheck(i, prefix, llamaVerdict(prefix, reference.size, tokens.size))
}.maxByOrNull { it.verdict.ordinal }
