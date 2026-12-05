package com.donfuldauer.kggml.benchmark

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
 * Only [OK] configurations may become a device default; [DRIFT] is kept in the report (backends legitimately round
 * differently, so long greedy generations drift apart) but never wins; [MISMATCH] is wrong output.
 */
enum class Verdict {
    /** Same output as the reference (llama: at least [LLAMA_OK_TOKENS] leading tokens; whisper: WER <= 10 %). */
    OK,

    /** Close but not the same (llama: 8 to 31 leading tokens; whisper: WER <= 25 %). */
    DRIFT,

    /** Different output (llama: fewer than [LLAMA_DRIFT_TOKENS] leading tokens; whisper: WER > 25 %). */
    MISMATCH,
}

/** Leading greedy tokens that must match the CPU reference for [Verdict.OK]. */
const val LLAMA_OK_TOKENS: Int = 32

/** Leading greedy tokens that must match the CPU reference for [Verdict.DRIFT] (fewer is [Verdict.MISMATCH]). */
const val LLAMA_DRIFT_TOKENS: Int = 8

/** Highest word error rate against the CPU reference transcript for [Verdict.OK]. */
const val WHISPER_OK_WER: Double = 0.1

/** Highest word error rate against the CPU reference transcript for [Verdict.DRIFT]. */
const val WHISPER_DRIFT_WER: Double = 0.25

/**
 * The verdict of a llama run whose greedy output shares [matchingPrefix] leading tokens with a reference of
 * [referenceSize] tokens. A reference shorter than a threshold (an early end of generation) only needs to match whole.
 */
fun llamaVerdict(matchingPrefix: Int, referenceSize: Int): Verdict = when {
    matchingPrefix >= minOf(LLAMA_OK_TOKENS, referenceSize) -> Verdict.OK
    matchingPrefix >= minOf(LLAMA_DRIFT_TOKENS, referenceSize) -> Verdict.DRIFT
    else -> Verdict.MISMATCH
}

/** The verdict of a whisper run whose transcript has [wordErrorRate] against the reference transcript. */
fun whisperVerdict(wordErrorRate: Double): Verdict = when {
    wordErrorRate <= WHISPER_OK_WER -> Verdict.OK
    wordErrorRate <= WHISPER_DRIFT_WER -> Verdict.DRIFT
    else -> Verdict.MISMATCH
}
