package com.donfuldauer.kggml.benchmarks

/**
 * Word error rate of a transcript against a reference: (substitutions + deletions + insertions) / reference words,
 * over words normalized the same way on both sides (lower case, letters, digits and apostrophes only), so punctuation
 * and casing never count. `0.0` is a perfect transcript; it can exceed `1.0` when the hypothesis has many extra words.
 */
internal object WordErrorRate {
    /** The words of [text] after normalization. */
    fun words(text: String): List<String> = text.lowercase()
        .map { if (it.isLetterOrDigit() || it == '\'') it else ' ' }
        .joinToString("")
        .split(' ')
        .filter(String::isNotEmpty)

    /**
     * The word error rate of [hypothesis] against [reference].
     *
     * @throws IllegalArgumentException if [reference] has no words.
     */
    fun of(reference: String, hypothesis: String): Double {
        val ref = words(reference)
        val hyp = words(hypothesis)
        require(ref.isNotEmpty()) { "the reference has no words" }
        // Levenshtein distance over words, one row at a time.
        var previous = IntArray(hyp.size + 1) { it }
        for (i in 1..ref.size) {
            val current = IntArray(hyp.size + 1)
            current[0] = i
            for (j in 1..hyp.size) {
                val substitution = previous[j - 1] + if (ref[i - 1] == hyp[j - 1]) 0 else 1
                current[j] = minOf(substitution, previous[j] + 1, current[j - 1] + 1)
            }
            previous = current
        }
        return previous[hyp.size].toDouble() / ref.size
    }
}
