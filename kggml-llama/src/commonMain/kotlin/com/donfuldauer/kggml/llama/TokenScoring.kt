package com.donfuldauer.kggml.llama

/**
 * Why the arguments of [LlamaEngine.score] are invalid for this model and a context of [contextLength] tokens, or
 * `null` when they are valid (#347).
 */
internal fun LlamaModelInfo.scoringError(
    tokens: IntArray,
    firstScored: Int,
    topK: Int,
    queries: List<IntArray>,
    contextLength: Int,
): String? {
    val vocabulary = vocabularySize
    val rows = tokens.size - firstScored + 1
    val width = queries.firstOrNull()?.size ?: 0
    val outOfVocabulary = tokens.firstOrNull { it !in 0 until vocabulary }
        ?: queries.firstNotNullOfOrNull { ids -> ids.firstOrNull { it !in 0 until vocabulary } }
    return when {
        tokens.isEmpty() -> "tokens is empty"
        tokens.size > contextLength -> "${tokens.size} tokens do not fit the context ($contextLength)"
        firstScored !in 1..tokens.size -> "firstScored must be in 1..${tokens.size}, was $firstScored"
        topK !in 0..vocabulary -> "topK must be in 0..$vocabulary, was $topK"
        queries.isNotEmpty() && queries.size != rows -> "${queries.size} query rows for $rows scored rows"
        queries.any { it.size != width } -> "query rows must all have the same size"
        rows.toLong() * maxOf(topK, width) > Int.MAX_VALUE -> "$rows rows of $topK top tokens / $width queries are too many values"
        outOfVocabulary != null -> "token $outOfVocabulary is not in the vocabulary (0 until $vocabulary)"
        else -> null
    }
}

/** The rows of [this], each of [width] token ids, concatenated row by row (the C ABI's layout). */
internal fun List<IntArray>.flatten(width: Int): IntArray {
    val flat = IntArray(size * width)
    forEachIndexed { row, ids -> ids.copyInto(flat, row * width) }
    return flat
}

/** The [TokenScores] of an OK `kggml_llama_score()` result. */
internal fun RawScoreResult.toTokenScores(firstScored: Int, topK: Int, queriesPerRow: Int): TokenScores =
    TokenScores(firstScored, topK, queriesPerRow, this)
