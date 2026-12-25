package com.donfuldauer.kggml.llama

/**
 * Packs tokenized texts into the batches of [LlamaEngine.embed] (#417), keeping their order: consecutive [inputs] share a
 * batch while it holds at most [maxTokens] tokens and [maxSequences] texts. Each input has `1..maxTokens` tokens.
 */
internal fun embeddingBatches(inputs: List<IntArray>, maxTokens: Int, maxSequences: Int): List<List<IntArray>> {
    val batches = mutableListOf<MutableList<IntArray>>()
    var tokens = 0
    for (input in inputs) {
        val current = batches.lastOrNull()
        if (current == null || current.size == maxSequences || input.size > maxTokens - tokens) {
            batches += mutableListOf(input)
            tokens = input.size
        } else {
            current += input
            tokens += input.size
        }
    }
    return batches
}

/** The token ids of every text, back to back. */
internal fun List<IntArray>.concatenate(): IntArray {
    val all = IntArray(sumOf { it.size })
    val _ = fold(0) { offset, ids ->
        ids.copyInto(all, offset)
        offset + ids.size
    }
    return all
}
