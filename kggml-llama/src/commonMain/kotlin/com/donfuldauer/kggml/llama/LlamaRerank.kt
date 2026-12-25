package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException

/**
 * One document scored by [LlamaEngine.rerank].
 *
 * Experimental: new in 0.7 (#416).
 *
 * @property index the document's index in the list passed to [LlamaEngine.rerank].
 * @property score its relevance to the query, higher is more relevant. The scale depends on the model, e.g. an
 *   unbounded logit (BGE rerankers), `-1..1` (Jina BERT v2 rerankers) or a probability in `0..1` (Qwen3 rerankers).
 *   Compare scores of the same model only.
 */
@ExperimentalKggmlApi
public data class RerankResult(val index: Int, val score: Float)

/** `KGGML_LLAMA_POOLING_RANK`; not a [LlamaPooling], since a rank context gives scores rather than embeddings. */
internal const val POOLING_RANK: Int = 4

/**
 * What `kggml_llama.h` says about a model's classification head: whether [LlamaEngine.rerank] can use it, and the
 * [labels] of its outputs (empty when the model file names none).
 */
internal class RawClassifier(val reranker: Boolean, val labels: List<String> = emptyList())

/**
 * A context of a [LlamaEngine] that turns sequences into vectors or scores (`embeddings = 1`), created on first use and
 * again when a batch needs more sequences than it holds: single texts do not pay for per-sequence state (recurrent
 * models). [pooling] is a `KGGML_LLAMA_POOLING_*` value. Only touched on the engine thread.
 */
internal class LlamaPooledContext(val pooling: Int) {
    /** The native context, `0` before the first [ensure]. */
    var handle: Long = 0L
        private set
    private var sequences = 0

    /** The context for batches of up to [sequences] sequences; [create] opens it. */
    fun ensure(bridge: NativeLlamaBridge, sequences: Int, create: () -> Long): Long {
        if (handle != 0L && this.sequences >= sequences) return handle
        free(bridge)
        handle = create()
        this.sequences = sequences
        return handle
    }

    fun free(bridge: NativeLlamaBridge) {
        if (handle != 0L) bridge.contextFree(handle)
        handle = 0L
    }
}

/**
 * The most tokens a (query, document) pair of [LlamaEngine.rerank] may have. Beyond its training context a BERT-style
 * model has no position embeddings, and ggml aborts the process.
 *
 * @throws InvalidInputException if the model is not a reranker or [topN] is less than 1.
 */
internal fun LlamaModelInfo.rerankLimit(config: LlamaContextConfig, topN: Int?): Int {
    if (!isReranker) {
        throw InvalidInputException("rerank needs a reranker model (LlamaModelInfo.isReranker); this one has no classification head")
    }
    if (topN != null && topN < 1) throw InvalidInputException("topN must be >= 1, was $topN")
    return if (trainContextLength > 0) minOf(config.embeddingContextLength, trainContextLength) else config.embeddingContextLength
}

/**
 * The tokens [LlamaEngine.rerank] evaluates for `documents[index]`: [query] and [document] in the model's pair format.
 *
 * @throws InvalidInputException if they are more than [limit] tokens.
 */
internal fun NativeLlamaBridge.rerankTokens(model: Long, query: ByteArray, document: String, index: Int, limit: Int): IntArray {
    val result = rerankTokenize(model, query, document.encodeToByteArray())
    check(result.status, "kggml_llama_rerank_tokenize")
    if (result.tokens.isEmpty()) throw InvalidInputException("query and documents[$index] produced no tokens")
    if (result.tokens.size > limit) {
        throw InvalidInputException(
            "query and documents[$index] are ${result.tokens.size} tokens together, more than $limit " +
                "(the smaller of embeddingContextLength and the model's training context)",
        )
    }
    return result.tokens
}

/** The [topN] best (`null`: all) of the documents' [scores], best first; equal scores keep the documents' order. */
internal fun rankedResults(scores: List<Float>, topN: Int?): List<RerankResult> =
    scores.mapIndexed(::RerankResult).sortedByDescending { it.score }.take(topN ?: scores.size)
