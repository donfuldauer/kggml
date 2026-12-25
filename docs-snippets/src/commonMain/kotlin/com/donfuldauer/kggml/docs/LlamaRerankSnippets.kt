package com.donfuldauer.kggml.docs

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.LlamaContextConfig
import com.donfuldauer.kggml.llama.LlamaEngine

internal suspend fun llamaRerank(modelPath: String, question: String, documents: List<String>) {
    // snippet:start llama-rerank
    // Reranking is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun best(query: String, passages: List<String>): List<String> = LlamaEngine(
        modelPath = modelPath, // a reranker GGUF, e.g. bge-reranker-v2-m3
        // The query and one passage must fit in this many tokens together.
        contextConfig = LlamaContextConfig(embeddingContextLength = 2048),
    ).use { engine -> engine.rerank(query, passages, topN = 3).map { passages[it.index] } } // most relevant first
    // snippet:end llama-rerank
    println(best(question, documents).size)
}
