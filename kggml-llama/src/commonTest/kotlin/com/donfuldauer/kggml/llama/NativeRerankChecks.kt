package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** The #416 checks of [NativeLlamaEngineContract] ([LlamaEngine.rerank]), kept apart so the class stays small. */
internal object NativeRerankChecks {
    private const val QUERY = "ab z"
    private val DOCUMENTS = listOf("z", "the quick brown fox", "ab z", "", "q ab ab z")

    // llama.cpp's own scores of QUERY with each of DOCUMENTS: kBertScores and kQwen3Scores in native/tests/test_rerank.cpp.
    private val BERT_SCORES = listOf(-0.080617f, -0.911738f, -0.849904f, -0.534566f, -0.010436f)
    private val QWEN3_SCORES = listOf(0.936365f, 0.989903f, 0.911246f, 0.937692f, 0.947093f)
    private const val TOLERANCE = 1e-4f

    private val CONTEXT = LlamaContextConfig(contextLength = 128, batchSize = 16, embeddingContextLength = 128)

    val all: List<suspend ((String, ByteArray) -> String, (String) -> Unit) -> Unit> = listOf(
        { write, delete -> scoresEqualLlamaCpp("bert", TinyRerankerModel.bert(), emptyList(), BERT_SCORES, write, delete) },
        { write, delete ->
            scoresEqualLlamaCpp("qwen3", TinyRerankerModel.qwen3(), TinyRerankerModel.QWEN3_LABELS, QWEN3_SCORES, write, delete)
        },
        { write, delete -> otherModelsAreRejected(write, delete) },
    )

    private suspend fun open(path: String, config: LlamaContextConfig): LlamaEngine =
        LlamaEngine(path, BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2), config)

    private suspend fun scoresEqualLlamaCpp(
        name: String,
        model: ByteArray,
        labels: List<String>,
        expected: List<Float>,
        write: (String, ByteArray) -> String,
        delete: (String) -> Unit,
    ) {
        val path = write("kggml-tiny-$name-reranker.gguf", model)
        try {
            val order = expected.indices.sortedByDescending { expected[it] }
            for (sequences in listOf(1, 2, LlamaContextConfig.DEFAULT_EMBEDDING_MAX_SEQUENCES)) {
                open(path, CONTEXT.copy(embeddingMaxSequences = sequences)).use { engine ->
                    assertTrue(engine.modelInfo.isReranker, name)
                    assertEquals(labels, engine.modelInfo.classifierLabels, name)
                    val ranked = engine.rerank(QUERY, DOCUMENTS)
                    assertContentEquals(order, ranked.map { it.index }, "$name, $sequences sequences")
                    ranked.forEach { assertEquals(expected[it.index], it.score, TOLERANCE, "$name, document ${it.index}") }
                    assertEquals(ranked.take(2), engine.rerank(QUERY, DOCUMENTS, topN = 2), name)
                }
            }
            open(path, CONTEXT).use { engine ->
                // Within embeddingContextLength, but past the model's own positions: llama.cpp would abort the process.
                val error = assertFailsWith<InvalidInputException> { engine.rerank(QUERY, listOf("z", "q ".repeat(40))) }
                assertTrue("documents[1]" in error.message.orEmpty(), error.message)
                assertEquals(1, engine.rerank(QUERY, listOf("z")).size, "usable afterwards")
            }
        } finally {
            delete(path)
        }
    }

    private suspend fun otherModelsAreRejected(write: (String, ByteArray) -> String, delete: (String) -> Unit) {
        val path = write("kggml-tiny-not-a-reranker.gguf", TinyLlamaModel.bytes())
        try {
            open(path, CONTEXT).use { engine ->
                assertEquals(false, engine.modelInfo.isReranker)
                assertEquals(emptyList(), engine.modelInfo.classifierLabels)
                assertFailsWith<InvalidInputException> { engine.rerank(QUERY, DOCUMENTS) }
            }
        } finally {
            delete(path)
        }
    }
}
