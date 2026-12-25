package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** The embedding checks of [NativeLlamaEngineContract] (one text; several, #417), kept apart so the class stays small. */
internal object NativeEmbeddingChecks {
    private val CONTEXT = LlamaContextConfig(contextLength = 256, batchSize = 16, embeddingContextLength = 32)
    private val TEXTS = listOf("ab z", "z", "ab ab ab z", "b a", "z ab ab", "q", "the quick brown fox", "ab z")

    /** One text: a unit vector unless asked otherwise, the same for the same text, and no change to the session. */
    suspend fun normalizedDeterministicAndInputDependent(engine: suspend (LlamaContextConfig) -> LlamaEngine) {
        val small = NativeLlamaEngineContract.SMALL
        engine(small.copy(embeddingPooling = LlamaPooling.MEAN)).use { e ->
            e.generateText("ab", GenerationOptions.GREEDY.copy(maxTokens = 4))
            val session = e.sessionTokenCount
            val a = e.embed("ab z")
            assertEquals(TinyLlamaModel.EMBD, a.size)
            assertTrue(abs(norm(a) - 1.0) < 1e-4)
            assertContentEquals(a, e.embed("ab z"))
            assertFalse(a.contentEquals(e.embed("z ab ab")))
            assertFalse(abs(norm(e.embed("ab z", normalize = false)) - 1.0) < 1e-4)
            assertEquals(session, e.sessionTokenCount, "embeddings never touch the generation session")
        }
        engine(small).use { lastToken -> assertEquals(TinyLlamaModel.EMBD, lastToken.embed("ab").size) }
    }

    private fun norm(vector: FloatArray): Double = sqrt(vector.sumOf { (it * it).toDouble() })

    /**
     * Batches of several texts give what single [LlamaEngine.embed] calls give, for every pooling, normalized or not,
     * whatever the batch limits. [engine] opens a CPU engine on the tiny model with the given context configuration.
     */
    suspend fun batchesEqualSingleCalls(engine: suspend (LlamaContextConfig) -> LlamaEngine) {
        for (pooling in LlamaPooling.entries) {
            val config = CONTEXT.copy(embeddingPooling = pooling)
            for (normalize in listOf(true, false)) {
                val single = engine(config).use { e -> TEXTS.map { e.embed(it, normalize) } }
                for (sequences in listOf(1, 3, LlamaContextConfig.DEFAULT_EMBEDDING_MAX_SEQUENCES)) {
                    engine(config.copy(embeddingMaxSequences = sequences)).use { e ->
                        assertClose(single, e.embed(TEXTS, normalize), "$pooling, normalize $normalize, $sequences sequences")
                        assertClose(single.take(1), listOf(e.embed(TEXTS[0], normalize)), "$pooling, single after batched")
                    }
                }
            }
        }
        engine(CONTEXT).use { e ->
            assertFailsWith<InvalidInputException> { e.embed(listOf("z", "ab ".repeat(40))) }
        }
    }

    private fun assertClose(expected: List<FloatArray>, actual: List<FloatArray>, what: String) {
        assertEquals(expected.size, actual.size, what)
        expected.zip(actual).forEachIndexed { text, (a, b) ->
            assertEquals(a.size, b.size, what)
            a.indices.forEach { assertEquals(a[it], b[it], TOLERANCE, "$what: text $text, value $it") }
        }
    }

    private const val TOLERANCE = 1e-4f
}
