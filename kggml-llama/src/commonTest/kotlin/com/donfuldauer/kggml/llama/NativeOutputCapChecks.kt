package com.donfuldauer.kggml.llama

import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

/** The #395 check of [NativeLlamaEngineContract] (`LlamaContextConfig.maxOutputs`), kept apart so the class stays small. */
internal object NativeOutputCapChecks {
    private val SMALL = LlamaContextConfig(contextLength = 256, batchSize = 16, embeddingContextLength = 64)
    private const val PROMPT = "ab z ab z ab z ab"

    private suspend fun LlamaEngine.greedy(): GenerationResult =
        generateText(PROMPT, GenerationOptions.GREEDY.copy(maxTokens = 6, reusePromptCache = false))

    /**
     * maxOutputs = n_outputs_max. Scoring splits its batches to the cap (llama.cpp would abort on more rows), generation
     * outputs one row per batch: both give what an uncapped engine gives on the tiny F32 model. [engine] opens a CPU
     * engine with the given context configuration.
     */
    suspend fun scoresAndGenerationUnchanged(engine: suspend (LlamaContextConfig) -> LlamaEngine) {
        val (reference, referenceText) = engine(SMALL).use {
            it.score(it.tokenize(PROMPT, addSpecial = true), firstScored = 1, topK = 4) to it.greedy().text
        }
        engine(SMALL.copy(maxOutputs = 1)).use { capped ->
            val scores = capped.score(capped.tokenize(PROMPT, addSpecial = true), firstScored = 1, topK = 4)
            assertEquals(reference.rows, scores.rows)
            for (r in 0 until scores.rows) {
                assertContentEquals(reference.topTokens(r), scores.topTokens(r), "row $r")
                if (r < scores.rows - 1) {
                    assertEquals(reference.tokenLogProbabilities[r], scores.tokenLogProbabilities[r], 1e-4f, "row $r")
                }
            }
            assertEquals(referenceText, capped.greedy().text)
        }
    }
}
