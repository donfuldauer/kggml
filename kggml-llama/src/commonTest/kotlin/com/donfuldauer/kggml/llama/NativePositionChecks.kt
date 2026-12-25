package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.StopReason
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * The #559 checks of [NativeLlamaEngineContract]: with contexts larger than the position table of a BERT or GPT-2 model,
 * ggml aborted the process where these calls now fail or stop.
 */
@OptIn(ExperimentalKggmlApi::class)
internal object NativePositionChecks {
    private val CONTEXT = LlamaContextConfig(contextLength = 256, batchSize = 32, embeddingContextLength = 256)
    private val ENDLESS = GenerationOptions.GREEDY.copy(
        maxTokens = GenerationOptions.UNLIMITED,
        grammar = LlamaGrammar.gbnf("root ::= [a-z] root"),
    )

    val all: List<suspend ((String, ByteArray) -> String, (String) -> Unit) -> Unit> = listOf(
        { write, delete -> onModel("bert", TinyRerankerModel.bert(), CONTEXT, write, delete, ::embeddingsAreLimited) },
        { write, delete -> onModel("gpt2", TinyGpt2Model.bytes(), CONTEXT, write, delete, ::generationStopsAtTheLimit) },
        { write, delete ->
            onModel("gpt2", TinyGpt2Model.bytes(), CONTEXT.copy(maxSequences = 3), write, delete, ::everySequenceHasTheLimit)
        },
    )

    private suspend fun onModel(
        name: String,
        model: ByteArray,
        config: LlamaContextConfig,
        write: (String, ByteArray) -> String,
        delete: (String) -> Unit,
        check: suspend (LlamaEngine) -> Unit,
    ) {
        val path = write("kggml-tiny-$name-positions.gguf", model)
        try {
            LlamaEngine(path, BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2), config).use { check(it) }
        } finally {
            delete(path)
        }
    }

    private suspend fun embeddingsAreLimited(engine: LlamaEngine) {
        val limit = TinyRerankerModel.CTX_TRAIN
        val long = "z ".repeat(100)
        for (error in listOf(
            assertFailsWith<InvalidInputException> { engine.embed(long) },
            assertFailsWith<InvalidInputException> { engine.embed(listOf("z", long)) }.also {
                assertTrue("texts[1]" in it.message.orEmpty(), it.message)
            },
        )) {
            assertTrue("$limit positions" in error.message.orEmpty(), error.message)
        }
        // The longest texts that fit, three to a batch: more tokens together than the model has positions.
        val fitting = generateSequence("z") { "$it z" }.first { engine.tokenize("$it z", addSpecial = true).size > limit }
        assertTrue(engine.tokenize(fitting, addSpecial = true).size >= limit - 1)
        val single = engine.embed(fitting)
        for (vector in engine.embed(List(3) { fitting })) {
            single.indices.forEach { assertEquals(single[it], vector[it], 1e-4f, "value $it") }
        }
    }

    private suspend fun generationStopsAtTheLimit(engine: LlamaEngine) {
        val limit = TinyGpt2Model.CTX_TRAIN
        assertEquals(limit, engine.contextLength)
        val result = engine.generateText("ab z", ENDLESS)
        assertEquals(StopReason.CONTEXT_FULL, result.stopReason)
        assertEquals(limit, engine.sessionTokenCount)
        assertFailsWith<InvalidInputException> { engine.generateText("z ".repeat(100), ENDLESS) }
        assertFailsWith<InvalidInputException> { engine.score(IntArray(limit + 1) { TinyLlamaModel.LETTER_BASE }) }
        assertEquals(limit, engine.score(IntArray(limit) { TinyLlamaModel.LETTER_BASE }).rows)
    }

    private suspend fun everySequenceHasTheLimit(engine: LlamaEngine) {
        val prompts = listOf("a", "ab z", "z")
        val results = engine.generateTextBatch(prompts, ENDLESS)
        assertTrue(results.all { it.stopReason == StopReason.CONTEXT_FULL }, "$results")
        // Each fills its own positions, as alone; the context holds all three.
        assertEquals(prompts.map { engine.generateText(it, ENDLESS).tokens.size }, results.map { it.tokens.size })
        assertFailsWith<InvalidInputException> { engine.generateTextBatch(listOf("a", "z ".repeat(100))) }
    }
}
