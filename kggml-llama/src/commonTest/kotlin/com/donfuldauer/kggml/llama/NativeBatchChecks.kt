package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.TokenEvent
import kotlin.math.abs
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.TestResult
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/** The #421 checks of [NativeLlamaEngineContract] (several sequences in one context), kept apart so the class stays small. */
@OptIn(ExperimentalKggmlApi::class)
internal object NativeBatchChecks {
    private val CONTEXT = LlamaContextConfig(contextLength = 512, batchSize = 16, maxSequences = 4)
    private val LETTERS: LlamaGrammar = LlamaGrammar.gbnf("root ::= [a-z] root")
    private val PROMPTS = listOf("ab z", "z", "ab ab ab z z ab ab ab z z ab ab ab z z ab", "b a")
    private val GREEDY = GenerationOptions.GREEDY.copy(maxTokens = 16, grammar = LETTERS, sampler = SamplerOptions(topLogprobs = 5))

    /** Log-probability noise batched decoding may add: two tokens closer than this may swap. */
    private const val NOISE = 1e-3f

    /**
     * Greedy batched output is the sequential output of each prompt. Both runs' log-probabilities are compared token by
     * token; a different token is accepted only where the model has the two within [NOISE] (then the texts part for good).
     */
    private fun assertSameGreedyOutput(expected: GenerationResult, actual: GenerationResult, what: String) {
        // Whatever the tokens: the grammar never ends, so both runs use up the same budget.
        assertEquals(expected.tokens.size, actual.tokens.size, what)
        assertEquals(expected.stopReason, actual.stopReason, what)
        val (a, b) = assertNotNull(expected.logprobs) to assertNotNull(actual.logprobs)
        for (i in 0 until minOf(a.size, b.size)) {
            assertEquals(a[i].logprob, b[i].logprob, NOISE, "$what, token $i")
            if (expected.tokens[i] != actual.tokens[i]) {
                val other = assertNotNull(a[i].top.firstOrNull { it.tokenId == actual.tokens[i] }, "$what, token $i")
                assertTrue(abs(other.logprob - a[i].logprob) <= NOISE, "$what, token $i")
                return
            }
        }
    }

    /** Every check, with a short timeout of its own so that a hang fails quickly on every platform. */
    fun test(
        engine: suspend (LlamaContextConfig) -> LlamaEngine,
        write: (String, ByteArray) -> String,
        delete: (String) -> Unit,
    ): TestResult = runTest(timeout = 60.seconds) {
        withContext(Dispatchers.Default) {
            abortsEndEverySequence(engine)
            aFullContextEndsTheSequencesOneAfterAnother(engine)
            continuationsAreReproducibleOneByOne(engine)
            batchesEqualSequentialGenerations(engine, write, delete)
        }
    }

    /** On the tiny Llama ([engine]) and, written with [write] and removed with [delete], the tiny recurrent model. */
    private suspend fun batchesEqualSequentialGenerations(
        engine: suspend (LlamaContextConfig) -> LlamaEngine,
        write: (String, ByteArray) -> String,
        delete: (String) -> Unit,
    ) {
        greedyBatchesEqualSingles(engine)
        val mamba = write("kggml-llama-tiny-mamba-batch-", TinyMambaModel.bytes())
        try {
            greedyBatchesEqualSingles { LlamaEngine(mamba, BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2), it) }
        } finally {
            delete(mamba)
        }
    }

    private suspend fun greedyBatchesEqualSingles(engine: suspend (LlamaContextConfig) -> LlamaEngine) {
        val single = engine(CONTEXT.copy(maxSequences = 1)).use { e -> PROMPTS.map { e.generateText(it, GREEDY) } }
        assertTrue(single.all { it.tokens.size == 16 })
        for (config in listOf(CONTEXT, CONTEXT.copy(batchSize = 4, maxOutputs = 4), CONTEXT.copy(microBatchSize = 3))) {
            engine(config).use { e ->
                repeat(2) { round ->
                    val batched = e.generateTextBatch(PROMPTS, GREEDY)
                    for (i in PROMPTS.indices) assertSameGreedyOutput(single[i], batched[i], "$config, round $round, prompt $i")
                }
                // A prefix common to all prompts is evaluated once and copied.
                val prefix = "ab z ".repeat(8)
                val shared = e.generateTextBatch(listOf(prefix + "a", prefix + "z ab", prefix + "b"), GREEDY)
                val alone = listOf(prefix + "a", prefix + "z ab", prefix + "b").map { e.generateText(it, GREEDY) }
                for (i in shared.indices) assertSameGreedyOutput(alone[i], shared[i], "$config, shared prefix, prompt $i")
                assertTrue(assertNotNull(shared[1].timings).promptTokens < assertNotNull(alone[1].timings).promptTokens / 2 + 8)
            }
        }
    }

    /** Continuation `i` of a prompt is what a single generation with seed `+ i` gives; stop rules and errors per sequence. */
    private suspend fun continuationsAreReproducibleOneByOne(
        engine: suspend (LlamaContextConfig) -> LlamaEngine,
    ) = engine(CONTEXT).use { e ->
        val options = GenerationOptions(temperature = 1.5f, seed = 40, maxTokens = 12, grammar = LETTERS)
        val continuations = e.generateTextContinuations("ab z", 4, options)
        assertTrue(continuations.map { it.text }.toSet().size > 1, "different seeds: $continuations")
        for (i in continuations.indices) {
            assertContentEquals(e.generateText("ab z", options.copy(seed = 40L + i)).tokens, continuations[i].tokens, "seed + $i")
        }
        val _ = e.generateText("ab z", GREEDY)
        val session = e.saveSession()
        assertEquals(4, e.generateTextContinuations("z", 4, options).size)
        assertEquals(0, e.sessionTokenCount, "a batch replaces the session")
        e.restoreSession(session)
        assertTrue(e.sessionTokenCount > 0)
    }

    /** The sequences share `contextLength`: the last ones to run get what the others leave. */
    private suspend fun aFullContextEndsTheSequencesOneAfterAnother(engine: suspend (LlamaContextConfig) -> LlamaEngine) =
        engine(CONTEXT.copy(contextLength = 256)).use { e ->
            val endless = GenerationOptions.GREEDY.copy(maxTokens = GenerationOptions.UNLIMITED, grammar = LETTERS)
            val counts = e.generateTextBatch(listOf("a", "b", "z"), endless).map { it.tokens.size }
            assertTrue(counts[0] > counts[1] && counts[1] > counts[2] && counts[2] >= 256 / 3 - 4, "$counts")
            assertTrue(counts[0] > 240, "the last sequence uses almost the whole context: $counts")
        }

    /** An abort ends every sequence, and the engine generates again. */
    private suspend fun abortsEndEverySequence(engine: suspend (LlamaContextConfig) -> LlamaEngine) = engine(CONTEXT).use { e ->
        var aborted = false
        val last = HashMap<Int, TokenEvent>()
        e.generateBatch(listOf("a", "b"), GREEDY.copy(maxTokens = GenerationOptions.UNLIMITED)).buffer(Channel.RENDEZVOUS).collect {
            last[it.sequence] = it.event
            if (!aborted) aborted = e.abortActiveGeneration()
        }
        assertEquals(setOf(0, 1), last.keys)
        for (event in last.values) assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(event).exception)
        assertEquals(2, e.generateBatch(listOf("a", "b"), GREEDY).toList().count { it.event is TokenEvent.Completed })
    }
}
