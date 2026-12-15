package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.toList

/**
 * The #299 checks of [NativeLlamaEngineContract]: speculative decoding on the tiny model and the real library, with
 * the tiny model itself and its [TinyLlamaModel.Variant]s as drafts; kept apart so the contract class stays readable.
 * Each check writes its fixtures with `write` and removes them with `delete`.
 */
@OptIn(ExperimentalKggmlApi::class)
internal object NativeSpeculativeChecks {
    /** Every check, in order. */
    val all: List<suspend ((String, ByteArray) -> String, (String) -> Unit) -> Unit> = listOf(
        ::outputEqualsPlainDecoding,
        ::stopRulesAndSessionsBehaveAsWithoutADraft,
        ::unusableDraftsFailTyped,
        ::cancellationKeepsTheEngineUsable,
    )

    private val CPU2 = BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2)
    private val CONTEXT = LlamaContextConfig(contextLength = 256, batchSize = 16)

    /** Letters only and never complete: `maxTokens` always produces that many tokens, whatever the model emits. */
    private val LETTERS = LlamaGrammar.gbnf("root ::= [a-z] root")

    /** Writes the model variants, runs [block] with their paths, then deletes them. */
    private suspend fun withFixtures(
        write: (String, ByteArray) -> String,
        delete: (String) -> Unit,
        block: suspend (paths: Map<TinyLlamaModel.Variant, String>) -> Unit,
    ) {
        val paths = TinyLlamaModel.Variant.entries.associateWith {
            write("kggml-llama-tiny-${it.name.lowercase()}-", TinyLlamaModel.bytes(variant = it))
        }
        try {
            block(paths)
        } finally {
            paths.values.forEach(delete)
        }
    }

    private suspend fun engine(model: String, draft: String?, context: LlamaContextConfig = CONTEXT): LlamaEngine =
        LlamaEngine(model, CPU2, context, LlamaEngineOptions(draftModel = draft?.let { LlamaDraftModel(it, maxDraftTokens = 4) }))

    /**
     * Greedy and seeded sampling (with and without a grammar) give the same tokens with a draft as without; the model
     * drafting for itself greedily is always accepted, the related ALT_WEIGHTS draft partly.
     */
    suspend fun outputEqualsPlainDecoding(write: (String, ByteArray) -> String, delete: (String) -> Unit) =
        withFixtures(write, delete) { paths ->
            val base = paths.getValue(TinyLlamaModel.Variant.BASE)
            val runs = listOf(
                GenerationOptions.GREEDY.copy(maxTokens = 40, grammar = LETTERS),
                GenerationOptions(temperature = 0.8f, seed = 1234, maxTokens = 40, grammar = LETTERS),
                GenerationOptions.GREEDY.copy(maxTokens = 40),
                GenerationOptions(temperature = 0.8f, seed = 99, maxTokens = 40),
            )
            val plain = engine(base, null).use { engine ->
                assertNull(engine.speculativeStats)
                runs.map { engine.generateText("ab z", it.copy(reusePromptCache = false)) }
            }
            for (variant in listOf(TinyLlamaModel.Variant.BASE, TinyLlamaModel.Variant.ALT_WEIGHTS)) {
                engine(base, paths.getValue(variant)).use { engine ->
                    runs.forEachIndexed { i, options ->
                        // The draft drafts without the grammar: only the unconstrained greedy run (2) shows a
                        // self-draft's full acceptance.
                        if (i == 2) engine.resetSpeculativeStats()
                        val result = engine.generateText("ab z", options.copy(reusePromptCache = false))
                        assertEquals(plain[i].tokens.toList(), result.tokens.toList(), "$variant, run $i")
                        assertEquals(plain[i].stopReason, result.stopReason)
                        if (i == 2 && variant == TinyLlamaModel.Variant.BASE && result.tokens.size > 2) {
                            val stats = engine.speculativeStats!!
                            assertTrue(stats.steps > 0, "$stats")
                            assertEquals(1.0, stats.acceptanceRate, "a self-draft is always right greedily: $stats")
                        }
                    }
                    if (variant == TinyLlamaModel.Variant.ALT_WEIGHTS) {
                        engine.resetSpeculativeStats()
                        val _ = engine.generateText("ab z", runs[2].copy(reusePromptCache = false, maxTokens = 60))
                        val stats = engine.speculativeStats!!
                        assertTrue(stats.acceptanceRate > 0.0 && stats.acceptanceRate < 1.0, "a related draft partly: $stats")
                    }
                    engine.resetSpeculativeStats()
                    assertEquals(LlamaSpeculativeStats(0, 0, 0), engine.speculativeStats)
                }
            }
        }

    /**
     * Stop sequences, `maxTokens`, a full context and the session (reuse, save / restore, clear) behave as without a
     * draft: the following prompt then continues identically.
     */
    suspend fun stopRulesAndSessionsBehaveAsWithoutADraft(write: (String, ByteArray) -> String, delete: (String) -> Unit) =
        withFixtures(write, delete) { paths ->
            val base = paths.getValue(TinyLlamaModel.Variant.BASE)
            val alt = paths.getValue(TinyLlamaModel.Variant.ALT_WEIGHTS)
            val letters = GenerationOptions.GREEDY.copy(maxTokens = 30, grammar = LETTERS)
            val reference = engine(base, null).use { it.generateText("ab z", letters) }
            // A stop sequence ending at several positions of the reference text, then a follow-up turn.
            val ends = listOf(1, 3, 7, 12).filter { it <= reference.text.length }
            for (end in ends) {
                val options = letters.copy(stopSequences = listOf(reference.text.substring(0, end)))
                val follow = GenerationOptions.GREEDY.copy(maxTokens = 6, grammar = LETTERS)
                val (plainStop, plainNext) = engine(base, null).use { e ->
                    e.generateText("ab z", options) to (e.sessionTokenCount to e.generateText("ab z" + reference.text.take(end), follow))
                }
                engine(base, alt).use { e ->
                    val stopped = e.generateText("ab z", options)
                    assertEquals(plainStop.tokens.toList(), stopped.tokens.toList(), "stop at $end")
                    assertEquals(StopReason.STOP_SEQUENCE, stopped.stopReason)
                    assertEquals(plainNext.first, e.sessionTokenCount, "the stopping token is not kept (end $end)")
                    assertEquals(
                        plainNext.second.tokens.toList(),
                        e.generateText("ab z" + reference.text.take(end), follow).tokens.toList(),
                    )
                }
            }
            // A full context, as without a draft (the last tokens decode the plain way).
            val small = LlamaContextConfig(contextLength = 32, batchSize = 8)
            val endless = GenerationOptions.GREEDY.copy(maxTokens = GenerationOptions.UNLIMITED, grammar = LETTERS)
            val plainFull = engine(base, null, small).use { it.generateText("ab z", endless) }
            engine(base, alt, small).use { e ->
                val full = e.generateText("ab z", endless)
                assertEquals(StopReason.CONTEXT_FULL, full.stopReason)
                assertEquals(plainFull.tokens.toList(), full.tokens.toList())
                assertEquals(e.contextLength, e.sessionTokenCount)
            }
            // Save / restore / clear leave the draft out of sync; the next text prompt resyncs it.
            engine(base, alt).use { e ->
                val first = e.generateText("ab z", letters.copy(maxTokens = 8))
                val saved = e.saveSession()
                e.clearSession()
                e.restoreSession(saved)
                val continued = e.generateText("ab z" + first.text, letters.copy(maxTokens = 8))
                val expected = engine(base, null).use { p ->
                    p.generateText("ab z", letters.copy(maxTokens = 8))
                    p.generateText("ab z" + first.text, letters.copy(maxTokens = 8))
                }
                assertEquals(expected.tokens.toList(), continued.tokens.toList())
            }
        }

    /** An incompatible vocabulary and a missing file fail the engine's creation with their typed exceptions. */
    suspend fun unusableDraftsFailTyped(write: (String, ByteArray) -> String, delete: (String) -> Unit) =
        withFixtures(write, delete) { paths ->
            val base = paths.getValue(TinyLlamaModel.Variant.BASE)
            val incompatible =
                assertFailsWith<InvalidInputException> { engine(base, paths.getValue(TinyLlamaModel.Variant.INCOMPATIBLE_VOCAB)) }
            assertTrue(
                "draft model vocabulary is incompatible with the target: the text of token 260 differs" in incompatible.message.orEmpty(),
                incompatible.message,
            )
            assertFailsWith<ModelLoadException> { engine(base, "$base.missing") }
            val mamba = write("kggml-llama-tiny-mamba-", TinyMambaModel.bytes())
            try {
                val recurrent = assertFailsWith<InvalidInputException> { engine(base, mamba) }
                assertTrue("needs a transformer target and draft" in recurrent.message.orEmpty(), recurrent.message)
            } finally {
                delete(mamba)
            }
            engine(base, base).use { assertTrue(it.generateText("ab", GenerationOptions.GREEDY.copy(maxTokens = 3)).tokens.isNotEmpty()) }
        }

    /** Aborting a speculative generation ends it with [InferenceCancelledException]; the engine stays usable. */
    suspend fun cancellationKeepsTheEngineUsable(write: (String, ByteArray) -> String, delete: (String) -> Unit) =
        withFixtures(write, delete) { paths ->
            val base = paths.getValue(TinyLlamaModel.Variant.BASE)
            engine(base, paths.getValue(TinyLlamaModel.Variant.ALT_WEIGHTS)).use { engine ->
                var aborted = false
                val endless = GenerationOptions.GREEDY.copy(maxTokens = GenerationOptions.UNLIMITED, grammar = LETTERS)
                val events = engine.generate("ab", endless)
                    .buffer(Channel.RENDEZVOUS)
                    .onEach { if (!aborted) aborted = engine.abortActiveGeneration() }
                    .toList()
                assertTrue(aborted)
                assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(events.last()).exception)
                val letters = GenerationOptions.GREEDY.copy(maxTokens = 5, grammar = LETTERS, reusePromptCache = false)
                val expected = engine(base, null).use { it.generateText("ab", letters) }
                assertEquals(expected.tokens.toList(), engine.generateText("ab", letters).tokens.toList())
            }
        }
}
