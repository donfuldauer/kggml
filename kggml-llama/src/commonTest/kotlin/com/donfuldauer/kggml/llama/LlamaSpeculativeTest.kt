package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/**
 * Speculative decoding (#299) with the fake bridge: the draft's load and free order, failures, the pending-token
 * protocol of the generation loop against plain decoding (every stop rule at every output position of a step),
 * log-probabilities, the counters, image prompts and step failures. The fake checks on every step that the target's KV
 * cache holds exactly the session the engine tracks.
 */
@OptIn(ExperimentalKggmlApi::class)
class LlamaSpeculativeTest {
    private val draftPath = "/models/draft.gguf"
    private val withDraft = LlamaEngineOptions(draftModel = LlamaDraftModel(draftPath, maxDraftTokens = 4))
    private val reply = "hello speculative world"

    /** The events of one generation of [prompt] on a fresh engine over a fresh fake (scripted with [reply]). */
    private suspend fun run(
        options: LlamaEngineOptions,
        generation: GenerationOptions = GenerationOptions.GREEDY,
        prompt: String = "hi",
        setup: (FakeLlamaBridge) -> Unit = {},
    ): Pair<List<TokenEvent>, FakeLlamaBridge> {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf(reply) + FakeLlamaBridge.EOS).also(setup)
        val events = openTestEngine(bridge, options = options).use { it.generate(prompt, generation).toList() }
        return events to bridge
    }

    private fun List<TokenEvent>.tokens() = filterIsInstance<TokenEvent.Token>().map { it.tokenId }

    private fun List<TokenEvent>.reason() = filterIsInstance<TokenEvent.Completed>().single().stopReason

    @Test
    fun draftModelsValidate() {
        assertFailsWith<IllegalArgumentException> { LlamaDraftModel("") }
        assertFailsWith<IllegalArgumentException> { LlamaDraftModel("/d.gguf", maxDraftTokens = 0) }
        assertFailsWith<IllegalArgumentException> { LlamaDraftModel("/d.gguf", maxDraftTokens = LlamaDraftModel.MAX_DRAFT_TOKENS + 1) }
        assertFailsWith<IllegalArgumentException> { LlamaDraftModel("/d.gguf", minDraftProbability = -0.1f) }
        assertFailsWith<IllegalArgumentException> { LlamaDraftModel("/d.gguf", minDraftProbability = 1.1f) }
        assertFailsWith<IllegalArgumentException> { LlamaDraftModel("/d.gguf", minDraftProbability = Float.NaN) }
        assertFailsWith<IllegalArgumentException> { LlamaDraftModel("/d.gguf", gpuLayers = -2) }
        val defaults = LlamaDraftModel("/d.gguf")
        assertEquals(3, defaults.maxDraftTokens)
        assertEquals(0f, defaults.minDraftProbability)
        assertEquals(BackendConfig.ALL_GPU_LAYERS, defaults.gpuLayers)
        assertNull(LlamaEngineOptions().draftModel)
        assertEquals(0.0, LlamaSpeculativeStats(0, 0, 0).acceptanceRate)
        assertEquals(0.75, LlamaSpeculativeStats(2, 8, 6).acceptanceRate)
    }

    @Test
    fun withoutADraftNothingSpeculates() = runTest {
        val (events, bridge) = run(LlamaEngineOptions())
        assertEquals(FakeLlamaBridge.tokensOf(reply), events.tokens())
        assertTrue(bridge.steps.items.isEmpty() && bridge.syncs.items.isEmpty())
        assertEquals(1, bridge.loads.items.size)
        openTestEngine(FakeLlamaBridge()).use { assertNull(it.speculativeStats) }
    }

    @Test
    fun theDraftLoadsOnTheModelsBackendAndIsFreedInOrder() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("a"))
        val engine = openTestEngine(
            bridge,
            options = withDraft.copy(draftModel = LlamaDraftModel(draftPath, gpuLayers = 7)),
            contextConfig = LlamaContextConfig(contextLength = 64, batchSize = 8, maxOutputs = 4),
        )
        val (path, params) = bridge.loads.items.last()
        assertEquals(draftPath, path)
        assertEquals(LlamaBackendKind.CPU, params.backend)
        assertEquals(0, params.gpuLayers, "a CPU model's draft stays on the CPU")
        val draftContext = bridge.contexts.items.last()
        assertEquals(64, draftContext.contextLength, "as long as the model's context")
        assertEquals(LlamaDraftModel.MAX_DRAFT_TOKENS + 1, draftContext.batchSize, "room for a whole step")
        assertEquals(0, draftContext.maxOutputs)
        assertEquals(bridge.contexts.items.first().keyCacheType, draftContext.keyCacheType)
        engine.closeAndAwait()
        val frees = bridge.frees.items
        assertEquals("speculative", frees.first { it != "sampler" }, "$frees")
        assertEquals(listOf("model", "model"), frees.takeLast(2))
        assertTrue(bridge.live.isEmpty())
    }

    @Test
    fun aGpuModelsDraftOffloadsItsGpuLayers() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(
            bridge,
            BackendConfig(ComputeBackend.GPU_VULKAN),
            setOf(ComputeBackend.GPU_VULKAN, ComputeBackend.CPU_ONLY),
            options = withDraft.copy(draftModel = LlamaDraftModel(draftPath, gpuLayers = 7)),
        ).use {
            val params = bridge.loads.items.last().second
            assertEquals(LlamaBackendKind.VULKAN, params.backend)
            assertEquals(7, params.gpuLayers)
        }
    }

    @Test
    fun unusableDraftsFailTheCreationAndFreeEverything() = runTest {
        val incompatible = FakeLlamaBridge().apply { speculativeStatus = LlamaStatus.INVALID_ARGUMENT }
        val failure = assertFailsWith<InvalidInputException> { openTestEngine(incompatible, options = withDraft) }
        assertTrue("draft model vocabulary is incompatible with the target" in failure.message.orEmpty(), failure.message)
        assertTrue(incompatible.live.isEmpty(), "${incompatible.live}")

        val missing = FakeLlamaBridge()
        assertFailsWith<ModelLoadException> {
            openTestEngine(missing, options = LlamaEngineOptions(draftModel = LlamaDraftModel("/models/missing-draft.gguf")))
        }
        assertTrue(missing.live.isEmpty(), "${missing.live}")
        assertEquals(1, missing.loads.items.count { it.first == "/models/missing-draft.gguf" }, "no backend fallback for a draft")
    }

    @Test
    fun outputAndSessionEqualPlainDecodingWhateverTheDraftAccepts() = runTest {
        val (plain, _) = run(LlamaEngineOptions())
        for (accept in listOf<(Int, Int) -> Int>({ _, k -> k }, { _, _ -> 0 }, { step, k -> step % k.coerceAtLeast(1) })) {
            val (events, bridge) = run(withDraft) { it.acceptDrafts = accept }
            assertEquals(plain.tokens(), events.tokens())
            assertEquals(StopReason.END_OF_GENERATION, events.reason())
            assertEquals(
                listOf(listOf(FakeLlamaBridge.BOS) + FakeLlamaBridge.tokensOf("hi")),
                bridge.syncs.items,
                "the draft gets the evaluated prompt",
            )
            assertTrue(bridge.steps.items.isNotEmpty())
            assertTrue(bridge.steps.items.all { it.outputs.size <= it.drafted + 1 })
        }
    }

    @Test
    fun everyStopRuleAtEveryOutputPositionOfAStepMatchesPlainDecoding() = runTest {
        // A stop sequence ending at each character, and maxTokens at each count, against the same engine without a draft;
        // the following generation then reuses the session prefix (the fake checks the KV cache on every step).
        for (end in 1..reply.length) {
            val stop = GenerationOptions.GREEDY.copy(stopSequences = listOf(reply.substring(0, end)))
            for (options in listOf(stop, GenerationOptions.GREEDY.copy(maxTokens = end))) {
                val plainBridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf(reply) + FakeLlamaBridge.EOS)
                val specBridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf(reply) + FakeLlamaBridge.EOS)
                specBridge.acceptDrafts = { step, k -> if (step % 2 == 0) k else k / 2 }
                val (plainEvents, plainSession) = openTestEngine(plainBridge).use { e ->
                    e.generate("hi", options).toList() to e.sessionTokenCount
                }
                val (specEvents, specSession) = openTestEngine(specBridge, options = withDraft).use { e ->
                    val events = e.generate("hi", options).toList()
                    val session = e.sessionTokenCount
                    // The next prompt starts with the session: its prefix is reused, and speculation goes on.
                    val again = e.generate("hi" + reply.substring(0, minOf(end, 3)), GenerationOptions.GREEDY.copy(maxTokens = 2)).toList()
                    assertIs<TokenEvent.Completed>(again.last(), "$again")
                    events to session
                }
                assertEquals(plainEvents.tokens(), specEvents.tokens(), "end $end, $options")
                assertEquals(plainEvents.reason(), specEvents.reason())
                assertTrue(specEvents.tokens().size <= (options.maxTokens.takeIf { it > 0 } ?: Int.MAX_VALUE))
                if (options.maxTokens == GenerationOptions.UNLIMITED) {
                    assertEquals(plainSession, specSession, "a stopping token is never kept (end $end)")
                } else {
                    // Plain decoding decodes the last token; speculation keeps it pending.
                    assertTrue(specSession in plainSession - 1..plainSession, "end $end: $specSession vs $plainSession")
                }
                assertTrue(specBridge.steps.items.all { it.outputs.size <= it.nMaxOut })
            }
        }
    }

    @Test
    fun theContextEndSwitchesToPlainDecodingAndStopsAsWithoutADraft() = runTest {
        val long = "x".repeat(80)
        val generation = GenerationOptions.GREEDY
        val script = FakeLlamaBridge.tokensOf(long)
        val plain = FakeLlamaBridge(script = script).let { b -> openTestEngine(b).use { it.generate("hi", generation).toList() } }
        val bridge = FakeLlamaBridge(script = script)
        val spec = openTestEngine(bridge, options = withDraft).use { it.generate("hi", generation).toList() }
        assertEquals(StopReason.CONTEXT_FULL, plain.reason())
        assertEquals(plain.tokens(), spec.tokens())
        assertEquals(StopReason.CONTEXT_FULL, spec.reason())
        assertTrue(bridge.steps.items.all { it.nPast + 1 + it.drafted <= bridge.contextSize })
        assertTrue(bridge.decodes.items.size > 1, "the last tokens were decoded the plain way")
    }

    @Test
    fun logprobsAreReadPerSampleOfAStep() = runTest {
        val generation = GenerationOptions.GREEDY.copy(sampler = SamplerOptions(topLogprobs = 2))
        val (plain, _) = run(LlamaEngineOptions(), generation)
        val (spec, bridge) = run(withDraft, generation) { it.acceptDrafts = { _, k -> k - 1 } }
        assertTrue(bridge.steps.items.any { it.outputs.size > 1 })
        val logprobs = { events: List<TokenEvent> -> events.filterIsInstance<TokenEvent.Token>().map { it.logprobs } }
        assertEquals(logprobs(plain), logprobs(spec))
    }

    @Test
    fun statsCountStepsAndResetFromAnyThread() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf(reply) + FakeLlamaBridge.EOS)
        bridge.acceptDrafts = { step, k -> if (step == 0) k else 1 }
        openTestEngine(bridge, options = withDraft).use { engine ->
            assertEquals(LlamaSpeculativeStats(0, 0, 0), engine.speculativeStats)
            engine.generateText("hi", GenerationOptions.GREEDY)
            val steps = bridge.steps.items.filter { it.drafted > 0 }
            val stats = engine.speculativeStats!!
            assertEquals(steps.size.toLong(), stats.steps)
            assertEquals(steps.sumOf { it.drafted }.toLong(), stats.draftedTokens)
            assertEquals(steps.sumOf { it.outputs.size - 1 }.toLong(), stats.acceptedTokens)
            assertTrue(stats.acceptanceRate > 0.0 && stats.acceptanceRate < 1.0, "$stats")
            withContext(Dispatchers.Default) {
                List(4) { async { repeat(100) { assertTrue(engine.speculativeStats!!.steps >= 0) } } }.awaitAll()
                engine.resetSpeculativeStats()
            }
            assertEquals(LlamaSpeculativeStats(0, 0, 0), engine.speculativeStats)
        }
    }

    @Test
    fun imagePromptsDecodePlainly() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ab"))
        val options = withDraft.copy(projectorPath = "/models/mmproj.gguf")
        openTestEngine(bridge, options = options).use { engine ->
            val image = LlamaImage.Encoded(FakeLlamaBridge.IMAGE_MAGIC + byteArrayOf(1, 2, 3))
            val events = engine.generate("look", listOf(image), GenerationOptions.GREEDY).toList()
            assertEquals(FakeLlamaBridge.tokensOf("ab"), events.tokens())
            assertTrue(bridge.steps.items.isEmpty() && bridge.syncs.items.isEmpty())
            // A text prompt afterwards resyncs the draft with the new session.
            bridge.script = FakeLlamaBridge.tokensOf("cd")
            engine.restoreSession(engine.saveSession())
            engine.clearSession()
            assertEquals(FakeLlamaBridge.tokensOf("cd"), engine.generate("x", GenerationOptions.GREEDY).toList().tokens())
            assertEquals(listOf(listOf(FakeLlamaBridge.BOS) + FakeLlamaBridge.tokensOf("x")), bridge.syncs.items)
        }
    }

    @Test
    fun aFailedOrCancelledStepEndsTheGenerationAndKeepsTheEngineUsable() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf(reply) + FakeLlamaBridge.EOS)
        openTestEngine(bridge, options = withDraft).use { engine ->
            bridge.stepStatusQueue.add(LlamaStatus.NATIVE_FAILURE)
            val failed = engine.generate("hi", GenerationOptions.GREEDY).toList().last()
            assertIs<NativeFailureException>(assertIs<TokenEvent.Error>(failed).exception)
            bridge.stepStatusQueue.add(LlamaStatus.CANCELLED)
            val cancelled = engine.generate("hi", GenerationOptions.GREEDY).toList().last()
            assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(cancelled).exception)
            val syncFailed = run {
                bridge.syncStatus = LlamaStatus.CANCELLED
                engine.generate("hi", GenerationOptions.GREEDY).toList().last().also { bridge.syncStatus = LlamaStatus.OK }
            }
            assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(syncFailed).exception)
            bridge.script = FakeLlamaBridge.tokensOf("ok") + FakeLlamaBridge.EOS
            assertEquals("ok", engine.generateText("hi", GenerationOptions.GREEDY).text)
        }
    }
}
