package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.NativeHold
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.concurrent.atomics.AtomicInt
import kotlin.coroutines.CoroutineContext
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Runnable
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/** The backends an Adreno phone with both GPU add-ons offers. */
private val ANDROID_BACKENDS = setOf(ComputeBackend.GPU_OPENCL, ComputeBackend.GPU_VULKAN, ComputeBackend.CPU_ONLY)

class LlamaEngineTest {
    private suspend fun LlamaEngine.events(prompt: String, options: GenerationOptions = GenerationOptions.GREEDY) =
        withContext(Dispatchers.Default) { generate(prompt, options).toList() }

    private fun List<TokenEvent>.text() = filterIsInstance<TokenEvent.Token>().joinToString("") { it.text }

    // ---- lifecycle & configuration ----------------------------------------------------------------------

    @Test
    fun cpuConfigHandsNoGpuLayersAndMapsThreadsAndFlags() = runTest {
        val bridge = FakeLlamaBridge()
        val config = BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 3, useFlashAttention = true, useMmap = false)
        openTestEngine(bridge, config, options = LlamaEngineOptions(useMlock = true)).use { engine ->
            val (path, params) = bridge.loads.items.single()
            assertEquals("/models/tiny.gguf", path)
            assertEquals(RawModelParams(LlamaBackendKind.CPU, 0, 0, useMmap = false, useMlock = true), params)
            val ctx = bridge.contexts.items.single()
            assertEquals(64, ctx.contextLength)
            assertEquals(8, ctx.batchSize)
            assertEquals(3, ctx.threads)
            assertEquals(3, ctx.batchThreads)
            assertEquals(1, ctx.flashAttention)
            assertFalse(ctx.embeddings)
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertFalse(engine.usesGpu)
            assertEquals(64, engine.contextLength)
            assertEquals("fake 1B F32", engine.modelInfo.description)
            assertEquals(300, engine.modelInfo.vocabularySize)
        }
    }

    @Test
    fun gpuConfigOffloadsTheRequestedLayersOnTheChosenDevice() = runTest {
        val bridge = FakeLlamaBridge()
        val config = BackendConfig(ComputeBackend.GPU_METAL, gpuLayers = 12)
        openTestEngine(
            bridge,
            config,
            available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL),
            options = LlamaEngineOptions(gpuDevice = 1),
        ).use { engine ->
            assertEquals(
                RawModelParams(LlamaBackendKind.METAL, 12, 1, useMmap = true, useMlock = false),
                bridge.loads.items.single().second,
            )
            assertEquals(0, bridge.contexts.items.single().threads, "AUTO_THREADS defers to the native performance-core count")
            assertEquals(-1, bridge.contexts.items.single().flashAttention, "null defers to LLAMA_FLASH_ATTN_TYPE_AUTO")
            assertEquals(ComputeBackend.GPU_METAL, engine.activeBackend)
            assertTrue(engine.usesGpu)
        }
    }

    @Test
    fun flashAttentionMapsNullToAutoAndExplicitValuesToOnOff() = runTest {
        assertEquals(-1, flashAttentionMode(BackendConfig()))
        assertEquals(1, flashAttentionMode(BackendConfig(useFlashAttention = true)))
        assertEquals(0, flashAttentionMode(BackendConfig(useFlashAttention = false)))
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge, BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, useFlashAttention = false)).use {
            assertEquals(0, bridge.contexts.items.single().flashAttention)
        }
    }

    @Test
    fun autoPrefersTheGpuAndCoreMlFallsBackBecauseLlamaCppHasNoCoreMlPath() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge, BackendConfig.DEFAULT, available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN)).use {
            assertEquals(ComputeBackend.GPU_VULKAN, it.activeBackend)
        }
        val coreMl = FakeLlamaBridge()
        openTestEngine(coreMl, BackendConfig(ComputeBackend.NPU_COREML), available = setOf(ComputeBackend.CPU_ONLY)).use {
            assertEquals(ComputeBackend.CPU_ONLY, it.activeBackend)
        }
    }

    @Test
    fun autoPrefersOpenClOverVulkanUnderTheBestAvailablePolicy() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge, BackendConfig.DEFAULT, available = ANDROID_BACKENDS).use {
            assertEquals(listOf(LlamaBackendKind.OPENCL), bridge.loads.items.map { load -> load.second.backend })
            assertEquals(ComputeBackend.GPU_OPENCL, it.activeBackend)
        }
    }

    @Test
    fun autoResolvesToTheCpuUnderTheCpuPolicyEvenWithAndroidGpusAvailable() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge, BackendConfig.DEFAULT, available = ANDROID_BACKENDS, autoPolicy = LlamaAutoPolicy.CPU).use {
            assertEquals(listOf(LlamaBackendKind.CPU), bridge.loads.items.map { load -> load.second.backend })
            assertEquals(0, bridge.loads.items.single().second.gpuLayers, "AUTO on the CPU must not offload layers")
            assertEquals(ComputeBackend.CPU_ONLY, it.activeBackend)
            assertFalse(it.usesGpu)
        }
    }

    @Test
    fun explicitGpuRequestsIgnoreTheCpuAutoPolicy() = runTest {
        for (requested in listOf(ComputeBackend.GPU_OPENCL, ComputeBackend.GPU_VULKAN)) {
            val bridge = FakeLlamaBridge()
            openTestEngine(bridge, BackendConfig(backend = requested), ANDROID_BACKENDS, autoPolicy = LlamaAutoPolicy.CPU).use {
                assertEquals(listOf(LlamaBackendKind.of(requested)), bridge.loads.items.map { load -> load.second.backend })
                assertEquals(requested, it.activeBackend)
            }
        }
    }

    @Test
    fun cpuAutoPolicyOffersOnlyTheCpuAndBestAvailableOffersEverything() {
        val all = ComputeBackend.entries.toSet() - ComputeBackend.AUTO
        assertEquals(setOf(ComputeBackend.CPU_ONLY), LlamaAutoPolicy.CPU.autoCandidates(all))
        assertEquals(setOf(ComputeBackend.CPU_ONLY), LlamaAutoPolicy.CPU.autoCandidates(emptySet()))
        assertEquals(all, LlamaAutoPolicy.BEST_AVAILABLE.autoCandidates(all))
    }

    @Test
    fun nativeBackendUnavailableFallsBackOrFailsTyped() = runTest {
        val metalBroken = { kind: Int -> if (kind == LlamaBackendKind.METAL) LlamaStatus.BACKEND_UNAVAILABLE else LlamaStatus.OK }
        val available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL)
        val bridge = FakeLlamaBridge(loadStatus = metalBroken)
        openTestEngine(bridge, BackendConfig(ComputeBackend.GPU_METAL), available).use { engine ->
            assertEquals(listOf(LlamaBackendKind.METAL, LlamaBackendKind.CPU), bridge.loads.items.map { it.second.backend })
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertEquals(0, bridge.loads.items.last().second.gpuLayers, "the CPU fallback must not offload layers")
        }
        val strict = FakeLlamaBridge(loadStatus = metalBroken)
        val e = assertFailsWith<BackendUnavailableException> {
            openTestEngine(
                strict,
                BackendConfig(ComputeBackend.GPU_METAL),
                available,
                options = LlamaEngineOptions(allowBackendFallback = false),
            )
        }
        assertEquals(ComputeBackend.GPU_METAL, e.backend)
    }

    @Test
    fun gpuContextFailingTheLoadTimeWarmUpFallsBackToTheCpu() = runTest {
        // #223: a Vulkan driver that cannot build a compute pipeline fails kggml_llama_context_create's warm-up with
        // BACKEND_UNAVAILABLE, so the engine frees the GPU model and loads on the CPU instead of failing mid-generation.
        val vulkanBroken = { kind: Int -> if (kind == LlamaBackendKind.VULKAN) LlamaStatus.BACKEND_UNAVAILABLE else LlamaStatus.OK }
        val available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN)
        val bridge = FakeLlamaBridge(contextStatus = vulkanBroken)
        openTestEngine(bridge, BackendConfig(ComputeBackend.GPU_VULKAN), available).use { engine ->
            assertEquals(listOf(LlamaBackendKind.VULKAN, LlamaBackendKind.CPU), bridge.loads.items.map { it.second.backend })
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertEquals(2, bridge.contexts.items.size)
            assertEquals(listOf("model"), bridge.frees.items, "the Vulkan model is freed before the CPU load")
            assertEquals(setOf("model", "context"), bridge.live.values.toSet())
        }
        awaitCondition { bridge.live.isEmpty() }

        val strict = FakeLlamaBridge(contextStatus = vulkanBroken)
        val e = assertFailsWith<BackendUnavailableException> {
            openTestEngine(
                strict,
                BackendConfig(ComputeBackend.GPU_VULKAN),
                available,
                options = LlamaEngineOptions(allowBackendFallback = false),
            )
        }
        assertEquals(ComputeBackend.GPU_VULKAN, e.backend)
        assertTrue(e.message!!.contains("kggml_llama_context_create"), e.message)
        assertTrue(strict.live.isEmpty(), "a failed context create must not leak the model")
    }

    @Test
    fun loadFailureIsTypedAndLeaksNothing() = runTest {
        val bridge = FakeLlamaBridge(loadStatus = { LlamaStatus.MODEL_LOAD_FAILED })
        val e = assertFailsWith<ModelLoadException> { openTestEngine(bridge) }
        assertTrue(e.message!!.contains("cannot load /models/tiny.gguf"), e.message)
        assertTrue(bridge.live.isEmpty())
    }

    @Test
    fun closeFreesEveryContextBeforeTheModel() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("hi"))
        val engine = openTestEngine(bridge)
        engine.embed("abc")
        assertEquals("hi", engine.events("x").text())
        assertEquals(3, bridge.live.size) // model + generation context + embedding context
        engine.close()
        awaitCondition { bridge.live.isEmpty() }
        assertEquals(listOf("context", "context", "model"), bridge.frees.items.filter { it != "sampler" })
    }

    // ---- generation ---------------------------------------------------------------------------------------

    @Test
    fun streamsTokensThenCompletesAtEndOfGeneration() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok!"))
        openTestEngine(bridge).use { engine ->
            val events = engine.events("hi")
            assertEquals(4, events.size)
            assertEquals(TokenEvent.Token(0, FakeLlamaBridge.tokensOf("o").single(), "o"), events[0])
            val completed = assertIs<TokenEvent.Completed>(events.last())
            assertEquals(TokenEvent.Completed(3, StopReason.END_OF_GENERATION), completed.copy(timings = null))
            assertEquals("ok!", events.text())
            // Prompt = BOS + "hi" in one batch with logits for the last token, then one decode per emitted token
            // (the end-of-generation token is never evaluated).
            val decodes = bridge.decodes.items
            assertEquals(listOf(FakeLlamaBridge.BOS) + FakeLlamaBridge.tokensOf("hi"), decodes[0].tokens)
            assertEquals(0, decodes[0].pos0)
            assertTrue(decodes.all { it.logitsLast && it.seqId == 0 })
            assertEquals(listOf(3, 4, 5), decodes.drop(1).map { it.pos0 })
            assertEquals(6, engine.sessionTokenCount)
            awaitCondition { bridge.live.values.none { it == "sampler" } }
        }
    }

    @Test
    fun maxTokensStopsGeneration() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("abcdefgh"))
        openTestEngine(bridge).use { engine ->
            val result = engine.generateText("p", GenerationOptions.GREEDY.copy(maxTokens = 3))
            assertEquals("abc", result.text)
            assertEquals(StopReason.MAX_TOKENS, result.stopReason)
            assertContentEquals(FakeLlamaBridge.tokensOf("abc").toIntArray(), result.tokens)
        }
    }

    @Test
    fun stopSequenceSpanningTokensStopsGeneration() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("one\n\nUser: two"))
        openTestEngine(bridge).use { engine ->
            val result = engine.generateText("p", GenerationOptions.GREEDY.copy(stopSequences = listOf("User:", "zzz")))
            assertEquals(StopReason.STOP_SEQUENCE, result.stopReason)
            assertEquals("one\n\nUser:", result.text)
        }
    }

    @Test
    fun fullContextCompletesWithContextFull() = runTest {
        val bridge = FakeLlamaBridge(script = List(100) { FakeLlamaBridge.tokensOf("x").single() }, contextSize = 10)
        openTestEngine(bridge, contextConfig = LlamaContextConfig(contextLength = 10)).use { engine ->
            val result = engine.generateText("abc", GenerationOptions.GREEDY.copy(maxTokens = GenerationOptions.UNLIMITED))
            assertEquals(StopReason.CONTEXT_FULL, result.stopReason)
            assertEquals(10 - 4 + 1, result.tokens.size) // 4 prompt tokens, 6 decoded outputs, 1 final emitted token
            assertEquals(10, engine.sessionTokenCount)
        }
    }

    @Test
    fun promptLongerThanTheContextIsInvalidInput() = runTest {
        val bridge = FakeLlamaBridge(contextSize = 8)
        openTestEngine(bridge, contextConfig = LlamaContextConfig(contextLength = 8)).use { engine ->
            val error = assertIs<TokenEvent.Error>(engine.events("abcdefghij").single())
            assertIs<InvalidInputException>(error.exception)
            assertFailsWith<InvalidInputException> { engine.generateText("abcdefghij") }
            assertTrue(bridge.decodes.items.isEmpty())
        }
    }

    @Test
    fun multiByteCharactersSplitAcrossTokensAreHeldBackUntilComplete() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("é🙂"))
        openTestEngine(bridge).use { engine ->
            val tokens = engine.events("p").filterIsInstance<TokenEvent.Token>()
            assertEquals(6, tokens.size)
            assertEquals(listOf("", "é", "", "", "", "🙂"), tokens.map { it.text })
        }
    }

    @Test
    fun followUpPromptsReuseTheCachedPrefix() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ab"))
        openTestEngine(bridge).use { engine ->
            engine.generateText("Q1", GenerationOptions.GREEDY)
            // Session: BOS Q 1 a b (the end-of-generation token is never evaluated).
            assertEquals(5, engine.sessionTokenCount)
            bridge.decodes.items.size.let { before ->
                engine.generateText("Q1aMORE", GenerationOptions.GREEDY)
                val prompt = bridge.decodes.items[before]
                assertEquals(4, prompt.pos0, "only the new suffix is evaluated")
                assertEquals(FakeLlamaBridge.tokensOf("MORE"), prompt.tokens)
            }
            bridge.decodes.items.size.let { before ->
                engine.generateText("Q2", GenerationOptions.GREEDY)
                val prompt = bridge.decodes.items[before]
                assertEquals(2, prompt.pos0, "the diverging tail is dropped from the KV cache")
                assertEquals(FakeLlamaBridge.tokensOf("2"), prompt.tokens)
            }
            bridge.decodes.items.size.let { before ->
                engine.generateText("Q2", GenerationOptions.GREEDY.copy(maxTokens = 1))
                val prompt = bridge.decodes.items[before]
                assertEquals(2, prompt.pos0, "an identical prompt still re-evaluates its last token for fresh logits")
            }
            bridge.decodes.items.size.let { before ->
                val clears = bridge.clears.load()
                engine.generateText("Q2", GenerationOptions.GREEDY.copy(reusePromptCache = false))
                assertEquals(0, bridge.decodes.items[before].pos0)
                assertEquals(clears + 1, bridge.clears.load())
            }
        }
    }

    @Test
    fun recurrentMemoryReusesOnlyAnExtendedSessionAndStartsOverOnDivergence() = runTest {
        // A recurrent / hybrid memory refuses to drop the end of a sequence (#388).
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ab"), partialRemoval = false)
        openTestEngine(bridge).use { engine ->
            assertEquals("ab", engine.generateText("Q1", GenerationOptions.GREEDY).text)
            // Session: BOS Q 1 a b. A prompt that extends it still evaluates only its suffix.
            bridge.decodes.items.size.let { before ->
                assertEquals("ab", engine.generateText("Q1abMORE", GenerationOptions.GREEDY).text)
                val prompt = bridge.decodes.items[before]
                assertEquals(5, prompt.pos0, "an extending prompt reuses the whole session")
                assertEquals(FakeLlamaBridge.tokensOf("MORE"), prompt.tokens)
            }
            // A prompt diverging inside the session: the refused truncation clears it and the whole prompt is evaluated.
            bridge.decodes.items.size.let { before ->
                val clears = bridge.clears.load()
                assertEquals("ab", engine.generateText("Q2", GenerationOptions.GREEDY).text)
                val prompt = bridge.decodes.items[before]
                assertEquals(0, prompt.pos0, "the session is evaluated from scratch")
                assertEquals(listOf(FakeLlamaBridge.BOS) + FakeLlamaBridge.tokensOf("Q2"), prompt.tokens)
                assertEquals(clears + 1, bridge.clears.load())
                assertEquals(2, bridge.seqRemoves.items.last(), "the tail removal was tried first")
                assertEquals(5, engine.sessionTokenCount)
            }
            // The same prompt again re-evaluates its last token, which needs a removal too: also from scratch.
            bridge.decodes.items.size.let { before ->
                assertEquals("a", engine.generateText("Q2", GenerationOptions.GREEDY.copy(maxTokens = 1)).text)
                assertEquals(0, bridge.decodes.items[before].pos0)
            }
        }
    }

    @Test
    fun recurrentMemoryClearsTheSessionAfterAFailedDecode() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ab"), partialRemoval = false)
        openTestEngine(bridge).use { engine ->
            assertEquals("ab", engine.generateText("Q1", GenerationOptions.GREEDY).text)
            var fail = true
            // The failing batch lands in the cache first, so the cleanup must drop the end of the sequence (#388).
            bridge.onDecode = { _, _, _ -> if (fail) LlamaStatus.NATIVE_FAILURE else LlamaStatus.OK }
            val failed = engine.events("Q1abX")
            assertIs<TokenEvent.Error>(failed.last())
            assertEquals(0, engine.sessionTokenCount, "the refused tail removal clears the session")
            fail = false
            assertEquals("ab", engine.generateText("Q3", GenerationOptions.GREEDY).text)
            assertEquals(5, engine.sessionTokenCount)
        }
    }

    @Test
    fun samplingOptionsAndGrammarReachTheNativeSampler() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("{}"))
        openTestEngine(bridge).use { engine ->
            val grammar = LlamaGrammar.gbnf("root ::= \"{}\"")
            val options = GenerationOptions(
                temperature = 0.5f,
                topK = 7,
                topP = 0.9f,
                minP = 0.1f,
                repeatPenalty = 1.1f,
                repeatLastN = 2,
                seed = 0xFFFFFFFEL,
                grammar = grammar,
            )
            engine.generateText("abc", options)
            val raw = bridge.samplers.items.single()
            assertEquals(RawSamplerParams(0.5f, 7, 0.9f, 0.1f, 1.1f, 2, 0xFFFFFFFE.toInt(), "root ::= \"{}\"", "root"), raw)
            // With a repetition penalty the last repeatLastN prompt tokens seed the penalty history, outside the grammar.
            assertEquals(FakeLlamaBridge.tokensOf("bc").map { it to false }, bridge.accepted.items)
            engine.generateText("abc", GenerationOptions.DEFAULT)
            assertEquals(-1, bridge.samplers.items.last().seed, "null seed = llama.cpp's random-seed sentinel 0xFFFFFFFF")
            assertEquals(null, bridge.samplers.items.last().grammar)
        }
    }

    @Test
    fun rejectedGrammarIsATerminalInvalidInputError() = runTest {
        val bridge = FakeLlamaBridge(samplerStatus = LlamaStatus.INVALID_ARGUMENT)
        openTestEngine(bridge).use { engine ->
            val error =
                assertIs<TokenEvent.Error>(engine.events("p", GenerationOptions(grammar = LlamaGrammar.gbnf("root ::= ("))).single())
            assertIs<InvalidInputException>(error.exception)
            assertTrue(error.exception.message!!.contains("grammar does not parse"), error.exception.message)
        }
    }

    @Test
    fun nativeDecodeFailureDropsThePartialBatchAndKeepsTheEngineUsable() = runTest {
        var fail = true
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("z"))
        bridge.onDecode = { _, _, _ -> if (fail) LlamaStatus.NATIVE_FAILURE else LlamaStatus.OK }
        openTestEngine(bridge).use { engine ->
            val error = assertIs<TokenEvent.Error>(engine.events("abc").single())
            assertIs<NativeFailureException>(error.exception)
            assertEquals(0, engine.sessionTokenCount)
            assertEquals(0, bridge.kvLength(bridge.live.entries.first { it.value == "context" }.key))
            fail = false
            assertEquals("z", engine.generateText("abc", GenerationOptions.GREEDY).text)
        }
    }

    @Test
    fun aFailedPromptDecodeReportsItsOwnDiagnosticNotTheCleanups() = runTest {
        // #387 B073: the cleanup's native call cleared the thread-local message before the error was built.
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("z"))
        bridge.onDecode = { b, _, _ ->
            b.lastErrorText = "llama_decode failed: -3"
            LlamaStatus.NATIVE_FAILURE
        }
        openTestEngine(bridge).use { engine ->
            val error = assertIs<TokenEvent.Error>(engine.events("abc").single())
            assertIs<NativeFailureException>(error.exception)
            assertTrue("llama_decode failed: -3" in error.exception.message.orEmpty(), error.exception.message)
            assertEquals(0, bridge.kvLength(bridge.live.entries.first { it.value == "context" }.key), "cleaned up")
        }
    }

    @Test
    fun closeBeforeTheNativeAbortIsArmedStillCancelsTheCall() = runTest {
        // #387 B071: a close() landing between clearAbort and abortGate.arm() fired an unarmed gate (a no-op), and
        // the native call then ran to completion.
        val bridge = FakeLlamaBridge()
        val dispatchers = ConcurrentLog<CloseSignallingDispatcher>()
        val factory = SerialDispatcherFactory { name ->
            CloseSignallingDispatcher(SerialDispatcherFactory.Default.create(name)).also { dispatchers.add(it) }
        }
        val engine = openTestEngine(bridge, dispatcherFactory = factory)
        val hold = NativeHold()
        bridge.onClearAbort = { hold.hold() } // the engine thread is right before arm()
        bridge.gate.blocking = true // without an abort the decode would never end
        val running = async(Dispatchers.Default) { runCatching { engine.embed("abc") } }
        awaitCondition { hold.isHeld }
        // From another thread: on Kotlin/Native, closing the engine's dispatcher waits for the running task, which
        // only ends once the hold is released. close() fires the (still unarmed) gate before it shuts the executor
        // down, so the hold is released only once that shutdown has started.
        val closing = async(Dispatchers.Default) { engine.close() }
        awaitCondition { dispatchers.items.single().closeStarted }
        hold.release()
        closing.await()
        assertIs<InferenceCancelledException>(running.await().exceptionOrNull())
    }

    // ---- cancellation -------------------------------------------------------------------------------------

    @Test
    fun cancellingTheCollectorAbortsTheRunningNativeDecode() = runTest {
        val bridge = FakeLlamaBridge(script = List(50) { FakeLlamaBridge.tokensOf("y").single() })
        bridge.onDecode = { b, ctx, pos ->
            if (pos > 0) {
                // Block like a long llama_decode until the abort callback would fire.
                while (!b.abortRequested(ctx)) { /* spin */ }
                LlamaStatus.CANCELLED
            } else {
                LlamaStatus.OK
            }
        }
        openTestEngine(bridge).use { engine ->
            val received = ConcurrentLog<TokenEvent>()
            val job = launch(Dispatchers.Default) { engine.generate("p", GenerationOptions.GREEDY).collect { received.add(it) } }
            awaitCondition { engine.isGenerating && bridge.decodes.items.size >= 2 && received.items.size == 1 }
            job.cancelAndJoin()
            assertEquals(1, received.items.size, "only the token sampled before the blocked decode")
            assertFalse(engine.isGenerating)
            // The cancelled token is not part of the session; the engine stays usable.
            assertEquals(2, engine.sessionTokenCount)
            bridge.onDecode = { _, _, _ -> LlamaStatus.OK }
            bridge.script = FakeLlamaBridge.tokensOf("k")
            assertEquals("k", engine.generateText("p", GenerationOptions.GREEDY).text)
            awaitCondition { bridge.live.values.none { it == "sampler" } }
        }
    }

    // ---- sessions -----------------------------------------------------------------------------------------

    @Test
    fun sessionRoundTripsIntoAnotherEngineAndContinuesFromThePrefix() = runTest {
        val source = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ab"))
        val saved = openTestEngine(source).use { engine ->
            engine.generateText("hello", GenerationOptions.GREEDY)
            engine.saveSession()
        }
        val target = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("c"))
        openTestEngine(target).use { engine ->
            engine.restoreSession(saved)
            assertEquals(8, engine.sessionTokenCount) // BOS hello a b
            engine.generateText("helloab, more", GenerationOptions.GREEDY)
            val prompt = target.decodes.items.first()
            assertEquals(8, prompt.pos0)
            assertEquals(FakeLlamaBridge.tokensOf(", more"), prompt.tokens)
            engine.clearSession()
            assertEquals(0, engine.sessionTokenCount)
        }
    }

    @Test
    fun corruptOrForeignSessionsAreRejected() = runTest {
        val other = FakeLlamaBridge(vocab = 999)
        val foreign = openTestEngine(other).use { it.saveSession() }
        openTestEngine(FakeLlamaBridge()).use { engine ->
            assertFailsWith<InvalidInputException> { engine.restoreSession(foreign) }
            assertFailsWith<InvalidInputException> { engine.restoreSession(byteArrayOf(1, 2, 3)) }
            // A payload llama.cpp rejects (here: the fake's state magic) empties the session.
            val bridge = FakeLlamaBridge()
            val rejected = SessionCodec.encode(
                SessionCodec.Fingerprint(300, 4, 1),
                SessionCodec.CacheTypes.F16,
                intArrayOf(1, 2),
                byteArrayOf(0x00, 2),
            )
            engine.generateText("abc", GenerationOptions.GREEDY)
            assertFailsWith<InvalidInputException> { engine.restoreSession(rejected) }
            assertEquals(0, engine.sessionTokenCount)
            assertTrue(bridge.live.isEmpty())
        }
    }

    // ---- embeddings & tokenizer ---------------------------------------------------------------------------

    @Test
    fun maxOutputsCapsTheGenerationContextOnly() = runTest {
        // #395: n_outputs_max on the generation context; the embedding context outputs every token, so it keeps 0.
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("a"))
        val config = LlamaContextConfig(contextLength = 64, batchSize = 8, embeddingContextLength = 16, maxOutputs = 1)
        openTestEngine(bridge, contextConfig = config).use { engine ->
            assertEquals(1, bridge.contexts.items.single().maxOutputs)
            val _ = engine.embed("hello") // creates the embedding context
            assertEquals(0, bridge.contexts.items.last().maxOutputs)
        }
        val defaults = FakeLlamaBridge()
        openTestEngine(defaults).use { assertEquals(0, defaults.contexts.items.single().maxOutputs, "null = n_batch") }
    }

    @Test
    fun embeddingsUseADedicatedContextAndLeaveTheSessionAlone() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("a"))
        val config = LlamaContextConfig(contextLength = 64, embeddingPooling = LlamaPooling.MEAN, embeddingContextLength = 16)
        openTestEngine(bridge, contextConfig = config).use { engine ->
            engine.generateText("abc", GenerationOptions.GREEDY)
            val session = engine.sessionTokenCount
            assertContentEquals(floatArrayOf(1f, 0f, 0f, 0f), engine.embed("hello"))
            assertContentEquals(floatArrayOf(6f, 0f, 0f, 0f), engine.embed("hello", normalize = false))
            val embCtx = bridge.contexts.items.last()
            assertTrue(embCtx.embeddings)
            assertEquals(LlamaPooling.MEAN.nativeValue, embCtx.pooling)
            assertEquals(16, embCtx.contextLength)
            assertEquals(16, embCtx.batchSize)
            assertEquals(16, embCtx.microBatchSize)
            assertEquals(2, bridge.contexts.items.size, "the embedding context is created once")
            assertEquals(session, engine.sessionTokenCount)
            assertFailsWith<InvalidInputException> { engine.embed("x".repeat(16)) }
        }
    }

    @Test
    fun tokenizeAndDetokenizeRoundTrip() = runTest {
        openTestEngine(FakeLlamaBridge()).use { engine ->
            val tokens = engine.tokenize("héllo")
            assertEquals(FakeLlamaBridge.tokensOf("héllo"), tokens.toList())
            assertEquals(FakeLlamaBridge.BOS, engine.tokenize("x", addSpecial = true).first())
            assertEquals("héllo", engine.detokenize(tokens))
            assertEquals("<s>x", engine.detokenize(engine.tokenize("x", addSpecial = true), renderSpecial = true))
        }
    }

    @Test
    fun nativeInfoReportsThePinnedUpstream() {
        val info = FakeLlamaBridge().nativeInfo()
        assertEquals("b12816", info.llamaCppVersion)
        assertEquals("7b74cb92d67384373e87512f4ffd2dbef756b944", info.llamaCppCommit)
    }
}

/** Delegates to [delegate] and records when its owner starts closing it. */
private class CloseSignallingDispatcher(private val delegate: CoroutineDispatcher) :
    CoroutineDispatcher(),
    AutoCloseable {
    private val started = AtomicInt(0)

    /** `true` once [close] was called. */
    val closeStarted: Boolean
        get() = started.load() != 0

    override fun isDispatchNeeded(context: CoroutineContext): Boolean = delegate.isDispatchNeeded(context)

    override fun dispatch(context: CoroutineContext, block: Runnable) = delegate.dispatch(context, block)

    override fun close() {
        started.store(1)
        (delegate as? AutoCloseable)?.close()
    }
}
