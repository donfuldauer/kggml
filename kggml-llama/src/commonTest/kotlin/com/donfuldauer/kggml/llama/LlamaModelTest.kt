package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.coroutines.CoroutineContext
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Runnable
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.TestResult
import kotlinx.coroutines.test.runTest

/** [LlamaModel] (#415) on [FakeLlamaBridge]: one load, engines of their own, and who frees the weights when. */
internal class LlamaModelTest {
    private val context = LlamaContextConfig(contextLength = 64, batchSize = 8)
    private val twoTokens = GenerationOptions.GREEDY.copy(maxTokens = 2)
    private val metal = BackendConfig(ComputeBackend.GPU_METAL, useDeviceProfile = false)
    private val metalAndCpu = setOf(ComputeBackend.GPU_METAL, ComputeBackend.CPU_ONLY)

    private fun bridge() = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("okokok"))

    /** A deadlock fails within seconds. */
    private fun test(
        block: suspend kotlinx.coroutines.test.TestScope.() -> Unit,
    ): TestResult = runTest(timeout = 20.seconds, testBody = block)

    private fun FakeLlamaBridge.liveCount(kind: String) = live.values.count { it == kind }

    @Test
    fun enginesUseOneLoadOfTheWeightsAdaptersAndProjector() = test {
        val bridge = bridge()
        val options = LlamaModelOptions(projectorPath = "/p.gguf", loraAdapters = listOf(LlamaLoraAdapter("/a.gguf", 0.5f)))
        val model = openTestModel(bridge, options = options)
        assertEquals(0, bridge.liveCount("context"), "a CPU model needs no context to find out that its backend works")
        val engines = List(3) { model.newEngine(context) }
        assertEquals(1, bridge.loads.items.size)
        assertEquals(listOf(1, 1, 1, 3), listOf("model", "lora", "mtmd", "context").map { bridge.liveCount(it) })
        engines.forEach {
            assertEquals("ok", it.generateText("hi", twoTokens).text)
            assertTrue(it.supportsVision)
            assertEquals("/p.gguf", it.options.projectorPath)
            assertEquals(model.modelInfo, it.modelInfo)
        }

        // Scales belong to an engine; a session is only cleared where they change.
        engines[0].setLoraScales(listOf(1f))
        assertEquals(listOf(listOf(1f), listOf(0.5f), listOf(0.5f)), engines.map { it.loraScales })
        assertEquals(listOf(true, false, false), engines.map { it.sessionTokenCount == 0 })

        engines.forEach { it.closeAndAwait() }
        assertEquals(setOf("model", "lora", "mtmd"), bridge.live.values.toSet(), "the model is still open")
        model.closeAndAwait()
        assertEquals(emptyMap(), bridge.live)
        assertEquals(listOf("mtmd", "lora", "model"), bridge.frees.items.takeLast(3))
    }

    @Test
    fun aModelKeepsTheAdaptersItWasLoadedWith() = test {
        val adapters = mutableListOf(LlamaLoraAdapter("/a.gguf", 0.5f))
        openTestModel(bridge(), options = LlamaModelOptions(loraAdapters = adapters)).use { model ->
            adapters.clear()
            model.newEngine(context).use { assertEquals(listOf(0.5f), it.loraScales) }
        }
    }

    @Test
    fun theLastEngineFreesAClosedModel() = test {
        val bridge = bridge()
        val model = openTestModel(bridge)
        val (first, second) = List(2) { model.newEngine(context) }
        val freed = async(Dispatchers.Default) { model.closeAndAwait() }
        awaitCondition { model.isClosed }
        assertFailsWith<IllegalStateException> { model.newEngine(context) }
        first.closeAndAwait()
        assertEquals("ok", second.generateText("hi", twoTokens).text)
        assertFalse(freed.isCompleted, "the weights are still in use")
        second.close()
        freed.await()
        assertEquals(emptyMap(), bridge.live)
        assertEquals(1, bridge.frees.items.count { it == "model" })
        model.close() // idempotent
        model.closeAndAwait()
    }

    @Test
    fun anEngineClosedAfterItsModelFreesItEvenWhenTheModelsThreadIsBusy() = test {
        val bridge = bridge()
        val busy = AtomicBoolean(false)
        val queued = ConcurrentLog<Runnable>()
        val dispatcher = object : CoroutineDispatcher() {
            override fun dispatch(context: CoroutineContext, block: Runnable) =
                if (busy.load()) queued.add(block) else Dispatchers.Default.dispatch(context, block)
        }
        val model = openTestModel(bridge, dispatcherFactory = { dispatcher })
        val engine = model.newEngine(context, KvCacheConfig.DEFAULT, null, null, SerialDispatcherFactory.Default)
        busy.store(true)
        model.close()
        engine.closeAndAwait()
        assertEquals(emptyMap(), bridge.live)
        busy.store(false)
        queued.items.forEach { it.run() }
        model.closeAndAwait()
        assertEquals(1, bridge.frees.items.count { it == "model" })
    }

    @Test
    fun oneEngineCanBeAbortedWhileAnotherIsInNativeCode() = test {
        val bridge = bridge()
        openTestModel(bridge).use { model ->
            val engines = List(2) { model.newEngine(context) }
            bridge.gate.blocking = true
            val runs = engines.map { engine -> async(Dispatchers.Default) { engine.generate("hi", twoTokens).toList().last() } }
            awaitCondition { bridge.gate.running == 2 } // nothing in Kotlin serializes the engines of a model
            assertTrue(engines[0].abortActiveGeneration())
            assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(runs[0].await()).exception)
            assertFalse(runs[1].isCompleted)
            engines[1].close()
            assertIs<InferenceCancelledException>(assertIs<TokenEvent.Error>(runs[1].await()).exception)
            bridge.gate.blocking = false
            assertEquals("ok", engines[0].generateText("hi", twoTokens).text)
            engines[0].close()
        }
        awaitCondition { bridge.live.isEmpty() }
    }

    @Test
    fun aGpuIsProbedWithASmallContextAndFallsBackForEveryEngine() = test {
        val working = bridge()
        openTestModel(working, metal, metalAndCpu).use { model ->
            assertEquals(ComputeBackend.GPU_METAL, model.activeBackend)
            assertNull(model.backendFallbackReason)
            assertEquals(listOf("context"), working.frees.items, "the probe is gone")
            assertTrue(working.contexts.items.single().contextLength <= 64)
        }

        val failing = FakeLlamaBridge(
            script = FakeLlamaBridge.tokensOf("ok"),
            contextStatus = { if (it == LlamaBackendKind.METAL) LlamaStatus.BACKEND_UNAVAILABLE else LlamaStatus.OK },
        )
        openTestModel(failing, metal, metalAndCpu).use { model ->
            assertEquals(ComputeBackend.CPU_ONLY, model.activeBackend)
            assertEquals("warm-up failed", model.backendFallbackReason)
            model.newEngine(context).use {
                assertEquals(ComputeBackend.CPU_ONLY, it.activeBackend)
                assertEquals("warm-up failed", it.backendFallbackReason)
            }
        }
        assertFailsWith<BackendUnavailableException> {
            openTestModel(failing, metal, metalAndCpu, LlamaModelOptions(allowBackendFallback = false))
        }
        awaitCondition { working.live.isEmpty() && failing.live.isEmpty() }
    }

    @Test
    fun anEngineWhoseContextFailsLeavesTheModelUsable() = test {
        var status = LlamaStatus.OK
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok"), contextStatus = { status })
        val model = openTestModel(bridge, metal, metalAndCpu)
        status = LlamaStatus.BACKEND_UNAVAILABLE
        assertFailsWith<BackendUnavailableException> { model.newEngine(context) }
        assertEquals(1, bridge.loads.items.size, "no fallback: the model is loaded")
        status = LlamaStatus.OK
        assertFailsWith<ModelLoadException> { model.newEngine(context, draftModel = LlamaDraftModel("/missing.gguf")) }
        assertFailsWith<IllegalStateException> {
            model.newEngine(context, KvCacheConfig.DEFAULT, null, null) { error("no thread") }
        }
        model.newEngine(context).use { assertEquals("ok", it.generateText("hi", twoTokens).text) }
        model.closeAndAwait() // every failed engine gave its hold on the weights back
        assertEquals(emptyMap(), bridge.live)
    }

    @Test
    fun aCancelledNewEngineReleasesTheModel() = test {
        val hold = AtomicBoolean(false)
        val held = AtomicBoolean(false)
        val bridge = FakeLlamaBridge(
            contextStatus = {
                held.store(hold.load())
                while (hold.load()) { // an uninterruptible native call; released below
                }
                LlamaStatus.OK
            },
        )
        val model = openTestModel(bridge)
        hold.store(true)
        val opening = async(Dispatchers.Default) { model.newEngine(context) }
        awaitCondition { held.load() }
        opening.cancel()
        hold.store(false)
        assertFailsWith<CancellationException> { opening.await() }
        model.closeAndAwait()
        assertEquals(emptyMap(), bridge.live)
    }

    @Test
    fun aFailedLoadFreesEverything() = test {
        val bridge = bridge().apply { loraStatus = { if ("bad" in it) LlamaStatus.MODEL_LOAD_FAILED else LlamaStatus.OK } }
        val adapters = listOf(LlamaLoraAdapter("/good.gguf"), LlamaLoraAdapter("/bad.gguf"))
        assertFailsWith<ModelLoadException> { openTestModel(bridge, options = LlamaModelOptions(loraAdapters = adapters)) }
        assertEquals(emptyMap(), bridge.live)
        assertEquals(listOf("lora", "model"), bridge.frees.items)
    }

    @Test
    fun engineSettingsAreCheckedAgainstTheModel() = test {
        val bridge = bridge()
        val noFlash = BackendConfig.CPU.copy(useFlashAttention = false)
        val quantized = KvCacheConfig(KvCacheType.Q8_0)
        openTestModel(bridge, noFlash).use { model ->
            assertFailsWith<IllegalArgumentException> { model.newEngine(context, quantized) }
            assertFailsWith<IllegalArgumentException> {
                model.newEngine(context.copy(maxSequences = 2), draftModel = LlamaDraftModel("/draft.gguf"))
            }
        }
        // Turned off by the device profile only: back on automatic for this engine.
        openTestModel(bridge, noFlash, requested = BackendConfig.CPU).use { model ->
            model.newEngine(context, quantized, cpuThreads = 3).use { engine ->
                assertNull(engine.backendConfig.useFlashAttention)
                assertEquals(3, engine.backendConfig.cpuThreads)
                assertEquals(quantized, engine.kvCacheConfig)
            }
            model.newEngine(context).use { assertEquals(false, it.backendConfig.useFlashAttention) }
        }
        assertFailsWith<IllegalArgumentException> { LlamaModelOptions(imageMinTokens = 2, imageMaxTokens = 1) }
        awaitCondition { bridge.live.isEmpty() }
    }

    /** Two models on one fake: closing one must not depend on what the other still holds (#570). */
    @Test
    fun theFakeFreesAModelWhateverAnotherModelHolds() = test {
        val bridge = bridge()
        openTestModel(bridge).use { other ->
            other.newEngine(context).use { engine ->
                openTestModel(bridge).closeAndAwait()
                assertEquals(listOf("model"), bridge.frees.items)
                val (model, _) = bridge.live.entries.single { it.value == "model" }
                assertFailsWith<IllegalStateException> { bridge.modelFree(model) } // its own context is live
                assertEquals("ok", engine.generateText("hi", twoTokens).text)
            }
        }
        awaitCondition { bridge.live.isEmpty() }
    }
}
