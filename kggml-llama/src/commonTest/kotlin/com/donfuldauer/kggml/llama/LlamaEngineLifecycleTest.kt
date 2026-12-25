package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.testing.EngineLifecycleContract
import com.donfuldauer.kggml.testing.NativeWorkGate
import kotlin.test.assertEquals
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.toList

/** The shared engine lifecycle suite ([EngineLifecycleContract]) on [LlamaEngine] and [FakeLlamaBridge]. */
internal open class LlamaEngineLifecycleTest : EngineLifecycleContract<LlamaEngine, FakeLlamaBridge>() {
    private val twoTokens = GenerationOptions.GREEDY.copy(maxTokens = 2)

    /** 500 scripted tokens: a [stream] is still producing when its collector stops or closes the engine. */
    override fun newBridge(): FakeLlamaBridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("ok".repeat(250)), contextSize = 1024)

    override suspend fun open(bridge: FakeLlamaBridge, dispatcherFactory: SerialDispatcherFactory): LlamaEngine =
        openTestEngine(bridge, contextConfig = LlamaContextConfig(contextLength = 1024), dispatcherFactory = dispatcherFactory)

    override fun liveHandles(bridge: FakeLlamaBridge): Int = bridge.live.size

    override fun gate(bridge: FakeLlamaBridge): NativeWorkGate = bridge.gate

    override suspend fun infer(engine: LlamaEngine) {
        assertEquals("ok", engine.generateText("hi", twoTokens).text)
    }

    override suspend fun inferFailure(engine: LlamaEngine): Throwable? = runCatching {
        (engine.generate("hi", twoTokens).toList().last() as? TokenEvent.Error)?.exception
    }.fold({ it }, { it })

    override fun abortActive(engine: LlamaEngine): Boolean = engine.abortActiveGeneration()

    override fun callsAfterClose(engine: LlamaEngine): List<suspend () -> Unit> = listOf(
        { engine.generate("hi") },
        { engine.generateText("hi") },
        { engine.tokenize("hi") },
        { engine.embed("hi") },
    )

    override fun stream(engine: LlamaEngine): Flow<Any?> =
        engine.generate("hi", GenerationOptions.GREEDY.copy(maxTokens = GenerationOptions.UNLIMITED))
}

/**
 * The same suite on an engine of a [LlamaModel] that is closed right after it created the engine (#415): the engine
 * alone keeps the model loaded and frees it.
 */
internal class LlamaSharedEngineLifecycleTest : LlamaEngineLifecycleTest() {
    override suspend fun open(bridge: FakeLlamaBridge, dispatcherFactory: SerialDispatcherFactory): LlamaEngine =
        openTestModel(bridge).use { model ->
            model.newEngine(LlamaContextConfig(contextLength = 1024), KvCacheConfig.DEFAULT, null, null, dispatcherFactory)
        }
}
