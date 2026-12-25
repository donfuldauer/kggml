package com.donfuldauer.kggml.llama.multimodal

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.testing.EngineLifecycleContract
import com.donfuldauer.kggml.testing.NativeWorkGate
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.toList

/** The shared engine lifecycle suite ([EngineLifecycleContract]) on [SpeechSynthesizer] and [FakeSpeechBridge]. */
internal class SpeechSynthesizerLifecycleTest : EngineLifecycleContract<SpeechSynthesizer, FakeSpeechBridge>() {
    override fun newBridge(): FakeSpeechBridge = FakeSpeechBridge(chunksPerSegment = 100)

    override suspend fun open(bridge: FakeSpeechBridge, dispatcherFactory: SerialDispatcherFactory): SpeechSynthesizer =
        openTestSpeech(bridge, dispatcherFactory = dispatcherFactory)

    override fun liveHandles(bridge: FakeSpeechBridge): Int = bridge.live.size

    override fun gate(bridge: FakeSpeechBridge): NativeWorkGate = bridge.gate

    override suspend fun infer(engine: SpeechSynthesizer) = assertTrue(engine.speak("One.").toList().isNotEmpty())

    override suspend fun inferFailure(engine: SpeechSynthesizer): Throwable? =
        runCatching { engine.speak("One.").toList() }.exceptionOrNull()

    override fun abortActive(engine: SpeechSynthesizer): Boolean = engine.abortActiveSpeech()

    override fun callsAfterClose(engine: SpeechSynthesizer): List<suspend () -> Unit> = listOf({ val _ = engine.speak("One.") })

    /** close() fails the flow, which the streaming tests of the contract expect to just end. */
    override fun stream(engine: SpeechSynthesizer): Flow<Any?> =
        engine.speak("One. Two.").catch { if (it !is InferenceCancelledException) throw it }
}
