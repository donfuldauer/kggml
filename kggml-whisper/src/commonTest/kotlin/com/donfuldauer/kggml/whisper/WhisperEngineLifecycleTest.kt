package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.testing.EngineLifecycleContract
import com.donfuldauer.kggml.testing.NativeWorkGate
import kotlin.test.assertEquals

/** The shared engine lifecycle suite ([EngineLifecycleContract]) on [WhisperEngine] and [FakeWhisperBridge]. */
internal class WhisperEngineLifecycleTest : EngineLifecycleContract<WhisperEngine, FakeWhisperBridge>() {
    override fun newBridge(): FakeWhisperBridge = FakeWhisperBridge()

    override suspend fun open(bridge: FakeWhisperBridge, dispatcherFactory: SerialDispatcherFactory): WhisperEngine =
        openTestEngine(bridge, dispatcherFactory = dispatcherFactory)

    override fun liveHandles(bridge: FakeWhisperBridge): Int =
        bridge.createdHandles.size - bridge.freedHandles.size + bridge.liveStateCount

    override fun gate(bridge: FakeWhisperBridge): NativeWorkGate = bridge.gate

    override suspend fun infer(engine: WhisperEngine) {
        assertEquals(" hello world", engine.transcribe(FloatArray(16_000)).segments.joinToString("") { it.text })
    }

    override suspend fun inferFailure(engine: WhisperEngine): Throwable? =
        runCatching { engine.transcribe(FloatArray(16_000)) }.exceptionOrNull()

    override fun abortActive(engine: WhisperEngine): Boolean = engine.abortActiveTranscription()

    override fun callsAfterClose(engine: WhisperEngine): List<suspend () -> Unit> = listOf(
        { engine.transcribe(FloatArray(16_000)) },
        { engine.transcribe(ShortArray(16_000)) },
        { engine.reinitialize(BackendConfig.CPU) },
    )
}
