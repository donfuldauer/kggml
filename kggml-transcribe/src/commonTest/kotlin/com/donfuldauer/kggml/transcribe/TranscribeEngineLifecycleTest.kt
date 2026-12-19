package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.testing.EngineLifecycleContract
import com.donfuldauer.kggml.testing.NativeWorkGate
import kotlin.test.assertEquals
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/** The shared engine lifecycle suite ([EngineLifecycleContract]) on [TranscribeEngine] and [FakeTranscribeBridge]. */
internal class TranscribeEngineLifecycleTest : EngineLifecycleContract<TranscribeEngine, FakeTranscribeBridge>() {
    private val audio = FakeTranscribeBridge.tone(1.0)

    override fun newBridge(): FakeTranscribeBridge = FakeTranscribeBridge()

    override suspend fun open(bridge: FakeTranscribeBridge, dispatcherFactory: SerialDispatcherFactory): TranscribeEngine =
        openTestEngine(bridge, dispatcherFactory = dispatcherFactory)

    /** Contexts plus streaming resamplers that were created but not freed. */
    override fun liveHandles(bridge: FakeTranscribeBridge): Int = bridge.live.size + bridge.liveResamplers.size

    override fun gate(bridge: FakeTranscribeBridge): NativeWorkGate = bridge.gate

    override suspend fun infer(engine: TranscribeEngine) {
        assertEquals("hello world", engine.transcribe(audio).text)
    }

    override suspend fun inferFailure(engine: TranscribeEngine): Throwable? =
        runCatching { engine.transcribe(audio) }.exceptionOrNull()

    override fun abortActive(engine: TranscribeEngine): Boolean = engine.abortActiveTranscription()

    override fun callsAfterClose(engine: TranscribeEngine): List<suspend () -> Unit> = listOf(
        { engine.transcribe(audio) },
        { engine.transcribeStream(flow { emit(audio) }) },
    )

    /** Ten seconds of 48 kHz stereo audio (resampled by a native resampler) in 0.5 s chunks. */
    override fun stream(engine: TranscribeEngine): Flow<Any?> = engine.transcribeStream(
        flow { repeat(CHUNKS) { emit(FakeTranscribeBridge.tone(0.5, rate = 48_000, channels = 2)) } },
        sampleRate = 48_000,
        channels = 2,
    )

    /** Close while the final send() may be suspended on the engine thread. */
    override fun closesAt(event: Any?): Boolean = event is TranscriptionEvent.Completed

    private companion object {
        const val CHUNKS = 20
    }
}
