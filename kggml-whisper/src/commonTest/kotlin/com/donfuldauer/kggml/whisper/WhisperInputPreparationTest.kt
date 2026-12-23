package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.testing.NativeHold
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.last
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runTest

/** Aborts that arrive while a call still converts its input to 16 kHz mono, before its inference has started. */
@OptIn(ExperimentalKggmlApi::class)
class WhisperInputPreparationTest {
    private val metal = BackendConfig(backend = ComputeBackend.GPU_METAL, cpuThreads = 2)
    private val recording = ShortArray(96_000)

    /** [fake] whose sample conversion waits for [hold]. */
    private class HeldConversion(val fake: FakeWhisperBridge, val hold: NativeHold) : NativeWhisperBridge by fake {
        override fun convertS16(input: ShortArray, frames: Int, channels: Int, sampleRate: Int, output: FloatArray): RawIntResult {
            hold.hold()
            return fake.convertS16(input, frames, channels, sampleRate, output)
        }
    }

    /** The failure of [call], during whose sample conversion [interrupt] ran. */
    private suspend fun TestScope.failureOf(
        fake: FakeWhisperBridge = FakeWhisperBridge(),
        interrupt: (WhisperEngine) -> Unit,
        call: suspend (WhisperEngine) -> Unit,
    ): Throwable? {
        val hold = NativeHold()
        val engine = openTestEngine(
            HeldConversion(fake, hold),
            metal,
            setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL),
            WhisperEngineOptions(vadModelPath = "/models/vad.bin"),
        )
        val running = async(Dispatchers.Default) { runCatching { call(engine) } }
        awaitCondition { hold.isHeld }
        interrupt(engine)
        hold.release()
        val failure = running.await().exceptionOrNull()
        assertFalse(engine.isTranscribing)
        call(engine) // the engine stays usable and the abort does not reach the next call
        engine.close()
        return failure
    }

    private val abort = { engine: WhisperEngine ->
        assertTrue(engine.isTranscribing, "the call was not reported as running")
        assertTrue(engine.abortActiveTranscription(), "the abort found nothing to signal")
    }

    @Test
    fun anAbortDuringTheConversionCancelsATranscription() = runTest {
        assertIs<InferenceCancelledException>(failureOf(interrupt = abort) { val _ = it.transcribe(recording, 48_000, 2) })
        assertIs<InferenceCancelledException>(failureOf(interrupt = abort) { val _ = it.transcribe(recording, 48_000, 2) {} })
        val events = failureOf(interrupt = abort) { engine ->
            val last = engine.transcribeEvents(recording, 48_000, 2).last()
            if (last is TranscriptionEvent.Error) throw last.exception
        }
        assertIs<InferenceCancelledException>(events)
    }

    @Test
    fun anAbortDuringTheConversionCancelsADetection() = runTest {
        assertIs<InferenceCancelledException>(failureOf(interrupt = abort) { val _ = it.detectLanguage(recording, 48_000, 2) })
        assertIs<InferenceCancelledException>(failureOf(interrupt = abort) { val _ = it.detectSpeech(recording, 48_000, 2) })
    }

    @Test
    fun theBackgroundDuringTheConversionStopsModelCallsOnly() = runTest {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val background = { engine: WhisperEngine -> WhisperBackgroundFallback(engine, scope).onEnterBackground() }
        val decoding = FakeWhisperBridge()
        assertIs<InferenceCancelledException>(failureOf(decoding, background) { val _ = it.transcribe(recording, 48_000, 2) })
        assertEquals(1, decoding.abortRequests.items.size)
        // Speech detection runs on the CPU only: it goes on.
        assertNull(failureOf(interrupt = background) { val _ = it.detectSpeech(recording, 48_000, 2) })
        scope.cancel()
    }
}
