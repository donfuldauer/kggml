package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.whisper.SileroVadOptions
import com.donfuldauer.kggml.whisper.StreamingOptions
import com.donfuldauer.kggml.whisper.streaming.VadDetector
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/**
 * Whisper Studio's "Silero VAD" toggle (#302): disabled without the downloaded VAD model, the model loaded with the
 * engine, and the energy vs. Silero detector / `TranscriptionOptions.vad` reaching the engine.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class WhisperStudioSileroVadTest {
    private class Harness(
        scope: TestScope,
        files: Map<String, ByteArray> = emptyMap(),
        val factory: FakeTranscriberFactory = FakeTranscriberFactory(),
    ) {
        val capture = FakeAudioCapture()
        val controller = WhisperStudioController(
            // Not backgroundScope: advanceUntilIdle() only drives foreground tasks.
            scope = CoroutineScope(StandardTestDispatcher(scope.testScheduler) + Job()),
            factory = factory,
            capture = capture,
            readFile = { path -> files[path] ?: throw IllegalArgumentException("No such file: $path") },
            ioDispatcher = StandardTestDispatcher(scope.testScheduler),
            initialModelPath = "/models/ggml-base.en.bin",
            backgroundStressSupported = false,
            maxLevels = 4,
            timeSource = scope.testScheduler.timeSource,
        )
        val state get() = controller.state.value
        val transcriber get() = factory.opened.last()

        /** One live dictation of a single 100 ms chunk, stopped so its turn is committed. */
        fun TestScope.dictate() {
            controller.startLive()
            advanceUntilIdle()
            capture.sendMs(100)
            advanceUntilIdle()
            controller.stop()
            advanceUntilIdle()
        }
    }

    @Test
    fun sileroVadToggleIsDisabledWithoutTheVadModel() = runTest {
        val h = Harness(this)
        assertNull(h.state.vadModelPath)
        assertFalse(h.state.canToggleSileroVad)
        h.controller.setSileroVad(true)
        assertFalse(h.state.sileroVad, "no VAD model: the toggle stays off")

        h.controller.setVadModelPath(" ")
        assertNull(h.state.vadModelPath, "a blank path is no model")
        h.controller.setVadModelPath(VAD_MODEL)
        assertTrue(h.state.canToggleSileroVad)
        h.controller.setSileroVad(true)
        assertTrue(h.state.sileroVad)

        // The model is deleted in the Models tab: the toggle turns off with it.
        h.controller.setVadModelPath(null)
        assertFalse(h.state.sileroVad)
        assertFalse(h.state.canToggleSileroVad)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun liveDictationUsesTheEnergyDetectorUnlessSileroVadIsOn() = runTest {
        val h = Harness(this)
        h.controller.setVadModelPath(VAD_MODEL)
        with(h) { dictate() }
        assertEquals(VAD_MODEL, h.transcriber.vadModelPath, "the downloaded VAD model is loaded with the engine")
        assertEquals(VadDetector.Energy, h.transcriber.streamOptions.single().vad.detector)

        h.controller.setSileroVad(true)
        with(h) { dictate() }
        assertEquals(1, h.factory.opened.size, "the engine already has the VAD model: nothing reloads")
        val silero = h.transcriber.streamOptions.last()
        assertEquals(VadDetector.Silero(), silero.vad.detector)
        assertNull(silero.transcription.vad, "streams detect speech with VadConfig.detector, never TranscriptionOptions.vad")
        assertEquals(1, h.state.committed.size)
        assertNull(h.state.error)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun fileTranscriptionWithSileroVadDecodesOnlyDetectedSpeech() = runTest {
        val h = Harness(this, files = mapOf("/audio/hello.wav" to wavBytes(ShortArray(16_000))))
        h.controller.setFilePath("/audio/hello.wav")
        h.controller.setVadModelPath(VAD_MODEL)
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertNull(h.transcriber.transcribeOptions.single().vad)
        assertFalse("Silero VAD" in h.state.status.orEmpty(), h.state.status)

        h.controller.setSileroVad(true)
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertEquals(SileroVadOptions(), h.transcriber.transcribeOptions.last().vad)
        assertTrue("Silero VAD: 1 speech region(s)" in h.state.status.orEmpty(), h.state.status)
        assertNull(h.state.error)
    }

    @Test
    fun sileroVadNeverReloadsAnEngineWithoutIt() = runTest {
        // Moonshine (#402): the engine ignores the Silero VAD toggle.
        val moonshineLike = FakeTranscriberFactory { it.supportsSileroVad = false }
        val h = Harness(this, files = mapOf("/audio/hello.wav" to wavBytes(ShortArray(16_000))), factory = moonshineLike)
        h.controller.setFilePath("/audio/hello.wav")
        h.controller.setVadModelPath(VAD_MODEL)
        h.controller.setSileroVad(true)
        repeat(2) {
            h.controller.transcribeFile()
            advanceUntilIdle()
        }
        assertEquals(1, moonshineLike.opened.size, "the model is not loaded again for a VAD it cannot use")
    }

    @Test
    fun sileroVadReopensAModelLoadedWithoutTheVadModel() = runTest {
        val h = Harness(this, files = mapOf("/audio/hello.wav" to wavBytes(ShortArray(16_000))))
        h.controller.setFilePath("/audio/hello.wav")
        h.controller.transcribeFile()
        advanceUntilIdle()
        val first = h.transcriber
        assertNull(first.vadModelPath)

        // Downloaded afterwards: still no reload while Silero VAD is off.
        h.controller.setVadModelPath(VAD_MODEL)
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertEquals(1, h.factory.opened.size)

        h.controller.setSileroVad(true)
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertEquals(2, h.factory.opened.size)
        assertTrue(first.awaitedClose, "the old model's native memory is released before the next load")
        assertEquals(VAD_MODEL, h.transcriber.vadModelPath)
        assertNull(h.state.error)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun sileroVadChosenWhileBusyIsQueuedForTheNextOperation() = runTest {
        val h = Harness(this)
        h.controller.setVadModelPath(VAD_MODEL)
        h.controller.startLive()
        advanceUntilIdle()
        assertFalse(h.state.canToggleSileroVad)
        // "Use in Whisper" in the Models tab while dictating: queued, the running stream keeps its detector.
        h.controller.setSileroVad(true)
        assertFalse(h.state.sileroVad)
        assertEquals(true, h.state.pendingSileroVad)
        h.capture.sendMs(100)
        advanceUntilIdle()
        h.controller.stop()
        advanceUntilIdle()
        assertEquals(VadDetector.Energy, h.transcriber.streamOptions.single().vad.detector)
        assertTrue(h.state.sileroVad, "applied when the dictation ended")
        assertNull(h.state.pendingSileroVad)
        with(h) { dictate() }
        assertEquals(VadDetector.Silero(), h.transcriber.streamOptions.last().vad.detector)
    }

    @Test
    fun aQueuedSileroVadIsDroppedWhenTheVadModelIsDeleted() = runTest {
        val h = Harness(this)
        h.controller.setVadModelPath(VAD_MODEL)
        h.controller.startLive()
        advanceUntilIdle()
        h.controller.setSileroVad(true)
        h.controller.setVadModelPath(null)
        assertNull(h.state.pendingSileroVad)
        h.controller.stop()
        advanceUntilIdle()
        assertFalse(h.state.sileroVad)
    }

    @Test
    fun anUnreadableVadModelDoesNotBlockTranscriptionWhileSileroVadIsOff() = runTest {
        val h = Harness(this, files = mapOf("/audio/hello.wav" to wavBytes(ShortArray(16_000))))
        h.controller.setFilePath("/audio/hello.wav")
        h.controller.setVadModelPath(VAD_MODEL)
        h.factory.vadFailure = ModelLoadException("cannot open VAD model file")
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertNull(h.state.error, "Silero VAD is off: the model opens without the broken VAD model")
        assertNull(h.transcriber.vadModelPath)
        assertEquals(1, h.transcriber.transcribeOptions.size)

        // With Silero VAD on the failure is the user's to see.
        h.controller.setSileroVad(true)
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertTrue(h.state.error.orEmpty().contains("VAD"), h.state.error)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun sileroVadMapsToTheSdkOptions() {
        assertEquals(StreamingOptions.DEFAULT, studioStreamingOptions(wordTimestamps = false))
        val streaming = studioStreamingOptions(wordTimestamps = false, sileroVad = true)
        assertEquals(VadDetector.Silero(), streaming.vad.detector)
        assertNull(streaming.transcription.vad)
        assertEquals(VadDetector.Energy, studioStreamingOptions(wordTimestamps = true).vad.detector)
        assertNull(StudioDecoding().toTranscriptionOptions().vad)
        assertEquals(SileroVadOptions(), StudioDecoding().toTranscriptionOptions(sileroVad = true).vad)
    }

    private companion object {
        const val VAD_MODEL = "/models/ggml-silero-v6.2.0.bin"
    }
}
