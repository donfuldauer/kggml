package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.whisper.StreamingOptions
import com.donfuldauer.kggml.whisper.TimestampOptions
import com.donfuldauer.kggml.whisper.WhisperEncoderWindow
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/** Whisper Studio's "Fit encoder window" toggle (#399). */
@OptIn(ExperimentalCoroutinesApi::class)
class WhisperStudioFitAudioTest {
    private class Harness(scope: TestScope) {
        val factory = FakeTranscriberFactory()
        val capture = FakeAudioCapture()
        val controller = WhisperStudioController(
            // Not backgroundScope: advanceUntilIdle() only drives foreground tasks.
            scope = CoroutineScope(StandardTestDispatcher(scope.testScheduler) + Job()),
            factory = factory,
            capture = capture,
            readFile = { path -> throw IllegalArgumentException("No such file: $path") },
            ioDispatcher = StandardTestDispatcher(scope.testScheduler),
            initialModelPath = "/models/ggml-base.en.bin",
            backgroundStressSupported = false,
            maxLevels = 4,
            timeSource = scope.testScheduler.timeSource,
        )
        val state get() = controller.state.value
        val transcriber get() = factory.opened.last()

        suspend fun TestScope.dictate() {
            controller.startLive()
            advanceUntilIdle()
            capture.sendMs(100)
            advanceUntilIdle()
            controller.stop()
            advanceUntilIdle()
        }
    }

    @Test
    fun fitAudioIsOffByDefault() = runTest {
        val h = Harness(this)
        assertFalse(h.state.fitAudio)
        with(h) { dictate() }
        assertEquals(listOf(false), h.transcriber.streamFitAudio)
    }

    @Test
    fun liveDictationWithFitAudioRequestsTheFittedWindow() = runTest {
        val h = Harness(this)
        h.controller.setFitAudio(true)
        assertTrue(h.state.fitAudio)
        with(h) { dictate() }
        assertEquals(listOf(true), h.transcriber.streamFitAudio)
        assertEquals(1, h.state.committed.size, "the stream still commits its turn")

        h.controller.setFitAudio(false)
        with(h) { dictate() }
        assertEquals(listOf(true, false), h.transcriber.streamFitAudio)
    }

    @Test
    fun fitAudioCannotChangeWhileBusy() = runTest {
        val h = Harness(this)
        h.controller.startLive()
        advanceUntilIdle()
        h.controller.setFitAudio(true)
        assertFalse(h.state.fitAudio)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun fitAudioMapsToTheSdkOptions() {
        assertEquals(StreamingOptions.DEFAULT, studioStreamingOptions(wordTimestamps = false, fitAudio = false))
        assertEquals(
            WhisperEncoderWindow.FitAudio(),
            studioStreamingOptions(wordTimestamps = false, fitAudio = true).transcription.encoderWindow,
        )
        val both = studioStreamingOptions(wordTimestamps = true, fitAudio = true).transcription
        assertEquals(WhisperEncoderWindow.FitAudio(), both.encoderWindow)
        assertEquals(TimestampOptions(), both.timestamps)
    }
}
