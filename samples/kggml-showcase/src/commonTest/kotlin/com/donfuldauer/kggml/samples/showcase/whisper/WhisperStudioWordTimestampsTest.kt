package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionWord
import com.donfuldauer.kggml.whisper.StreamingOptions
import com.donfuldauer.kggml.whisper.TimestampOptions
import com.donfuldauer.kggml.whisper.WhisperDecoding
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

/** Whisper Studio's "Word timestamps" toggle (#303), split from [WhisperStudioControllerTest]. */
@OptIn(ExperimentalCoroutinesApi::class)
class WhisperStudioWordTimestampsTest {
    private class Harness(
        scope: TestScope,
        val factory: FakeTranscriberFactory = FakeTranscriberFactory(),
        val capture: FakeAudioCapture? = FakeAudioCapture(),
        files: Map<String, ByteArray> = emptyMap(),
        modelPath: String = "/models/ggml-tiny.en.bin",
        backgroundStressSupported: Boolean = false,
    ) {
        val controller = WhisperStudioController(
            // Not backgroundScope: advanceUntilIdle() only drives foreground tasks. Work left running at the end of
            // a test (an open stream) is simply abandoned with this unparented scope.
            scope = CoroutineScope(StandardTestDispatcher(scope.testScheduler) + Job()),
            factory = factory,
            capture = capture,
            readFile = { path -> files[path] ?: throw IllegalArgumentException("No such file: $path") },
            ioDispatcher = StandardTestDispatcher(scope.testScheduler),
            initialModelPath = modelPath,
            backgroundStressSupported = backgroundStressSupported,
            maxLevels = 4,
            timeSource = scope.testScheduler.timeSource,
        )
        val state get() = controller.state.value
        val transcriber get() = factory.opened.last()
    }

    @OptIn(ExperimentalKggmlApi::class)
    private fun timedSegments() = listOf(
        TranscriptionEvent.CommittedSegment(
            index = 0,
            text = " Hello there.",
            startMs = 0,
            endMs = 900,
            words = listOf(TranscriptionWord("Hello", 0, 400, 0.95f), TranscriptionWord("there.", 400, 900, 0.3f)),
        ),
    )

    @Test
    fun wordTimestampsAreOffByDefaultSoNoWordsAreRequestedOrShown() = runTest {
        val h = Harness(
            this,
            factory = FakeTranscriberFactory { it.fileSegments = timedSegments() },
            files = mapOf("/audio/hello.wav" to wavBytes(ShortArray(16_000))),
        )
        assertFalse(h.state.wordTimestamps)
        h.controller.setFilePath("/audio/hello.wav")
        h.controller.transcribeFile()
        advanceUntilIdle()
        assertEquals(listOf(false), h.transcriber.transcribeWordTimestamps)
        assertEquals(emptyList(), h.state.committed.single().words)

        h.controller.startLive()
        advanceUntilIdle()
        h.capture!!.sendMs(100)
        advanceUntilIdle()
        h.controller.stop()
        advanceUntilIdle()
        assertEquals(listOf(false), h.transcriber.streamWordTimestamps)
        assertEquals(emptyList(), h.state.committed.single().words)
    }

    @Test
    fun fileTranscriptionWithWordTimestampsShowsTheWords() = runTest {
        val h = Harness(
            this,
            factory = FakeTranscriberFactory { it.fileSegments = timedSegments() },
            files = mapOf("/audio/hello.wav" to wavBytes(ShortArray(16_000))),
        )
        h.controller.setWordTimestamps(true)
        assertTrue(h.state.wordTimestamps)
        h.controller.setFilePath("/audio/hello.wav")
        h.controller.transcribeFile()
        advanceUntilIdle()

        assertEquals(listOf(true), h.transcriber.transcribeWordTimestamps)
        val words = h.state.committed.single().words
        assertEquals(listOf(TranscriptWord("Hello", 0, 400, 0.95f), TranscriptWord("there.", 400, 900, 0.3f)), words)
        assertEquals(listOf("0:00.00", "0:00.40"), words.map { it.startLabel })
        assertEquals(listOf(false, true), words.map { it.isLowConfidence })
    }

    @Test
    fun liveDictationWithWordTimestampsShowsTheCommittedWords() = runTest {
        val h = Harness(this, factory = FakeTranscriberFactory { it.wordProbability = { i -> if (i == 1) 0.2f else 0.8f } })
        h.controller.setWordTimestamps(true)
        h.controller.startLive()
        advanceUntilIdle()
        val mic = h.capture!!
        mic.sendMs(100)
        mic.sendMs(150)
        advanceUntilIdle()
        h.controller.stop()
        advanceUntilIdle()

        assertEquals(listOf(true), h.transcriber.streamWordTimestamps)
        assertEquals(
            listOf(TranscriptWord("word1", 0, 100, 0.8f), TranscriptWord("word2", 100, 250, 0.2f)),
            h.state.committed.single().words,
        )
        assertEquals(listOf("0:00.00", "0:00.10"), h.state.committed.single().words.map { it.startLabel })
    }

    @Test
    fun wordTimestampsCannotChangeWhileBusy() = runTest {
        val h = Harness(this)
        h.controller.startLive()
        advanceUntilIdle()
        h.controller.setWordTimestamps(true)
        assertFalse(h.state.wordTimestamps)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun wordTimestampsMapToTheSdkOptions() {
        assertNull(StudioDecoding().toTranscriptionOptions().timestamps)
        assertEquals(TimestampOptions(), StudioDecoding().toTranscriptionOptions(wordTimestamps = true).timestamps)
        val beam = StudioDecoding(beamSearch = true, beamSize = 3).toTranscriptionOptions(wordTimestamps = true)
        assertEquals(WhisperDecoding.BeamSearch(beamSize = 3), beam.decoding, "the decoding choice is kept")
        assertEquals(TimestampOptions(), beam.timestamps)
        assertEquals(StreamingOptions.DEFAULT, studioStreamingOptions(wordTimestamps = false))
        assertEquals(TimestampOptions(), studioStreamingOptions(wordTimestamps = true).transcription.timestamps)
    }

    @Test
    fun wordTimestampFormatIsMinutesSecondsCentiseconds() {
        assertEquals("0:00.00", formatWordTimestamp(0))
        assertEquals("0:00.00", formatWordTimestamp(-5))
        assertEquals("0:03.25", formatWordTimestamp(3_250))
        assertEquals("0:03.25", formatWordTimestamp(3_259), "rounded down")
        assertEquals("1:01.07", formatWordTimestamp(61_070))
        assertEquals("12:01.07", formatWordTimestamp(721_070))
        assertEquals("0:59.99", formatWordTimestamp(59_999))
    }
}
