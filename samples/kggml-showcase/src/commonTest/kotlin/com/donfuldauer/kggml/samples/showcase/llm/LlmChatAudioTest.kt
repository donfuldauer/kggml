package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.llama.LlamaAudio
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import com.donfuldauer.kggml.samples.showcase.whisper.AudioCapture
import com.donfuldauer.kggml.samples.showcase.whisper.CaptureFormat
import com.donfuldauer.kggml.samples.showcase.whisper.FakeAudioCapture
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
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
 * The chat's "Attach audio" (#297) with a fake microphone (`FakeAudioCapture`) and a fake engine that takes audio
 * (`FakeChatModel.supportsAudio`): enabled state, record / stop, the 30 s cap, the clip in the sent messages as
 * `LlamaAudio.Pcm` in the capture's format, removal and errors. The rest of `LlmChatController` is covered by
 * `LlmChatControllerTest`.
 */
@OptIn(ExperimentalCoroutinesApi::class, ExperimentalKggmlApi::class)
class LlmChatAudioTest {
    private class AudioHarness(
        scope: TestScope,
        val factory: FakeChatModelFactory = FakeChatModelFactory(),
        capture: AudioCapture? = null,
    ) {
        val controller = LlmChatController(
            scope = CoroutineScope(StandardTestDispatcher(scope.testScheduler) + Job()),
            factory = factory,
            residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver()),
            ioDispatcher = StandardTestDispatcher(scope.testScheduler),
            audioCapture = capture,
            initialModelPath = "/models/ultravox.gguf",
            timeSource = scope.testScheduler.timeSource,
        )
        val state get() = controller.state.value
        val model get() = factory.opened.last()

        fun say(text: String) {
            controller.setDraft(text)
            controller.send()
        }
    }

    private fun TestScope.audioHarness(
        capture: FakeAudioCapture = FakeAudioCapture(CaptureFormat(48_000, 2)),
    ): Pair<AudioHarness, FakeAudioCapture> {
        val h = AudioHarness(this, FakeChatModelFactory { it.supportsAudio = true }, capture = capture)
        h.controller.loadModel()
        advanceUntilIdle()
        return h to capture
    }

    @Test
    fun attachAudioNeedsAMicrophoneAndAModelThatTakesAudio() = runTest {
        val noAudio = AudioHarness(this, capture = FakeAudioCapture())
        assertTrue(noAudio.state.micAvailable)
        assertFalse(noAudio.state.canRecordAudio, "no model loaded yet")
        noAudio.controller.loadModel()
        advanceUntilIdle()
        assertFalse(noAudio.state.loaded!!.supportsAudio)
        assertFalse(noAudio.state.canRecordAudio, "the projector takes no audio")
        noAudio.controller.startAudioRecording()
        assertFalse(noAudio.state.isRecordingAudio)

        val noMic = AudioHarness(this, FakeChatModelFactory { it.supportsAudio = true })
        noMic.controller.loadModel()
        advanceUntilIdle()
        assertFalse(noMic.state.micAvailable)
        assertFalse(noMic.state.canRecordAudio, "no microphone")

        val (h, _) = audioHarness()
        assertTrue(h.state.loaded!!.supportsAudio)
        assertTrue(h.state.canRecordAudio)
    }

    @Test
    fun recordedClipIsSentAsPcmInTheCaptureFormat() = runTest {
        val (h, capture) = audioHarness()
        h.controller.toggleAudioRecording()
        advanceUntilIdle()
        assertTrue(h.state.isRecordingAudio)
        assertEquals(0L, h.state.recordingMs)
        assertEquals(1, capture.prepareCount)
        assertFalse(h.state.canRecordAudio, "already recording")
        h.controller.setDraft("What is said?")
        assertFalse(h.state.canSend, "the clip is still being recorded")
        capture.sendMs(500, amplitude = 0.5f)
        capture.sendMs(700, amplitude = -0.25f)
        advanceUntilIdle()
        assertEquals(1200L, h.state.recordingMs)

        h.controller.toggleAudioRecording()
        advanceUntilIdle()
        assertFalse(h.state.isRecordingAudio)
        assertEquals("Audio clip (1.2 s)", h.state.audio!!.label)
        assertContains(h.state.status!!, "Recorded Audio clip (1.2 s)")
        assertTrue(h.state.canSend)

        h.controller.send()
        assertNull(h.state.audio, "the clip went with the message")
        advanceUntilIdle()
        val clip = assertIs<LlamaAudio.Pcm>(h.model.calls.single().audio.single())
        assertEquals(48_000, clip.sampleRate)
        assertEquals(2, clip.channels)
        assertEquals(48_000 * 2 * 1200 / 1000, clip.samples.size)
        assertEquals(0.5f, clip.samples.first())
        assertEquals(-0.25f, clip.samples.last())
        val sent = h.state.messages.first()
        assertEquals("What is said?", sent.content)
        assertEquals(listOf<Any>(clip), sent.media)
        assertEquals("Heard 1 clip(s).", h.state.messages.last().content)

        // Later turns resend the conversation with the earlier clip; the new message carries none.
        h.say("Thanks")
        advanceUntilIdle()
        assertEquals(1, h.model.calls.last().audio.size)
        assertEquals("Echo: Thanks", h.state.messages.last().content)
    }

    @Test
    fun recordingStopsByItselfAtThirtySeconds() = runTest {
        val (h, capture) = audioHarness(FakeAudioCapture(CaptureFormat(16_000, 1)))
        h.controller.startAudioRecording()
        advanceUntilIdle()
        repeat(LlmChatController.MAX_AUDIO_CLIP_SECONDS + 2) { capture.sendMs(1000) }
        advanceUntilIdle()
        assertFalse(h.state.isRecordingAudio, "stopped without a tap")
        val audio = h.state.audio!!
        assertEquals(30_000L, audio.durationMs)
        assertEquals(16_000 * 30, audio.clip.samples.size)
        assertEquals("Audio clip (30.0 s)", audio.label)
    }

    @Test
    fun aClipAloneCanBeSentAndAnAttachedClipCanBeRemoved() = runTest {
        val (h, capture) = audioHarness()
        h.controller.startAudioRecording()
        advanceUntilIdle()
        capture.sendMs(300)
        advanceUntilIdle()
        h.controller.stopAudioRecording()
        advanceUntilIdle()
        assertNotNull(h.state.audio)
        h.controller.clearAudio()
        assertNull(h.state.audio)
        assertFalse(h.state.canSend, "nothing to send")
        h.say("text only")
        advanceUntilIdle()
        assertTrue(h.model.calls.single().audio.isEmpty())

        h.controller.startAudioRecording()
        advanceUntilIdle()
        capture.sendMs(300)
        advanceUntilIdle()
        h.controller.stopAudioRecording()
        advanceUntilIdle()
        assertTrue(h.state.canSend, "a clip without text is a message")
        h.controller.send()
        advanceUntilIdle()
        assertEquals("", h.model.calls.last().lastUserText)
        assertEquals(1, h.model.calls.last().lastUserAudio.size)
    }

    @Test
    fun microphoneFailuresAndEmptyRecordingsAreReported() = runTest {
        val (h, capture) = audioHarness(FakeAudioCapture().apply { prepareFailure = IllegalStateException("permission denied") })
        h.controller.startAudioRecording()
        advanceUntilIdle()
        assertFalse(h.state.isRecordingAudio)
        assertEquals("Microphone unavailable: IllegalStateException: permission denied", h.state.error)
        assertNull(h.state.audio)

        capture.prepareFailure = null
        h.controller.startAudioRecording()
        advanceUntilIdle()
        assertNull(h.state.error, "a new recording clears the error")
        capture.finish()
        advanceUntilIdle()
        assertFalse(h.state.isRecordingAudio)
        assertEquals("No audio was recorded", h.state.error)
        assertNull(h.state.audio)
    }

    @Test
    fun aClipSentToAModelWithoutAudioFailsInBand() = runTest {
        val capture = FakeAudioCapture()
        val factory = FakeChatModelFactory { it.supportsAudio = true }
        val h = AudioHarness(this, factory, capture = capture)
        h.controller.loadModel()
        advanceUntilIdle()
        h.controller.startAudioRecording()
        advanceUntilIdle()
        capture.sendMs(200)
        advanceUntilIdle()
        h.controller.stopAudioRecording()
        advanceUntilIdle()
        // An engine that rejects the clip reports it in-band (InvalidInputException), shown like any chat error.
        h.model.supportsAudio = false
        h.controller.send()
        advanceUntilIdle()
        assertContains(h.state.error!!, "the projector takes no audio")
    }

    @Test
    fun answeredClipsAreNotResentToAModelWithoutAudio() = runTest {
        val capture = FakeAudioCapture()
        val factory = FakeChatModelFactory { it.supportsAudio = it.spec.modelPath == "/models/ultravox.gguf" }
        val h = AudioHarness(this, factory, capture = capture)
        h.controller.loadModel()
        advanceUntilIdle()
        for (question in listOf("What is said?", "")) {
            h.controller.startAudioRecording()
            advanceUntilIdle()
            capture.sendMs(200)
            advanceUntilIdle()
            h.controller.stopAudioRecording()
            advanceUntilIdle()
            h.say(question)
            advanceUntilIdle()
            assertEquals("Heard 1 clip(s).", h.state.messages.last().content)
        }

        h.controller.useModel("/models/text.gguf")
        h.say("Thanks")
        advanceUntilIdle()
        assertNull(h.state.error)
        assertEquals("Echo: Thanks", h.state.messages.last().content)
        val sent = h.model.calls.single()
        assertTrue(sent.audio.isEmpty())
        // The turns stay, so user and assistant still alternate; a turn that was only a clip says so.
        assertEquals(
            listOf("What is said?", "Heard 1 clip(s).", "(audio clip)", "Heard 1 clip(s).", "Thanks"),
            sent.messages.map { it.content }.takeLast(5),
        )
        h.controller.showRenderedPrompt()
        advanceUntilIdle()
        assertTrue(h.model.formatCalls.single().audio.isEmpty())

        // The conversation on screen keeps the clips: a model that takes audio hears them again.
        h.controller.useModel("/models/ultravox.gguf")
        h.say("And now?")
        advanceUntilIdle()
        assertEquals(2, h.model.calls.single().audio.size)
    }

    @Test
    fun closingStopsARunningRecording() = runTest {
        val (h, capture) = audioHarness()
        h.controller.startAudioRecording()
        advanceUntilIdle()
        capture.sendMs(100)
        advanceUntilIdle()
        h.controller.close()
        advanceUntilIdle()
        assertFalse(h.state.isRecordingAudio)
        assertNull(h.state.audio)
    }
}
