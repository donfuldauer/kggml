package com.donfuldauer.kggml.samples.showcase.speech

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.core.MemoryPressureLevel
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.samples.showcase.llm.FakeChatModelFactory
import com.donfuldauer.kggml.samples.showcase.llm.LlmChatController
import com.donfuldauer.kggml.samples.showcase.models.ModelChoice
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import com.donfuldauer.kggml.samples.showcase.whisper.AudioGate
import com.donfuldauer.kggml.samples.showcase.whisper.CaptureFormat
import com.donfuldauer.kggml.samples.showcase.whisper.FakeAudioCapture
import com.donfuldauer.kggml.samples.showcase.whisper.FakeTranscriberFactory
import com.donfuldauer.kggml.samples.showcase.whisper.WhisperStudioController
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/** "Speak" and the voice conversation (#414) with fakes for the microphone, the three engines and the speaker. */
@OptIn(ExperimentalCoroutinesApi::class, ExperimentalKggmlApi::class)
class SpeechControllerTest {
    private class Harness(
        scope: TestScope,
        val voices: FakeSpeechVoiceFactory = FakeSpeechVoiceFactory(),
        val playback: FakeAudioPlayback = FakeAudioPlayback(),
        val chats: FakeChatModelFactory = FakeChatModelFactory(),
        heard: String? = "What is Kggml?",
        fallbackFailure: Throwable? = null,
    ) {
        private val dispatcher = StandardTestDispatcher(scope.testScheduler)
        val gate = AudioGate()
        val residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver())
        val microphone = FakeAudioCapture(CaptureFormat(48_000, 2))
        val transcribers = FakeTranscriberFactory { transcriber ->
            transcriber.fallbackFailure = fallbackFailure
            transcriber.fileSegments = listOfNotNull(heard?.let { TranscriptionEvent.CommittedSegment(0, " $it", 0, 1_000) })
        }
        val chat = LlmChatController(
            scope = CoroutineScope(dispatcher + Job()),
            factory = chats,
            residents = residents,
            ioDispatcher = dispatcher,
            audioCapture = microphone,
            initialModelPath = "/m/llm.gguf",
            audioGate = gate,
        )
        val controller = SpeechController(
            scope = CoroutineScope(dispatcher + Job()),
            factory = voices,
            playback = playback,
            chat = chat,
            transcriberFactory = transcribers,
            residents = residents,
            ioDispatcher = dispatcher,
            audioCapture = microphone,
            audioGate = gate,
        ).apply {
            useModel("/m/kokoro.gguf", "/m/mmproj-kokoro.gguf")
            setTranscriberPath("/m/ggml-tiny.bin")
        }
        val state get() = controller.state.value
        val voice get() = voices.opened.last()
    }

    @Test
    fun speaksAnAnswerAndKeepsTheVoiceLoaded() = runTest {
        val h = Harness(this)
        h.controller.speak(1, "one two three")
        assertEquals(SpeechStage.LOADING_VOICE, h.state.stage)
        advanceUntilIdle()
        assertEquals(SpeechStage.IDLE, h.state.stage)
        assertNull(h.state.speakingMessage)
        assertEquals(listOf(3 * FakeSpeechVoice.CHUNK), h.playback.played)
        assertContains(h.state.status.orEmpty(), "Spoke 1.5 s")
        assertEquals(listOf<Pair<String, String?>>("one two three" to "alba"), h.voice.spoken)
        assertEquals("/m/mmproj-kokoro.gguf", h.voice.projectorPath)

        h.controller.stepVoice(-1)
        assertEquals("cleo", h.state.voice)
        h.controller.stepVoice(2)
        assertEquals("bob", h.state.voice)
        h.controller.speak(3, "again")
        advanceUntilIdle()
        assertEquals("again" to "bob", h.voice.spoken.last())
        assertEquals(1, h.voices.opened.size)
    }

    @Test
    fun stopEndsTheSpeechAndNothingElseStartsMeanwhile() = runTest {
        val h = Harness(this, playback = FakeAudioPlayback(hold = true))
        h.controller.speak(1, "one two")
        advanceUntilIdle()
        assertEquals(SpeechStage.SPEAKING, h.state.stage)
        assertEquals(SpokenMessage(conversation = 0, index = 1), h.state.speakingMessage)
        h.controller.speak(3, "other")
        h.controller.talk()
        advanceUntilIdle()
        assertEquals(1, h.playback.played.size)
        assertEquals(SpokenMessage(conversation = 0, index = 1), h.state.speakingMessage)

        h.controller.stop()
        advanceUntilIdle()
        assertEquals(SpeechStage.IDLE, h.state.stage)
        assertEquals("Stopped", h.state.status)
        assertFalse(h.voice.closed, "a stopped voice stays loaded")
    }

    @Test
    fun aQuestionIsNotTranscribedOnTheGpuAfterTheCpuReloadFailed() = runTest {
        val h = Harness(this, fallbackFailure = IllegalStateException("no memory"))
        h.controller.talk()
        h.microphone.sendMs(200)
        advanceUntilIdle()
        h.controller.talk()
        advanceUntilIdle()
        val transcriber = h.transcribers.opened.single()
        assertEquals(emptyList(), transcriber.fallbackAtInference, "#554: the model is still on the GPU")
        assertTrue("no memory" in h.state.error.orEmpty(), "${h.state.error}")
        assertTrue(transcriber.closed)
        assertEquals(1, transcriber.fallbackCloses)
        assertEquals(SpeechStage.IDLE, h.state.stage)
    }

    @Test
    fun aVoiceTurnListensTranscribesAnswersAndSpeaks() = runTest {
        val h = Harness(this)
        h.chat.setDraft("half a message")
        h.controller.talk()
        repeat(5) { h.microphone.sendMs(200) }
        advanceUntilIdle()
        assertEquals(SpeechStage.LISTENING, h.state.stage)
        assertEquals(1_000, h.state.recordingMs)

        h.controller.talk() // ends the question
        advanceUntilIdle()
        val transcriber = h.transcribers.opened.single()
        assertEquals("/m/ggml-tiny.bin", transcriber.modelPath)
        assertEquals(1_000, transcriber.transcribedFiles.single().durationMs)
        assertTrue(transcriber.awaitedClose, "the speech-to-text model is released before the chat answers")
        assertEquals(1 to 1, transcriber.fallbackInstalls to transcriber.fallbackCloses, "no GPU work in the background")
        assertEquals(listOf(true), transcriber.fallbackAtInference, "#551: installed before the question is transcribed")
        assertEquals(listOf("What is Kggml?", "Echo: What is Kggml?"), h.chat.state.value.messages.map { it.content })
        assertEquals("Echo: What is Kggml?", h.voice.spoken.single().first)
        assertEquals("half a message", h.chat.state.value.draft)
        assertEquals(SpeechStage.IDLE, h.state.stage)
        assertNull(h.state.error)
    }

    @Test
    fun aQuestionEndsByItselfAtTheCap() = runTest {
        val h = Harness(this)
        h.controller.talk()
        repeat(VoiceTurn.MAX_QUESTION_SECONDS + 5) { h.microphone.sendMs(1_000) }
        advanceUntilIdle()
        val audio = h.transcribers.opened.single().transcribedFiles.single()
        assertEquals(VoiceTurn.MAX_QUESTION_SECONDS * 1_000L, audio.durationMs)
        assertEquals(1, h.playback.played.size)
    }

    @Test
    fun silenceAsksTheChatNothing() = runTest {
        for (heard in listOf(null, "[BLANK_AUDIO]")) {
            val h = Harness(this, heard = heard)
            h.controller.talk()
            h.microphone.sendMs(500)
            advanceUntilIdle()
            h.controller.talk()
            advanceUntilIdle()
            assertEquals("Heard nothing", h.state.status)
            assertTrue(h.chat.state.value.messages.isEmpty())
            assertTrue(h.voices.opened.isEmpty())
        }
    }

    @Test
    fun stopWhileAnsweringCancelsTheChatReply() = runTest {
        val h = Harness(this, chats = FakeChatModelFactory { it.tokenGate = Channel(Channel.UNLIMITED) })
        h.controller.talk()
        h.microphone.sendMs(500)
        h.microphone.finish()
        advanceUntilIdle()
        assertEquals(SpeechStage.ANSWERING, h.state.stage)
        assertTrue(h.chat.state.value.isBusy)
        h.controller.stop()
        advanceUntilIdle()
        assertFalse(h.chat.state.value.isBusy)
        assertEquals("Stopped", h.state.status)
        assertTrue(h.playback.played.isEmpty())
    }

    @Test
    fun aQuestionIsNotSentToAnotherConversation() = runTest {
        val h = Harness(this)
        h.controller.talk()
        h.microphone.sendMs(500)
        advanceUntilIdle()
        h.chat.clearConversation()
        h.controller.talk()
        advanceUntilIdle()
        assertContains(h.state.error.orEmpty(), "the conversation changed")
        assertTrue(h.chat.state.value.messages.isEmpty())
        assertEquals("What is Kggml?", h.chat.state.value.draft)
    }

    @Test
    fun aChatReplyCancelledBeforeItStartedLeavesTheChatIdle() = runTest {
        val h = Harness(this)
        assertTrue(h.chat.ask("Hello"))
        h.chat.cancel()
        advanceUntilIdle()
        assertFalse(h.chat.state.value.isBusy)
        assertTrue(h.chat.ask("Hello again"))
        advanceUntilIdle()
        assertEquals("Echo: Hello again", h.chat.state.value.messages.last().content)
    }

    @Test
    fun withoutAChatModelTheQuestionStaysInTheMessageField() = runTest {
        val h = Harness(this)
        h.chat.setModelPath("")
        h.controller.talk()
        h.microphone.sendMs(500)
        h.microphone.finish()
        advanceUntilIdle()
        assertContains(h.state.error.orEmpty(), "choose a chat model")
        assertEquals("What is Kggml?", h.chat.state.value.draft)
    }

    @Test
    fun aVoiceQuestionLeavesTheMessageBeingWrittenAlone() = runTest {
        val h = Harness(this, chats = FakeChatModelFactory { it.supportsAudio = true })
        h.chat.loadModel()
        advanceUntilIdle()
        h.chat.startAudioRecording()
        advanceUntilIdle()
        h.microphone.sendMs(500)
        advanceUntilIdle()
        // One microphone, one audio session: neither Talk nor Speak while the chat records.
        h.controller.talk()
        h.controller.speak(1, "hello")
        assertEquals(SpeechStage.IDLE, h.state.stage)
        h.chat.stopAudioRecording()
        advanceUntilIdle()
        val clip = assertNotNull(h.chat.state.value.audio)
        h.chat.setDraft("half a message")

        h.controller.talk()
        assertFalse(h.chat.state.value.canRecordAudio, "the voice turn has the microphone")
        advanceUntilIdle()
        h.microphone.sendMs(500)
        advanceUntilIdle()
        h.controller.talk()
        advanceUntilIdle()
        assertNull(h.state.error)
        assertTrue(h.chat.state.value.messages.first().media.isEmpty())
        assertEquals(clip, h.chat.state.value.audio)
        assertEquals("half a message", h.chat.state.value.draft)
        assertTrue(h.chat.state.value.canRecordAudio)

        h.chat.setModelPath("") // a refused question is added below the message
        h.controller.talk()
        advanceUntilIdle()
        h.microphone.sendMs(500)
        advanceUntilIdle()
        h.controller.talk()
        advanceUntilIdle()
        assertContains(h.state.error.orEmpty(), "choose a chat model")
        assertEquals("half a message\nWhat is Kggml?", h.chat.state.value.draft)
        assertEquals(clip, h.chat.state.value.audio)
    }

    @Test
    fun dictationAndSpeechNeverShareTheAudio() = runTest {
        val h = Harness(this, playback = FakeAudioPlayback(hold = true))
        val dispatcher = StandardTestDispatcher(testScheduler)
        val studio = WhisperStudioController(
            scope = CoroutineScope(dispatcher + Job()),
            factory = FakeTranscriberFactory(),
            capture = FakeAudioCapture(),
            readFile = { ByteArray(0) },
            ioDispatcher = dispatcher,
            initialModelPath = "/m/ggml-tiny.bin",
            audioGate = h.gate,
        )
        h.controller.speak(1, "hello")
        advanceUntilIdle()
        studio.startLive()
        assertFalse(studio.state.value.isBusy)
        assertContains(studio.state.value.error.orEmpty(), "the chat's voice")

        h.controller.stop()
        advanceUntilIdle()
        studio.startLive()
        studio.cancel() // before the work has started: the audio is given back all the same
        advanceUntilIdle()
        assertFalse(studio.state.value.isBusy)
        studio.startLive()
        advanceUntilIdle()
        assertTrue(studio.state.value.isBusy)
        assertNull(studio.state.value.error)
        h.controller.speak(1, "hello")
        h.controller.talk()
        assertEquals(SpeechStage.IDLE, h.state.stage)
        assertContains(h.state.error.orEmpty(), "the Whisper Studio")

        studio.cancel()
        advanceUntilIdle()
        h.controller.speak(1, "hello")
        advanceUntilIdle()
        assertEquals(SpeechStage.SPEAKING, h.state.stage)
        assertNull(h.state.error)
    }

    @Test
    fun stopRightAfterTheStartLeavesNothingBusy() = runTest {
        val h = Harness(this)
        for (start in listOf({ h.controller.speak(1, "hello") }, { h.controller.talk() })) {
            start()
            h.controller.stop()
            advanceUntilIdle()
            assertEquals(SpeechStage.IDLE, h.state.stage)
            assertFalse(h.chat.state.value.voiceActive)
        }
        h.controller.speak(1, "hello")
        advanceUntilIdle()
        assertEquals(1, h.playback.played.size)
    }

    @Test
    fun failuresAreShownAndTheNextSpeechWorks() = runTest {
        val h = Harness(this, voices = FakeSpeechVoiceFactory(failure = ModelLoadException("not a speech model")))
        h.controller.speak(1, "hello")
        advanceUntilIdle()
        assertContains(h.state.error.orEmpty(), "not a speech model")

        h.voices.failure = null
        h.playback.failure = IllegalStateException("no audio output")
        h.controller.speak(1, "hello")
        advanceUntilIdle()
        assertContains(h.state.error.orEmpty(), "no audio output")

        h.playback.failure = null
        h.voice.failure = InvalidInputException("no sounds for this text")
        h.controller.speak(1, "hello")
        advanceUntilIdle()
        assertContains(h.state.error.orEmpty(), "no sounds for this text")

        h.voice.failure = null
        h.controller.speak(1, "hello")
        advanceUntilIdle()
        assertNull(h.state.error)

        h.microphone.prepareFailure = IllegalStateException("microphone denied")
        h.controller.talk()
        advanceUntilIdle()
        assertContains(h.state.error.orEmpty(), "microphone denied")
        assertEquals(SpeechStage.IDLE, h.state.stage)
    }

    @Test
    fun anotherModelReplacesTheLoadedVoice() = runTest {
        val h = Harness(this)
        h.controller.speak(1, "hello")
        advanceUntilIdle()
        h.controller.useModel("/m/pocket-tts.gguf", "/m/mmproj-pocket-tts.gguf")
        assertNull(h.state.voice)
        assertTrue(h.state.voices.isEmpty())
        h.controller.speak(1, "hello")
        advanceUntilIdle()
        assertTrue(h.voices.opened.first().closed)
        assertEquals("/m/pocket-tts.gguf", h.voice.modelPath)
        assertEquals(1, h.residents.state.value.entries.size)
    }

    @Test
    fun anEvictedVoiceIsFreedBeforeTheNextLoad() = runTest {
        val h = Harness(this)
        h.controller.speak(1, "one")
        advanceUntilIdle()
        val evicted = h.voice
        val _ = h.residents.evict(MemoryPressureLevel.CRITICAL)
        assertTrue(evicted.closed)
        assertFalse(evicted.awaitedClose)
        h.controller.speak(1, "one")
        advanceUntilIdle()
        assertEquals(2, h.voices.opened.size)
        assertTrue(evicted.awaitedClose)
    }

    @Test
    fun theVoicesOfAReplacedModelAreNotShown() = runTest {
        lateinit var h: Harness
        // The Model Manager selects another model while the first one loads.
        h = Harness(this, voices = FakeSpeechVoiceFactory { h.controller.useModel("/m/pocket.gguf", "/m/mmproj-pocket.gguf") })
        h.controller.speak(1, "one")
        advanceUntilIdle()
        assertEquals(1, h.playback.played.size)
        assertEquals("/m/pocket.gguf", h.state.modelPath)
        assertTrue(h.state.voices.isEmpty())
        assertNull(h.state.voice)
    }

    @Test
    fun closeWhileSpeakingReleasesTheVoice() = runTest {
        val h = Harness(this, playback = FakeAudioPlayback(hold = true))
        h.controller.speak(1, "hello")
        advanceUntilIdle()
        h.controller.close()
        advanceUntilIdle()
        assertTrue(h.voice.closed)
        assertTrue(h.residents.state.value.entries.isEmpty())
        h.controller.speak(1, "hello")
        advanceUntilIdle()
        assertEquals(1, h.voices.opened.size)
    }

    @Test
    fun downloadedModelsFillOnlyEmptyPaths() = runTest {
        val h = Harness(this)
        val voice = ModelChoice("kokoro", "Kokoro", "", "/d/kokoro.gguf", projectorPath = "/d/mmproj-kokoro.gguf")
        val whisper = ModelChoice("tiny", "Tiny", "", "/d/tiny.bin")
        h.controller.offerInstalled(voice, whisper)
        assertEquals("/m/kokoro.gguf", h.state.modelPath)
        assertEquals("/m/ggml-tiny.bin", h.state.transcriberPath)

        h.controller.useModel("", null)
        h.controller.setTranscriberPath("")
        assertFalse(h.state.canSpeak)
        h.controller.offerInstalled(voice.copy(projectorPath = null), null)
        assertEquals("", h.state.modelPath, "a model without its projector cannot speak")
        h.controller.offerInstalled(voice, whisper)
        assertEquals("/d/mmproj-kokoro.gguf", h.state.projectorPath)
        assertEquals("/d/tiny.bin", h.state.transcriberPath)
        assertTrue(h.state.canTalk)
    }
}
