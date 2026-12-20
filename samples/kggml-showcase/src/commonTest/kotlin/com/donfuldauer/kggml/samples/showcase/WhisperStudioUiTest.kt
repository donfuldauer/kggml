package com.donfuldauer.kggml.samples.showcase

import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.assert
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertIsNotSelected
import androidx.compose.ui.test.assertIsOff
import androidx.compose.ui.test.assertIsOn
import androidx.compose.ui.test.assertIsSelected
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextReplacement
import androidx.compose.ui.test.v2.runComposeUiTest
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionWord
import com.donfuldauer.kggml.samples.showcase.models.CatalogModel
import com.donfuldauer.kggml.samples.showcase.models.CatalogSource
import com.donfuldauer.kggml.samples.showcase.models.FakeModelStore
import com.donfuldauer.kggml.samples.showcase.models.ModelKind
import com.donfuldauer.kggml.samples.showcase.whisper.FakeAudioCapture
import com.donfuldauer.kggml.samples.showcase.whisper.FakeTranscriberFactory
import com.donfuldauer.kggml.samples.showcase.whisper.STUDIO_BACKENDS
import com.donfuldauer.kggml.samples.showcase.whisper.StudioActivity
import com.donfuldauer.kggml.samples.showcase.whisper.StudioDecoding
import com.donfuldauer.kggml.samples.showcase.whisper.WhisperStudioContent
import com.donfuldauer.kggml.samples.showcase.whisper.WhisperStudioState
import com.donfuldauer.kggml.samples.showcase.whisper.WhisperStudioTags
import com.donfuldauer.kggml.samples.showcase.whisper.wavBytes
import com.donfuldauer.kggml.whisper.SileroVadOptions
import com.donfuldauer.kggml.whisper.streaming.VadDetector
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.coroutines.Dispatchers

/**
 * Compose UI tests of the Live Whisper Dictation & Audio Studio, driven by a deterministic microphone and
 * transcriber (see `WhisperFakes.kt`): stream start/stop/cancel controls, the backend switcher, partial vs.
 * committed rendering, file transcription, and error states.
 */
@OptIn(ExperimentalTestApi::class)
class WhisperStudioUiTest : UiTestBase() {
    private val mic = FakeAudioCapture()

    private companion object {
        const val SILERO_FILE = "ggml-silero-v6.2.0.bin"
    }

    private fun ComposeUiTest.openStudio(
        factory: FakeTranscriberFactory = FakeTranscriberFactory(),
        files: Map<String, ByteArray> = emptyMap(),
        modelPath: String = "/models/ggml-tiny.en.bin",
        backgroundStressSupported: Boolean = false,
        /** The Model Manager's store and catalog (the app's default model folder when `null`). */
        models: ModelManagerEnvironment? = null,
    ) {
        val environment = WhisperStudioEnvironment(
            transcriberFactory = factory,
            audioCapture = mic,
            readFile = { files.getValue(it) },
            initialModelPath = modelPath,
            backgroundStressSupported = backgroundStressSupported,
        )
        setContent {
            if (models == null) {
                ShowcaseApp(
                    inspector = { fakeSnapshot() },
                    ioDispatcher = Dispatchers.Unconfined,
                    initialDestination = ShowcaseDestination.WHISPER_STUDIO,
                    whisperEnvironment = environment,
                )
            } else {
                ShowcaseApp(
                    inspector = { fakeSnapshot() },
                    ioDispatcher = Dispatchers.Unconfined,
                    initialDestination = ShowcaseDestination.WHISPER_STUDIO,
                    whisperEnvironment = environment,
                    modelEnvironment = models,
                )
            }
        }
        onNodeWithTag(ShowcaseDestination.WHISPER_STUDIO.navTag).assertIsSelected()
        onNodeWithTag(ShowcaseDestination.WHISPER_STUDIO.screenTag).assertIsDisplayed()
    }

    private fun ComposeUiTest.waitForTag(tag: String) =
        waitUntil(timeoutMillis = 5_000) { onAllNodes(hasTestTag(tag)).fetchSemanticsNodes().isNotEmpty() }

    private fun ComposeUiTest.waitForText(tag: String, text: String) = waitUntil(timeoutMillis = 5_000) {
        onAllNodes(hasTestTag(tag) and hasText(text, substring = true)).fetchSemanticsNodes().isNotEmpty()
    }

    @Test
    fun navigatingToTheStudioShowsItsControls() = runComposeUiTest {
        setContent { ShowcaseApp(inspector = { fakeSnapshot() }, ioDispatcher = Dispatchers.Unconfined) }
        onNodeWithTag(ShowcaseDestination.WHISPER_STUDIO.navTag).performClick()
        onNodeWithTag(ShowcaseDestination.WHISPER_STUDIO.screenTag).assertIsDisplayed()
        onNodeWithTag(WhisperStudioTags.MODEL_PATH).assertExists()
        onNodeWithTag(WhisperStudioTags.START).assertExists()
        onNodeWithTag(WhisperStudioTags.WAVEFORM).assertExists()
        STUDIO_BACKENDS.forEach { onNodeWithTag(WhisperStudioTags.backendChip(it)).assertExists() }
    }

    @Test
    fun liveStreamingRendersPartialThenCommittedSegments() = runComposeUiTest {
        openStudio()
        onNodeWithTag(WhisperStudioTags.STOP).assertIsNotEnabled()
        onNodeWithTag(WhisperStudioTags.START).performScrollTo().assertIsEnabled().performClick()
        waitForText(WhisperStudioTags.ACTIVITY, "Listening")
        onNodeWithTag(WhisperStudioTags.ACTIVITY).assertTextContains("48000 Hz", substring = true)
        onNodeWithTag(WhisperStudioTags.START).assertIsNotEnabled()
        onNodeWithTag(WhisperStudioTags.STOP).assertIsEnabled()
        onNodeWithTag(WhisperStudioTags.backendChip(ComputeBackend.CPU_ONLY)).assertIsNotEnabled()
        onNodeWithTag(WhisperStudioTags.ACTIVE_BACKEND).assertTextContains("Active: Metal", substring = true)

        mic.sendMs(100)
        mic.sendMs(100)
        waitForTag(WhisperStudioTags.PARTIAL)
        waitForText(WhisperStudioTags.PARTIAL, "word1 word2")
        onNodeWithTag(WhisperStudioTags.PARTIAL).assertTextContains("lag 0 ms", substring = true)
        onNodeWithTag("committed-0").assertDoesNotExist()

        onNodeWithTag(WhisperStudioTags.STOP).performScrollTo().performClick()
        waitForTag("committed-0")
        onNodeWithTag("committed-0").assertTextContains("word1 word2.")
        onNodeWithTag("committed-0").assertTextContains("0:00.0 → 0:00.2")
        onNodeWithTag(WhisperStudioTags.PARTIAL).assertDoesNotExist()
        waitForText(WhisperStudioTags.ACTIVITY, "Idle")
        onNodeWithTag(WhisperStudioTags.STATUS).assertTextContains("Completed: 1 segment(s)", substring = true)
        onNodeWithTag(WhisperStudioTags.START).assertIsEnabled()
    }

    @Test
    fun cancelStopsTheStreamWithoutCommitting() = runComposeUiTest {
        openStudio()
        onNodeWithTag(WhisperStudioTags.START).performScrollTo().performClick()
        waitForText(WhisperStudioTags.ACTIVITY, "Listening")
        mic.sendMs(100)
        waitForTag(WhisperStudioTags.PARTIAL)
        onNodeWithTag(WhisperStudioTags.CANCEL).performScrollTo().assertIsEnabled().performClick()
        waitForText(WhisperStudioTags.ACTIVITY, "Idle")
        onNodeWithTag(WhisperStudioTags.STATUS).assertTextContains("Cancelled")
        onNodeWithTag(WhisperStudioTags.PARTIAL).assertDoesNotExist()
        onNodeWithTag("committed-0").assertDoesNotExist()
    }

    @Test
    fun backendSwitcherReloadsTheModelOnTheChosenBackend() = runComposeUiTest {
        val factory = FakeTranscriberFactory()
        openStudio(factory = factory)
        onNodeWithTag(WhisperStudioTags.ACTIVE_BACKEND).assertTextContains("Model not loaded")
        onNodeWithTag(WhisperStudioTags.backendChip(ComputeBackend.AUTO)).assertIsSelected()

        onNodeWithTag(WhisperStudioTags.backendChip(ComputeBackend.CPU_ONLY)).performScrollTo().performClick()
        onNodeWithTag(WhisperStudioTags.backendChip(ComputeBackend.CPU_ONLY)).assertIsSelected()
        onNodeWithTag(WhisperStudioTags.backendChip(ComputeBackend.AUTO)).assertIsNotSelected()
        onNodeWithTag(WhisperStudioTags.START).performScrollTo().performClick()
        waitForText(WhisperStudioTags.ACTIVE_BACKEND, "Active: CPU (use_gpu=false)")
        assertEquals(BackendConfig.CPU, factory.opened.single().config)
        onNodeWithTag(WhisperStudioTags.STOP).performScrollTo().performClick()
        waitForText(WhisperStudioTags.ACTIVITY, "Idle")

        // An idle loaded model is reloaded right away on the newly selected backend.
        onNodeWithTag(WhisperStudioTags.backendChip(ComputeBackend.GPU_METAL)).performScrollTo().performClick()
        waitForText(WhisperStudioTags.ACTIVE_BACKEND, "Active: Metal on Fake GPU (use_gpu=true)")
        assertEquals(listOf(BackendConfig(backend = ComputeBackend.GPU_METAL)), factory.opened.single().reinitialized)
    }

    @Test
    fun streamChunkPickerOffersTheLoadedModelsSizesAndReloadsWithTheChosenOne() = runComposeUiTest {
        // #506: Nemotron 3.5 ASR streaming offers four chunk sizes (TranscribeEngineOptions.streamChunkMs).
        val factory = FakeTranscriberFactory(streamChunkSizesMs = listOf(1120, 560, 320, 80))
        openStudio(factory = factory, modelPath = "/models/nemotron-3.5-asr-streaming-0.6b-Q4_K_M.gguf")
        onNodeWithTag(WhisperStudioTags.STREAM_CHUNK).assertDoesNotExist()
        onNodeWithTag(WhisperStudioTags.START).performScrollTo().performClick()
        waitForText(WhisperStudioTags.ACTIVITY, "Listening")
        onNodeWithTag(WhisperStudioTags.streamChunkChip(null)).performScrollTo().assertIsSelected().assertIsNotEnabled()
        onNodeWithTag(WhisperStudioTags.streamChunkChip(null)).assertTextContains("1120 ms (default)")
        onNodeWithTag(WhisperStudioTags.STOP).performScrollTo().performClick()
        waitForText(WhisperStudioTags.ACTIVITY, "Idle")

        onNodeWithTag(WhisperStudioTags.streamChunkChip(320)).performScrollTo().assertIsNotSelected().performClick()
        waitUntil(timeoutMillis = 5_000) { factory.opened.size == 2 }
        waitForText(WhisperStudioTags.ACTIVITY, "Idle")
        onNodeWithTag(WhisperStudioTags.streamChunkChip(320)).assertIsSelected()
        onNodeWithTag(WhisperStudioTags.streamChunkChip(null)).assertIsNotSelected()
        assertEquals(listOf(null, 320), factory.opened.map { it.streamChunkMs })
        listOf(560, 80).forEach { onNodeWithTag(WhisperStudioTags.streamChunkChip(it)).assertExists() }
    }

    @Test
    fun aModelWithoutChunkSizesShowsNoPicker() = runComposeUiTest {
        openStudio()
        onNodeWithTag(WhisperStudioTags.START).performScrollTo().performClick()
        waitForText(WhisperStudioTags.ACTIVITY, "Listening")
        onNodeWithTag(WhisperStudioTags.STREAM_CHUNK).assertDoesNotExist()
    }

    @Test
    fun streamErrorIsRendered() = runComposeUiTest {
        openStudio(factory = FakeTranscriberFactory { it.streamError = InferenceCancelledException("app entered background") })
        onNodeWithTag(WhisperStudioTags.START).performScrollTo().performClick()
        waitForText(WhisperStudioTags.ACTIVITY, "Listening")
        mic.sendMs(100)
        waitForTag(WhisperStudioTags.ERROR)
        onNodeWithTag(WhisperStudioTags.ERROR).assertTextContains("app entered background", substring = true)
    }

    @Test
    fun modelLoadErrorIsRendered() = runComposeUiTest {
        openStudio(factory = FakeTranscriberFactory(failure = ModelLoadException("not a whisper model")))
        onNodeWithTag(WhisperStudioTags.START).performScrollTo().performClick()
        waitForTag(WhisperStudioTags.ERROR)
        onNodeWithTag(WhisperStudioTags.ERROR).assertTextContains("ModelLoadException: not a whisper model")
        waitForText(WhisperStudioTags.ACTIVITY, "Idle")
    }

    @Test
    fun startIsDisabledWithoutAModelPath() = runComposeUiTest {
        openStudio(modelPath = "")
        onNodeWithTag(WhisperStudioTags.START).assertIsNotEnabled()
        onNodeWithTag(WhisperStudioTags.MODEL_PATH).performTextReplacement("/models/ggml-base.bin")
        onNodeWithTag(WhisperStudioTags.START).assertIsEnabled()
    }

    @Test
    fun fileTranscriptionRendersTimestampedSegments() = runComposeUiTest {
        val factory = FakeTranscriberFactory {
            it.fileSegments = listOf(
                TranscriptionEvent.CommittedSegment(0, " First sentence.", 0, 1_200),
                TranscriptionEvent.CommittedSegment(1, " Second sentence.", 1_200, 2_000),
            )
        }
        openStudio(factory = factory, files = mapOf("/audio/clip.wav" to wavBytes(ShortArray(32_000))))
        onNodeWithTag(WhisperStudioTags.TRANSCRIBE_FILE).performScrollTo().assertIsNotEnabled()
        onNodeWithTag(WhisperStudioTags.FILE_PATH).performScrollTo().performTextReplacement("/audio/clip.wav")
        onNodeWithTag(WhisperStudioTags.TRANSCRIBE_FILE).performScrollTo().assertIsEnabled().performClick()
        waitForTag("committed-1")
        onNodeWithTag("committed-0").assertTextContains("First sentence.")
        onNodeWithTag("committed-1").assertTextContains("0:01.2 → 0:02.0")
        onNodeWithTag(WhisperStudioTags.STATUS).assertTextContains("Transcribed 2.0 s in ", substring = true)
        assertEquals(32_000, factory.opened.single().transcribedFiles.single().sampleCount)
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun wordTimestampsListEachWordWithItsStartTime() = runComposeUiTest {
        val factory = FakeTranscriberFactory {
            it.fileSegments = listOf(
                TranscriptionEvent.CommittedSegment(
                    index = 0,
                    text = " Hello there.",
                    startMs = 3_000,
                    endMs = 4_100,
                    words = listOf(TranscriptionWord("Hello", 3_250, 3_600, 0.92f), TranscriptionWord("there.", 3_600, 4_100, 0.31f)),
                ),
            )
        }
        openStudio(factory = factory, files = mapOf("/audio/clip.wav" to wavBytes(ShortArray(16_000))))
        onNodeWithTag(WhisperStudioTags.FILE_PATH).performScrollTo().performTextReplacement("/audio/clip.wav")

        // Off by default: no words requested or listed.
        onNodeWithTag(WhisperStudioTags.WORD_TIMESTAMPS).performScrollTo().assertIsOff()
        onNodeWithTag(WhisperStudioTags.TRANSCRIBE_FILE).performScrollTo().performClick()
        waitForTag("committed-0")
        waitForText(WhisperStudioTags.ACTIVITY, "Idle")
        onNodeWithTag(WhisperStudioTags.words("committed-0")).assertDoesNotExist()

        onNodeWithTag(WhisperStudioTags.WORD_TIMESTAMPS).performScrollTo().performClick()
        onNodeWithTag(WhisperStudioTags.WORD_TIMESTAMPS).assertIsOn()
        onNodeWithTag(WhisperStudioTags.TRANSCRIBE_FILE).performScrollTo().performClick()
        waitForTag(WhisperStudioTags.words("committed-0"))
        assertEquals(listOf(false, true), factory.opened.single().transcribeWordTimestamps)

        onNodeWithTag(WhisperStudioTags.word("committed-0", 0)).performScrollTo().assertIsDisplayed()
            .assertTextContains("Hello").assertTextContains("0:03.25")
            .assert(SemanticsMatcher.keyNotDefined(SemanticsProperties.StateDescription))
        onNodeWithTag(WhisperStudioTags.word("committed-0", 1)).performScrollTo().assertIsDisplayed()
            .assertTextContains("there.").assertTextContains("0:03.60")
            .assert(SemanticsMatcher.expectValue(SemanticsProperties.StateDescription, "low confidence"))
    }

    @Test
    fun wordTimestampsListTheWordsOfLiveCommittedSegments() = runComposeUiTest {
        openStudio()
        onNodeWithTag(WhisperStudioTags.WORD_TIMESTAMPS).performScrollTo().performClick()
        onNodeWithTag(WhisperStudioTags.START).performScrollTo().performClick()
        waitForText(WhisperStudioTags.ACTIVITY, "Listening")
        onNodeWithTag(WhisperStudioTags.WORD_TIMESTAMPS).assertIsNotEnabled()
        mic.sendMs(100)
        mic.sendMs(100)
        waitForText(WhisperStudioTags.PARTIAL, "word1 word2")
        onNodeWithTag(WhisperStudioTags.STOP).performScrollTo().performClick()
        waitForTag(WhisperStudioTags.words("committed-0"))
        onNodeWithTag(WhisperStudioTags.word("committed-0", 0)).performScrollTo().assertTextContains("word1")
            .assertTextContains("0:00.00")
        onNodeWithTag(WhisperStudioTags.word("committed-0", 1)).performScrollTo().assertTextContains("word2")
            .assertTextContains("0:00.10")
    }

    @Test
    fun fitEncoderWindowIsOffByDefaultAndReachesLiveDictation() = runComposeUiTest {
        val factory = FakeTranscriberFactory()
        openStudio(factory = factory)
        onNodeWithTag(WhisperStudioTags.FIT_AUDIO).performScrollTo().assertIsOff().performClick()
        onNodeWithTag(WhisperStudioTags.FIT_AUDIO).assertIsOn()
        onNodeWithTag(WhisperStudioTags.START).performScrollTo().performClick()
        waitForText(WhisperStudioTags.ACTIVITY, "Listening")
        onNodeWithTag(WhisperStudioTags.FIT_AUDIO).assertIsNotEnabled()
        mic.sendMs(100)
        waitForText(WhisperStudioTags.PARTIAL, "word1")
        onNodeWithTag(WhisperStudioTags.STOP).performScrollTo().performClick()
        waitForTag("committed-0")
        assertEquals(listOf(true), factory.opened.single().streamFitAudio)
    }

    /** A Model Manager over an in-memory folder holding [installed] files, with a Silero VAD catalog entry. */
    private fun vadModels(vararg installed: String) = ModelManagerEnvironment(
        store = FakeModelStore().apply { installed.forEach { files[it] = 1000 } },
        memoryObserver = ManualMemoryPressureObserver(),
        residentBudgetBytes = 10_000,
        catalog = listOf(
            CatalogModel(
                id = "silero",
                displayName = "Test Silero VAD",
                kind = ModelKind.VAD,
                source = CatalogSource.Direct("https://example.invalid/$SILERO_FILE"),
                fileName = SILERO_FILE,
                approxSizeBytes = 1000,
                license = "MIT",
            ),
        ),
    )

    @Test
    fun sileroVadToggleIsDisabledUntilTheVadModelIsDownloaded() = runComposeUiTest {
        openStudio(models = vadModels())
        onNodeWithTag(WhisperStudioTags.SILERO_VAD).performScrollTo().assertIsOff().assertIsNotEnabled()
        onNodeWithTag(WhisperStudioTags.SILERO_VAD_MISSING).assertExists()
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun downloadedSileroVadModelReachesFileTranscriptionAndLiveDictation() = runComposeUiTest {
        val factory = FakeTranscriberFactory()
        openStudio(factory = factory, files = mapOf("/audio/a.wav" to wavBytes(ShortArray(16_000))), models = vadModels(SILERO_FILE))
        waitUntil(timeoutMillis = 5_000) {
            onAllNodes(hasTestTag(WhisperStudioTags.SILERO_VAD_MISSING)).fetchSemanticsNodes().isEmpty()
        }
        onNodeWithTag(WhisperStudioTags.SILERO_VAD).performScrollTo().assertIsOff().assertIsEnabled().performClick()
        onNodeWithTag(WhisperStudioTags.SILERO_VAD).assertIsOn()

        onNodeWithTag(WhisperStudioTags.FILE_PATH).performScrollTo().performTextReplacement("/audio/a.wav")
        onNodeWithTag(WhisperStudioTags.TRANSCRIBE_FILE).performScrollTo().performClick()
        waitForText(WhisperStudioTags.STATUS, "Silero VAD: 1 speech region(s)")
        val transcriber = factory.opened.single()
        assertEquals("/data/models/$SILERO_FILE", transcriber.vadModelPath)
        assertEquals(SileroVadOptions(), transcriber.transcribeOptions.single().vad)

        onNodeWithTag(WhisperStudioTags.START).performScrollTo().performClick()
        waitForText(WhisperStudioTags.ACTIVITY, "Listening")
        onNodeWithTag(WhisperStudioTags.SILERO_VAD).assertIsNotEnabled()
        mic.sendMs(100)
        waitForText(WhisperStudioTags.PARTIAL, "word1")
        onNodeWithTag(WhisperStudioTags.STOP).performScrollTo().performClick()
        waitForTag("committed-0")
        assertEquals(VadDetector.Silero(), transcriber.streamOptions.single().vad.detector)
    }

    @Test
    fun detectLanguageShowsTheTopThreeAndTheTranscriptHeaderTheDetectedLanguage() = runComposeUiTest {
        val factory = FakeTranscriberFactory {
            it.fileSegments = listOf(TranscriptionEvent.CommittedSegment(0, " Guten Tag.", 0, 1_000))
            it.fileLanguage = "de"
            it.fileLanguageProbability = 0.7f
        }
        openStudio(factory = factory, files = mapOf("/audio/tag.wav" to wavBytes(ShortArray(16_000))))
        onNodeWithTag(WhisperStudioTags.DETECT_LANGUAGE).performScrollTo().assertIsNotEnabled()
        onNodeWithTag(WhisperStudioTags.FILE_PATH).performScrollTo().performTextReplacement("/audio/tag.wav")
        onNodeWithTag(WhisperStudioTags.DETECT_LANGUAGE).performScrollTo().assertIsEnabled().performClick()
        waitForTag(WhisperStudioTags.detectedLanguage(2))
        onNodeWithTag(WhisperStudioTags.detectedLanguage(0)).assertTextContains("1. german (de) 70.0 %")
        onNodeWithTag(WhisperStudioTags.detectedLanguage(1)).assertTextContains("english (en)", substring = true)
        onNodeWithTag(WhisperStudioTags.detectedLanguage(3)).assertDoesNotExist()

        onNodeWithTag(WhisperStudioTags.TRANSCRIBE_FILE).performScrollTo().performClick()
        waitForTag(WhisperStudioTags.TRANSCRIPT_LANGUAGE)
        onNodeWithTag(WhisperStudioTags.TRANSCRIPT_LANGUAGE).assertTextContains("Detected language: de 70.0 %")
    }

    @Test
    fun beamSearchChoiceReachesTheFileTranscription() = runComposeUiTest {
        val factory = FakeTranscriberFactory()
        openStudio(factory = factory, files = mapOf("/audio/clip.wav" to wavBytes(ShortArray(16_000))))
        onNodeWithTag(WhisperStudioTags.DECODING_GREEDY).performScrollTo().assertIsSelected()
        onNodeWithTag(WhisperStudioTags.BEAM_SIZE).assertDoesNotExist()
        onNodeWithTag(WhisperStudioTags.DECODING_BEAM).performScrollTo().performClick()
        onNodeWithTag(WhisperStudioTags.DECODING_BEAM).assertIsSelected()
        onNodeWithTag(WhisperStudioTags.BEAM_SIZE).performScrollTo().assertTextContains("Beam size 5")
        onNodeWithTag(WhisperStudioTags.BEAM_SIZE_DOWN).performScrollTo().performClick()
        onNodeWithTag(WhisperStudioTags.BEAM_SIZE).assertTextContains("Beam size 4")
        repeat(4) { onNodeWithTag(WhisperStudioTags.BEAM_SIZE_UP).performScrollTo().performClick() }
        onNodeWithTag(WhisperStudioTags.BEAM_SIZE).assertTextContains("Beam size 8")
        onNodeWithTag(WhisperStudioTags.BEAM_SIZE_UP).assertIsNotEnabled()

        onNodeWithTag(WhisperStudioTags.FILE_PATH).performScrollTo().performTextReplacement("/audio/clip.wav")
        onNodeWithTag(WhisperStudioTags.TRANSCRIBE_FILE).performScrollTo().performClick()
        waitForText(WhisperStudioTags.STATUS, "beam search × 8")
        assertEquals(StudioDecoding(beamSearch = true, beamSize = 8), factory.opened.single().transcribeDecodings.single())
    }

    @Test
    fun backgroundStressToggleIsOfferedOnlyWhereSupported() = runComposeUiTest {
        openStudio(backgroundStressSupported = true)
        onNodeWithTag(WhisperStudioTags.BACKGROUND_STRESS).performScrollTo().assertIsOff().performClick()
        onNodeWithTag(WhisperStudioTags.BACKGROUND_STRESS).assertIsOn()
    }

    @Test
    fun backgroundStressToggleIsHiddenOnDesktop() = runComposeUiTest {
        openStudio(backgroundStressSupported = false)
        onNodeWithTag(WhisperStudioTags.BACKGROUND_STRESS).assertDoesNotExist()
    }

    @Test
    fun missingMicrophoneIsExplained() = runComposeUiTest {
        setContent {
            WhisperStudioContent(state = WhisperStudioState(modelPath = "/m.bin", micAvailable = false))
        }
        onNodeWithTag(WhisperStudioTags.MIC_UNAVAILABLE).assertExists()
        onNodeWithTag(WhisperStudioTags.START).assertIsNotEnabled()
    }

    @Test
    fun loadingStateDisablesTheControls() = runComposeUiTest {
        setContent {
            WhisperStudioContent(
                state = WhisperStudioState(modelPath = "/m.bin", micAvailable = true, activity = StudioActivity.LOADING_MODEL),
            )
        }
        onNodeWithTag(WhisperStudioTags.ACTIVITY).assertTextContains("Loading model…")
        onNodeWithTag(WhisperStudioTags.START).assertIsNotEnabled()
        onNodeWithTag(WhisperStudioTags.CANCEL).assertIsEnabled()
        onNodeWithTag(WhisperStudioTags.MODEL_PATH).assertIsNotEnabled()
        STUDIO_BACKENDS.forEach { onNodeWithTag(WhisperStudioTags.backendChip(it)).assertIsNotEnabled() }
    }
}
