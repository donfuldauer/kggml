package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.SpeechOptions
import com.donfuldauer.kggml.core.SpeechResult
import com.donfuldauer.kggml.core.SpeechStreamOptions
import com.donfuldauer.kggml.core.SpeechToTextEngine
import com.donfuldauer.kggml.core.SpeechVadConfig
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionSegment
import com.donfuldauer.kggml.whisper.WhisperSpeechToTextEngine.Companion.toSpeechResult
import com.donfuldauer.kggml.whisper.WhisperSpeechToTextEngine.Companion.toWhisper
import com.donfuldauer.kggml.whisper.streaming.VadConfig as WhisperVadConfig
import com.donfuldauer.kggml.whisper.streaming.VadDetector
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/** [WhisperEngine.asSpeechToTextEngine] (#402): the engine-neutral view maps options and results and delegates. */
class WhisperSpeechToTextEngineTest {

    // ---- option and result mapping ------------------------------------------------------------------

    @Test
    fun speechOptionsMapToWhisperDefaultsWithTheirLanguage() {
        assertEquals(TranscriptionOptions.DEFAULT, SpeechOptions.DEFAULT.toWhisper())
        assertEquals(TranscriptionOptions(language = "de"), SpeechOptions(language = "de").toWhisper())
    }

    @Test
    fun streamOptionsMapPartialIntervalAndDefaultGate() {
        val mapped = SpeechStreamOptions(transcription = SpeechOptions("fr"), partialIntervalMs = 500).toWhisper()
        assertEquals(StreamingOptions(TranscriptionOptions(language = "fr"), WhisperVadConfig(), partialStepMs = 500), mapped)
        assertEquals(0, SpeechStreamOptions(partialIntervalMs = 0).toWhisper().partialStepMs)
        assertEquals(StreamingOptions.DEFAULT, SpeechStreamOptions.DEFAULT.toWhisper())
    }

    @Test
    fun vadMapsToAnEnergyGateSplitAtWhispersWindow() {
        val vad = SpeechVadConfig(
            frameMs = 20,
            speechThreshold = 0.02f,
            minSpeechMs = 100,
            trailingSilenceMs = 800,
            preRollMs = 200,
            maxTurnMs = 120_000,
        )
        val mapped = SpeechStreamOptions(vad = vad).toWhisper().vad
        assertEquals(
            WhisperVadConfig(
                frameMs = 20,
                speechThreshold = 0.02f,
                minSpeechMs = 100,
                trailingSilenceMs = 800,
                preRollMs = 200,
                maxTurnMs = 30_000,
            ),
            mapped,
        )
        assertEquals(VadDetector.Energy, mapped.detector)
        assertEquals(12_000, SpeechVadConfig(maxTurnMs = 12_000).toWhisper().maxTurnMs)
    }

    @Test
    fun theLargestCoreOnsetStillFitsWhispersWindow() {
        // The core limits keep pre-roll + onset + one frame below 30 s, so the clamp to Whisper's window never fails.
        val largest = SpeechVadConfig(
            frameMs = SpeechVadConfig.MAX_FRAME_MS,
            minSpeechMs = SpeechVadConfig.MAX_ONSET_MS,
            preRollMs = SpeechVadConfig.MAX_ONSET_MS,
            maxTurnMs = SpeechVadConfig.MAX_TURN_MS,
        )
        assertEquals(30_000, largest.toWhisper().maxTurnMs)
    }

    @Test
    fun resultMapsSegmentsTextLanguageAndDuration() {
        val result = TranscriptionResult(
            segments = listOf(WhisperSegment(0, " hello", 0, 900, 0.1f), WhisperSegment(1, " world", 900, 1_800, 0.2f)),
            audioDurationMs = 2_000,
            backend = ComputeBackend.CPU_ONLY,
            language = "en",
        )
        assertEquals(
            SpeechResult(
                text = "hello world",
                segments = listOf(TranscriptionSegment(" hello", 0, 900), TranscriptionSegment(" world", 900, 1_800)),
                language = "en",
                audioDurationMs = 2_000,
            ),
            result.toSpeechResult(),
        )
    }

    // ---- delegation to the engine -------------------------------------------------------------------

    @Test
    fun viewReportsTheEnginesStateAndLanguages() = runTest {
        val engine = openTestEngine(FakeWhisperBridge(languageCount = 99))
        val view: SpeechToTextEngine = engine.asSpeechToTextEngine()
        assertEquals(engine.backendConfig, view.backendConfig)
        assertEquals(engine.activeBackend, view.activeBackend)
        assertEquals(engine.backendFallbackReason, view.backendFallbackReason)
        assertEquals(engine.activeDeviceName, view.activeDeviceName)
        assertEquals(engine.supportedLanguages, view.supportedLanguages)
        assertTrue(view.isMultilingual)
        assertFalse(view.isTranscribing)
        assertFalse(view.abortActiveTranscription(), "nothing is running")
        engine.close()

        val english = openTestEngine(FakeWhisperBridge(languageCount = 1)).asSpeechToTextEngine()
        assertEquals(listOf("en"), english.supportedLanguages)
        assertFalse(english.isMultilingual)
        english.close()
    }

    @Test
    fun transcribePassesTheLanguageAndReturnsASpeechResult() = runTest {
        val bridge = FakeWhisperBridge(languageCount = 99)
        val view = openTestEngine(bridge).asSpeechToTextEngine()
        val result = view.transcribe(FloatArray(32_000), options = SpeechOptions(language = "de"))
        assertEquals("hello world", result.text)
        assertEquals(listOf(" hello", " world"), result.segments.map { it.text })
        assertEquals("de", result.language)
        assertEquals(2_000, result.audioDurationMs)
        assertEquals("de", bridge.transcribes.items.single().params.language)
        view.close()
    }

    @Test
    fun transcribeRejectsALanguageTheModelDoesNotSupport() = runTest {
        val bridge = FakeWhisperBridge(languageCount = 1)
        val view = openTestEngine(bridge).asSpeechToTextEngine()
        assertFailsWith<InvalidInputException> { view.transcribe(FloatArray(16_000), options = SpeechOptions("de")) }
        assertTrue(bridge.transcribes.items.isEmpty())
        view.close()
    }

    @Test
    fun transcribeStreamEmitsTheEnginesEvents() = runTest {
        val bridge = FakeWhisperBridge()
        val view = openTestEngine(bridge).asSpeechToTextEngine()
        val speech = FloatArray(900 * 16) { if (it % 2 == 0) 0.1f else -0.1f }
        val audio = speech + FloatArray(900 * 16)
        val chunks = (audio.indices step 320).map { audio.copyOfRange(it, minOf(audio.size, it + 320)) }
        val events = withContext(Dispatchers.Default) {
            withTimeout(10.seconds) {
                view.transcribeStream(flowOf(*chunks.toTypedArray()), options = SpeechStreamOptions(partialIntervalMs = 0))
                    .toList()
            }
        }
        assertIs<TranscriptionEvent.CommittedSegment>(events.first())
        assertEquals(TranscriptionEvent.Completed(segmentCount = 1, audioDurationMs = 1_800), events.last().untimed())
        view.close()
    }

    @Test
    fun sourceFailuresFollowTheInterfaceContract() = runTest {
        val view = openTestEngine(FakeWhisperBridge()).asSpeechToTextEngine()
        // An InferenceException from the audio source ends the stream with a terminal Error carrying it.
        val failure = InvalidInputException("capture failed")
        val events = withContext(Dispatchers.Default) {
            withTimeout(10.seconds) { view.transcribeStream(flow { throw failure }).toList() }
        }
        assertEquals(listOf<TranscriptionEvent>(TranscriptionEvent.Error(failure)), events)
        // Any other exception from the source propagates to the collector unchanged.
        val e = assertFailsWith<IllegalArgumentException> {
            withContext(Dispatchers.Default) {
                withTimeout(10.seconds) { view.transcribeStream(flow { throw IllegalArgumentException("mic gone") }).toList() }
            }
        }
        assertEquals("mic gone", e.message)
        view.close()
    }

    @Test
    fun closingTheViewClosesTheEngine() = runTest {
        val engine = openTestEngine(FakeWhisperBridge())
        val view = engine.asSpeechToTextEngine()
        view.closeAndAwait()
        assertTrue(engine.isClosed)
        assertTrue(view.isClosed)
        assertFailsWith<IllegalStateException> { view.transcribe(FloatArray(16_000)) }
        assertFailsWith<IllegalStateException> { view.transcribeStream(flowOf(FloatArray(320))) }
        view.close() // idempotent
    }

    @Test
    fun theViewOfAClosedEngineIsClosed() = runTest {
        val engine = openTestEngine(FakeWhisperBridge())
        engine.close()
        assertTrue(engine.asSpeechToTextEngine().isClosed)
        assertNull(engine.asSpeechToTextEngine().activeDeviceName)
    }
}
