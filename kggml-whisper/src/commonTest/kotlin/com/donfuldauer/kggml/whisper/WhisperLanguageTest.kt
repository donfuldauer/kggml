package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.testing.NativeHold
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.test.runTest

/** Language support of [WhisperEngine] (#301) on [FakeWhisperBridge], plus the pure [WhisperLanguages] table. */
class WhisperLanguageTest {
    // ---- WhisperLanguages -----------------------------------------------------------------------------

    @Test
    fun tableHasWhispersHundredLanguagesInIdOrder() {
        assertEquals(100, WhisperLanguages.CODES.size)
        assertEquals(100, WhisperLanguages.NAMES.size)
        assertEquals(listOf("en", "zh", "de"), WhisperLanguages.CODES.take(3))
        assertEquals("su", WhisperLanguages.CODES[98])
        assertEquals("yue", WhisperLanguages.CODES[99])
        assertEquals("cantonese", WhisperLanguages.NAMES[99])
        assertEquals(WhisperLanguages.CODES.size, WhisperLanguages.CODES.toSet().size, "codes are unique")
        assertEquals(WhisperLanguages.NAMES.size, WhisperLanguages.NAMES.toSet().size, "names are unique")
    }

    @Test
    fun idOfAcceptsCodesAndNamesCaseInsensitively() {
        for (spelling in listOf("de", "DE", "De", "german", "German", "GERMAN")) assertEquals(2, WhisperLanguages.idOf(spelling))
        assertEquals(0, WhisperLanguages.idOf("English"))
        assertEquals(-1, WhisperLanguages.idOf("xx-not-a-language"))
        assertEquals(-1, WhisperLanguages.idOf("auto"))
    }

    @Test
    fun normalizeChecksTheModelsLanguageCount() {
        assertNull(WhisperLanguages.normalize(null, 99))
        assertNull(WhisperLanguages.normalize(null, 1))
        for (count in listOf(1, 99, 100)) assertEquals("auto", WhisperLanguages.normalize("AUTO", count))
        assertEquals("de", WhisperLanguages.normalize("German", 99))
        assertEquals("su", WhisperLanguages.normalize("su", 99))
        assertEquals("yue", WhisperLanguages.normalize("Cantonese", 100))
        assertEquals("en", WhisperLanguages.normalize("english", 1))
        val unknown = assertFailsWith<InvalidInputException> { WhisperLanguages.normalize("xx-not-a-language", 99) }
        assertTrue(unknown.message!!.contains("unknown language"), unknown.message)
        val beyond = assertFailsWith<InvalidInputException> { WhisperLanguages.normalize("yue", 99) }
        assertTrue(beyond.message!!.contains("99 languages"), beyond.message)
        val englishOnly = assertFailsWith<InvalidInputException> { WhisperLanguages.normalize("de", 1) }
        assertTrue(englishOnly.message!!.contains("English-only"), englishOnly.message)
    }

    @Test
    fun detectionsAreSortedByProbabilityThenById() {
        val detection = languageDetection(floatArrayOf(0.2f, 0.1f, 0.5f, 0.2f))
        assertEquals(listOf("de", "en", "es", "zh"), detection.probabilities.map { it.language })
        assertEquals("de", detection.language)
        assertEquals(0.5f, detection.probability)
        assertEquals("german", detection.probabilities.first().name)
        assertFailsWith<NativeFailureException> { languageDetection(FloatArray(0)) }
    }

    // ---- engine: languages of the model --------------------------------------------------------------

    @Test
    fun languagesOfTheLoadedModelAreExposed() = runTest {
        openTestEngine(FakeWhisperBridge(languageCount = 99)).use { engine ->
            assertTrue(engine.isMultilingual)
            assertEquals(WhisperLanguages.CODES.take(99), engine.supportedLanguages)
        }
        openTestEngine(FakeWhisperBridge(languageCount = 100)).use { engine ->
            assertEquals("yue", engine.supportedLanguages.last())
        }
        openTestEngine(FakeWhisperBridge(languageCount = 1)).use { engine ->
            assertFalse(engine.isMultilingual)
            assertEquals(listOf("en"), engine.supportedLanguages)
        }
    }

    @Test
    fun languagesSurviveReinitialize() = runTest {
        openTestEngine(FakeWhisperBridge(languageCount = 100)).use { engine ->
            val _ = engine.reinitialize(BackendConfig.CPU.copy(cpuThreads = 2))
            assertEquals(100, engine.supportedLanguages.size)
        }
    }

    // ---- engine: validation before any native work ---------------------------------------------------

    @Test
    fun invalidLanguagesFailBeforeAnyNativeCall() = runTest {
        val bridge = FakeWhisperBridge(languageCount = 99)
        openTestEngine(bridge).use { engine ->
            for (language in listOf("xx-not-a-language", "yue")) {
                val options = TranscriptionOptions(language = language)
                assertFailsWith<InvalidInputException> { engine.transcribe(FloatArray(16_000), options = options) }
                assertFailsWith<InvalidInputException> { engine.transcribe(ShortArray(48_000), 48_000, options = options) }
            }
            assertTrue(bridge.transcribes.items.isEmpty())
            assertTrue(bridge.conversions.items.isEmpty())
        }
    }

    @Test
    fun englishOnlyModelsRejectOtherLanguagesAndDetection() = runTest {
        val bridge = FakeWhisperBridge(languageCount = 1)
        openTestEngine(bridge).use { engine ->
            assertFailsWith<InvalidInputException> {
                engine.transcribe(FloatArray(16_000), options = TranscriptionOptions(language = "de"))
            }
            val e = assertFailsWith<InvalidInputException> { engine.detectLanguage(FloatArray(16_000)) }
            assertTrue(e.message!!.contains("English-only"), e.message)
            assertTrue(bridge.transcribes.items.isEmpty())
            assertTrue(bridge.detections.items.isEmpty())

            val result = engine.transcribe(FloatArray(16_000), options = TranscriptionOptions(language = "auto"))
            assertEquals("en", result.language)
            assertNull(result.languageProbability)
        }
    }

    @Test
    fun englishOnlyModelsRejectTranslationBeforeAnyNativeCall() = runTest {
        val bridge = FakeWhisperBridge(languageCount = 1)
        openTestEngine(bridge).use { engine ->
            for (language in listOf(null, "en", "auto")) {
                val options = TranscriptionOptions(language = language, translate = true)
                val e = assertFailsWith<InvalidInputException> { engine.transcribe(FloatArray(16_000), options = options) }
                assertTrue(e.message!!.contains("English-only"), e.message)
                assertTrue(e.message!!.contains("translate"), e.message)
                assertFailsWith<InvalidInputException> { engine.transcribe(ShortArray(48_000), 48_000, options = options) }
            }
            assertTrue(bridge.transcribes.items.isEmpty())
            assertTrue(bridge.conversions.items.isEmpty())

            // The engine stays usable, and plain transcription of English still works.
            val result = engine.transcribe(FloatArray(16_000), options = TranscriptionOptions(language = "en"))
            assertEquals("en", result.language)
            assertFalse(bridge.transcribes.items.single().params.translate)
        }
    }

    @Test
    fun multilingualModelsForwardTranslation() = runTest {
        val bridge = FakeWhisperBridge(languageCount = 100)
        openTestEngine(bridge).use { engine ->
            val _ = engine.transcribe(FloatArray(16_000), options = TranscriptionOptions(language = "de", translate = true))
            assertTrue(bridge.transcribes.items.single().params.translate)
        }
    }

    @Test
    fun spellingsAreNormalizedToTheCode() = runTest {
        val bridge = FakeWhisperBridge()
        openTestEngine(bridge).use { engine ->
            for (spelling in listOf("German", "DE", "de")) {
                val result = engine.transcribe(FloatArray(16_000), options = TranscriptionOptions(language = spelling))
                assertEquals("de", result.language)
                assertNull(result.languageProbability)
            }
            assertEquals(listOf("de", "de", "de"), bridge.transcribes.items.map { it.params.language })
            val _ = engine.transcribe(FloatArray(16_000), options = TranscriptionOptions(language = "Auto"))
            assertEquals("auto", bridge.transcribes.items.last().params.language)
        }
    }

    @Test
    fun unchangedOptionsAreForwardedAsIs() = runTest {
        val bridge = FakeWhisperBridge()
        openTestEngine(bridge).use { engine ->
            val _ = engine.transcribe(FloatArray(16_000))
            assertNull(bridge.transcribes.items.single().params.language)
        }
    }

    @Test
    fun autoTranscriptionsReportTheDetectedLanguage() = runTest {
        openTestEngine(FakeWhisperBridge()).use { engine ->
            for (language in listOf(null, "auto")) {
                val result = engine.transcribe(FloatArray(16_000), options = TranscriptionOptions(language = language))
                assertEquals("de", result.language)
                assertEquals(0.6f, result.languageProbability)
            }
        }
    }

    @Test
    fun anUnknownNativeLanguageIdIsReportedAsNull() = runTest {
        val fake = FakeWhisperBridge()
        val bridge = object : NativeWhisperBridge by fake {
            override fun resultLanguage(handle: Long) = RawLanguageResult(WhisperStatus.OK, -1, -1f)
        }
        openTestEngine(bridge).use { engine ->
            val result = engine.transcribe(FloatArray(16_000))
            assertNull(result.language)
            assertNull(result.languageProbability)
        }
    }

    @Test
    fun handBuiltResultsKeepTheirOldShape() {
        val result = TranscriptionResult(emptyList(), 0, ComputeBackend.CPU_ONLY)
        assertNull(result.language)
        assertNull(result.languageProbability)
        assertEquals("fr", result.copy(language = "fr").language)
    }

    // ---- engine: detectLanguage ------------------------------------------------------------------------

    @Test
    fun detectLanguageSortsTheNativeProbabilities() = runTest {
        val bridge = FakeWhisperBridge(languageCount = 99)
        openTestEngine(bridge, config = BackendConfig.CPU.copy(cpuThreads = 3)).use { engine ->
            val samples = FloatArray(16_000)
            val detection = engine.detectLanguage(samples)
            assertEquals("de", detection.language)
            assertEquals(0.6f, detection.probability)
            assertEquals(99, detection.probabilities.size)
            assertEquals(listOf("de", "en", "zh"), detection.probabilities.take(3).map { it.language })
            val call = bridge.detections.items.single()
            assertSame(samples, call.samples, "16 kHz mono crosses the bridge without a Kotlin copy")
            assertEquals(16_000, call.count)
            assertEquals(3, call.threads)
            assertEquals(99, call.capacity)
        }
    }

    @Test
    fun detectLanguageConvertsOtherFormatsNatively() = runTest {
        val bridge = FakeWhisperBridge()
        openTestEngine(bridge).use { engine ->
            val _ = engine.detectLanguage(FloatArray(88_200), sampleRate = 44_100, channels = 2)
            val _ = engine.detectLanguage(ShortArray(48_000), sampleRate = 48_000)
            assertEquals(listOf("f32:44100:2:44100", "s16:48000:1:48000"), bridge.conversions.items)
            assertEquals(listOf(16_000, 16_000), bridge.detections.items.map { it.count })
        }
    }

    @Test
    fun detectLanguageRejectsInvalidInputWithoutNativeWork() = runTest {
        val bridge = FakeWhisperBridge()
        openTestEngine(bridge).use { engine ->
            assertFailsWith<InvalidInputException> { engine.detectLanguage(FloatArray(0)) }
            assertFailsWith<InvalidInputException> { engine.detectLanguage(ShortArray(0)) }
            assertFailsWith<InvalidInputException> { engine.detectLanguage(FloatArray(3), channels = 2) }
            assertFailsWith<InvalidInputException> { engine.detectLanguage(FloatArray(16_000), sampleRate = 10) }
            assertTrue(bridge.detections.items.isEmpty())
        }
    }

    @Test
    fun detectLanguageAfterCloseIsIllegalState() = runTest {
        val engine = openTestEngine(FakeWhisperBridge())
        engine.close()
        assertFailsWith<IllegalStateException> { engine.detectLanguage(FloatArray(16_000)) }
        assertFailsWith<IllegalStateException> { engine.detectLanguage(ShortArray(16_000)) }
    }

    @Test
    fun nativeDetectionFailuresAreTyped() = runTest {
        val bridge = FakeWhisperBridge().apply { detectStatus = WhisperStatus.NATIVE_FAILURE }
        openTestEngine(bridge).use { engine ->
            val e = assertFailsWith<NativeFailureException> { engine.detectLanguage(FloatArray(16_000)) }
            assertTrue(e.message!!.contains("kggml_whisper_detect_language"), e.message)
        }
    }

    @Test
    fun cancellingTheCallerAbortsTheDetectionAndTheEngineStaysUsable() = runTest {
        val bridge = FakeWhisperBridge()
        openTestEngine(bridge).use { engine ->
            bridge.gate.blocking = true
            val running = async(Dispatchers.Default) { engine.detectLanguage(FloatArray(16_000)) }
            awaitCondition { bridge.gate.entered == 1 }
            assertTrue(engine.isTranscribing)
            running.cancel()
            assertFailsWith<CancellationException> { running.await() }
            assertTrue(bridge.abortRequests.items.isNotEmpty(), "the native abort was requested")
            bridge.gate.blocking = false
            assertEquals("de", engine.detectLanguage(FloatArray(16_000)).language)
        }
    }

    @Test
    fun abortActiveTranscriptionAlsoAbortsADetection() = runTest {
        val bridge = FakeWhisperBridge()
        openTestEngine(bridge).use { engine ->
            bridge.gate.blocking = true
            val running = async(Dispatchers.Default) { runCatching { engine.detectLanguage(FloatArray(16_000)) } }
            awaitCondition { bridge.gate.entered == 1 }
            assertTrue(engine.abortActiveTranscription())
            val failure = running.await().exceptionOrNull()
            assertIs<InferenceException>(failure)
            bridge.gate.blocking = false
        }
    }

    @Test
    fun closingTheEngineDuringADetectionCancelsIt() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        bridge.gate.blocking = true
        val running = async(Dispatchers.Default) { runCatching { engine.detectLanguage(FloatArray(16_000)) } }
        awaitCondition { bridge.gate.entered == 1 }
        engine.close()
        assertIs<InferenceCancelledException>(running.await().exceptionOrNull())
    }

    @Test
    fun closeBeforeTheNativeAbortIsArmedStillCancelsTheCall() = runTest {
        // #387 B045: a close() landing after the call started but before abortGate.arm() fired an unarmed gate (a
        // no-op), and the decode then ran to completion.
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val hold = NativeHold()
        bridge.onClearAbort = {
            hold.hold() // the engine thread is between the closed check and arm()
        }
        bridge.gate.blocking = true // without an abort the transcription would never end
        val running = async(Dispatchers.Default) { runCatching { engine.transcribe(FloatArray(16_000)) } }
        awaitCondition { hold.isHeld }
        // From another thread: on Kotlin/Native, closing the engine's dispatcher waits for the running task, which
        // only ends once the hold is released.
        val closing = async(Dispatchers.Default) { engine.close() }
        awaitCondition { engine.isClosed }
        hold.release()
        closing.await()
        assertIs<InferenceCancelledException>(running.await().exceptionOrNull())
        assertTrue(bridge.abortRequests.items.isNotEmpty(), "the native abort was requested")
    }

    // ---- streaming ---------------------------------------------------------------------------------------

    @Test
    fun streamsRejectAnInvalidLanguageBeforeCollectingAudio() = runTest {
        val bridge = FakeWhisperBridge(languageCount = 1)
        openTestEngine(bridge).use { engine ->
            var collected = false
            val audio = flow {
                collected = true
                emit(FloatArray(16_000))
            }
            val options = StreamingOptions(TranscriptionOptions(language = "de"))
            assertFailsWith<InvalidInputException> { engine.transcribeStream(audio, options = options) }
            assertFailsWith<InvalidInputException> {
                engine.transcribeStream(flow<ShortArray> { collected = true }, options = options)
            }
            assertFalse(collected)
            assertTrue(bridge.stateTranscribes.items.isEmpty())
        }
    }

    @Test
    fun streamsRejectTranslationOnEnglishOnlyModelsBeforeCollectingAudio() = runTest {
        val bridge = FakeWhisperBridge(languageCount = 1)
        openTestEngine(bridge).use { engine ->
            var collected = false
            val audio = flow {
                collected = true
                emit(FloatArray(16_000))
            }
            val options = StreamingOptions(TranscriptionOptions(translate = true))
            val e = assertFailsWith<InvalidInputException> { engine.transcribeStream(audio, options = options) }
            assertTrue(e.message!!.contains("English-only"), e.message)
            assertFailsWith<InvalidInputException> {
                engine.transcribeStream(flow<ShortArray> { collected = true }, options = options)
            }
            assertFalse(collected)
            assertTrue(bridge.stateTranscribes.items.isEmpty())
        }
    }
}
