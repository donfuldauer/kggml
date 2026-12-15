package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.math.abs
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.test.TestResult
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/**
 * Language support of [WhisperEngine] (#301) against the real native library: the Kotlin language table against
 * whisper.cpp's, detection on the multilingual [TinyWhisperModel] variant, the language of `"auto"` transcriptions and
 * model-aware validation. The fixture has random weights, so only invariants are checked, never which language wins.
 * Subclassed by `jvmTest` (JNI), `appleTest` (cinterop on the iOS simulator and macOS) and Android device tests.
 */
abstract class NativeWhisperLanguageContract {
    /** Writes [bytes] to a fresh temporary file and returns its path. */
    protected abstract fun writeTempFile(prefix: String, bytes: ByteArray): String

    protected abstract fun deleteFile(path: String)

    private lateinit var englishPath: String
    private lateinit var multilingualPath: String

    @BeforeTest
    fun writeModels() {
        englishPath = writeTempFile("kggml-whisper-tiny-", TinyWhisperModel.bytes())
        multilingualPath = writeTempFile("kggml-whisper-tiny-ml-", TinyWhisperModel.bytes(multilingual = true))
    }

    @AfterTest
    fun deleteModels() {
        if (::englishPath.isInitialized) deleteFile(englishPath)
        if (::multilingualPath.isInitialized) deleteFile(multilingualPath)
    }

    private fun nativeTest(block: suspend CoroutineScope.() -> Unit): TestResult = runTest(timeout = 240.seconds) {
        withContext(Dispatchers.Default, block)
    }

    private fun speech(ms: Int) = FloatArray(ms * 16) { 0.1f * ((it % 100) / 50f - 1f) }

    @Test
    fun kotlinLanguageTableMatchesWhisperCpp() {
        val bridge = WhisperBridgeHolder.platform.get()
        assertEquals(WhisperLanguages.CODES.size, bridge.langTableSize(), "whisper.cpp's language count changed")
        for (id in WhisperLanguages.CODES.indices) {
            assertEquals(WhisperLanguages.CODES[id], bridge.langCode(id), "code of language $id")
            assertEquals(WhisperLanguages.NAMES[id], bridge.langName(id), "name of language $id")
        }
        assertNull(bridge.langCode(WhisperLanguages.CODES.size))
        assertNull(bridge.langName(-1))
    }

    @Test
    fun detectsOverEveryLanguageOfTheModel() = nativeTest {
        WhisperEngine(multilingualPath, BackendConfig.CPU).use { engine ->
            assertTrue(engine.isMultilingual)
            assertEquals(TinyWhisperModel.MULTILINGUAL_LANGUAGES, engine.supportedLanguages.size)
            assertEquals(WhisperLanguages.CODES.take(99), engine.supportedLanguages)
            val detection = engine.detectLanguage(speech(2_000))
            assertEquals(engine.supportedLanguages.size, detection.probabilities.size)
            assertEquals(engine.supportedLanguages.toSet(), detection.probabilities.map { it.language }.toSet())
            assertEquals(detection.probabilities.first().language, detection.language)
            assertEquals(detection.probabilities.first().probability, detection.probability)
            detection.probabilities.zipWithNext { a, b -> assertTrue(a.probability >= b.probability, "sorted: $a, $b") }
            detection.probabilities.forEach { assertTrue(it.probability in 0f..1f, "$it") }
            val sum = detection.probabilities.sumOf { it.probability.toDouble() }
            assertTrue(abs(sum - 1.0) < 1e-3, "probabilities sum to $sum")
            val german = detection.probabilities.single { it.language == "de" }
            assertEquals("german", german.name)

            // Other input shapes go through the native converter; 100 ms is padded to 1 s.
            assertEquals(99, engine.detectLanguage(ShortArray(48_000), sampleRate = 48_000).probabilities.size)
            assertEquals(99, engine.detectLanguage(speech(1_000) + speech(1_000), channels = 2).probabilities.size)
            assertEquals(99, engine.detectLanguage(speech(100)).probabilities.size)
            assertFailsWith<InvalidInputException> { engine.detectLanguage(FloatArray(0)) }
        }
    }

    @Test
    fun autoTranscriptionReportsTheDetectedLanguage() = nativeTest {
        WhisperEngine(multilingualPath, BackendConfig.CPU).use { engine ->
            val pcm = speech(2_000)
            val detection = engine.detectLanguage(pcm)
            for (language in listOf("auto", null)) {
                val result = engine.transcribe(pcm, options = TranscriptionOptions(language = language))
                assertEquals(detection.language, result.language, "language = $language")
                val probability = assertNotNull(result.languageProbability)
                assertTrue(abs(probability - detection.probability) < 1e-5f, "$probability vs ${detection.probability}")
            }
            for (spelling in listOf("de", "DE", "German")) {
                val result = engine.transcribe(pcm, options = TranscriptionOptions(language = spelling))
                assertEquals("de", result.language, spelling)
                assertNull(result.languageProbability, spelling)
            }
        }
    }

    @Test
    fun unsupportedLanguagesFailBeforeAnyAudioIsRead() = nativeTest {
        WhisperEngine(multilingualPath, BackendConfig.CPU).use { engine ->
            val yue = TranscriptionOptions(language = "yue") // large-v3 only
            assertFailsWith<InvalidInputException> { engine.transcribe(speech(1_000), options = yue) }
            assertFailsWith<InvalidInputException> { engine.transcribe(ShortArray(16_000), options = yue) }
            var collected = false
            val audio = flow {
                collected = true
                emit(speech(1_000))
            }
            assertFailsWith<InvalidInputException> { engine.transcribeStream(audio, options = StreamingOptions(yue)) }
            assertFalse(collected, "no audio may be collected for an invalid language")
        }
    }

    @Test
    fun englishOnlyModelsAcceptOnlyEnglish() = nativeTest {
        WhisperEngine(englishPath, BackendConfig.CPU).use { engine ->
            assertFalse(engine.isMultilingual)
            assertEquals(listOf("en"), engine.supportedLanguages)
            assertFailsWith<InvalidInputException> { engine.detectLanguage(speech(1_000)) }
            assertFailsWith<InvalidInputException> {
                engine.transcribe(speech(1_000), options = TranscriptionOptions(language = "de"))
            }
            // whisper.cpp would ignore translate on an English-only model and return English (#400).
            assertFailsWith<InvalidInputException> {
                engine.transcribe(speech(1_000), options = TranscriptionOptions(translate = true))
            }
            for (language in listOf(null, "auto", "en", "English")) {
                val result = engine.transcribe(speech(1_000), options = TranscriptionOptions(language = language))
                assertEquals("en", result.language, "language = $language")
                assertNull(result.languageProbability, "language = $language")
            }
        }
    }

    @Test
    fun closedEnginesRejectDetection() = nativeTest {
        val engine = WhisperEngine(multilingualPath, BackendConfig.CPU)
        engine.close()
        assertFailsWith<IllegalStateException> { engine.detectLanguage(speech(1_000)) }
    }
}
