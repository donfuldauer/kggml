package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.SpeechOptions
import com.donfuldauer.kggml.core.SpeechStreamOptions
import com.donfuldauer.kggml.core.SpeechVadConfig
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.runtime.KggmlRuntime
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.TestResult
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/**
 * [TranscribeEngine] against the real native library (transcribe.cpp + shared ggml) with the tiny synthetic Moonshine
 * streaming model ([TinyMoonshineModel], written at test time). Shared by every platform: `jvmTest` (JNI), the Apple
 * test source sets (cinterop) and the Android device tests subclass it and supply file I/O and the decision whether the
 * native library is present. Real transcription quality is a manual check (`kggml-transcribe/README.md`, "Manual
 * verification").
 */
abstract class NativeTranscribeContract {
    /** Writes [bytes] to a fresh temporary file with [suffix] and returns its path. */
    protected abstract fun writeTempFile(prefix: String, suffix: String, bytes: ByteArray): String

    protected abstract fun deleteFile(path: String)

    private val written = ArrayList<String>()
    private lateinit var modelPath: String

    @BeforeTest
    fun writeFixtures() {
        modelPath = file("kggml-tiny-moonshine-", ".gguf", TinyMoonshineModel.bytes())
    }

    @AfterTest
    fun deleteFixtures() {
        written.forEach(::deleteFile)
        written.clear()
    }

    private fun file(prefix: String, suffix: String, bytes: ByteArray): String =
        writeTempFile(prefix, suffix, bytes).also { written += it }

    protected fun nativeTest(block: suspend CoroutineScope.() -> Unit): TestResult = runTest(timeout = 120.seconds) {
        withContext(Dispatchers.Default, block)
    }

    private suspend fun cpuEngine(): TranscribeEngine =
        TranscribeEngine(modelPath, BackendConfig(ComputeBackend.CPU_ONLY, cpuThreads = 1))

    /** Deterministic noise in [-0.5, 0.5] (an energy gate sees it as speech). */
    private fun noise(seconds: Double, seed: Int = 1, rate: Int = 16_000): FloatArray {
        var state = seed * 0x9E3779B9.toInt() + 1
        return FloatArray((seconds * rate).toInt()) {
            state = state xor (state shl 13)
            state = state xor (state ushr 17)
            state = state xor (state shl 5)
            ((state and 0xFFFF).toFloat() / 65_535.0f * 2.0f - 1.0f) * 0.5f
        }
    }

    @Test
    fun nativeInfoMatchesThePinnedUpstream() {
        val info = TranscribeEngine.nativeInfo()
        assertEquals(KggmlRuntime.info().runtimeVersion, info.moduleVersion) // both from gradle.properties
        assertEquals("0.6.0", info.transcribeCppVersion)
        assertEquals("fcdf11ce393741db1bf7a84c9d3b6d74c6684866", info.transcribeCppCommit)
        assertEquals(listOf("moonshine_streaming"), info.families)
    }

    @Test
    fun theTinyModelLoadsOnTheCpuAndReportsItself() = nativeTest {
        val engine = cpuEngine()
        try {
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertEquals(TranscribeModelInfo("moonshine_streaming", "kggml-test-tiny", listOf("en"), false, true), engine.modelInfo)
        } finally {
            engine.closeAndAwait()
        }
    }

    @Test
    fun transcriptionIsDeterministicAndConsistent() = nativeTest {
        val engine = cpuEngine()
        try {
            val audio = noise(1.0)
            val first = engine.transcribe(audio, options = SpeechOptions(language = "en"))
            assertEquals(1_000L, first.audioDurationMs)
            assertEquals("en", first.language)
            assertTrue(first.segments.all { it.startMs in 0..it.endMs && it.endMs <= 1_000 }, first.segments.toString())
            assertEquals(first.text, engine.transcribe(audio).text)
            // Resampled input (48 kHz stereo) runs through the runtime's converter.
            val stereo = FloatArray(audio.size * 6) { audio[(it / 2) / 3] }
            assertEquals(1_000L, engine.transcribe(stereo, 48_000, 2).audioDurationMs)
        } finally {
            engine.closeAndAwait()
        }
    }

    @Test
    fun invalidInputIsTypedAndLeavesTheEngineUsable() = nativeTest {
        val engine = cpuEngine()
        try {
            val audio = noise(0.5)
            audio[100] = Float.NaN
            assertFailsWith<InvalidInputException> { engine.transcribe(audio) }
            assertFailsWith<InvalidInputException> { engine.transcribe(noise(0.5), options = SpeechOptions(language = "xx")) }
            assertEquals(500L, engine.transcribe(noise(0.5)).audioDurationMs)
        } finally {
            engine.closeAndAwait()
        }
    }

    @Test
    fun streamingCommitsAppendOnlyTextAndCompletes() = nativeTest {
        val engine = cpuEngine()
        try {
            val audio = noise(2.0, seed = 7)
            val events = engine.transcribeStream(
                flow { for (i in audio.indices step 5_120) emit(audio.copyOfRange(i, minOf(audio.size, i + 5_120))) },
                options = SpeechStreamOptions(partialIntervalMs = 100),
            ).toList()
            val completed = assertIs<TranscriptionEvent.Completed>(events.last(), events.toString())
            assertEquals(2_000L, completed.audioDurationMs)
            val segments = events.filterIsInstance<TranscriptionEvent.CommittedSegment>()
            assertEquals(segments.size, completed.segmentCount)
            assertEquals(segments.indices.toList(), segments.map { it.index })
            assertTrue(segments.all { it.text.isNotBlank() && it.endMs <= 2_000 }, segments.toString())
        } finally {
            engine.closeAndAwait()
        }
    }

    @Test
    fun streamingWithVadAndResamplingCompletes() = nativeTest {
        val engine = cpuEngine()
        try {
            val speech = noise(1.0, seed = 3, rate = 44_100)
            val audio = speech + FloatArray(44_100) + speech
            val events = engine.transcribeStream(
                flow { for (i in audio.indices step 4_410) emit(audio.copyOfRange(i, minOf(audio.size, i + 4_410))) },
                sampleRate = 44_100,
                options = SpeechStreamOptions(vad = SpeechVadConfig()),
            ).toList()
            assertEquals(3_000L, assertIs<TranscriptionEvent.Completed>(events.last(), events.toString()).audioDurationMs)
        } finally {
            engine.closeAndAwait()
        }
    }

    @Test
    fun independentEnginesTranscribeConcurrently() = nativeTest {
        val engines = List(2) { cpuEngine() }
        try {
            val audio = noise(1.0)
            val texts = engines.map { engine -> async { engine.transcribe(audio).text } }.awaitAll()
            assertEquals(texts[0], texts[1])
        } finally {
            engines.forEach { it.closeAndAwait() }
        }
    }

    @Test
    fun loadFailuresAreTyped() = nativeTest {
        assertFailsWith<ModelLoadException> { TranscribeEngine(modelPath + ".missing", BackendConfig.CPU) }
        val other = file("kggml-tiny-other-", ".gguf", TinyMoonshineModel.bytes(architecture = "whisper"))
        val e = assertFailsWith<ModelLoadException> { TranscribeEngine(other, BackendConfig.CPU) }
        assertContains(e.message.orEmpty(), "moonshine_streaming")
        // A family of an add-on that is not installed names the add-on's coordinate (#403).
        val parakeet = file("kggml-tiny-parakeet-", ".gguf", TinyMoonshineModel.bytes(architecture = "parakeet"))
        val missing = assertFailsWith<ModelLoadException> { TranscribeEngine(parakeet, BackendConfig.CPU) }
        assertContains(missing.message.orEmpty(), "com.donfuldauer:kggml-transcribe-fastconformer")
        if (ComputeBackend.GPU_VULKAN !in platformAvailableBackends()) {
            assertFailsWith<BackendUnavailableException> {
                TranscribeEngine(modelPath, BackendConfig(ComputeBackend.GPU_VULKAN), TranscribeEngineOptions(allowBackendFallback = false))
            }
        }
    }
}
