package com.donfuldauer.kggml.transcribe.fastconformer

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.SpeechStreamOptions
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.transcribe.TranscribeEngine
import com.donfuldauer.kggml.transcribe.TranscribeEngineOptions
import java.io.File
import java.nio.file.Files
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.TestResult
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * The FastConformer add-on on the JVM: [FastConformer.install] loads `libkggml_transcribe_fastconformer(_jni)` from the
 * host build tree and registers the `parakeet` family with `kggml-transcribe`, whose engine then loads, runs and
 * streams the tiny synthetic models of [TinyParakeetModel] (offline TDT and cache-aware streaming RNN-T at every chunk
 * size). Skipped unless Gradle found the host builds; with `-Pkggml.requireNative=true` a missing library is a failure.
 */
class JvmFastConformerTest {
    private val tempDir: File = Files.createTempDirectory("kggml-fastconformer-test").toFile().apply { deleteOnExit() }

    @BeforeTest
    fun requireNativeLibrary() {
        val present = System.getProperty("kggml.transcribe.native.path") != null
        if (System.getProperty("kggml.test.requireNative").toBoolean()) {
            assertTrue(present, "-Pkggml.requireNative=true but the transcribe host build was not found")
        }
        assumeTrue(present, "native transcribe host build not found; run kggml-transcribe/native/scripts/build-host.sh")
        FastConformer.install()
    }

    @AfterTest
    fun deleteFixtures() {
        tempDir.listFiles()?.forEach(File::delete)
    }

    private fun model(streaming: Boolean): String =
        File.createTempFile("kggml-tiny-parakeet-", ".gguf", tempDir).apply {
            deleteOnExit()
            writeBytes(TinyParakeetModel.bytes(streaming))
        }.absolutePath

    private fun nativeTest(block: suspend CoroutineScope.() -> Unit): TestResult = runTest(timeout = 120.seconds) {
        withContext(Dispatchers.Default, block)
    }

    /** Deterministic noise in [-0.5, 0.5]. */
    private fun noise(seconds: Double, seed: Int = 1): FloatArray {
        var state = seed * 0x9E3779B9.toInt() + 1
        return FloatArray((seconds * 16_000).toInt()) {
            state = state xor (state shl 13)
            state = state xor (state ushr 17)
            state = state xor (state shl 5)
            ((state and 0xFFFF).toFloat() / 65_535.0f * 2.0f - 1.0f) * 0.5f
        }
    }

    private val cpu = BackendConfig(ComputeBackend.CPU_ONLY, cpuThreads = 1)

    @Test
    fun installRegistersTheFamilyOnce() {
        assertTrue(FastConformer.isInstalled)
        assertContains(TranscribeEngine.nativeInfo().families, FastConformer.FAMILY)
        FastConformer.install() // idempotent
        assertEquals(1, TranscribeEngine.nativeInfo().families.count { it == FastConformer.FAMILY })
    }

    @Test
    fun anOfflineTdtModelTranscribes() = nativeTest {
        val engine = TranscribeEngine(model(streaming = false), cpu)
        try {
            val info = engine.modelInfo
            assertEquals(FastConformer.FAMILY, info.family)
            assertEquals(listOf("en", "de", "fr"), info.languages)
            assertFalse(info.supportsStreaming)
            assertEquals(emptyList(), info.streamChunkSizesMs)
            val audio = noise(1.0)
            val first = engine.transcribe(audio)
            assertEquals(1_000L, first.audioDurationMs)
            assertEquals(first.text, engine.transcribe(audio).text)
            assertFailsWith<InvalidInputException> {
                TranscribeEngine(model(streaming = false), cpu, TranscribeEngineOptions(streamChunkMs = 320))
            }
        } finally {
            engine.closeAndAwait()
        }
    }

    @Test
    fun aRecordingLongerThanOneMoonshineDecodeTranscribes() = nativeTest {
        val engine = TranscribeEngine(model(streaming = false), cpu)
        try {
            assertEquals(82_000L, engine.transcribe(noise(82.0)).audioDurationMs)
        } finally {
            engine.closeAndAwait()
        }
    }

    @Test
    fun aStreamingModelStreamsAtEveryChunkSize() = nativeTest {
        val path = model(streaming = true)
        val audio = noise(2.0, seed = 7)
        for (chunk in listOf(null, 1_120, 560, 320, 80)) {
            val engine = TranscribeEngine(path, cpu, TranscribeEngineOptions(streamChunkMs = chunk))
            try {
                assertTrue(engine.modelInfo.supportsStreaming)
                assertEquals(listOf(1_120, 560, 320, 80), engine.modelInfo.streamChunkSizesMs)
                val events = engine.transcribeStream(
                    flow { for (i in audio.indices step 5_120) emit(audio.copyOfRange(i, minOf(audio.size, i + 5_120))) },
                    options = SpeechStreamOptions(partialIntervalMs = 100),
                ).toList()
                val completed = assertIs<TranscriptionEvent.Completed>(events.last(), "chunk $chunk: $events")
                assertEquals(2_000L, completed.audioDurationMs, "chunk $chunk")
                val segments = events.filterIsInstance<TranscriptionEvent.CommittedSegment>()
                assertEquals(segments.size, completed.segmentCount, "chunk $chunk")
            } finally {
                engine.closeAndAwait()
            }
        }
    }

    /**
     * The manual check of a real model (`README.md`, "Manual verification"): skipped unless `KGGML_FASTCONFORMER_MODEL`
     * names a downloaded Nemotron 3.5 ASR or Parakeet TDT v3 GGUF. Transcribes whisper.cpp's `samples/jfk.wav` and,
     * for a streaming model, streams it at every chunk size the model offers.
     */
    @Test
    fun aRealModelTranscribesJfk() = nativeTest {
        val path = System.getenv("KGGML_FASTCONFORMER_MODEL")?.takeIf { it.isNotBlank() }
        assumeTrue(path != null, "KGGML_FASTCONFORMER_MODEL not set")
        val audio = readPcm16(File("../kggml-whisper/native/third_party/whisper.cpp/samples/jfk.wav"))
        val expected = "ask not what your country can do for you"
        fun words(text: String) = text.lowercase().replace(Regex("[^a-z' ]"), " ").split(' ').filter(String::isNotEmpty)
        val engine = TranscribeEngine(checkNotNull(path), BackendConfig.CPU)
        val chunks = try {
            val text = engine.transcribe(audio).text
            println("KGGML_FASTCONFORMER transcribe: $text")
            assertContains(words(text).joinToString(" "), expected, message = "transcript: $text")
            engine.modelInfo.streamChunkSizesMs
        } finally {
            engine.closeAndAwait()
        }
        for (chunk in chunks) {
            val streaming = TranscribeEngine(path, BackendConfig.CPU, TranscribeEngineOptions(streamChunkMs = chunk))
            try {
                val text = streaming.transcribeStream(
                    flow { for (i in audio.indices step 1_600) emit(audio.copyOfRange(i, minOf(audio.size, i + 1_600))) },
                ).toList().filterIsInstance<TranscriptionEvent.CommittedSegment>().joinToString("") { it.text }
                println("KGGML_FASTCONFORMER stream $chunk ms: $text")
                assertContains(words(text).joinToString(" "), expected, message = "chunk $chunk: $text")
            } finally {
                streaming.closeAndAwait()
            }
        }
    }

    /** The samples of a 16 kHz mono 16-bit PCM WAV file. */
    private fun readPcm16(file: File): FloatArray {
        val bytes = file.readBytes()
        val buffer = java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        var offset = 12 // "RIFF", size, "WAVE"
        while (offset + 8 <= bytes.size) {
            val id = String(bytes, offset, 4, Charsets.US_ASCII)
            val size = buffer.getInt(offset + 4)
            if (id == "data") {
                return FloatArray(size / 2) { buffer.getShort(offset + 8 + it * 2) / 32_768.0f }
            }
            offset += 8 + size + (size and 1)
        }
        error("no data chunk in $file")
    }

    @Test
    fun aChunkSizeTheModelDoesNotOfferIsRejected() = nativeTest {
        val e = assertFailsWith<InvalidInputException> {
            TranscribeEngine(model(streaming = true), cpu, TranscribeEngineOptions(streamChunkMs = 100))
        }
        assertContains(e.message.orEmpty(), "streamChunkMs = 100")
    }
}
