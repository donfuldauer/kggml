package com.donfuldauer.kggml.integration

import com.donfuldauer.kggml.audio.CaptureFormat
import com.donfuldauer.kggml.audio.MicrophoneCapture
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.SpeechResult
import com.donfuldauer.kggml.core.SpeechStreamOptions
import com.donfuldauer.kggml.core.SpeechToTextEngine
import com.donfuldauer.kggml.core.SpeechVadConfig
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.runtime.KggmlRuntime
import com.donfuldauer.kggml.transcribe.TinyMoonshineModel
import com.donfuldauer.kggml.transcribe.TranscribeEngine
import com.donfuldauer.kggml.whisper.TinyWhisperModel
import com.donfuldauer.kggml.whisper.WhisperEngine
import java.io.File
import java.nio.file.Files
import kotlin.random.Random
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.minutes
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * The two speech-to-text engines in ONE process (issue #402): `:kggml-transcribe` (transcribe.cpp, Moonshine streaming)
 * next to `:kggml-whisper` (whisper.cpp), both dynamically linked against the single `:kggml-runtime` ggml and driven
 * through the engine-neutral [SpeechToTextEngine].
 *
 * - Both transcribe concurrently with the results they produce alone (no shared ggml state, no interposition between
 *   transcribe.cpp and whisper.cpp, which both define `transcribe`-named code).
 * - On Linux, `/proc/self/maps` shows every `libggml*` library mapped once, from the runtime's build.
 * - `kggml-audio`'s capture path streams into the Moonshine engine.
 *
 * Skipped unless Gradle found the host builds; with `-Pkggml.requireNative=true` a missing build fails instead.
 */
class SpeechEnginesCoexistenceTest {
    private val requireNative = System.getProperty("kggml.test.requireNative").toBoolean()
    private val tempDir: File = Files.createTempDirectory("kggml-speech-test").toFile().apply { deleteOnExit() }
    private lateinit var whisperModel: File
    private lateinit var moonshineModel: File

    @BeforeTest
    fun setUp() {
        val properties = listOf("kggml.native.path", "kggml.whisper.native.path", "kggml.transcribe.native.path")
        val present = properties.all { System.getProperty(it) != null }
        if (requireNative) assertTrue(present, "-Pkggml.requireNative=true but a host native build was not found: $properties")
        assumeTrue(present, "host native builds not found; run kggml-{runtime,whisper,transcribe}/native/scripts/build-host.sh")
        whisperModel = File(tempDir, "tiny-whisper.bin").apply { writeBytes(TinyWhisperModel.bytes()) }
        moonshineModel = File(tempDir, "tiny-moonshine.gguf").apply { writeBytes(TinyMoonshineModel.bytes()) }
    }

    @AfterTest
    fun tearDown() {
        FakeMicrophoneMixerProvider.reset()
        tempDir.deleteRecursively()
    }

    private fun noise(samples: Int, seed: Int): FloatArray {
        val random = Random(seed)
        return FloatArray(samples) { random.nextFloat() * 0.2f - 0.1f }
    }

    private suspend fun moonshine(): TranscribeEngine = TranscribeEngine(moonshineModel.absolutePath, CPU)

    private suspend fun whisper(): SpeechToTextEngine = WhisperEngine(whisperModel.absolutePath, CPU).asSpeechToTextEngine()

    private suspend fun SpeechToTextEngine.runAll(): List<SpeechResult> = (1..3).map { transcribe(noise(16_000, it)) }

    @Test
    fun moonshineAndWhisperTranscribeConcurrentlyWithTheResultsTheyProduceAlone() = runBlocking {
        withTimeout(5.minutes) {
            moonshine().use { moonshine ->
                whisper().use { whisper ->
                    val soloMoonshine = moonshine.runAll()
                    val soloWhisper = whisper.runAll()
                    repeat(3) {
                        coroutineScope {
                            val a = async(Dispatchers.Default) { moonshine.runAll() }
                            val b = async(Dispatchers.Default) { whisper.runAll() }
                            assertEquals(soloMoonshine, a.await(), "Moonshine output changed while Whisper was transcribing")
                            assertEquals(soloWhisper, b.await(), "Whisper output changed while Moonshine was transcribing")
                        }
                    }
                    (soloMoonshine + soloWhisper).forEach { assertEquals(1_000L, it.audioDurationMs) }
                    assertEquals(ComputeBackend.CPU_ONLY, moonshine.activeBackend)
                    assertEquals(ComputeBackend.CPU_ONLY, whisper.activeBackend)
                }
            }
        }
    }

    @Test
    fun aMoonshineStreamRunsWhileWhisperTranscribes() = runBlocking {
        withTimeout(5.minutes) {
            moonshine().use { moonshine ->
                whisper().use { whisper ->
                    val expected = whisper.runAll()
                    val audio = flow { repeat(20) { emit(noise(1_600, 100 + it)) } }
                    val stream = async(Dispatchers.Default) { moonshine.transcribeStream(audio).toList() }
                    assertEquals(expected, whisper.runAll())
                    val events = stream.await()
                    assertEquals(2_000L, assertIs<TranscriptionEvent.Completed>(events.last(), events.toString()).audioDurationMs)
                }
            }
        }
    }

    @Test
    fun microphoneFramesStreamIntoMoonshine() = runBlocking {
        FakeMicrophoneMixerProvider.selectAsDefault()
        FakeMicrophoneMixerProvider.reset()
        val mic = MicrophoneCapture()
        val format = mic.format()
        assertEquals(CaptureFormat(16_000, 1), format)
        val events = moonshine().use { engine ->
            // 3 s of audio in 100 ms chunks, cut into turns by the energy gate.
            engine.transcribeStream(
                mic.frames().take(30),
                sampleRate = format.sampleRate,
                channels = format.channels,
                options = SpeechStreamOptions(vad = SpeechVadConfig()),
            ).toList()
        }
        assertEquals(3_000L, assertIs<TranscriptionEvent.Completed>(events.last(), events.toString()).audioDurationMs)
        assertEquals(1, FakeMicrophoneMixerProvider.closed.get(), "the microphone line is closed after the stream")
    }

    @Test
    fun everyGgmlLibraryIsMappedFromTheSingleRuntimeBuild() = runBlocking {
        val maps = File("/proc/self/maps")
        assumeTrue(maps.isFile, "/proc/self/maps is Linux-only; the dynamic-linkage audits cover the other hosts")
        moonshine().use { moonshine ->
            whisper().use { whisper ->
                val _ = moonshine.transcribe(noise(16_000, 1))
                val _ = whisper.transcribe(noise(16_000, 1))
                assertTrue(KggmlRuntime.isInitialized())
                val mapped: Map<String, Set<String>> = maps.readLines()
                    .mapNotNull { line -> line.substringAfter('/', "").takeIf { it.isNotEmpty() }?.let { "/$it" } }
                    .filter { it.endsWith(".so") || ".so." in it }
                    .distinct()
                    .groupBy { File(it).name.substringBefore(".so") }
                    .mapValues { (_, paths) -> paths.map { File(it).canonicalPath }.toSet() }
                val runtimeDir = File(System.getProperty("kggml.native.path")).canonicalFile
                val ggml = mapped.filterKeys { it.startsWith("libggml") }
                assertTrue("libggml-base" in ggml, "libggml-base is not mapped: ${mapped.keys}")
                for ((library, paths) in ggml) {
                    assertEquals(1, paths.size, "$library is mapped from more than one file: $paths")
                    assertEquals(runtimeDir, File(paths.single()).parentFile, "$library is not the :kggml-runtime build")
                }
                for (engine in listOf("libkggml_whisper", "libkggml_transcribe")) {
                    assertEquals(1, mapped[engine]?.size, "$engine must be mapped exactly once: ${mapped[engine]}")
                }
            }
        }
    }

    private companion object {
        val CPU = BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2)
    }
}
