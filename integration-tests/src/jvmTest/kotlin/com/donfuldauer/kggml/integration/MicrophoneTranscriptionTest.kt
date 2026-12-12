package com.donfuldauer.kggml.integration

import com.donfuldauer.kggml.audio.AudioCaptureException
import com.donfuldauer.kggml.audio.CaptureFormat
import com.donfuldauer.kggml.audio.MicrophoneCapture
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.whisper.TinyWhisperModel
import com.donfuldauer.kggml.whisper.WhisperEngine
import java.io.File
import java.nio.file.Files
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * `kggml-audio` feeding `WhisperEngine.transcribeStream` (issue #287): the real JVM capture path over a fake
 * microphone ([FakeMicrophoneMixerProvider]) into the tiny Whisper fixture. Capture failures reach the collector
 * unchanged, never as an `InferenceException`.
 *
 * Skipped unless Gradle found the runtime and Whisper host builds; with `-Pkggml.requireNative=true` it fails instead.
 */
class MicrophoneTranscriptionTest {
    private val requireNative = System.getProperty("kggml.test.requireNative").toBoolean()
    private val tempDir: File = Files.createTempDirectory("kggml-microphone-test").toFile().apply { deleteOnExit() }
    private lateinit var whisperModel: File

    @BeforeTest
    fun setUp() {
        val properties = listOf("kggml.native.path", "kggml.whisper.native.path")
        val present = properties.all { System.getProperty(it) != null }
        if (requireNative) assertTrue(present, "-Pkggml.requireNative=true but a host native build was not found: $properties")
        assumeTrue(present, "host native builds not found; run kggml-{runtime,whisper}/native/scripts/build-host.sh")
        whisperModel = File(tempDir, "tiny-whisper.bin").apply { writeBytes(TinyWhisperModel.bytes()) }
        FakeMicrophoneMixerProvider.selectAsDefault()
    }

    @AfterTest
    fun tearDown() {
        FakeMicrophoneMixerProvider.reset()
        tempDir.deleteRecursively()
    }

    private suspend fun whisper(): WhisperEngine = WhisperEngine(whisperModel.absolutePath, BackendConfig.CPU)

    @Test
    fun microphoneFramesStreamIntoWhisperAndTheLineIsReleased() = runBlocking {
        FakeMicrophoneMixerProvider.reset()
        val mic = MicrophoneCapture()
        val format = mic.format()
        assertEquals(CaptureFormat(16_000, 1), format)
        val events = whisper().use { engine ->
            // 3 s of audio in 100 ms chunks.
            engine.transcribeStream(mic.frames().take(30), sampleRate = format.sampleRate, channels = format.channels)
                .toList()
        }
        val completed = assertIs<TranscriptionEvent.Completed>(events.last())
        assertEquals(3_000L, completed.audioDurationMs)
        assertEquals(1, FakeMicrophoneMixerProvider.opened.get())
        assertEquals(1, FakeMicrophoneMixerProvider.closed.get(), "the microphone line is closed after the stream")
    }

    @Test
    fun aDeviceLostDuringStreamingReachesTheCollector() = runBlocking {
        FakeMicrophoneMixerProvider.reset(failAfterReads = 5)
        val mic = MicrophoneCapture()
        val e = whisper().use { engine ->
            assertFailsWith<AudioCaptureException> { engine.transcribeStream(mic.frames()).collect() }
        }
        assertEquals(AudioCaptureException.Reason.DEVICE_LOST, e.reason)
        assertEquals(1, FakeMicrophoneMixerProvider.closed.get())
    }

    @Test
    fun anInjectedCaptureFailureIsRethrownUnchanged() = runBlocking {
        val injected = AudioCaptureException(AudioCaptureException.Reason.INTERRUPTED, "injected")
        var chunks = 0
        val frames = MicrophoneCapture().frames().onEach { if (++chunks == 5) throw injected }
        val e = whisper().use { engine ->
            assertFailsWith<AudioCaptureException> { engine.transcribeStream(frames).collect() }
        }
        assertSame(injected, e)
        assertEquals(1, FakeMicrophoneMixerProvider.closed.get())
    }
}
