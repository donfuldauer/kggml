package com.donfuldauer.kggml.samples.showcase.whisper

import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.donfuldauer.kggml.audio.AudioCaptureException
import com.donfuldauer.kggml.audio.MicrophoneCapture
import com.donfuldauer.kggml.audio.MicrophoneConfig
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import java.util.concurrent.atomic.AtomicReference
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.shadows.ShadowAudioRecord

/**
 * The showcase's microphone ([MicrophoneAudioCapture], `kggml-audio`) over Robolectric's `AudioRecord`, whose samples
 * come from a scripted `ShadowAudioRecord.AudioRecordSource` instead of a microphone: the real `AudioRecord` calls of
 * `kggml-audio`, end to end through its public API.
 */
@OptIn(ExperimentalKggmlApi::class) // kggml-audio is experimental API.
@RunWith(AndroidJUnit4::class)
class AndroidAudioCaptureTest {
    private val record = AtomicReference<AudioRecord>()

    /** Serves float reads from [read] and remembers the `AudioRecord` the capture created. */
    private fun microphone(read: (FloatArray, Int, Int) -> Int) {
        ShadowAudioRecord.setSourceProvider { audioRecord ->
            record.set(audioRecord)
            object : ShadowAudioRecord.AudioRecordSource {
                override fun readInFloatArray(audioData: FloatArray, offsetInFloats: Int, sizeInFloats: Int, isBlocking: Boolean): Int =
                    read(audioData, offsetInFloats, sizeInFloats)
            }
        }
    }

    @After
    fun clearMicrophone() {
        ShadowAudioRecord.clearSource()
    }

    @Test
    fun prepareReportsSixteenKilohertzMono() = runBlocking {
        assertEquals(CaptureFormat(16_000, 1), MicrophoneAudioCapture().prepare())
    }

    @Test
    fun framesAreHundredMillisecondFloatChunksFromTheVoiceRecognitionSource() = runBlocking {
        var next = 0f
        microphone { data, offset, size ->
            for (i in 0 until size) data[offset + i] = next++
            size
        }
        val chunks = MicrophoneAudioCapture().frames().take(2).toList()
        assertEquals(listOf(1_600, 1_600), chunks.map { it.size }, "100 ms at 16 kHz mono")
        assertEquals(0f, chunks[0].first())
        assertEquals(1_599f, chunks[0].last())
        assertEquals(1_600f, chunks[1].first(), "consecutive chunks continue the stream")

        val audioRecord = record.get()
        assertEquals(MediaRecorder.AudioSource.VOICE_RECOGNITION, audioRecord.audioSource)
        assertEquals(16_000, audioRecord.sampleRate)
        assertEquals(AudioFormat.ENCODING_PCM_FLOAT, audioRecord.audioFormat)
        assertEquals(1, audioRecord.channelCount)
        assertEquals(AudioRecord.STATE_UNINITIALIZED, audioRecord.state, "released once the collector stops")
    }

    @Test
    fun shortReadsAreJoinedIntoWholeChunks() = runBlocking {
        val reads = ArrayDeque(listOf(160, 0, 160))
        microphone { data, offset, size ->
            val n = minOf(size, reads.removeFirstOrNull() ?: size)
            for (i in 0 until n) data[offset + i] = 0.5f
            n
        }
        val chunk = MicrophoneCapture(MicrophoneConfig(chunkMs = 20)).frames().take(1).toList().single()
        assertContentEquals(FloatArray(320) { 0.5f }, chunk)
    }

    @Test
    fun readErrorFailsTheStreamAndReleasesTheRecorder() {
        microphone { _, _, _ -> AudioRecord.ERROR_INVALID_OPERATION }
        val e = assertFailsWith<AudioCaptureException> { runBlocking { MicrophoneAudioCapture().frames().collect() } }
        assertEquals(AudioCaptureException.Reason.DEVICE_LOST, e.reason)
        assertEquals(AudioRecord.STATE_UNINITIALIZED, record.get().state)
    }
}
