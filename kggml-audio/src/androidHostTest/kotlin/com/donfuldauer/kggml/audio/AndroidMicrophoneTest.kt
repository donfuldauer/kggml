package com.donfuldauer.kggml.audio

import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull

/**
 * [AndroidMicrophone]'s format choice and `AudioRecord` handling over a fake `AudioRecord` (host JVM). The real
 * `AudioRecord` is exercised by `androidDeviceTest` and by the showcase's Robolectric test.
 */
class AndroidMicrophoneTest {
    private class FakeRecord(
        private val initialized: Boolean = true,
        private val recording: Boolean = true,
        private val startError: RuntimeException? = null,
        private val reads: (FloatArray, Int, Int) -> Int,
    ) : RecordHandle {
        val calls = mutableListOf<String>()

        override val state: Int
            get() = if (initialized && "release" !in calls) AudioRecord.STATE_INITIALIZED else AudioRecord.STATE_UNINITIALIZED

        override val recordingState: Int
            get() = if (recording && "start" in calls) AudioRecord.RECORDSTATE_RECORDING else AudioRecord.RECORDSTATE_STOPPED

        override fun startRecording() {
            calls += "start"
            startError?.let { throw it }
        }

        override fun read(buffer: FloatArray, offset: Int, length: Int): Int = reads(buffer, offset, length)

        override fun stop() {
            calls += "stop"
        }

        override fun release() {
            calls += "release"
        }
    }

    private class FakeApi(
        private val supportedRates: Set<Int> = setOf(16_000, 48_000),
        private val create: () -> RecordHandle,
    ) : AudioRecordApi {
        val created = mutableListOf<List<Int>>()

        override fun minBufferSize(sampleRate: Int, channelMask: Int, encoding: Int): Int {
            assertEquals(AudioFormat.ENCODING_PCM_FLOAT, encoding)
            return if (sampleRate in supportedRates) MIN_BUFFER else AudioRecord.ERROR_BAD_VALUE
        }

        override fun create(source: Int, sampleRate: Int, channelMask: Int, encoding: Int, bufferBytes: Int): RecordHandle {
            created += listOf(source, sampleRate, channelMask, encoding, bufferBytes)
            return create()
        }
    }

    private fun capture(api: AudioRecordApi, config: MicrophoneConfig = MicrophoneConfig()) =
        MicrophoneCapture(config, AndroidMicrophone(api, Dispatchers.IO))

    private val counting: (FloatArray, Int, Int) -> Int = run {
        var next = 0
        { buffer, offset, length ->
            repeat(length) { buffer[offset + it] = (next++).toFloat() }
            length
        }
    }

    @Test
    fun formatIsTheConfiguredRateWhenSupportedElse48k() = runBlocking {
        val api = FakeApi { error("format() never opens the microphone") }
        assertEquals(CaptureFormat(16_000, 1), capture(api).format())
        assertEquals(CaptureFormat(48_000, 2), capture(api, MicrophoneConfig(sampleRate = 22_050, channels = 2)).format())
    }

    @Test
    fun framesComeFromVoiceRecognitionAsFloatChunksAndTheRecordIsReleased() = runBlocking {
        val record = FakeRecord(reads = counting)
        val api = FakeApi { record }
        val chunks = capture(api).frames().take(2).toList()
        assertEquals(listOf(1_600, 1_600), chunks.map { it.size }, "100 ms at 16 kHz mono")
        assertContentEquals(FloatArray(1_600) { it.toFloat() }, chunks[0])
        assertEquals(1_600f, chunks[1][0])
        assertEquals(
            listOf(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                16_000,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_FLOAT,
                1_600 * 4 * 4, // four chunks of floats, above the minimum buffer
            ),
            api.created.single(),
        )
        // Cancellation may also interrupt a read with stop() before the reading thread stops and releases the record.
        assertEquals("start", record.calls.first())
        assertEquals(listOf("stop", "release"), record.calls.takeLast(2))
    }

    @Test
    fun anUnsupportedRateCapturesAt48k() = runBlocking {
        val api = FakeApi { FakeRecord(reads = counting) }
        val chunks = capture(api, MicrophoneConfig(sampleRate = 11_025, channels = 2, chunkMs = 10)).frames().take(1).toList()
        assertEquals(960, chunks.single().size, "10 ms at 48 kHz stereo")
        assertEquals(48_000, api.created.single()[1])
        assertEquals(AudioFormat.CHANNEL_IN_STEREO, api.created.single()[2])
    }

    @Test
    fun noSupportedRateIsUnsupportedFormat() = runBlocking {
        val api = FakeApi(supportedRates = emptySet()) { error("not created") }
        val e = assertFailsWith<AudioCaptureException> { capture(api).frames().collect() }
        assertEquals(AudioCaptureException.Reason.UNSUPPORTED_FORMAT, e.reason)
        val fromFormat = assertFailsWith<AudioCaptureException> { capture(api).format() }
        assertEquals(AudioCaptureException.Reason.UNSUPPORTED_FORMAT, fromFormat.reason, "format() never reports an unusable rate")
    }

    @Test
    fun anUninitializedRecordIsUnavailableAndReleased() = runBlocking {
        val record = FakeRecord(initialized = false, reads = counting)
        val e = assertFailsWith<AudioCaptureException> { capture(FakeApi { record }).frames().collect() }
        assertEquals(AudioCaptureException.Reason.UNAVAILABLE, e.reason)
        assertTrue("RECORD_AUDIO" in e.message.orEmpty() && "another app" in e.message.orEmpty(), e.message)
        assertEquals(listOf("release"), record.calls)
    }

    @Test
    fun aRecordThatDoesNotStartIsUnavailable() = runBlocking {
        val notRecording = FakeRecord(recording = false, reads = counting)
        assertEquals(
            AudioCaptureException.Reason.UNAVAILABLE,
            assertFailsWith<AudioCaptureException> { capture(FakeApi { notRecording }).frames().collect() }.reason,
        )
        assertEquals(listOf("start", "stop", "release"), notRecording.calls)

        val failing = FakeRecord(startError = IllegalStateException("busy"), reads = counting)
        val e = assertFailsWith<AudioCaptureException> { capture(FakeApi { failing }).frames().collect() }
        assertEquals(AudioCaptureException.Reason.UNAVAILABLE, e.reason)
        assertEquals("busy", e.cause?.message)
        assertEquals("release", failing.calls.last())
    }

    @Test
    fun aSecurityExceptionIsPermissionDenied() = runBlocking {
        val denied = SecurityException("RECORD_AUDIO")
        val e = assertFailsWith<AudioCaptureException> { capture(FakeApi { throw denied }).frames().collect() }
        assertEquals(AudioCaptureException.Reason.PERMISSION_DENIED, e.reason)
        assertSame(denied, e.cause)

        val rejected = assertFailsWith<AudioCaptureException> {
            capture(FakeApi { throw IllegalArgumentException("bad") }).frames().collect()
        }
        assertEquals(AudioCaptureException.Reason.UNSUPPORTED_FORMAT, rejected.reason)
    }

    @Test
    fun cancellingWhileNoAudioArrivesReturnsPromptlyAndReleasesTheRecord() = runBlocking {
        val reading = java.util.concurrent.CountDownLatch(1)
        val record = FakeRecord { _, _, _ ->
            reading.countDown()
            0 // a microphone that never delivers
        }
        val capture = capture(FakeApi { record })
        val job = launch(Dispatchers.Default) { capture.frames().collect() }
        assertTrue(reading.await(5, java.util.concurrent.TimeUnit.SECONDS), "the capture is polling for audio")
        val cancelled: Unit? = withTimeoutOrNull(5_000) { job.cancelAndJoin() }
        assertTrue(cancelled != null, "cancellation did not wait for audio that never comes")
        assertEquals("release", record.calls.last())
    }

    @Test
    fun aReadErrorIsDeviceLostAndReleasesTheRecord() = runBlocking {
        var reads = 0
        val record = FakeRecord { buffer, offset, length ->
            if (reads++ == 0) length.also { buffer.fill(0.5f, offset, offset + length) } else AudioRecord.ERROR_DEAD_OBJECT
        }
        val received = mutableListOf<FloatArray>()
        val e = assertFailsWith<AudioCaptureException> { capture(FakeApi { record }).frames().collect { received += it } }
        assertEquals(AudioCaptureException.Reason.DEVICE_LOST, e.reason)
        assertTrue("${AudioRecord.ERROR_DEAD_OBJECT}" in e.message.orEmpty(), e.message)
        assertEquals(1, received.size)
        assertEquals(listOf("start", "stop", "release"), record.calls)
    }

    private companion object {
        const val MIN_BUFFER = 3_840
    }
}
