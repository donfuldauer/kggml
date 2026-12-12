package com.donfuldauer.kggml.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers

internal actual fun platformMicrophone(): PlatformMicrophone = AndroidMicrophone()

/** The calls [AndroidMicrophone] makes on `AudioRecord`, behind an interface so host tests can fake them. */
internal interface AudioRecordApi {
    /** `AudioRecord.getMinBufferSize`: a positive byte count when the format is supported. */
    fun minBufferSize(sampleRate: Int, channelMask: Int, encoding: Int): Int

    /** Creates an `AudioRecord` (it may throw `SecurityException` without `RECORD_AUDIO`). */
    fun create(source: Int, sampleRate: Int, channelMask: Int, encoding: Int, bufferBytes: Int): RecordHandle
}

/** The parts of an `AudioRecord` [AndroidMicrophone] uses. */
internal interface RecordHandle {
    /** `AudioRecord.getState`. */
    val state: Int

    /** `AudioRecord.getRecordingState`. */
    val recordingState: Int

    /** `AudioRecord.startRecording`. */
    fun startRecording()

    /** `AudioRecord.read(float[], int, int, READ_NON_BLOCKING)`: what is available now, possibly `0`. */
    fun read(buffer: FloatArray, offset: Int, length: Int): Int

    /** `AudioRecord.stop`. */
    fun stop()

    /** `AudioRecord.release`. */
    fun release()
}

/** The real `AudioRecord`. */
private object PlatformAudioRecordApi : AudioRecordApi {
    override fun minBufferSize(sampleRate: Int, channelMask: Int, encoding: Int): Int =
        AudioRecord.getMinBufferSize(sampleRate, channelMask, encoding)

    // The app holds RECORD_AUDIO (module README); without it the constructor throws SecurityException or returns an
    // uninitialized record, both mapped by AndroidMicrophone.open.
    @SuppressLint("MissingPermission")
    override fun create(source: Int, sampleRate: Int, channelMask: Int, encoding: Int, bufferBytes: Int): RecordHandle {
        val record = AudioRecord(source, sampleRate, channelMask, encoding, bufferBytes)
        return object : RecordHandle {
            override val state: Int get() = record.state
            override val recordingState: Int get() = record.recordingState

            override fun startRecording() = record.startRecording()

            override fun read(buffer: FloatArray, offset: Int, length: Int): Int =
                record.read(buffer, offset, length, AudioRecord.READ_NON_BLOCKING)

            override fun stop() = record.stop()

            override fun release() = record.release()
        }
    }
}

/**
 * Android microphone through `AudioRecord`: source `VOICE_RECOGNITION` (no automatic gain or noise suppression meant
 * for calls), `ENCODING_PCM_FLOAT`, the configured rate when `AudioRecord` supports it and 48 kHz otherwise, a buffer of
 * at least four chunks. Reads block on [dispatcher].
 */
internal class AndroidMicrophone(
    private val api: AudioRecordApi = PlatformAudioRecordApi,
    dispatcher: CoroutineDispatcher = Dispatchers.IO,
) : BlockingMicrophone(dispatcher) {
    override suspend fun format(config: MicrophoneConfig): CaptureFormat = resolve(config)

    private fun resolve(config: MicrophoneConfig): CaptureFormat {
        val mask = channelMask(config.channels)
        val rate = listOf(config.sampleRate, FALLBACK_RATE).firstOrNull { api.minBufferSize(it, mask, ENCODING) > 0 }
            ?: throw AudioCaptureException(
                AudioCaptureException.Reason.UNSUPPORTED_FORMAT,
                "AudioRecord supports neither ${config.sampleRate} Hz nor $FALLBACK_RATE Hz float capture with " +
                    "${config.channels} channel(s)",
            )
        return CaptureFormat(rate, config.channels)
    }

    override fun open(config: MicrophoneConfig): BlockingLine {
        val format = resolve(config)
        val record = create(config, format)
        try {
            start(record)
        } catch (e: AudioCaptureException) {
            release(record)
            throw e
        }
        return AudioRecordLine(record, format)
    }

    /** Creates the `AudioRecord` for [format], mapping a refused permission or format. */
    private fun create(config: MicrophoneConfig, format: CaptureFormat): RecordHandle {
        val mask = channelMask(format.channels)
        val minBytes = api.minBufferSize(format.sampleRate, mask, ENCODING)
        val chunkBytes = format.samplesIn(config.chunkMs) * Float.SIZE_BYTES
        return try {
            api.create(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                format.sampleRate,
                mask,
                ENCODING,
                maxOf(minBytes, chunkBytes * BUFFERED_CHUNKS),
            )
        } catch (
            @Suppress("TooGenericExceptionCaught") e: RuntimeException, // Mapped by type below; others rethrown.
        ) {
            throw when (e) {
                is SecurityException -> AudioCaptureException(
                    AudioCaptureException.Reason.PERMISSION_DENIED,
                    "The app does not hold the RECORD_AUDIO permission",
                    e,
                )
                is IllegalArgumentException ->
                    AudioCaptureException(AudioCaptureException.Reason.UNSUPPORTED_FORMAT, "AudioRecord rejected $format", e)
                else -> e
            }
        }
    }

    /** Starts recording, or fails with [AudioCaptureException.Reason.UNAVAILABLE] saying why it could not. */
    private fun start(record: RecordHandle) {
        val initialized = record.state == AudioRecord.STATE_INITIALIZED
        val startError = if (initialized) runCatching { record.startRecording() }.exceptionOrNull() else null
        val problem = when {
            !initialized ->
                "The microphone could not be opened: the app may not hold the RECORD_AUDIO permission, or another " +
                    "app holds the microphone"
            startError != null -> "AudioRecord did not start: ${startError.message}"
            record.recordingState != AudioRecord.RECORDSTATE_RECORDING ->
                "AudioRecord did not start recording: another app may hold the microphone"
            else -> return
        }
        throw AudioCaptureException(AudioCaptureException.Reason.UNAVAILABLE, problem, startError)
    }

    /**
     * Reads without blocking in `AudioRecord` and polls every [POLL_MS] while no audio is available, so an
     * [interrupt] always ends a pending read within one poll. A `READ_BLOCKING` read cannot promise that: a `stop()`
     * landing between its active check and the native buffer wait leaves it waiting for audio that never comes.
     */
    private class AudioRecordLine(private val record: RecordHandle, override val format: CaptureFormat) : BlockingLine {
        @Volatile
        private var interrupted = false

        override fun read(buffer: FloatArray, offset: Int, length: Int): Int {
            while (!interrupted) {
                val read = record.read(buffer, offset, length)
                if (read < 0) {
                    throw AudioCaptureException(
                        AudioCaptureException.Reason.DEVICE_LOST,
                        "AudioRecord.read failed with $read: the microphone stopped delivering audio",
                    )
                }
                if (read > 0) return read
                Thread.sleep(POLL_MS)
            }
            return 0
        }

        override fun interrupt() {
            interrupted = true
        }

        override fun close() = release(record)
    }

    private companion object {
        const val ENCODING = AudioFormat.ENCODING_PCM_FLOAT
        const val FALLBACK_RATE = 48_000
        const val BUFFERED_CHUNKS = 4

        /** Wait between two empty non-blocking reads: well below a chunk (10 ms minimum). */
        const val POLL_MS = 5L

        fun channelMask(channels: Int): Int =
            if (channels == 2) AudioFormat.CHANNEL_IN_STEREO else AudioFormat.CHANNEL_IN_MONO

        /** Stops (when started) and releases [record]; never throws, since it runs on cleanup paths. */
        fun release(record: RecordHandle) {
            try {
                if (record.state == AudioRecord.STATE_INITIALIZED) record.stop()
            } catch (_: IllegalStateException) {
                // Not recording (it never started): nothing to stop.
            } finally {
                record.release()
            }
        }
    }
}
