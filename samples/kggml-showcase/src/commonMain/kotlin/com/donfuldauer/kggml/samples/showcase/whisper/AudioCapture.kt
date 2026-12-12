package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.audio.MicrophoneCapture
import com.donfuldauer.kggml.audio.MicrophoneConfig
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import kotlin.math.sqrt
import kotlinx.coroutines.flow.Flow

/** Format of the interleaved float PCM chunks emitted by an [AudioCapture]. */
data class CaptureFormat(val sampleRate: Int, val channels: Int) {
    init {
        require(sampleRate > 0) { "sampleRate must be > 0, was $sampleRate" }
        require(channels in 1..8) { "channels must be in 1..8, was $channels" }
    }

    /** Duration of [sampleCount] interleaved samples, in milliseconds. */
    fun durationMs(sampleCount: Int): Long = sampleCount.toLong() / channels * 1000 / sampleRate
}

/**
 * Live microphone PCM source. The app's own seam over `kggml-audio` ([MicrophoneAudioCapture]), so the Whisper Studio's
 * tests can drive it with a fake.
 *
 * Audio never touches the file system: chunks are handed straight to `WhisperEngine.transcribeStream`, which
 * downmixes and resamples them natively.
 */
interface AudioCapture {
    /**
     * Prepares the platform audio session (permission / session category where applicable) and returns the format
     * [frames] will emit.
     *
     * @throws Exception if the microphone is unavailable (e.g. permission denied).
     */
    suspend fun prepare(): CaptureFormat

    /**
     * Cold flow of interleaved float PCM chunks in `[-1, 1]`. Collecting it opens the microphone; cancelling the
     * collection stops and releases it. Each emitted array is a fresh copy owned by the collector.
     */
    fun frames(): Flow<FloatArray>
}

/** The platform microphone through `kggml-audio`, or `null` when this platform has no supported capture path. */
fun platformAudioCapture(): AudioCapture? = MicrophoneAudioCapture()

/**
 * The microphone through `kggml-audio`'s [MicrophoneCapture] (Android `AudioRecord`, iOS `AVAudioEngine`, desktop
 * `javax.sound.sampled`): 16 kHz mono when the device supports it, else the nearest format it delivers, which
 * `transcribeStream` resamples natively.
 */
@OptIn(ExperimentalKggmlApi::class) // kggml-audio is experimental API.
class MicrophoneAudioCapture : AudioCapture {
    private val microphone = MicrophoneCapture(MicrophoneConfig(sampleRate = 16_000, chunkMs = 100))

    override suspend fun prepare(): CaptureFormat {
        requestMicrophonePermission()
        val format = microphone.format()
        return CaptureFormat(format.sampleRate, format.channels)
    }

    override fun frames(): Flow<FloatArray> = microphone.frames()
}

/**
 * Asks for microphone permission where the platform lets a library-level call do it (iOS); on Android `MainActivity`
 * requests `RECORD_AUDIO`, and desktops need none. A denied permission makes capture fail with a visible error.
 */
expect suspend fun requestMicrophonePermission()

/** Reads a local audio file fully into memory (no temporary copies are written). */
expect fun readAudioFile(path: String): ByteArray

/** Default model path shown in the Whisper Studio (e.g. from `KGGML_WHISPER_MODEL`), or empty. */
expect fun defaultWhisperModelPath(): String

/** Root-mean-square level of [chunk] in `[0, 1]` (input is clamped), used by the waveform visualizer. */
fun rmsLevel(chunk: FloatArray): Float {
    if (chunk.isEmpty()) return 0f
    var sum = 0.0
    for (sample in chunk) {
        val s = sample.coerceIn(-1f, 1f).toDouble()
        sum += s * s
    }
    return sqrt(sum / chunk.size).toFloat().coerceIn(0f, 1f)
}
