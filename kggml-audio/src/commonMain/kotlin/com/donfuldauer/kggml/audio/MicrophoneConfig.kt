package com.donfuldauer.kggml.audio

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * What [MicrophoneCapture] asks the device for, how it cuts the audio into chunks and how much it buffers.
 *
 * @property sampleRate requested rate in Hz, `8_000..48_000` (default `16_000`, Whisper's rate). Android and the JVM
 *   fall back to the nearest supported rate when the device cannot deliver it ([MicrophoneCapture.format] reports
 *   the rate actually used); iOS and macOS always deliver it.
 * @property channels `1` (mono, the default) or `2` (stereo, interleaved).
 * @property chunkMs audio per emitted chunk in milliseconds, `10..1_000` (default `100`).
 * @property bufferChunks chunks buffered between the device and the collector, `2..1_000` (default `50`, 5 s of
 *   audio at the default [chunkMs]). The device keeps recording while the collector is busy; [overflow] decides
 *   what happens once this buffer is full.
 * @property overflow what happens when [bufferChunks] chunks are waiting for the collector.
 * @property appleSession how the library configures `AVAudioSession` on iOS (ignored on every other platform).
 */
@ExperimentalKggmlApi
public data class MicrophoneConfig(
    val sampleRate: Int = DEFAULT_SAMPLE_RATE,
    val channels: Int = 1,
    val chunkMs: Int = DEFAULT_CHUNK_MS,
    val bufferChunks: Int = DEFAULT_BUFFER_CHUNKS,
    val overflow: CaptureOverflow = CaptureOverflow.FAIL,
    val appleSession: AppleAudioSession = AppleAudioSession.RECORD,
) {
    init {
        require(sampleRate in MIN_SAMPLE_RATE..MAX_SAMPLE_RATE) {
            "sampleRate must be in $MIN_SAMPLE_RATE..$MAX_SAMPLE_RATE Hz, was $sampleRate"
        }
        require(channels in 1..2) { "channels must be 1 or 2, was $channels" }
        require(chunkMs in MIN_CHUNK_MS..MAX_CHUNK_MS) { "chunkMs must be in $MIN_CHUNK_MS..$MAX_CHUNK_MS, was $chunkMs" }
        require(bufferChunks in MIN_BUFFER_CHUNKS..MAX_BUFFER_CHUNKS) {
            "bufferChunks must be in $MIN_BUFFER_CHUNKS..$MAX_BUFFER_CHUNKS, was $bufferChunks"
        }
    }

    /** Limits and defaults of [MicrophoneConfig]. */
    public companion object {
        /** Default [sampleRate]: 16 kHz, the rate Whisper models run at. */
        public const val DEFAULT_SAMPLE_RATE: Int = 16_000

        /** Default [chunkMs]. */
        public const val DEFAULT_CHUNK_MS: Int = 100

        /** Default [bufferChunks]. */
        public const val DEFAULT_BUFFER_CHUNKS: Int = 50

        /** Lowest accepted [sampleRate] in Hz. */
        public const val MIN_SAMPLE_RATE: Int = 8_000

        /** Highest accepted [sampleRate] in Hz. */
        public const val MAX_SAMPLE_RATE: Int = 48_000

        /** Shortest accepted [chunkMs]. */
        public const val MIN_CHUNK_MS: Int = 10

        /** Longest accepted [chunkMs]. */
        public const val MAX_CHUNK_MS: Int = 1_000

        /** Fewest accepted [bufferChunks]. */
        public const val MIN_BUFFER_CHUNKS: Int = 2

        /** Most accepted [bufferChunks]. */
        public const val MAX_BUFFER_CHUNKS: Int = 1_000
    }
}

/**
 * A PCM format [MicrophoneCapture] delivers: 32-bit float samples in `[-1, 1]`, interleaved when [channels] is `2`.
 * Pass it on to `WhisperEngine.transcribeStream(frames, sampleRate = format.sampleRate, channels = format.channels)`.
 *
 * @property sampleRate frames per second, in Hz.
 * @property channels `1` or `2`.
 */
@ExperimentalKggmlApi
public data class CaptureFormat(val sampleRate: Int, val channels: Int) {
    init {
        require(sampleRate > 0) { "sampleRate must be > 0, was $sampleRate" }
        require(channels in 1..2) { "channels must be 1 or 2, was $channels" }
    }

    /**
     * Number of floats (frames × [channels]) in [durationMs] (`>= 0`) milliseconds of audio in this format.
     *
     * @throws IllegalArgumentException when [durationMs] is negative or the count does not fit an [Int].
     */
    public fun samplesIn(durationMs: Int): Int {
        require(durationMs >= 0) { "durationMs must be >= 0, was $durationMs" }
        val samples = sampleRate.toLong() * durationMs / MILLIS_PER_SECOND * channels
        require(samples <= Int.MAX_VALUE) { "$durationMs ms of $this is $samples samples, more than an array holds" }
        return samples.toInt()
    }
}

/** What [MicrophoneCapture.frames] does when [MicrophoneConfig.bufferChunks] chunks are waiting for the collector. */
@ExperimentalKggmlApi
public enum class CaptureOverflow {
    /**
     * End the flow with [AudioCaptureException.Reason.OVERFLOW] once the chunks already buffered are delivered: audio is
     * never dropped silently. The default, for transcription.
     */
    FAIL,

    /** Drop the oldest buffered chunk to make room for the newest one (for level meters and other live displays). */
    DROP_OLDEST,
}

/** How [MicrophoneCapture] handles the app's `AVAudioSession` on iOS. Ignored on Android, the JVM and macOS. */
@ExperimentalKggmlApi
public enum class AppleAudioSession {
    /**
     * Category `record`, mode `measurement`, option `duckOthers` (Apple's setup for speech recognition): the library
     * activates the session when capture starts and deactivates it, notifying other apps, when the last capture
     * using it ends. The default. An app has one session, so that deactivation also stops audio the app itself is
     * still playing: use [UNMANAGED] when the app plays audio beyond the capture.
     */
    RECORD,

    /**
     * Category `playAndRecord`, mode `default`, options `defaultToSpeaker`, `allowBluetooth` (HFP) and `duckOthers`,
     * for apps that also play audio while capturing: activated and deactivated like [RECORD].
     */
    PLAY_AND_RECORD,

    /**
     * The library never touches the session: the app configures and activates it (a record-capable category) before
     * collecting, and deactivates it afterwards.
     */
    UNMANAGED,
}

private const val MILLIS_PER_SECOND = 1_000
