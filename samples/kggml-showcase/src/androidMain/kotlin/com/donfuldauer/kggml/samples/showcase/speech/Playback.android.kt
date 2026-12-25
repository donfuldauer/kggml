package com.donfuldauer.kggml.samples.showcase.speech

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import kotlin.time.Duration.Companion.milliseconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

actual fun platformAudioPlayback(): AudioPlayback = AudioPlayback { audio, sampleRate ->
    withContext(Dispatchers.IO) {
        val track = openTrack(sampleRate)
        try {
            track.play()
            var frames = 0L
            audio.collect { chunk ->
                var offset = 0
                while (offset < chunk.size) {
                    currentCoroutineContext().ensureActive()
                    // A tenth of a second at a time, so a stop takes effect at once.
                    val count = minOf(chunk.size - offset, sampleRate / Output.WRITES_PER_SECOND)
                    val written = track.write(chunk, offset, count, AudioTrack.WRITE_BLOCKING)
                    check(written > 0) { "AudioTrack.write failed ($written)" }
                    offset += written
                }
                frames += chunk.size
            }
            val unheard = frames - (track.playbackHeadPosition.toLong() and Output.UNSIGNED_INT)
            track.stop() // Plays out what was written, also when it never filled the buffer.
            delay((unheard * Output.MS_PER_SECOND / sampleRate + Output.LATENCY_MS).milliseconds)
        } finally {
            track.release() // Also silences what is still buffered.
        }
    }
}

private fun openTrack(sampleRate: Int): AudioTrack {
    val format = AudioFormat.Builder()
        .setSampleRate(sampleRate)
        .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
        .build()
    val minimum = AudioTrack.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT)
    check(minimum > 0) { "No audio output for $sampleRate Hz mono ($minimum)" }
    return AudioTrack.Builder()
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANT)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build(),
        )
        .setAudioFormat(format)
        .setBufferSizeInBytes(minimum * 2)
        .setTransferMode(AudioTrack.MODE_STREAM)
        .build()
}

private object Output {
    const val WRITES_PER_SECOND = 10
    const val MS_PER_SECOND = 1000L

    /** What the device's mixer and speaker still hold when the track has played its last frame. */
    const val LATENCY_MS = 200L

    /** `playbackHeadPosition` is an unsigned 32-bit count. */
    const val UNSIGNED_INT = 0xFFFF_FFFFL
}
