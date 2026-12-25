package com.donfuldauer.kggml.samples.showcase.speech

import javax.sound.sampled.AudioFormat
import javax.sound.sampled.AudioSystem
import kotlin.time.Duration.Companion.milliseconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

actual fun platformAudioPlayback(): AudioPlayback = AudioPlayback { audio, sampleRate ->
    withContext(Dispatchers.IO) {
        // Java Sound plays no float PCM everywhere: 16-bit little-endian mono.
        val format = AudioFormat(sampleRate.toFloat(), Short.SIZE_BITS, 1, true, false)
        AudioSystem.getSourceDataLine(format).use { line ->
            line.open(format)
            line.start()
            var frames = 0L
            audio.collect { chunk ->
                val bytes = pcm16(chunk)
                var offset = 0
                while (offset < bytes.size) {
                    currentCoroutineContext().ensureActive()
                    // A tenth of a second at a time, so a stop takes effect at once.
                    offset +=
                        line.write(bytes, offset, minOf(bytes.size - offset, sampleRate / Output.WRITES_PER_SECOND * Short.SIZE_BYTES))
                }
                frames += chunk.size
            }
            // Not drain(): it cannot be cancelled.
            val unheard = (frames - line.longFramePosition).coerceAtLeast(0)
            delay((unheard * Output.MS_PER_SECOND / sampleRate + Output.LATENCY_MS).milliseconds)
        }
    }
}

/** [samples] in `[-1, 1]` as signed 16-bit little-endian PCM. */
internal fun pcm16(samples: FloatArray): ByteArray {
    val bytes = ByteArray(samples.size * Short.SIZE_BYTES)
    samples.forEachIndexed { i, sample ->
        val value = (sample.coerceIn(-1f, 1f) * Short.MAX_VALUE).toInt()
        bytes[2 * i] = value.toByte()
        bytes[2 * i + 1] = (value shr Byte.SIZE_BITS).toByte()
    }
    return bytes
}

private object Output {
    const val WRITES_PER_SECOND = 10
    const val MS_PER_SECOND = 1000L

    /** What the sound card still holds when the line has played its last frame. */
    const val LATENCY_MS = 100L
}
