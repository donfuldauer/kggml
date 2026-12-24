package com.donfuldauer.kggml.samples.showcase.whisper

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch

/**
 * Records [capture] in memory until [stop] completes or [maxSeconds] are reached, calling [onLength] with the length so
 * far in milliseconds. Returns the interleaved PCM in [format], or `null` when not a single frame arrived.
 */
suspend fun recordClip(
    capture: AudioCapture,
    format: CaptureFormat,
    stop: CompletableDeferred<Unit>,
    maxSeconds: Int,
    onLength: (Long) -> Unit,
): FloatArray? {
    val limit = format.sampleRate * format.channels * maxSeconds
    val chunks = ArrayList<FloatArray>()
    var total = 0
    coroutineScope {
        val pump = launch {
            capture.frames().collect { chunk ->
                val take = minOf(chunk.size, limit - total)
                if (take > 0) {
                    chunks += if (take == chunk.size) chunk else chunk.copyOf(take)
                    total += take
                    onLength(format.durationMs(total))
                }
                if (total >= limit) stop.complete(Unit)
            }
        }
        val stopper = launch {
            stop.await()
            pump.cancel()
        }
        pump.join()
        stopper.cancel()
    }
    val size = total / format.channels * format.channels
    if (size == 0) return null
    val samples = FloatArray(size)
    var offset = 0
    for (chunk in chunks) {
        val count = minOf(chunk.size, size - offset)
        chunk.copyInto(samples, offset, 0, count)
        offset += count
    }
    return samples
}
