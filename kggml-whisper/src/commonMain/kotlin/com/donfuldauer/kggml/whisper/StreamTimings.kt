package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.InferenceTimings
import kotlin.time.DurationUnit
import kotlin.time.TimeMark

// The timing statistics of WhisperEngine (#413): native per-state counters plus the engine thread's clock.

/** Where one or more stream decodes spent their time (#413): encoder and decoder ms, and the calls' engine time. */
internal data class StreamTimings(val encodeMs: Double = 0.0, val decodeMs: Double = 0.0, val totalMs: Double = 0.0) {
    /** These timings for [audioDurationMs] of audio. */
    fun toInferenceTimings(audioDurationMs: Long): InferenceTimings =
        InferenceTimings(encodeMs = encodeMs, decodeMs = decodeMs, totalMs = totalMs, audioDurationMs = audioDurationMs)
}

/** The duration of [frames] input frames at [sampleRate] Hz, in milliseconds. */
internal fun audioMs(frames: Int, sampleRate: Int): Long = frames.toLong() * MS_PER_SECOND / sampleRate

/** Milliseconds elapsed since this mark. */
internal fun TimeMark.elapsedMs(): Double = elapsedNow().toDouble(DurationUnit.MILLISECONDS)

/**
 * The native timings of the last transcription on context [handle] (#413), `null` when they cannot be read: timing
 * statistics are informational, so a failed read never fails a transcription that succeeded.
 */
internal fun NativeWhisperBridge.timingsOrNull(handle: Long): RawTimings? = timings(handle).takeIf { it.status == WhisperStatus.OK }

/** The native timings of the last decode on streaming [state] (#413), `null` when they cannot be read. */
internal fun NativeWhisperBridge.stateTimingsOrNull(state: Long): RawTimings? =
    stateTimings(state).takeIf { it.status == WhisperStatus.OK }

/** The [InferenceTimings] of a transcription that took [totalMs] on the engine thread, with its native [timings]. */
internal fun speechTimings(timings: RawTimings?, totalMs: Double, audioDurationMs: Long): InferenceTimings? =
    timings?.streamTimings(totalMs)?.toInferenceTimings(audioDurationMs)

/** These native timings as the [StreamTimings] of a call that took [totalMs] on the engine thread. */
internal fun RawTimings.streamTimings(totalMs: Double): StreamTimings = StreamTimings(encodeMs, decodeMs, totalMs)

/** The sum of [this] and [other]; `null` (unknown) as soon as one of them is. */
internal operator fun StreamTimings?.plus(other: StreamTimings?): StreamTimings? =
    if (this == null ||
        other == null
    ) {
        null
    } else {
        StreamTimings(encodeMs + other.encodeMs, decodeMs + other.decodeMs, totalMs + other.totalMs)
    }
