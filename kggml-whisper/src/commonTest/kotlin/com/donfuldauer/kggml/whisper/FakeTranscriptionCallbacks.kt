package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.testing.ConcurrentLog
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource

/**
 * The `kggml_whisper_transcribe_with_callbacks()` of [FakeWhisperBridge] (#409): runs the fake transcription, then
 * reports [progress] and the fake's segments to the listener, interleaved (p0, s0, p1, s1, ...), honouring aborts and
 * a listener stopping the decode like the native code.
 */
internal class FakeTranscriptionCallbacks(private val bridge: FakeWhisperBridge) {
    /** Progress values reported, interleaved with the segments. */
    var progress: List<Int> = listOf(0, 50)

    /** After announcing this many segments, the decode spins until its context is aborted (`-1`: never). */
    var blockAfterAnnounced: Int = -1

    /** `false`: no segment is announced, like whisper.cpp skipping a window's callback (DTW). */
    var announceSegments: Boolean = true

    /** Added to every announced index: `> 0` announces segments that do not exist, so reading them fails. */
    var announcedIndexOffset: Int = 0

    /** Calls received (also recorded in [FakeWhisperBridge.transcribes]). */
    val calls = ConcurrentLog<TranscribeCall>()

    /** [NativeWhisperBridge.transcribeWithCallbacks]. */
    fun transcribe(
        handle: Long,
        samples: FloatArray,
        count: Int,
        params: RawTranscribeParams,
        listener: WhisperTranscriptionListener,
    ): Int {
        calls.add(TranscribeCall(handle, samples, count, params))
        val status = bridge.transcribe(handle, samples, count, params)
        if (status != WhisperStatus.OK) return status
        val n = bridge.segmentCount(handle).value
        for (step in 0 until maxOf(n, progress.size)) {
            if (bridge.abortRequested(handle)) break
            progress.getOrNull(step)?.let { percent ->
                val stop = callback { listener.onProgress(percent) }
                if (stop != WhisperStatus.OK) return stopped(handle, stop)
            }
            if (step < n && announceSegments) {
                val stop = callback { listener.onNewSegments(step + announcedIndexOffset, 1) }
                if (stop != WhisperStatus.OK) return stopped(handle, stop)
            }
            if (step + 1 == blockAfterAnnounced) {
                val deadline = TimeSource.Monotonic.markNow() + 10.seconds
                while (!bridge.abortRequested(handle)) check(deadline.hasNotPassedNow()) { "decode never aborted" }
            }
        }
        return if (bridge.abortRequested(handle)) cancelled() else WhisperStatus.OK
    }

    /** The platform bridges never let an exception unwind through native frames: they drop it and stop the decode. */
    private inline fun callback(block: () -> Int): Int = try {
        block()
    } catch (_: Throwable) {
        WhisperStatus.NATIVE_FAILURE
    }

    private fun stopped(handle: Long, status: Int): Int {
        if (bridge.abortRequested(handle)) return cancelled()
        bridge.lastErrorMessage = "a transcription callback stopped the transcription with status $status"
        return status
    }

    private fun cancelled(): Int {
        bridge.lastErrorMessage = "transcription cancelled"
        return WhisperStatus.CANCELLED
    }
}
