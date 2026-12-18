package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.TranscriptionEvent
import kotlinx.coroutines.async
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.SendChannel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.supervisorScope

// Offline transcription with progress and incremental segments (#409): WhisperEngine.transcribeEvents.

/** Receives the segments and progress of a [WhisperEngine.transcribeEvents] call, on the engine thread (#409). */
internal interface TranscriptionSink {
    /** [segment] is final; segments arrive in index order, each once. */
    fun onSegment(segment: WhisperSegment)

    /** [percent] (`0..100`) of the input has been decoded. */
    fun onProgress(percent: Int)
}

/**
 * The [WhisperTranscriptionListener] of one `kggml_whisper_transcribe_with_callbacks()` call: reads every announced
 * segment with [read] (inside the callback, while it is readable) into [segments] and passes it on to [sink].
 */
internal class SegmentAnnouncer(
    private val sink: TranscriptionSink,
    private val read: (index: Int) -> WhisperSegment,
) : WhisperTranscriptionListener {
    /** Segments read so far, in index order. */
    val segments: MutableList<WhisperSegment> = ArrayList()

    /** The failure that made a callback stop the decode, rethrown by the caller after the native call. */
    var failure: InferenceException? = null
        private set

    override fun onNewSegments(firstIndex: Int, count: Int): Int = report {
        for (index in segments.size until firstIndex + count) {
            val segment = read(index)
            segments += segment
            sink.onSegment(segment)
        }
    }

    override fun onProgress(percent: Int): Int = report { sink.onProgress(percent) }

    /** Runs [block]; a typed failure stops the decode (never unwinds through native frames) and is kept in [failure]. */
    private inline fun report(block: () -> Unit): Int = try {
        block()
        WhisperStatus.OK
    } catch (e: InferenceException) {
        failure = e
        WhisperStatus.NATIVE_FAILURE
    }
}

/**
 * Runs [run] (a transcription of input lasting [audioDurationMs]) with a [TranscriptionSink] and passes its events to
 * [onEvent] on the calling coroutine, in order: [TranscriptionEvent.CommittedSegment]s and strictly increasing
 * [TranscriptionEvent.Progress] events, then `Progress(100)` once [run] succeeded. The engine thread only queues them
 * (unbounded: at most one per segment and one per percent), so a slow [onEvent] never blocks the decoder. Events
 * queued before a failure of [run] are delivered before it is rethrown; [onEvent] throwing cancels [run] (the native
 * decode is aborted) and is rethrown.
 */
internal suspend fun transcribeReporting(
    audioDurationMs: Long,
    onEvent: suspend (TranscriptionEvent) -> Unit,
    run: suspend (TranscriptionSink) -> TranscriptionResult,
): TranscriptionResult = supervisorScope {
    // A supervisor scope: a failed decode must not cancel the loop before it delivered the events queued until then.
    val events = Channel<TranscriptionEvent>(Channel.UNLIMITED)
    val sink = EventSink(events, audioDurationMs)
    val decode = async {
        try {
            run(sink).also { sink.onProgress(PERCENT_DONE) }
        } finally {
            events.close()
        }
    }
    for (event in events) onEvent(event)
    decode.await()
}

/**
 * The event flow of [WhisperEngine.transcribeEvents]: the events of [transcribeReporting], then
 * [TranscriptionEvent.Completed]. An [InferenceException] ends the flow with a [TranscriptionEvent.Error]; an engine
 * closed before the call ran (its executor rejects the call) with an [InferenceCancelledException].
 */
internal fun transcriptionEvents(
    engine: WhisperEngine,
    audioDurationMs: Long,
    run: suspend (TranscriptionSink) -> TranscriptionResult,
): Flow<TranscriptionEvent> = channelFlow {
    val result = try {
        transcribeReporting(audioDurationMs, { send(it) }, run)
    } catch (e: InferenceException) {
        send(TranscriptionEvent.Error(e))
        return@channelFlow
    } catch (e: IllegalStateException) {
        if (!engine.isClosed) throw e
        send(TranscriptionEvent.Error(InferenceCancelledException("WhisperEngine was closed during transcribeEvents", e)))
        return@channelFlow
    }
    send(TranscriptionEvent.Completed(result.segments.size, result.audioDurationMs))
}

/** Turns [TranscriptionSink] callbacks into events of [out]; progress only when it increases. */
private class EventSink(private val out: SendChannel<TranscriptionEvent>, private val audioDurationMs: Long) :
    TranscriptionSink {
    /** Last reported percentage. Only touched by the engine thread and, after the run, by the same coroutine. */
    private var lastPercent = -1

    override fun onSegment(segment: WhisperSegment) = emit(segment.toEvent())

    override fun onProgress(percent: Int) {
        val value = percent.coerceIn(0, PERCENT_DONE)
        if (value <= lastPercent) return
        lastPercent = value
        emit(TranscriptionEvent.Progress(value, audioDurationMs * value / PERCENT_DONE))
    }

    private fun emit(event: TranscriptionEvent) {
        // An unlimited channel: fails only once the receiver is gone, when the decode is being cancelled anyway.
        val _ = out.trySend(event)
    }
}

private const val PERCENT_DONE = 100
