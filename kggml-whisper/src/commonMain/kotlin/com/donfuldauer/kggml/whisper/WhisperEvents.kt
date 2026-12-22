package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.TranscriptionEvent
import kotlinx.coroutines.async
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.SendChannel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.supervisorScope

// Offline transcription with progress and incremental segments (#409): WhisperEngine.transcribeEvents and
// WhisperEngine.transcribe with onEvent.

/**
 * [WhisperEngine.transcribe] that also reports its progress and every segment as soon as it is final (#409), e.g. to
 * fill a progress bar and the transcript of a long file while keeping the full [TranscriptionResult] (with its
 * [TranscriptionResult.language] and [TranscriptionResult.speechRegions]) at the end.
 *
 * [onEvent] runs on the calling coroutine, in order, with the [TranscriptionEvent.Progress] and
 * [TranscriptionEvent.CommittedSegment] events [WhisperEngine.transcribeEvents] emits (never `Completed` or `Error`:
 * the call returns the result or throws); the last is `Progress(100)`. The decoder only queues the events, so a slow
 * [onEvent] never blocks it. Throwing from [onEvent] aborts the native decode and is rethrown. Cancelling the caller
 * aborts it too; the events delivered before stay valid. See the [WhisperEngine.transcribe] overload without [onEvent]
 * for the input, the exceptions and the result.
 *
 * Experimental (#409): progress reporting may change.
 */
@ExperimentalKggmlApi
public suspend fun WhisperEngine.transcribe(
    samples: FloatArray,
    sampleRate: Int = WhisperEngine.SAMPLE_RATE,
    channels: Int = 1,
    options: TranscriptionOptions = TranscriptionOptions.DEFAULT,
    onEvent: suspend (TranscriptionEvent) -> Unit,
): TranscriptionResult {
    val input = checkedInput(PcmSamples.F32(samples), sampleRate, channels, options)
    return transcribeReporting(input.audioDurationMs, onEvent) { sink -> transcribeChecked(input, sink) }
}

/**
 * [WhisperEngine.transcribe] of interleaved signed 16-bit PCM that reports its progress and segments to [onEvent]; see
 * the `FloatArray` overload with [onEvent].
 *
 * Experimental (#409): progress reporting may change.
 */
@ExperimentalKggmlApi
public suspend fun WhisperEngine.transcribe(
    samples: ShortArray,
    sampleRate: Int = WhisperEngine.SAMPLE_RATE,
    channels: Int = 1,
    options: TranscriptionOptions = TranscriptionOptions.DEFAULT,
    onEvent: suspend (TranscriptionEvent) -> Unit,
): TranscriptionResult {
    val input = checkedInput(PcmSamples.S16(samples), sampleRate, channels, options)
    return transcribeReporting(input.audioDurationMs, onEvent) { sink -> transcribeChecked(input, sink) }
}

/**
 * Transcribes interleaved float PCM in `[-1, 1]` like [WhisperEngine.transcribe], reporting progress and segments as
 * they are decoded (#409): for long audio such as a podcast, a meeting or a voice memo, an app can show a progress bar
 * and the transcript so far, and stop early keeping what was already transcribed.
 *
 * Each collection runs one transcription on the engine's thread, serialized with every other call; the flow is cold, so
 * [samples] is read when it is collected and must not change until the collection ends. Events, in order:
 * - [TranscriptionEvent.Progress] — the share of the input decoded so far, strictly increasing (whisper.cpp reports it
 *   once per 30 s decoder window), and `100` once the decode finished.
 * - [TranscriptionEvent.CommittedSegment] — each segment as soon as whisper.cpp finalizes it, indices from 0, times in
 *   milliseconds from the start of [samples], with its words when [TranscriptionOptions.timestamps] asks for them. They
 *   equal the segments [WhisperEngine.transcribe] returns for the same input and options.
 * - [TranscriptionEvent.Completed] — the segment count and the input's duration; the last event.
 * - [TranscriptionEvent.Error] — a typed [com.donfuldauer.kggml.core.InferenceException] (malformed audio, options the
 *   native layer rejects, a native failure, or [WhisperEngine.abortActiveTranscription] / [WhisperEngine.close] of the
 *   engine, reported as [InferenceCancelledException]). It is terminal: no event follows it and the flow then completes
 *   normally.
 *
 * Cancelling the collector (e.g. `take`, `first`, or cancelling its scope) aborts the native decode through
 * whisper.cpp's abort callback, which stops it within one graph computation; the segments emitted before stay valid.
 * Events are buffered without bound (one per segment and at most one per percent), so a slow collector never blocks the
 * decoder.
 *
 * Experimental (#409): progress reporting and this function's events may change.
 *
 * @param samples interleaved samples; `samples.size` must be a multiple of [channels].
 * @param sampleRate input sample rate in Hz, `1000..384000`.
 * @param channels interleaved channel count, `1..8`.
 * @throws IllegalArgumentException immediately if [TranscriptionOptions.vad] is set on an engine without
 *   [WhisperEngineOptions.vadModelPath] ([WhisperEngine.hasVadModel] `false`).
 * @throws InvalidInputException immediately for an unsupported [sampleRate] / [channels], a sample count that is not a
 *   multiple of [channels], a language the model does not support ([TranscriptionOptions.language]) or
 *   [TranscriptionOptions.translate] on an English-only model.
 * @throws IllegalStateException immediately if the engine is closed.
 */
@ExperimentalKggmlApi
public fun WhisperEngine.transcribeEvents(
    samples: FloatArray,
    sampleRate: Int = WhisperEngine.SAMPLE_RATE,
    channels: Int = 1,
    options: TranscriptionOptions = TranscriptionOptions.DEFAULT,
): Flow<TranscriptionEvent> {
    val input = checkedInput(PcmSamples.F32(samples), sampleRate, channels, options)
    return transcriptionEvents(this, input.audioDurationMs) { sink -> transcribeChecked(input, sink) }
}

/**
 * [WhisperEngine.transcribeEvents] for interleaved signed 16-bit PCM (normalized as `sample / 32768`), read in place by
 * the native converter. See the `FloatArray` overload for the event contract.
 *
 * Experimental (#409): progress reporting and this function's events may change.
 */
@ExperimentalKggmlApi
public fun WhisperEngine.transcribeEvents(
    samples: ShortArray,
    sampleRate: Int = WhisperEngine.SAMPLE_RATE,
    channels: Int = 1,
    options: TranscriptionOptions = TranscriptionOptions.DEFAULT,
): Flow<TranscriptionEvent> {
    val input = checkedInput(PcmSamples.S16(samples), sampleRate, channels, options)
    return transcriptionEvents(this, input.audioDurationMs) { sink -> transcribeChecked(input, sink) }
}

/** The PCM of one transcription: interleaved float or signed 16-bit samples, read in place by native code. */
internal sealed interface PcmSamples {
    /** Number of interleaved samples. */
    val size: Int

    /** Float PCM in `[-1, 1]`. */
    class F32(val samples: FloatArray) : PcmSamples {
        override val size: Int get() = samples.size
    }

    /** Signed 16-bit PCM. */
    class S16(val samples: ShortArray) : PcmSamples {
        override val size: Int get() = samples.size
    }
}

/**
 * A transcription's input, checked before anything is queued: [frames] frames of [samples] at [sampleRate] Hz and
 * [channels] channels, transcribed with [options] (language normalized).
 */
internal class CheckedInput(
    val samples: PcmSamples,
    val sampleRate: Int,
    val channels: Int,
    val frames: Int,
    val options: TranscriptionOptions,
) {
    /** Duration of the input (before the >= 1000 ms zero-padding floor). */
    val audioDurationMs: Long get() = frames.toLong() * MS_PER_SECOND / sampleRate

    /** Converts [samples] natively to 16 kHz mono float into [out]. */
    fun convert(bridge: NativeWhisperBridge, out: FloatArray): RawIntResult = when (samples) {
        is PcmSamples.F32 -> bridge.convertF32(samples.samples, frames, channels, sampleRate, out)
        is PcmSamples.S16 -> bridge.convertS16(samples.samples, frames, channels, sampleRate, out)
    }
}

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
    var failure: Throwable? = null
        private set

    override fun onNewSegments(firstIndex: Int, count: Int): Int = report {
        for (index in segments.size until firstIndex + count) {
            val segment = read(index)
            segments += segment
            sink.onSegment(segment)
        }
    }

    override fun onProgress(percent: Int): Int = report { sink.onProgress(percent) }

    /** Runs [block]; a failure stops the decode (never unwinds through native frames) and is kept in [failure]. */
    private fun report(block: () -> Unit): Int {
        // Any Throwable, not only the typed ones: the platform bridges would drop it.
        failure = runCatching(block).exceptionOrNull() ?: return WhisperStatus.OK
        return WhisperStatus.NATIVE_FAILURE
    }
}

/**
 * Runs [run] (a transcription of input lasting [audioDurationMs]) with a [TranscriptionSink] and passes its events to
 * [onEvent] on the calling coroutine, in order: [TranscriptionEvent.CommittedSegment]s and strictly increasing
 * [TranscriptionEvent.Progress] events, then `Progress(100)` once [run] succeeded. The engine thread only queues them
 * (unbounded: at most one per segment and one per percent), so a slow [onEvent] never blocks the decoder. Events queued
 * before a failure of [run] are delivered before it is rethrown; [onEvent] throwing cancels [run] (the native decode is
 * aborted) and is rethrown.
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
    send(TranscriptionEvent.Completed(result.segments.size, result.audioDurationMs, result.timings))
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
