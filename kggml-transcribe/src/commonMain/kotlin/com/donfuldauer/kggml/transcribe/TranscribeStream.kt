package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.SpeechStreamOptions
import com.donfuldauer.kggml.core.SpeechToTextEngine
import com.donfuldauer.kggml.core.SpeechVadConfig
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.speech.EnergyFrameClassifier
import com.donfuldauer.kggml.core.speech.SpeechTurn
import com.donfuldauer.kggml.core.speech.SpeechTurnDetector
import com.donfuldauer.kggml.core.speech.TurnLimits
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.SendChannel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * One [TranscribeEngine.transcribeStream] collection. It runs as a whole inside one serial block on the engine thread:
 * the audio flow is collected there (its upstream on [audioDispatcher]), converted to 16 kHz mono, and fed to the
 * native stream in steps of at least [FEED_SAMPLES].
 *
 * ```
 * audio chunk ─▶ resampler ─▶ (VAD turns) ─▶ stream_feed ─▶ committed delta ─▶ CommittedSegment
 *                                                        └─▶ tentative text  ─▶ PartialHypothesis
 * turn end / end of audio ─▶ stream_finalize ─▶ last CommittedSegment ─▶ (end of audio) Completed
 * ```
 *
 * A model that does not stream ([nativeStreaming] `false`) is transcribed turn by turn with `kggml_transcribe_run`.
 * Failures ([InferenceException], from native code or the audio flow) end the flow with a terminal
 * [TranscriptionEvent.Error]; cancellation propagates.
 */
@Suppress("TooManyFunctions", "LongParameterList") // One function per pipeline step; the engine passes its state.
internal class TranscribeStream(
    private val engine: TranscribeEngine,
    private val bridge: NativeTranscribeBridge,
    private val sampleRate: Int,
    private val channels: Int,
    private val language: String?,
    private val options: SpeechStreamOptions,
    private val nativeStreaming: Boolean,
    private val out: SendChannel<TranscriptionEvent>,
    /** Where the audio flow's upstream runs (never the engine thread, which waits for native work). */
    private val audioDispatcher: CoroutineDispatcher = Dispatchers.Default,
) {
    private val partials = options.partialIntervalMs > 0
    private val convert = sampleRate != SpeechToTextEngine.SAMPLE_RATE || channels != 1
    private var resampler = 0L
    private var converted = FloatArray(0)

    /** Input frames received, for [TranscriptionEvent.Completed.audioDurationMs]. */
    private var inputFrames = 0L

    // Audio waiting to be fed (streaming without VAD): fed once it holds FEED_SAMPLES.
    private var pending = FloatArray(FEED_SAMPLES * 2)
    private var pendingCount = 0

    /** Most audio of one native stream or turn: only Moonshine decodes have a limit. */
    private val maxDecodeSamples = maxDecodeSamples(engine.modelInfo.family)

    // VAD: turns committed by the detector during the last accept(), and how much of the turn in progress was fed.
    private val turns = ArrayDeque<SpeechTurn>()
    private var fedInTurn = 0
    private var turnScratch = FloatArray(0)
    private val detector: SpeechTurnDetector? = if (nativeStreaming && options.vad == null) {
        null
    } else {
        detector(options.vad ?: SpeechVadConfig())
    }

    // The native stream: active flag, stream position (16 kHz samples) of its first sample, samples fed so far.
    private var streamActive = false
    private var streamBase = 0L
    private var streamFed = 0L
    private var emittedBytes = 0
    private var segmentStartMs = 0L
    private var lastPartial = ""
    private var segments = 0

    /** Runs the whole collection; emits a terminal [TranscriptionEvent.Error] for an [InferenceException]. */
    suspend fun run(audioFlow: Flow<FloatArray>) {
        try {
            if (convert) {
                val created = bridge.resamplerCreate(sampleRate, channels)
                bridge.checkPcm(created.status, "kggml_pcm_resampler_create")
                resampler = created.handle
            }
            collect(audioFlow)
            endOfAudio()
            out.send(TranscriptionEvent.Completed(segments, inputFrames * MS_PER_SECOND / sampleRate))
        } catch (e: CancellationException) {
            throw e
        } catch (e: InferenceException) {
            out.send(TranscriptionEvent.Error(e))
        } finally {
            withContext(NonCancellable) { release() }
        }
    }

    /**
     * Collects [audioFlow] until it ends. [TranscribeEngine.close] stops a collection that is waiting for audio: it
     * then fails with the engine's closed error. A [CancellationException] the flow itself raises (e.g. a timeout in it)
     * is rethrown.
     */
    private suspend fun collect(audioFlow: Flow<FloatArray>) = coroutineScope {
        var cancellation: CancellationException? = null
        val collector = launch {
            try {
                // flowOn queues chunks: each is copied before emit() returns, as the flow may reuse its buffer.
                audioFlow.map { it.copyOf() }.flowOn(audioDispatcher).collect(::accept)
            } catch (e: CancellationException) {
                cancellation = e
                throw e
            }
        }
        val watcher = launch {
            engine.closedSignal.await()
            collector.cancel()
        }
        collector.join()
        watcher.cancel()
        // While this scope lives, the collector is cancelled by the watcher or by the audio flow's own cancellation.
        if (collector.isCancelled) throw cancellation?.takeUnless { engine.isClosed } ?: engine.closedError()
    }

    private suspend fun accept(chunk: FloatArray) {
        if (chunk.size % channels != 0) {
            throw InvalidInputException("audio chunk size (${chunk.size}) is not a multiple of channels ($channels)")
        }
        if (chunk.isEmpty()) return
        val frames = chunk.size / channels
        inputFrames += frames
        if (!convert) return audio(chunk, chunk.size)
        val capacity = bridge.resamplerMaxOutput(resampler, frames)
        val result = bridge.resamplerProcess(resampler, chunk, frames, channels, outputBuffer(capacity))
        bridge.checkPcm(result.status, "kggml_pcm_resampler_process")
        audio(converted, result.value)
    }

    private suspend fun endOfAudio() {
        if (convert) {
            val result = bridge.resamplerFlush(resampler, outputBuffer(bridge.resamplerMaxOutput(resampler, 0)))
            bridge.checkPcm(result.status, "kggml_pcm_resampler_flush")
            audio(converted, result.value)
        }
        val gate = detector
        if (gate == null) {
            feedPending()
            if (streamActive) finalizeStream()
        } else {
            val _ = gate.flush() // a turn in progress is queued (or there was none)
            processTurns()
        }
    }

    /** The resampler's output buffer, grown to hold [capacity] samples. */
    private fun outputBuffer(capacity: Long): FloatArray {
        if (capacity < 0 || capacity > Int.MAX_VALUE) throw InvalidInputException("audio chunk too large to resample")
        if (converted.size < capacity) converted = FloatArray(capacity.toInt())
        return converted
    }

    /** `samples[0 until count]` of 16 kHz mono audio. */
    private suspend fun audio(samples: FloatArray, count: Int) {
        if (count == 0) return
        val gate = detector
        if (gate == null) return buffer(samples, count) // native feeds reject non-finite samples themselves
        // The energy gate would classify a non-finite frame as silence and never pass it to native code.
        for (i in 0 until count) {
            if (!samples[i].isFinite()) throw InvalidInputException("audio sample ${samples[i]} is not finite")
        }
        gate.accept(samples, 0, count)
        processTurns()
    }

    // ---- streaming without VAD: one native stream over the whole audio ----

    private suspend fun buffer(samples: FloatArray, count: Int) {
        if (pendingCount + count > pending.size) pending = pending.copyOf(maxOf(pending.size * 2, pendingCount + count))
        samples.copyInto(pending, pendingCount, 0, count)
        pendingCount += count
        if (pendingCount >= FEED_SAMPLES) feedPending()
    }

    /** Feeds the buffered audio; a native stream that reaches [maxDecodeSamples] ends and the next one starts there. */
    private suspend fun feedPending() {
        val total = pendingCount
        pendingCount = 0
        var offset = 0
        while (offset < total) {
            if (!streamActive) beginStream(base = streamBase + streamFed)
            val count = minOf((total - offset).toLong(), maxDecodeSamples - streamFed).toInt()
            feed(pending, offset, count)
            offset += count
            if (streamFed >= maxDecodeSamples) finalizeStream()
        }
    }

    // ---- with VAD (or a model that does not stream): one native stream / run per speech turn ----

    private fun detector(vad: SpeechVadConfig): SpeechTurnDetector = SpeechTurnDetector(
        classifier = EnergyFrameClassifier(vad.frameMs * SpeechToTextEngine.SAMPLE_RATE / MS_PER_SECOND.toInt(), vad.speechThreshold),
        limits = TurnLimits(
            minSpeechMs = vad.minSpeechMs,
            trailingSilenceMs = vad.trailingSilenceMs,
            preRollMs = vad.preRollMs,
            // Never a turn longer than one decode can take.
            maxTurnMs = msOf(minOf(vad.maxTurnMs * SAMPLES_PER_MS, maxDecodeSamples)).toInt(),
            minTurnSamples = MIN_RUN_SAMPLES,
        ),
        onTurn = turns::addLast,
    )

    /** Transcribes the turns the detector committed, then feeds the turn in progress (streaming models). */
    private suspend fun processTurns() {
        while (turns.isNotEmpty()) {
            val turn = turns.removeFirst()
            if (nativeStreaming) finishTurn(turn) else runTurn(turn)
        }
        if (nativeStreaming) feedActiveTurn()
    }

    /** Feeds the part of [turn] not fed yet and ends its native stream. */
    private suspend fun finishTurn(turn: SpeechTurn) {
        if (!streamActive) beginStream(base = turn.startSample)
        if (turn.audioSamples > fedInTurn) feed(turn.samples, fedInTurn, turn.audioSamples - fedInTurn)
        fedInTurn = 0
        finalizeStream()
    }

    /** Feeds the turn in progress once at least [FEED_SAMPLES] of it are new. */
    private suspend fun feedActiveTurn() {
        val gate = detector ?: return
        val available = gate.activeTurnSamples
        if (available - fedInTurn < FEED_SAMPLES) return
        if (turnScratch.size < available) turnScratch = FloatArray(maxOf(available, turnScratch.size * 2))
        val copied = gate.copyActiveTurn(turnScratch)
        if (!streamActive) beginStream(base = gate.activeTurnStartSample)
        feed(turnScratch, fedInTurn, copied - fedInTurn)
        fedInTurn = copied
    }

    /** A model that does not stream: one `kggml_transcribe_run` per turn (zero-padded to [MIN_RUN_SAMPLES]). */
    private suspend fun runTurn(turn: SpeechTurn) {
        val status = engine.abortable(bridge) { bridge.run(engine.context, turn.samples, turn.samples.size, language) }
        engine.throwOnFailure(bridge, status, "kggml_transcribe_run")
        val result = bridge.result(engine.context)
        bridge.check(result.status, "kggml_transcribe_text", engine.activeBackend)
        val text = decodeUtf8(result.text)
        if (text.isBlank()) return
        val start = msOf(turn.startSample)
        out.send(TranscriptionEvent.CommittedSegment(segments++, text, start, start + turn.audioDurationMs))
    }

    // ---- the native stream ----

    private suspend fun beginStream(base: Long) {
        val interval = if (partials) options.partialIntervalMs else DEFAULT_DECODE_INTERVAL
        val chunk = engine.options.streamChunkMs ?: DEFAULT_CHUNK
        val status = engine.abortable(bridge) { bridge.streamBegin(engine.context, language, interval, chunk) }
        engine.throwOnFailure(bridge, status, "kggml_transcribe_stream_begin")
        streamActive = true
        streamBase = base
        streamFed = 0
        emittedBytes = 0
        segmentStartMs = msOf(base)
        lastPartial = ""
    }

    private suspend fun feed(samples: FloatArray, offset: Int, count: Int) {
        val result = engine.abortable(bridge) { bridge.streamFeed(engine.context, samples, offset, count) }
        // A failed feed ends the native stream, except INVALID_ARGUMENT (rejected input), which leaves it active for
        // release() to reset.
        if (result.status != TranscribeStatus.OK && result.status != TranscribeStatus.INVALID_ARGUMENT) {
            streamActive = false
        }
        engine.throwOnFailure(bridge, result.status, "kggml_transcribe_stream_feed")
        streamFed += count
        if (result.changed) publish(final = false)
    }

    private suspend fun finalizeStream() {
        val status = engine.abortable(bridge) { bridge.streamFinalize(engine.context) }
        streamActive = false
        engine.throwOnFailure(bridge, status, "kggml_transcribe_stream_finalize")
        publish(final = true)
    }

    /**
     * Emits the committed text that arrived since the last segment (complete UTF-8 characters only; whitespace waits
     * for the next word) and, unless [final], the hypothesis after it when it changed.
     */
    private suspend fun publish(final: Boolean) {
        val text = bridge.streamText(engine.context)
        bridge.check(text.status, "kggml_transcribe_stream_text", engine.activeBackend)
        val committed = text.committed
        val now = msOf(streamBase + streamFed).coerceAtLeast(segmentStartMs)
        val end = completeUtf8Prefix(committed, committed.size)
        if (end > emittedBytes) {
            val delta = decodeUtf8(committed, emittedBytes, end)
            if (delta.isNotBlank()) {
                emittedBytes = end
                out.send(TranscriptionEvent.CommittedSegment(segments++, delta, segmentStartMs, now))
                segmentStartMs = now
                lastPartial = ""
            }
        }
        if (final || !partials) return
        val hypothesis = decodeUtf8(committed, emittedBytes, committed.size) + decodeUtf8(text.tentative)
        if (hypothesis.isBlank() || hypothesis == lastPartial) return
        lastPartial = hypothesis
        out.send(TranscriptionEvent.PartialHypothesis(hypothesis, segmentStartMs, now))
    }

    /** Abandons an unfinished native stream and frees the resampler. Runs on the engine thread, never throws. */
    private fun release() {
        if (streamActive) {
            streamActive = false
            val _ = bridge.streamReset(engine.context) // best effort: the context stays usable either way
        }
        if (resampler != 0L) {
            bridge.resamplerFree(resampler)
            resampler = 0L
        }
    }

    internal companion object {
        /** Smallest feed: 100 ms of 16 kHz audio (each feed costs a roughly fixed amount of work). */
        const val FEED_SAMPLES = 1_600

        /**
         * Shortest one-shot run, 100 ms (shorter audio is zero-padded): the parakeet front end rejects less than one 10 ms mel hop, which a
         * short clip has and a turn split at its maximum length can leave when the audio ends.
         */
        const val MIN_RUN_SAMPLES = 1_600

        /** `min_decode_interval_ms` for the family's own cadence (no partial hypotheses requested). */
        const val DEFAULT_DECODE_INTERVAL = -1

        /** `chunk_ms` for the model's default stream chunk size ([TranscribeEngineOptions.streamChunkMs] = `null`). */
        const val DEFAULT_CHUNK = -1

        const val MS_PER_SECOND = 1_000L

        private const val SAMPLES_PER_MS = SpeechToTextEngine.SAMPLE_RATE / MS_PER_SECOND

        /**
         * The most audio one Moonshine decode covers (transcribe.cpp's `max_audio_ms`: 4,096 encoder positions of
         * 20 ms); a native stream ignores the audio after it, so a VAD turn is split there and a stream without VAD
         * continues in a new native stream.
         */
        const val MAX_DECODE_MS = 81_920

        /** [MAX_DECODE_MS] in 16 kHz samples. */
        const val MAX_DECODE_SAMPLES = MAX_DECODE_MS * SpeechToTextEngine.SAMPLE_RATE / MS_PER_SECOND

        /** The only family with a decode limit ([TranscribeModelInfo.family]). */
        private const val MOONSHINE_FAMILY = "moonshine_streaming"

        /** The most 16 kHz samples one decode of a [family] model covers; `Long.MAX_VALUE` when it has no limit. */
        fun maxDecodeSamples(family: String): Long = if (family == MOONSHINE_FAMILY) MAX_DECODE_SAMPLES else Long.MAX_VALUE

        fun msOf(sample: Long): Long = sample * MS_PER_SECOND / SpeechToTextEngine.SAMPLE_RATE
    }
}
