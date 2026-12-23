package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionWord
import com.donfuldauer.kggml.core.speech.OverflowPolicy
import com.donfuldauer.kggml.core.speech.PcmRingBuffer
import com.donfuldauer.kggml.core.speech.SpeechTurn
import com.donfuldauer.kggml.whisper.streaming.SileroFrameClassifier
import com.donfuldauer.kggml.whisper.streaming.VadDetector
import com.donfuldauer.kggml.whisper.streaming.WindowFloor
import com.donfuldauer.kggml.whisper.streaming.vadTurnDetector
import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.AtomicLong
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.plusAssign
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.ProducerScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** The audio source of a [WhisperStream]. */
internal sealed interface StreamSource {
    class F32(val flow: Flow<FloatArray>) : StreamSource

    class S16(val flow: Flow<ShortArray>) : StreamSource
}

/**
 * One [WhisperEngine.transcribeStream] pipeline (a fresh instance per call; every collection of [flow] runs its own
 * independent pipeline with its own native state):
 *
 * ```
 * audio Flow ─(producer: native streaming resampler)─▶ PcmRingBuffer ─(consumer)─▶ SpeechTurnDetector (energy, or the
 *     stream's own Silero VAD on the engine thread, #302)
 *     ├─ turn in progress, every partialStep of new audio ─▶ decode (single segment, no timestamps) ─▶ Partial
 *     └─ finished turn ─▶ decode with carried prompt tokens ─▶ CommittedSegment… ─▶ prompt history
 * end of audio ─▶ VAD flush ─▶ last turn ─▶ Completed
 * ```
 *
 * The producer and the consumer are separate coroutines joined only by the lock-free single-producer /
 * single-consumer ring buffer and two conflated wake-up channels, so audio keeps being ingested (and resampled)
 * while the consumer waits for a decode on the engine thread. A full ring buffer suspends the producer.
 */
internal class WhisperStream(
    private val engine: WhisperEngine,
    private val bridges: WhisperBridgeHolder,
    private val sampleRate: Int,
    private val channels: Int,
    private val options: StreamingOptions,
    private val source: StreamSource,
) {
    fun flow(): Flow<TranscriptionEvent> = channelFlow { Collection(this).run() }.flowOn(Dispatchers.Default)

    /** State of one collection. */
    private inner class Collection(private val out: ProducerScope<TranscriptionEvent>) {
        private val ring = PcmRingBuffer(WindowFloor.samplesForMs(options.bufferMs), OverflowPolicy.DROP_NEWEST)
        private val dataSignal = Channel<Unit>(Channel.CONFLATED)
        private val spaceSignal = Channel<Unit>(Channel.CONFLATED)
        private val inputDone = AtomicBoolean(false)
        private val inputFrames = AtomicLong(0L)

        /** What the consumer fails with: a pipeline failure, or a [CancellationException] of the audio flow's own. */
        private val producerError = AtomicReference<Exception?>(null)

        private val pendingTurns = ArrayDeque<SpeechTurn>()
        private val silero = options.vad.detector as? VadDetector.Silero

        /** The probabilities of the stream's Silero VAD while [engine]'s classifyStream runs a drain (#302). */
        private var sileroProbabilities: ((FloatArray, Int) -> FloatArray)? = null
        private val vad = if (silero == null) {
            vadTurnDetector(options.vad) { pendingTurns.addLast(it) }
        } else {
            val classifier = SileroFrameClassifier(
                frameSamples = VadDetector.Silero.WINDOW_SAMPLES,
                threshold = silero.threshold,
                negativeThreshold = silero.negativeThreshold,
            ) { frames, samples -> checkNotNull(sileroProbabilities) { "Silero VAD used outside a drain" }(frames, samples) }
            vadTurnDetector(options.vad, classifier) { pendingTurns.addLast(it) }
        }
        private val partialStepSamples = WindowFloor.samplesForMs(options.partialStepMs)
        private val partialOptions = options.transcription.copy(
            singleSegment = true,
            noTimestamps = true,
            temperatureIncrement = 0f, // one greedy pass: partials are about latency, not robustness
            // One decoder (#300), also at a temperature > 0: beam search or best-of would multiply partial latency.
            decoding = WhisperDecoding.Greedy(bestOf = 1),
            timestamps = null, // partials stay timestamp-free for latency (#303)
        )
        private var partialBuffer = FloatArray(0)
        private var partialTurnStart = -1L
        private var partialTurnSamples = 0
        private var committed = 0

        /** The sums over every decode of the stream, partials included (#413). */
        private var timings: StreamTimings? = StreamTimings()

        /** With automatic language: the language of the last committed turn, reused by partial decodes. */
        private val autoLanguage = options.transcription.language.let { it == null || it == WhisperLanguages.AUTO }
        private var lastLanguage: String? = null

        suspend fun run() {
            val slot = try {
                engine.openStream(silero = silero != null) { dataSignal.trySend(Unit) }
            } catch (e: CancellationException) {
                throw e // a CancellationException is an IllegalStateException: never treat it as "closed"
            } catch (e: IllegalStateException) {
                if (!engine.isClosed) throw e
                out.send(TranscriptionEvent.Error(closedError()))
                return
            } catch (e: InferenceException) {
                out.send(TranscriptionEvent.Error(e))
                return
            }
            val prompt = PromptHistory(if (options.carryPromptTokens) minOf(options.maxPromptTokens, slot.maxPromptTokens) else 0)
            val producer = out.launch { produce() }
            try {
                consume(slot, prompt)
            } catch (e: CancellationException) {
                throw e
            } catch (e: InferenceException) {
                out.send(TranscriptionEvent.Error(e))
            } catch (e: IllegalStateException) {
                if (!engine.isClosed) throw e
                out.send(TranscriptionEvent.Error(closedError()))
            } finally {
                producer.cancel()
                withContext(NonCancellable) { engine.closeStream(slot) }
            }
        }

        // ---- consumer: VAD, decodes, events ------------------------------------------------------------

        private suspend fun consume(slot: StreamSlot, prompt: PromptHistory) {
            while (true) {
                if (engine.isClosed) throw closedError()
                // Read before draining (`done` first: it is set after the error), so everything written before them is
                // drained: turns the VAD finished from audio that arrived before the producer failed are committed
                // before the failure is reported (#387).
                val done = inputDone.load()
                val failure = producerError.load()
                drain(slot)
                spaceSignal.trySend(Unit)
                commitPending(slot, prompt)
                if (failure != null) throw failure
                if (done && ring.available == 0) {
                    vad.flush()
                    commitPending(slot, prompt)
                    val durationMs = inputFrames.load() * 1_000L / sampleRate
                    out.send(TranscriptionEvent.Completed(committed, durationMs, timings?.toInferenceTimings(durationMs)))
                    return
                }
                maybeDecodePartial(slot, prompt)
                if (ring.available == 0 && !inputDone.load()) dataSignal.receive()
            }
        }

        /**
         * Runs the VAD over everything readable. The energy detector runs right here; Silero classifies on the engine
         * thread with the stream's own VAD (one native call per batch of frames), serialized with the decodes.
         */
        private suspend fun drain(slot: StreamSlot) {
            if (silero == null) {
                vad.drain(ring)
                return
            }
            engine.classifyStream(slot) { probabilities ->
                sileroProbabilities = probabilities
                try {
                    val _ = vad.drain(ring) // the consumed sample count is not needed
                } finally {
                    sileroProbabilities = null
                }
            }
        }

        private suspend fun commitPending(slot: StreamSlot, prompt: PromptHistory) {
            while (pendingTurns.isNotEmpty()) {
                val turn = pendingTurns.removeFirst()
                val decode = engine.decodeStream(
                    slot,
                    turn.samples,
                    turn.samples.size,
                    options.transcription,
                    prompt.tokens,
                    prompt.size,
                )
                timings += decode.timings
                if (autoLanguage) lastLanguage = decode.language
                val segments = decode.segments
                val turnStartMs = samplesToMs(turn.startSample)
                val turnEndMs = samplesToMs(turn.startSample + turn.audioSamples)
                for (segment in segments) {
                    if (segment.text.isBlank()) {
                        // Blank only because its last character moved to the next segment: that one's tokens continue these.
                        if (segment.cut) prompt.append(segment.tokens)
                        continue
                    }
                    val start = (turnStartMs + segment.startMs).coerceIn(turnStartMs, turnEndMs)
                    val end = (turnStartMs + segment.endMs).coerceIn(start, turnEndMs)
                    val words = streamWords(segment.words, turnStartMs, turnEndMs - turnStartMs, start, end)
                    out.send(TranscriptionEvent.CommittedSegment(committed++, segment.text, start, end, words))
                    prompt.append(segment.tokens)
                }
            }
        }

        private suspend fun maybeDecodePartial(slot: StreamSlot, prompt: PromptHistory) {
            if (partialStepSamples == 0) return
            val active = vad.activeTurnSamples
            if (active == 0) return
            val start = vad.activeTurnStartSample
            if (start != partialTurnStart) {
                partialTurnStart = start
                partialTurnSamples = 0
            }
            // Only the newest audio is decoded: a backlog that built up during the previous decode is skipped.
            if (active - partialTurnSamples < partialStepSamples) return
            partialTurnSamples = active
            if (partialBuffer.size < active) partialBuffer = FloatArray(options.vad.maxTurnSamples)
            val n = vad.copyActiveTurn(partialBuffer)
            // Partials skip the detection once a turn has told the stream which language is spoken.
            val language = lastLanguage
            val options = if (language != null) partialOptions.copy(language = language) else partialOptions
            val decode = engine.decodeStream(slot, partialBuffer, n, options, prompt.tokens, prompt.size)
            timings += decode.timings
            val segments = decode.segments
            val text = segments.joinToString(separator = "") { it.text }
            if (text.isBlank()) return
            val startMs = samplesToMs(start)
            out.send(TranscriptionEvent.PartialHypothesis(text, startMs, samplesToMs(start + n)))
        }

        // ---- producer: audio flow -> 16 kHz mono -> ring buffer ---------------------------------------

        private suspend fun produce() {
            val converter = Converter()
            // Any other exception of the audio flow fails this coroutine, which cancels the consumer: it must not see an
            // end of input before that, or it would report the truncated audio as Completed.
            var ended = false
            try {
                when (source) {
                    is StreamSource.F32 -> source.flow.collect { chunk ->
                        val frames = frames(chunk.size)
                        if (sampleRate == WhisperEngine.SAMPLE_RATE && channels == 1) {
                            write(chunk, chunk.size) // already 16 kHz mono float
                        } else {
                            val (pcm, n) = converter.f32(chunk, frames)
                            write(pcm, n)
                        }
                    }
                    is StreamSource.S16 -> source.flow.collect { chunk ->
                        val (pcm, n) = converter.s16(chunk, frames(chunk.size))
                        write(pcm, n)
                    }
                }
                val (tail, n) = converter.flush()
                write(tail, n)
                ended = true
            } catch (e: InferenceException) {
                producerError.store(e)
                ended = true
            } catch (e: CancellationException) {
                out.ensureActive() // rethrows if the collection itself was cancelled
                // The audio flow's own cancellation (e.g. a timeout in it) only ends this coroutine, not the collection:
                // the consumer throws it, so the truncated audio is not reported as complete.
                producerError.store(e)
                ended = true
            } finally {
                converter.close()
                if (ended) {
                    inputDone.store(true)
                    dataSignal.trySend(Unit)
                }
            }
        }

        private fun frames(size: Int): Int {
            if (size % channels != 0) {
                throw InvalidInputException("audio chunk of $size samples is not a multiple of channels ($channels)")
            }
            val frames = size / channels
            inputFrames += frames.toLong()
            return frames
        }

        /** Copies `src[0 until count]` into the ring buffer, suspending while it is full. */
        private suspend fun write(src: FloatArray, count: Int) {
            var offset = 0
            while (offset < count) {
                val free = ring.remainingCapacity
                if (free == 0) {
                    spaceSignal.receive()
                    continue
                }
                val n = minOf(free, count - offset)
                offset += ring.write(src, offset, n)
                dataSignal.trySend(Unit)
            }
        }

        private fun samplesToMs(samples: Long): Long = samples * 1_000L / WhisperEngine.SAMPLE_RATE

        private fun closedError() = InferenceCancelledException("WhisperEngine was closed during transcribeStream")

        /** Lazily created native streaming resampler (chunk boundaries are seamless). Producer coroutine only. */
        private inner class Converter {
            private var handle = 0L
            private var buffer = FloatArray(0)

            fun f32(chunk: FloatArray, frames: Int): Pair<FloatArray, Int> {
                val bridge = bridges.get()
                val r = resampler(bridge, PcmFormat.F32)
                ensureCapacity(bridge, r, frames)
                val result = bridge.resamplerProcessF32(r, chunk, frames, channels, buffer)
                bridge.check(result.status, "kggml_whisper_resampler_process")
                return buffer to result.value
            }

            fun s16(chunk: ShortArray, frames: Int): Pair<FloatArray, Int> {
                val bridge = bridges.get()
                val r = resampler(bridge, PcmFormat.S16)
                ensureCapacity(bridge, r, frames)
                val result = bridge.resamplerProcessS16(r, chunk, frames, channels, buffer)
                bridge.check(result.status, "kggml_whisper_resampler_process")
                return buffer to result.value
            }

            fun flush(): Pair<FloatArray, Int> {
                if (handle == 0L) return buffer to 0
                val bridge = bridges.get()
                ensureCapacity(bridge, handle, 0)
                val result = bridge.resamplerFlush(handle, buffer)
                bridge.check(result.status, "kggml_whisper_resampler_flush")
                return buffer to result.value
            }

            fun close() {
                val h = handle
                handle = 0L
                if (h != 0L) bridges.get().resamplerFree(h)
            }

            private fun resampler(bridge: NativeWhisperBridge, format: Int): Long {
                if (handle == 0L) {
                    val created = bridge.resamplerCreate(sampleRate, channels, format)
                    bridge.check(created.status, "kggml_whisper_resampler_create")
                    handle = created.handle
                }
                return handle
            }

            private fun ensureCapacity(bridge: NativeWhisperBridge, r: Long, frames: Int) {
                val bound = bridge.resamplerMaxOutput(r, frames)
                if (bound < 0 || bound > Int.MAX_VALUE) {
                    throw InvalidInputException("cannot resample $frames frames at $sampleRate Hz")
                }
                if (buffer.size < bound) buffer = FloatArray(bound.toInt())
            }
        }
    }
}

/**
 * Maps the decode-relative [words] of a committed segment of a speech turn into stream time (#303): offset by
 * [turnStartMs] and clamped to the committed segment's (already clamped) [segmentStartMs]..[segmentEndMs]. Words that
 * start in the zero padding past the turn's [turnAudioMs] of real audio (the 1,000 ms floor of a short turn) are
 * dropped.
 */
internal fun streamWords(
    words: List<TranscriptionWord>,
    turnStartMs: Long,
    turnAudioMs: Long,
    segmentStartMs: Long,
    segmentEndMs: Long,
): List<TranscriptionWord> = words.filter { it.startMs < turnAudioMs }.map {
    val start = (turnStartMs + it.startMs).coerceIn(segmentStartMs, segmentEndMs)
    val end = (turnStartMs + it.endMs).coerceIn(start, segmentEndMs)
    TranscriptionWord(text = it.text, startMs = start, endMs = end, probability = it.probability)
}

/**
 * Bounded history of committed text tokens carried into `whisper_full_params.prompt_tokens`; keeps the newest
 * [capacity] tokens. [tokens]`[0 until size]` is the current prompt, oldest first.
 */
internal class PromptHistory(val capacity: Int) {
    init {
        require(capacity >= 0) { "capacity must be >= 0, was $capacity" }
    }

    val tokens: IntArray = IntArray(capacity)

    var size: Int = 0
        private set

    /** Appends [newTokens], dropping the oldest tokens beyond [capacity]. */
    fun append(newTokens: IntArray) {
        if (capacity == 0 || newTokens.isEmpty()) return
        if (newTokens.size >= capacity) {
            newTokens.copyInto(tokens, 0, newTokens.size - capacity, newTokens.size)
            size = capacity
            return
        }
        val overflow = size + newTokens.size - capacity
        if (overflow > 0) {
            tokens.copyInto(tokens, 0, overflow, size)
            size -= overflow
        }
        newTokens.copyInto(tokens, size)
        size += newTokens.size
    }

    fun toList(): List<Int> = tokens.copyOf(size).toList()
}
