package com.donfuldauer.kggml.whisper.streaming

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.whisper.WhisperEngine
import kotlin.math.sqrt

/** State of a [VadTurnDetector]. */
internal enum class VadState {
    /** Idle: no turn in progress. Frames are only kept as pre-roll; nothing is sent to inference. */
    SILENCE,

    /** Voiced frames are being accumulated into the current turn. */
    SPEECH,

    /** The current turn's speech stopped; waiting [VadConfig.trailingSilenceMs] before committing it. */
    TRAILING_PAUSE,

    /** A turn was just emitted. The next frame starts from [SILENCE] (or a new turn, after a forced split). */
    TURN_COMMITTED,
}

/** Why a [SpeechTurn] was emitted. */
internal enum class TurnEndReason {
    /** The speaker paused for [VadConfig.trailingSilenceMs]. */
    PAUSE,

    /** The turn reached [VadConfig.maxTurnMs] and was split; speech may continue in the next turn. */
    MAX_LENGTH,

    /** [VadTurnDetector.flush] ended the stream while a turn was in progress. */
    FLUSH,
}

/**
 * How a [VadConfig] classifies audio frames as speech in [com.donfuldauer.kggml.whisper.WhisperEngine.transcribeStream]
 * (#302): [Energy] (default) or [Silero].
 *
 * Experimental: VAD options and results may change. [Energy] and [Silero] are marked `@ExperimentalKggmlApi` (not this
 * interface, which the stable [VadConfig] constructor names).
 */
public sealed interface VadDetector {
    /**
     * RMS energy against [VadConfig.speechThreshold], per [VadConfig.frameMs] frame (the default). Cheap and
     * deterministic, but in background noise (fans, traffic, music) a fixed threshold either never closes a turn or
     * clips quiet speech.
     */
    @ExperimentalKggmlApi
    public data object Energy : VadDetector

    /**
     * Silero VAD (needs [com.donfuldauer.kggml.whisper.WhisperEngineOptions.vadModelPath]): a neural speech probability
     * per 32 ms frame (the model's 512-sample window), with hysteresis: a frame is speech when its probability is at
     * least [threshold], and once speech started it stays speech while the probability is at least
     * `max(threshold - negativeThresholdOffset, 0.01)` (whisper.cpp's and Silero's `neg_threshold`). Far more robust
     * than [Energy] in noise. [VadConfig.frameMs] and [VadConfig.speechThreshold] are then not used; the onset, pause,
     * pre-roll and 30 s split rules of [VadConfig] apply unchanged. Each stream runs its own Silero state on the
     * engine's thread with one CPU thread (also on a GPU engine; legal in the iOS background).
     *
     * @property threshold speech probability threshold, in the open interval `(0, 1)`.
     * @property negativeThresholdOffset how far below [threshold] the probability may drop before speech ends, in `0..1`.
     */
    @ExperimentalKggmlApi
    public data class Silero(
        val threshold: Float = 0.5f,
        val negativeThresholdOffset: Float = 0.15f,
    ) : VadDetector {
        init {
            require(threshold > 0f && threshold < 1f) { "threshold must be in (0, 1), was $threshold" }
            require(negativeThresholdOffset in 0f..1f) {
                "negativeThresholdOffset must be in 0..1, was $negativeThresholdOffset"
            }
        }

        /** The probability below which speech ends (`max(threshold - negativeThresholdOffset, 0.01)`). */
        internal val negativeThreshold: Float get() = maxOf(threshold - negativeThresholdOffset, MIN_NEGATIVE_THRESHOLD)

        internal companion object {
            /** Samples per Silero probability (the 16 kHz models' window): 32 ms. */
            const val WINDOW_SAMPLES: Int = 512

            /** [WINDOW_SAMPLES] in ms. */
            const val FRAME_MS: Int = 32

            private const val MIN_NEGATIVE_THRESHOLD = 0.01f
        }
    }
}

/**
 * Deterministic parameters of the voice-activity turn detector that segments
 * [com.donfuldauer.kggml.whisper.WhisperEngine.transcribeStream] audio into turns. All durations are at 16 kHz.
 *
 * @property frameMs analysis frame length of the [VadDetector.Energy] detector; each frame is classified voiced /
 *   unvoiced by its RMS. [VadDetector.Silero] uses its model's 32 ms frames instead.
 * @property speechThreshold RMS (linear, full scale = 1.0) at or above which a frame is voiced ([VadDetector.Energy]).
 * @property minSpeechMs consecutive voiced audio needed to start a turn (shorter blips are ignored).
 * @property trailingSilenceMs consecutive unvoiced audio after speech that commits the turn.
 * @property preRollMs audio preceding the speech onset that is prepended to a turn (soft word starts).
 * @property maxTurnMs longest turn before it is force-committed; at most Whisper's 30,000 ms window.
 *   [preRollMs] + [minSpeechMs] rounded up to whole detector frames (at least one) + one more frame must fit in it, so
 *   a turn is never split at its onset; otherwise the constructor throws [IllegalArgumentException].
 * @property detector how frames are classified: [VadDetector.Energy] (default, RMS against [speechThreshold]) or
 *   [VadDetector.Silero] (a neural VAD, far more robust in noise; needs
 *   [com.donfuldauer.kggml.whisper.WhisperEngineOptions.vadModelPath]). Experimental: VAD options and results may
 *   change (#302). Reading it requires `@OptIn(ExperimentalKggmlApi::class)`; passing it to the constructor or to `copy`
 *   uses experimental API too.
 */
public data class VadConfig(
    val frameMs: Int = 30,
    val speechThreshold: Float = 0.015f,
    val minSpeechMs: Int = 90,
    val trailingSilenceMs: Int = 600,
    val preRollMs: Int = 300,
    val maxTurnMs: Int = 30_000,
    @IntroducedAt("0.5.0") @property:ExperimentalKggmlApi
    val detector: VadDetector = VadDetector.Energy,
) {
    init {
        require(frameMs in 10..100) { "frameMs must be in 10..100, was $frameMs" }
        require(speechThreshold > 0f && speechThreshold.isFinite()) {
            "speechThreshold must be finite and > 0, was $speechThreshold"
        }
        require(minSpeechMs >= 0) { "minSpeechMs must be >= 0, was $minSpeechMs" }
        require(trailingSilenceMs >= 0) { "trailingSilenceMs must be >= 0, was $trailingSilenceMs" }
        require(preRollMs >= 0) { "preRollMs must be >= 0, was $preRollMs" }
        require(maxTurnMs in WindowFloor.MIN_WINDOW_MS..30_000) {
            "maxTurnMs must be in ${WindowFloor.MIN_WINDOW_MS}..30000, was $maxTurnMs"
        }
        // The detector's own frame: frameMs for the energy detector, 32 ms for Silero (which ignores frameMs).
        val effectiveFrameMs = if (detector is VadDetector.Silero) VadDetector.Silero.FRAME_MS else frameMs
        // The onset the detector buffers: minSpeechMs rounded up to whole frames (at least one).
        val onsetMs = maxOf(1L, (minSpeechMs.toLong() + effectiveFrameMs - 1) / effectiveFrameMs) * effectiveFrameMs
        require(preRollMs.toLong() + onsetMs + effectiveFrameMs <= maxTurnMs) {
            "preRollMs + minSpeechMs rounded up to whole frames ($onsetMs ms) + the detector's frame " +
                "($effectiveFrameMs ms) must fit in maxTurnMs"
        }
    }

    internal val frameSamples: Int get() = WindowFloor.samplesForMs(frameMs)
    internal val onsetFrames: Int get() = maxOf(1, ceilDiv(minSpeechMs, frameMs))
    internal val pauseFrames: Int get() = maxOf(1, ceilDiv(trailingSilenceMs, frameMs))
    internal val maxTurnSamples: Int get() = WindowFloor.samplesForMs(maxTurnMs)

    private fun ceilDiv(a: Int, b: Int) = (a + b - 1) / b
}

/**
 * A committed speech turn, ready for `whisper_full_with_state`.
 *
 * [samples] is guaranteed to hold at least [WindowFloor.MIN_WINDOW_SAMPLES] (1,000 ms): turns with less audio
 * are zero-padded at the end. The detector allocates a fresh array per turn, which the receiver owns.
 *
 * @property samples 16 kHz mono PCM, `size >= WindowFloor.MIN_WINDOW_SAMPLES`.
 * @property audioSamples real (unpadded) audio at the front of [samples].
 * @property startSample stream position (in samples since the detector started or was [VadTurnDetector.reset])
 *   of `samples[0]`, including pre-roll.
 * @property reason why the turn ended.
 */
internal class SpeechTurn(
    public val samples: FloatArray,
    public val audioSamples: Int,
    public val startSample: Long,
    public val reason: TurnEndReason,
) {
    init {
        check(samples.size >= WindowFloor.MIN_WINDOW_SAMPLES) { "turn below the 1,000 ms floor: ${samples.size}" }
        check(audioSamples in 1..samples.size) { "audioSamples out of range: $audioSamples" }
    }

    /** `true` when [samples] carries zero padding after [audioSamples]. */
    public val isPadded: Boolean get() = audioSamples < samples.size

    /** Duration of the real audio in milliseconds. */
    public val audioDurationMs: Long get() = audioSamples * 1_000L / WhisperEngine.SAMPLE_RATE

    /** The turn's position, length and end reason, without the samples. */
    override fun toString(): String =
        "SpeechTurn(start=$startSample, audioSamples=$audioSamples, size=${samples.size}, reason=$reason)"
}

/**
 * Classifies consecutive frames of [frameSamples] 16 kHz samples as voiced or not, for a [VadTurnDetector] (#302). A
 * classifier may keep state across calls (it sees one continuous audio stream).
 */
internal interface FrameClassifier {
    /** Samples per frame. */
    val frameSamples: Int

    /** Classifies the [count] frames stored back to back in `frames[0 until count * frameSamples]` into [voiced]. */
    fun classify(frames: FloatArray, count: Int, voiced: BooleanArray)
}

/** [VadDetector.Energy]: a frame is voiced when its RMS is at least [threshold]. Stateless. */
internal class EnergyFrameClassifier(override val frameSamples: Int, private val threshold: Float) : FrameClassifier {
    override fun classify(frames: FloatArray, count: Int, voiced: BooleanArray) {
        for (i in 0 until count) voiced[i] = rms(frames, i * frameSamples) >= threshold
    }

    private fun rms(x: FloatArray, offset: Int): Float {
        var sum = 0.0
        for (k in offset until offset + frameSamples) sum += x[k].toDouble() * x[k]
        return sqrt(sum / frameSamples).toFloat()
    }
}

/**
 * [VadDetector.Silero]: one speech probability per frame from [probabilities] (`frames`, sample count -> one
 * probability per frame, continuing the model's LSTM state), with hysteresis between [threshold] and
 * [negativeThreshold] carried across calls.
 */
internal class SileroFrameClassifier(
    override val frameSamples: Int,
    private val threshold: Float,
    private val negativeThreshold: Float,
    private val probabilities: (frames: FloatArray, samples: Int) -> FloatArray,
) : FrameClassifier {
    private var speaking = false

    override fun classify(frames: FloatArray, count: Int, voiced: BooleanArray) {
        if (count == 0) return
        val probs = probabilities(frames, count * frameSamples)
        check(probs.size == count) { "expected $count speech probabilities, got ${probs.size}" }
        for (i in 0 until count) {
            speaking = probs[i] >= if (speaking) negativeThreshold else threshold
            voiced[i] = speaking
        }
    }
}

/**
 * Deterministic Voice Activity Detection turn segmenter for 16 kHz mono PCM.
 *
 * Audio is cut into fixed frames of the [classifier]'s [FrameClassifier.frameSamples] ([VadConfig.frameMs] for the
 * default energy classifier, 32 ms for Silero), which it classifies as voiced or not, in batches of every complete
 * frame available. Per frame:
 * - [VadState.SILENCE]: the frame is kept as pre-roll only. [VadConfig.minSpeechMs] of consecutive voiced frames
 *   starts a turn (pre-roll + onset frames) → [VadState.SPEECH]. Pure silence never reaches [onTurn].
 * - [VadState.SPEECH]: the frame is appended; an unvoiced frame → [VadState.TRAILING_PAUSE].
 * - [VadState.TRAILING_PAUSE]: the frame is appended; a voiced frame → [VadState.SPEECH];
 *   [VadConfig.trailingSilenceMs] of unvoiced frames commits the turn ([TurnEndReason.PAUSE]).
 * - A turn that cannot take another frame without exceeding [VadConfig.maxTurnMs] is committed
 *   ([TurnEndReason.MAX_LENGTH]); if the next frame is voiced it immediately starts the next turn.
 * - [VadState.TURN_COMMITTED]: reported after each commit until the next frame is processed.
 *
 * Every emitted [SpeechTurn] is zero-padded to the 1,000 ms [WindowFloor]; no shorter slice is ever passed to
 * [onTurn]. Not thread-safe: drive it from the single consumer of the [PcmRingBuffer].
 * Internal buffers are allocated once; the only per-turn allocation is the emitted [SpeechTurn.samples].
 *
 * @property config thresholds and turn-length limits.
 */
internal class VadTurnDetector(
    public val config: VadConfig = VadConfig(),
    private val classifier: FrameClassifier = EnergyFrameClassifier(config.frameSamples, config.speechThreshold),
    private val onTurn: (SpeechTurn) -> Unit,
) {
    /** A detector with the default energy classifier of [config]. */
    constructor(config: VadConfig, onTurn: (SpeechTurn) -> Unit) :
        this(config, EnergyFrameClassifier(config.frameSamples, config.speechThreshold), onTurn)

    private val frameSamples = classifier.frameSamples
    private val onsetFrames = framesForMs(config.minSpeechMs, frameSamples)
    private val pauseFrames = framesForMs(config.trailingSilenceMs, frameSamples)

    // Up to ~1 s of frames, classified together (one native call per batch for Silero).
    private val batchFrames = maxOf(1, WhisperEngine.SAMPLE_RATE / frameSamples)
    private val batch = FloatArray(batchFrames * frameSamples)
    private val voiced = BooleanArray(batchFrames)
    private var batchFill = 0

    // Pre-roll + onset history while in SILENCE (circular).
    private val historyCapacity = WindowFloor.samplesForMs(config.preRollMs) + onsetFrames * frameSamples
    private val history = FloatArray(historyCapacity)
    private var historyEnd = 0L // total samples ever appended to history since it was last cleared

    private val turn = FloatArray(config.maxTurnSamples)
    private var turnFill = 0
    private var turnStart = 0L

    private var onsetCount = 0
    private var pauseCount = 0
    private var continueAfterSplit = false

    /** Samples processed into complete frames since construction or [reset]. */
    public var streamPosition: Long = 0L
        private set

    /** Current state (see [VadState]). */
    public var state: VadState = VadState.SILENCE
        private set

    /** Number of turns emitted since construction or [reset]. */
    public var turnsEmitted: Long = 0L
        private set

    /**
     * Audio samples (pre-roll included) accumulated so far in the turn in progress, or `0` when no turn is in
     * progress ([VadState.SILENCE] / [VadState.TURN_COMMITTED]). Used for partial (unstable) transcriptions.
     */
    public val activeTurnSamples: Int
        get() = if (state == VadState.SPEECH || state == VadState.TRAILING_PAUSE) turnFill else 0

    /** Stream position (see [SpeechTurn.startSample]) of the first sample of the turn in progress; `-1` if none. */
    public val activeTurnStartSample: Long
        get() = if (activeTurnSamples > 0) turnStart else -1L

    /**
     * Copies the [activeTurnSamples] samples of the turn in progress into `dst[offset ...]` without changing any
     * state, and returns how many were copied (`0` when no turn is in progress).
     */
    public fun copyActiveTurn(dst: FloatArray, offset: Int = 0): Int {
        val n = activeTurnSamples
        if (offset < 0 || offset > dst.size - n) {
            throw IndexOutOfBoundsException("offset=$offset, length=$n out of bounds for array of size ${dst.size}")
        }
        turn.copyInto(dst, offset, 0, n)
        return n
    }

    /** Feeds `src[offset until offset + length]`; may invoke [onTurn] zero or more times before returning. */
    public fun accept(src: FloatArray, offset: Int = 0, length: Int = src.size - offset) {
        if (offset < 0 || length < 0 || offset > src.size - length) {
            throw IndexOutOfBoundsException("offset=$offset, length=$length out of bounds for array of size ${src.size}")
        }
        var pos = offset
        val end = offset + length
        while (pos < end) {
            val n = minOf(batch.size - batchFill, end - pos)
            src.copyInto(batch, batchFill, pos, pos + n)
            batchFill += n
            pos += n
            if (batchFill == batch.size) processBatch()
        }
        processBatch()
    }

    /**
     * Drains every currently readable sample of [buffer] (as its consumer) through the detector, reading
     * straight into the frame batch without intermediate copies. Returns the number of samples consumed.
     */
    @IgnorableReturnValue
    public fun drain(buffer: PcmRingBuffer): Long {
        var total = 0L
        while (true) {
            val n = buffer.read(batch, batchFill, batch.size - batchFill)
            total += n
            batchFill += n
            if (n == 0 || batchFill == batch.size) processBatch()
            if (n == 0) return total
        }
    }

    /**
     * Ends the stream: a turn in progress (plus any partial trailing frame) is committed with
     * [TurnEndReason.FLUSH], zero-padded to the 1,000 ms floor if shorter. A partial trailing frame right after a
     * [TurnEndReason.MAX_LENGTH] split while speech continued is the turn in progress too. Pending onset audio that never
     * reached [VadConfig.minSpeechMs] is discarded. The detector is then back in [VadState.SILENCE] and can be
     * reused; [streamPosition] keeps counting.
     *
     * @return `true` if a turn was emitted.
     */
    @IgnorableReturnValue
    public fun flush(): Boolean {
        processBatch() // never leaves a complete frame behind
        if (state == VadState.TURN_COMMITTED && continueAfterSplit && batchFill > 0) {
            // Speech ran on past a MAX_LENGTH split: the partial frame is the start of the next turn (turnFill is 0).
            turnStart = streamPosition
            state = VadState.SPEECH
        }
        val inTurn = state == VadState.SPEECH || state == VadState.TRAILING_PAUSE
        if (inTurn && batchFill > 0) {
            // A turn always has room for one more full frame (otherwise it was already split).
            batch.copyInto(turn, turnFill, 0, batchFill)
            turnFill += batchFill
        }
        streamPosition += batchFill
        batchFill = 0
        val emitted = inTurn && turnFill > 0
        if (emitted) commit(TurnEndReason.FLUSH)
        toSilence()
        return emitted
    }

    /** Discards all buffered audio and state without emitting anything, and restarts [streamPosition] at 0. */
    public fun reset() {
        batchFill = 0
        toSilence()
        streamPosition = 0L
        turnsEmitted = 0L
    }

    /** Classifies every complete frame of the batch in one call and runs the state machine over them. */
    private fun processBatch() {
        val frames = batchFill / frameSamples
        if (frames == 0) return
        classifier.classify(batch, frames, voiced)
        for (i in 0 until frames) processFrame(i * frameSamples, voiced[i])
        val used = frames * frameSamples
        batch.copyInto(batch, 0, used, batchFill)
        batchFill -= used
    }

    private fun processFrame(offset: Int, voiced: Boolean) {
        streamPosition += frameSamples
        if (state == VadState.TURN_COMMITTED) {
            if (continueAfterSplit && voiced) {
                continueAfterSplit = false
                startTurn(includeHistory = false)
                appendToTurn(offset)
                state = VadState.SPEECH
                splitIfFull()
                return
            }
            toSilence()
        }
        when (state) {
            VadState.SILENCE -> {
                appendToHistory(offset)
                if (voiced) {
                    if (++onsetCount >= onsetFrames) {
                        startTurn(includeHistory = true)
                        state = VadState.SPEECH
                        splitIfFull()
                    }
                } else {
                    onsetCount = 0
                }
            }
            VadState.SPEECH -> {
                appendToTurn(offset)
                if (!voiced) {
                    pauseCount = 1
                    state = VadState.TRAILING_PAUSE
                    if (pauseCount >= pauseFrames) return commit(TurnEndReason.PAUSE)
                }
                splitIfFull()
            }
            VadState.TRAILING_PAUSE -> {
                appendToTurn(offset)
                if (voiced) {
                    pauseCount = 0
                    state = VadState.SPEECH
                } else if (++pauseCount >= pauseFrames) {
                    return commit(TurnEndReason.PAUSE)
                }
                splitIfFull()
            }
            VadState.TURN_COMMITTED -> error("unreachable")
        }
    }

    private fun splitIfFull() {
        if (turnFill + frameSamples > turn.size) {
            val speaking = state == VadState.SPEECH
            commit(TurnEndReason.MAX_LENGTH)
            continueAfterSplit = speaking
        }
    }

    private fun startTurn(includeHistory: Boolean) {
        turnFill = 0
        if (includeHistory) {
            val n = minOf(historyEnd, historyCapacity.toLong()).toInt()
            val start = ((historyEnd - n) % historyCapacity).toInt()
            val first = minOf(n, historyCapacity - start)
            history.copyInto(turn, 0, start, start + first)
            if (n > first) history.copyInto(turn, first, 0, n - first)
            turnFill = n
        }
        turnStart = streamPosition - turnFill - if (includeHistory) 0 else frameSamples
        historyEnd = 0L
        onsetCount = 0
        pauseCount = 0
    }

    private fun appendToTurn(offset: Int) {
        batch.copyInto(turn, turnFill, offset, offset + frameSamples)
        turnFill += frameSamples
    }

    private fun appendToHistory(offset: Int) {
        // frameSamples <= historyCapacity (onsetFrames >= 1), so a frame wraps at most once.
        val start = (historyEnd % historyCapacity).toInt()
        val first = minOf(frameSamples, historyCapacity - start)
        batch.copyInto(history, start, offset, offset + first)
        if (frameSamples > first) batch.copyInto(history, 0, offset + first, offset + frameSamples)
        historyEnd += frameSamples
    }

    private fun commit(reason: TurnEndReason) {
        val emitted = SpeechTurn(WindowFloor.padToMinimum(turn, turnFill), turnFill, turnStart, reason)
        turnFill = 0
        pauseCount = 0
        onsetCount = 0
        continueAfterSplit = false
        state = VadState.TURN_COMMITTED
        turnsEmitted++
        onTurn(emitted)
    }

    private fun toSilence() {
        state = VadState.SILENCE
        turnFill = 0
        historyEnd = 0L
        onsetCount = 0
        pauseCount = 0
        continueAfterSplit = false
    }

    private companion object {
        /** Frames of [frameSamples] covering [ms] (at least one), computed in `Long` so a huge [ms] cannot wrap. */
        fun framesForMs(ms: Int, frameSamples: Int): Int {
            val samples = ms.toLong() * WhisperEngine.SAMPLE_RATE / MS_PER_SECOND
            return ((samples + frameSamples - 1) / frameSamples).coerceIn(1L, Int.MAX_VALUE.toLong()).toInt()
        }

        const val MS_PER_SECOND = 1_000L
    }
}
