package com.donfuldauer.kggml.core.speech

import com.donfuldauer.kggml.core.InternalKggmlApi
import com.donfuldauer.kggml.core.SpeechToTextEngine
import com.donfuldauer.kggml.core.SpeechVadConfig
import kotlin.math.sqrt

/** State of a [SpeechTurnDetector]. */
@InternalKggmlApi
public enum class VadState {
    /** Idle: no turn in progress. Frames are only kept as pre-roll; nothing is sent to inference. */
    SILENCE,

    /** Voiced frames are being accumulated into the current turn. */
    SPEECH,

    /** The current turn's speech stopped; waiting the trailing silence before committing it. */
    TRAILING_PAUSE,

    /** A turn was just emitted. The next frame starts from [SILENCE] (or a new turn, after a forced split). */
    TURN_COMMITTED,
}

/** Why a [SpeechTurn] was emitted. */
@InternalKggmlApi
public enum class TurnEndReason {
    /** The speaker paused for the trailing silence. */
    PAUSE,

    /** The turn reached the longest turn and was split; speech may continue in the next turn. */
    MAX_LENGTH,

    /** [SpeechTurnDetector.flush] ended the stream while a turn was in progress. */
    FLUSH,
}

/**
 * A committed speech turn, ready for inference.
 *
 * [samples] holds at least the detector's minimum turn length (Whisper: 1,000 ms): turns with less audio are
 * zero-padded at the end. The detector allocates a fresh array per turn, which the receiver owns.
 *
 * @property samples 16 kHz mono PCM, `size >= audioSamples`.
 * @property audioSamples real (unpadded) audio at the front of [samples].
 * @property startSample stream position (in samples since the detector started or was [SpeechTurnDetector.reset])
 *   of `samples[0]`, including pre-roll.
 * @property reason why the turn ended.
 */
@InternalKggmlApi
public class SpeechTurn(
    public val samples: FloatArray,
    public val audioSamples: Int,
    public val startSample: Long,
    public val reason: TurnEndReason,
) {
    init {
        check(audioSamples in 1..samples.size) { "audioSamples out of range: $audioSamples" }
    }

    /** `true` when [samples] carries zero padding after [audioSamples]. */
    public val isPadded: Boolean get() = audioSamples < samples.size

    /** Duration of the real audio in milliseconds. */
    public val audioDurationMs: Long get() = audioSamples * 1_000L / SpeechToTextEngine.SAMPLE_RATE

    /** The turn's position, length and end reason, without the samples. */
    override fun toString(): String =
        "SpeechTurn(start=$startSample, audioSamples=$audioSamples, size=${samples.size}, reason=$reason)"
}

/**
 * Classifies consecutive frames of [frameSamples] 16 kHz samples as voiced or not, for a [SpeechTurnDetector] (#302). A
 * classifier may keep state across calls (it sees one continuous audio stream).
 */
@InternalKggmlApi
public interface FrameClassifier {
    /** Samples per frame. */
    public val frameSamples: Int

    /** Classifies the [count] frames stored back to back in `frames[0 until count * frameSamples]` into [voiced]. */
    public fun classify(frames: FloatArray, count: Int, voiced: BooleanArray)
}

/**
 * The energy detector: a frame is voiced when its RMS is at least [threshold] (linear, full scale = 1.0). Stateless.
 *
 * @property frameSamples samples per frame.
 * @param threshold RMS at or above which a frame is voiced.
 */
@InternalKggmlApi
public class EnergyFrameClassifier(override val frameSamples: Int, private val threshold: Float) : FrameClassifier {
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
 * The limits of a [SpeechTurnDetector]. All durations are ms of 16 kHz audio.
 *
 * Shared by the Kggml speech engines; not part of the public API ([InternalKggmlApi]).
 *
 * @property minSpeechMs consecutive speech needed to start a turn, `>= 0`.
 * @property trailingSilenceMs consecutive silence after speech that ends the turn, `>= 0`.
 * @property preRollMs audio before the speech onset that is prepended to a turn, `>= 0`.
 * @property maxTurnMs longest turn before it is split, `> 0` and at most [SpeechVadConfig.MAX_TURN_MS]; the pre-roll,
 *   the onset rounded up to whole frames (at least one) and one more frame must fit in it (checked by
 *   [SpeechTurnDetector]).
 * @property minTurnSamples length every emitted turn is zero-padded to, `>= 0`.
 */
@InternalKggmlApi
public data class TurnLimits(
    val minSpeechMs: Int,
    val trailingSilenceMs: Int,
    val preRollMs: Int,
    val maxTurnMs: Int,
    val minTurnSamples: Int = 0,
) {
    init {
        require(minSpeechMs >= 0) { "minSpeechMs must be >= 0, was $minSpeechMs" }
        require(trailingSilenceMs >= 0) { "trailingSilenceMs must be >= 0, was $trailingSilenceMs" }
        require(preRollMs >= 0) { "preRollMs must be >= 0, was $preRollMs" }
        require(maxTurnMs > 0) { "maxTurnMs must be > 0, was $maxTurnMs" }
        require(minTurnSamples >= 0) { "minTurnSamples must be >= 0, was $minTurnSamples" }
    }
}

/**
 * Deterministic Voice Activity Detection turn segmenter for 16 kHz mono PCM, shared by the speech engines (#402).
 *
 * Audio is cut into fixed frames of the [classifier]'s [FrameClassifier.frameSamples], which it classifies as voiced
 * or not, in batches of every complete frame available. Per frame:
 * - [VadState.SILENCE]: the frame is kept as pre-roll only. [TurnLimits.minSpeechMs] of consecutive voiced frames starts a turn
 *   (pre-roll + onset frames) → [VadState.SPEECH]. Pure silence never reaches [onTurn].
 * - [VadState.SPEECH]: the frame is appended; an unvoiced frame → [VadState.TRAILING_PAUSE].
 * - [VadState.TRAILING_PAUSE]: the frame is appended; a voiced frame → [VadState.SPEECH]; [TurnLimits.trailingSilenceMs]
 *   of unvoiced frames commits the turn ([TurnEndReason.PAUSE]).
 * - A turn that cannot take another frame without exceeding [TurnLimits.maxTurnMs] is committed
 *   ([TurnEndReason.MAX_LENGTH]). After a split in [VadState.SPEECH] a voiced next frame immediately starts the next
 *   turn; after a split in [VadState.TRAILING_PAUSE] the next turn needs a new onset.
 * - [VadState.TURN_COMMITTED]: reported after each commit until the next frame is processed.
 *
 * Every emitted [SpeechTurn] is zero-padded to [TurnLimits.minTurnSamples] (Whisper: its 1,000 ms window floor); no shorter
 * slice is ever passed to [onTurn]. Not thread-safe: drive it from the single consumer of the [PcmRingBuffer].
 * Internal buffers are allocated once; the only per-turn allocation is the emitted [SpeechTurn.samples].
 *
 * Shared by the Kggml speech engines; not part of the public API ([InternalKggmlApi]).
 *
 * @param classifier classifies frames as voiced (its [FrameClassifier.frameSamples] is the frame length).
 * @property limits onset, pause, pre-roll and turn-length limits.
 * @param onTurn receives every committed turn, on the thread that fed the audio.
 */
@Suppress("TooManyFunctions", "ReturnCount") // One small function per state-machine step; early return on commit.
@InternalKggmlApi
public class SpeechTurnDetector(
    private val classifier: FrameClassifier,
    public val limits: TurnLimits,
    private val onTurn: (SpeechTurn) -> Unit,
) {
    init {
        require(classifier.frameSamples > 0) { "frameSamples must be > 0, was ${classifier.frameSamples}" }
    }

    private val minTurnSamples = limits.minTurnSamples
    private val frameSamples = classifier.frameSamples
    private val onsetFrames = framesForMs(limits.minSpeechMs, frameSamples)
    private val pauseFrames = framesForMs(limits.trailingSilenceMs, frameSamples)

    // Sizes in Long first, checked before any buffer is allocated: limits near Int.MAX_VALUE ms (or a huge frame)
    // must be rejected, never wrap into small buffers or fail an allocation.
    private val historySamples = samplesForMs(limits.preRollMs) + onsetFrames.toLong() * frameSamples
    private val turnSamples = samplesForMs(limits.maxTurnMs)

    init {
        require(turnSamples <= MAX_TURN_SAMPLES) {
            "maxTurnMs (${limits.maxTurnMs} ms) is longer than a turn buffer can hold ($MAX_TURN_SAMPLES samples)"
        }
        require(historySamples + frameSamples <= turnSamples) {
            "preRollMs + minSpeechMs rounded up to whole frames + one frame must fit in maxTurnMs (${limits.maxTurnMs} ms)"
        }
    }

    // Up to ~1 s of frames, classified together (one native call per batch for Silero).
    private val batchFrames = maxOf(1, SpeechToTextEngine.SAMPLE_RATE / frameSamples)
    private val batch = FloatArray(batchFrames * frameSamples)
    private val voiced = BooleanArray(batchFrames)
    private var batchFill = 0

    // Pre-roll + onset history while in SILENCE (circular); fits in Int, checked above.
    private val historyCapacity = historySamples.toInt()
    private val history = FloatArray(historyCapacity)
    private var historyEnd = 0L // total samples ever appended to history since it was last cleared

    private val turn = FloatArray(turnSamples.toInt())
    private var turnFill = 0
    private var turnStart = 0L

    private var onsetCount = 0
    private var pauseCount = 0
    private var continueAfterSplit = false

    /** Samples processed since construction or [reset]: complete frames, plus the partial frame [flush] consumes. */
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
     * [TurnEndReason.FLUSH], zero-padded to [TurnLimits.minTurnSamples] if shorter. A partial trailing frame right after a
     * [TurnEndReason.MAX_LENGTH] split while speech continued is the turn in progress too. Pending onset audio that never
     * reached [TurnLimits.minSpeechMs] is discarded. The detector is then back in [VadState.SILENCE] and can be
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

    /**
     * Discards all buffered audio and segmentation state without emitting anything, and restarts [streamPosition] at
     * 0. The classifier's own state (e.g. Silero's hysteresis) is kept: an unrelated stream needs a new classifier.
     */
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
        val samples = FloatArray(maxOf(turnFill, minTurnSamples))
        turn.copyInto(samples, 0, 0, turnFill)
        val emitted = SpeechTurn(samples, turnFill, turnStart, reason)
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
        const val MS_PER_SECOND = 1_000L

        /** Number of 16 kHz samples in [ms] milliseconds (`ms >= 0`). */
        fun samplesForMs(ms: Int): Long = ms.toLong() * SpeechToTextEngine.SAMPLE_RATE / MS_PER_SECOND

        /** Longest turn buffer: [SpeechVadConfig.MAX_TURN_MS] (5 minutes) of 16 kHz audio. */
        const val MAX_TURN_SAMPLES: Long = SpeechVadConfig.MAX_TURN_MS.toLong() * SpeechToTextEngine.SAMPLE_RATE /
            MS_PER_SECOND

        /** Frames of [frameSamples] covering [ms] (at least one), computed in `Long` so a huge [ms] cannot wrap. */
        fun framesForMs(ms: Int, frameSamples: Int): Int {
            val samples = ms.toLong() * SpeechToTextEngine.SAMPLE_RATE / MS_PER_SECOND
            return ((samples + frameSamples - 1) / frameSamples).coerceIn(1L, Int.MAX_VALUE.toLong()).toInt()
        }
    }
}
