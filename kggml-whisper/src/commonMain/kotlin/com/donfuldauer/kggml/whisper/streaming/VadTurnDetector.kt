package com.donfuldauer.kggml.whisper.streaming

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.speech.EnergyFrameClassifier
import com.donfuldauer.kggml.core.speech.FrameClassifier
import com.donfuldauer.kggml.core.speech.SpeechTurn
import com.donfuldauer.kggml.core.speech.SpeechTurnDetector
import com.donfuldauer.kggml.core.speech.TurnLimits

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
 * The turn detector of [com.donfuldauer.kggml.whisper.WhisperEngine.transcribeStream]: `:kggml-core-api`'s
 * [SpeechTurnDetector] (shared with the other speech engines, #402) with [config]'s limits, every turn zero-padded to
 * the 1,000 ms [WindowFloor], and [classifier] ([VadDetector.Energy]'s RMS gate by default).
 */
internal fun vadTurnDetector(
    config: VadConfig = VadConfig(),
    classifier: FrameClassifier = EnergyFrameClassifier(config.frameSamples, config.speechThreshold),
    onTurn: (SpeechTurn) -> Unit,
): SpeechTurnDetector = SpeechTurnDetector(
    classifier = classifier,
    limits = TurnLimits(
        minSpeechMs = config.minSpeechMs,
        trailingSilenceMs = config.trailingSilenceMs,
        preRollMs = config.preRollMs,
        maxTurnMs = config.maxTurnMs,
        minTurnSamples = WindowFloor.MIN_WINDOW_SAMPLES,
    ),
    onTurn = onTurn,
)
