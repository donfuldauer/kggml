package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.whisper.streaming.WindowFloor

/**
 * How much audio Whisper's encoder processes per decode ([TranscriptionOptions.encoderWindow], #399).
 *
 * Experimental: the encoder window option may change. The sealed interface itself is not marked, so that
 * [TranscriptionOptions] stays usable without an opt-in; its implementations and constants are.
 *
 * Whisper's encoder always runs over a fixed 30 s window (1,500 encoder frames of 20 ms) by default, so a 2 s
 * utterance costs as much encoder work as 30 s of audio. That fixed cost dominates live dictation
 * ([WhisperEngine.transcribeStream], whose turns and partial hypotheses are usually a few seconds long) on mobile CPUs.
 * [FitAudio] encodes only the audio a call has (whisper.cpp's `audio_ctx`), which makes the encoder pass roughly
 * proportionally cheaper.
 *
 * Quality: Whisper was trained on 30 s windows. A shorter window can cost some accuracy, and some models (reported for
 * `large-v3` and `large-v3-turbo`) can repeat or invent words at the end of the audio with it: measure it on your model
 * (`docs/KNOWN_LIMITATIONS.md`). [Full] stays the default.
 *
 * Interactions: input longer than 30 s, and an engine that encodes with Core ML
 * ([com.donfuldauer.kggml.core.ComputeBackend.NPU_COREML], whose model takes a fixed 30 s input), always use the full
 * window. Language detection ([WhisperEngine.detectLanguage], and `"auto"` languages) always encodes the full window.
 * Temperature fallback re-decodes the same encoder output. Token timestamps ([TimestampOptions]), DTW alignment heads
 * included, work with either window.
 */
public sealed interface WhisperEncoderWindow {
    /**
     * The model's full 30 s window for every decode, whatever the input length (whisper.cpp's default). Experimental:
     * the encoder window option may change.
     */
    @ExperimentalKggmlApi
    public data object Full : WhisperEncoderWindow

    /**
     * A window fitted to each decode's audio: its length (after the 1,000 ms padding floor) plus [marginMs], rounded up
     * to a multiple of [GRANULARITY_FRAMES] encoder frames so the engine builds few distinct encoder graphs, and capped
     * at the model's window. In [WhisperEngine.transcribeStream] every finished turn and every partial hypothesis is
     * fitted to its own length.
     *
     * Experimental: the encoder window option may change.
     *
     * @property marginMs silence the window adds after the audio, in `0..30000` ms (default [DEFAULT_MARGIN_MS]). A
     *   margin gives the decoder room to place its end-of-segment timestamp; with less than about 1 s, tiny.en and base.en
     *   repeat or invent words at the end of the audio (measured, #399).
     */
    @ExperimentalKggmlApi
    public data class FitAudio(val marginMs: Int = DEFAULT_MARGIN_MS) : WhisperEncoderWindow {
        init {
            require(marginMs in 0..MAX_MARGIN_MS) { "marginMs must be in 0..$MAX_MARGIN_MS, was $marginMs" }
        }
    }

    /** Constants of [WhisperEncoderWindow]. */
    public companion object {
        /** Default [FitAudio.marginMs]. Experimental: the encoder window option may change. */
        @ExperimentalKggmlApi
        public const val DEFAULT_MARGIN_MS: Int = 2_000

        /** Largest [FitAudio.marginMs]. Experimental: the encoder window option may change. */
        @ExperimentalKggmlApi
        public const val MAX_MARGIN_MS: Int = 30_000

        /** Length of one encoder frame (two 10 ms mel frames). Experimental: the encoder window option may change. */
        @ExperimentalKggmlApi
        public const val FRAME_MS: Int = 20

        /**
         * [FitAudio] windows are a multiple of this many encoder frames (1.28 s). Experimental: the encoder window option
         * may change.
         */
        @ExperimentalKggmlApi
        public const val GRANULARITY_FRAMES: Int = 64
    }
}

/**
 * The `audio_ctx` (encoder frames, `0` = the model's full window) a decode of [samples] 16 kHz samples runs with on a
 * model whose window is [modelFrames] frames.
 */
internal fun WhisperEncoderWindow.audioContextFor(samples: Int, modelFrames: Int): Int = when (this) {
    WhisperEncoderWindow.Full -> 0
    is WhisperEncoderWindow.FitAudio -> fitAudioContext(samples, marginMs, modelFrames)
}

/** [WhisperEncoderWindow.FitAudio]'s window: see its KDoc. `0` when it would reach the model's window. */
internal fun fitAudioContext(samples: Int, marginMs: Int, modelFrames: Int): Int {
    if (modelFrames <= 0) return 0
    // Native code pads input shorter than the 1,000 ms floor before encoding it.
    val fed = maxOf(samples, WindowFloor.MIN_WINDOW_SAMPLES).toLong()
    val rate = WhisperEngine.SAMPLE_RATE.toLong()
    val audioMs = (fed * 1_000 + rate - 1) / rate
    val frameMs = WhisperEncoderWindow.FRAME_MS.toLong()
    val frames = (audioMs + marginMs + frameMs - 1) / frameMs
    val granularity = WhisperEncoderWindow.GRANULARITY_FRAMES.toLong()
    val rounded = (frames + granularity - 1) / granularity * granularity
    return if (rounded >= modelFrames) 0 else rounded.toInt()
}
