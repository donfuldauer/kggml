package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * Decoding strategy of a transcription ([TranscriptionOptions.decoding]).
 *
 * Experimental: decoding options may change. The sealed interface itself is not marked, so that
 * [TranscriptionOptions] stays usable without an opt-in; its implementations and constants are.
 *
 * whisper.cpp decodes every 30 s window at [TranscriptionOptions.temperature] first and, when that decode fails the
 * entropy or log-probability test, again at each higher temperature step ([TranscriptionOptions.temperatureIncrement])
 * up to `1.0`. The strategy decides how many decoders each step runs: at temperature `0`, [Greedy] runs one and
 * [BeamSearch] runs [BeamSearch.beamSize] beams; at every temperature above `0` both sample [Greedy.bestOf] /
 * [BeamSearch.bestOf] independent decoders and keep the best-scoring one.
 *
 * Cost: decode time grows roughly with the number of decoders. The decoder KV cache is created for one decoder and,
 * the first time a step needs `n` decoders, grown to `n + 2` units of one decoder's cache (never shrunk while the
 * engine lives). One unit is `2 × n_text_layer × n_text_state × 512 × 2` bytes (F16, whatever the weights'
 * quantization): about 3 MB for tiny, 6 MB for base, 19 MB for small, 50 MB for medium, 84 MB for large and 10.5 MB
 * for large-v3-turbo. The default (greedy, best of 5) already grows it to 7 units on the first temperature fallback,
 * so `BeamSearch(beamSize = 5)` raises the peak only for engines that never fell back; 8 decoders take 10 units
 * (839 MB on large). A cache that cannot be allocated throws [com.donfuldauer.kggml.core.OutOfMemoryException]
 * (device memory on a GPU backend): use fewer decoders or [com.donfuldauer.kggml.core.ComputeBackend.CPU_ONLY]. The
 * engine replaces its decoder state (dropping the text context carried over from earlier calls) and stays usable; if
 * even a fresh state cannot be allocated, every call throws `OutOfMemoryException` until
 * [WhisperEngine.reinitialize] or a new engine loads the model again.
 *
 * Streaming partial hypotheses ([WhisperEngine.transcribeStream]) always decode greedily with one decoder, for
 * latency; committed segments use the configured strategy.
 */
public sealed interface WhisperDecoding {
    /**
     * Greedy decoding: one decoder at temperature `0`; [bestOf] independently sampled decoders (the best score wins)
     * at temperatures above `0`, i.e. after a temperature fallback or with [TranscriptionOptions.temperature] `> 0`.
     *
     * Experimental: decoding options may change.
     *
     * @property bestOf sampled decoders per temperature step above `0`, in `1..`[MAX_DECODERS] (default `5`).
     */
    @ExperimentalKggmlApi
    public data class Greedy(val bestOf: Int = DEFAULT_BEST_OF) : WhisperDecoding {
        init {
            require(bestOf in 1..MAX_DECODERS) { "bestOf must be in 1..$MAX_DECODERS, was $bestOf" }
        }
    }

    /**
     * Beam search with [beamSize] beams at temperature `0`; temperature-fallback steps above `0` sample [bestOf]
     * decoders as [Greedy] does. Typically lowers the word error rate on hard audio (accents, noise, rare words) and
     * costs about [beamSize] times the decoder time of greedy decoding and `max(beamSize, bestOf) + 2` units of KV
     * cache (see [WhisperDecoding]).
     *
     * Experimental: decoding options may change.
     *
     * @property beamSize beams at temperature `0`, in `1..`[MAX_DECODERS] (default `5`).
     * @property bestOf sampled decoders per temperature step above `0`, in `1..`[MAX_DECODERS] (default `5`).
     */
    @ExperimentalKggmlApi
    public data class BeamSearch(val beamSize: Int = DEFAULT_BEAM_SIZE, val bestOf: Int = DEFAULT_BEST_OF) :
        WhisperDecoding {
        init {
            require(beamSize in 1..MAX_DECODERS) { "beamSize must be in 1..$MAX_DECODERS, was $beamSize" }
            require(bestOf in 1..MAX_DECODERS) { "bestOf must be in 1..$MAX_DECODERS, was $bestOf" }
        }
    }

    /** Constants of [WhisperDecoding]. */
    public companion object {
        /**
         * Upper bound of [Greedy.bestOf], [BeamSearch.beamSize] and [BeamSearch.bestOf] (whisper.cpp's
         * `WHISPER_MAX_DECODERS`). Experimental: decoding options may change.
         */
        @ExperimentalKggmlApi
        public const val MAX_DECODERS: Int = 8

        /** Default [Greedy.bestOf] and [BeamSearch.bestOf]. Experimental: decoding options may change. */
        @ExperimentalKggmlApi
        public const val DEFAULT_BEST_OF: Int = 5

        /** Default [BeamSearch.beamSize]. Experimental: decoding options may change. */
        @ExperimentalKggmlApi
        public const val DEFAULT_BEAM_SIZE: Int = 5
    }
}
