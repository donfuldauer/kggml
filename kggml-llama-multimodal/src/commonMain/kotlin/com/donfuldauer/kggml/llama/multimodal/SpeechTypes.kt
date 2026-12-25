package com.donfuldauer.kggml.llama.multimodal

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * Construction options of a [SpeechSynthesizer].
 *
 * Experimental: new in 0.7.0.
 *
 * @property allowBackendFallback whether an unavailable GPU backend falls back (to the CPU) instead of failing the load
 *   with [com.donfuldauer.kggml.core.BackendUnavailableException].
 */
@ExperimentalKggmlApi
public data class SpeechSynthesizerOptions(val allowBackendFallback: Boolean = true)

/**
 * How [SpeechSynthesizer.speak] speaks one text.
 *
 * Experimental: new in 0.7.0.
 *
 * @property voice one of [SpeechSynthesizer.supportedVoices]; `null` is the model's default voice (the first one).
 * @property speakerReference a recording of the voice to speak with, instead of [voice]; only for models with
 *   [SpeechSynthesizer.supportsSpeakerReference]. Use it only with the consent of the person who is recorded.
 * @property language the language of the text, e.g. `"en-us"` or `"en-gb"`; `null` derives it from the voice. Only
 *   Kokoro models use it (to turn the text into phonemes).
 * @property seed the same seed, text and options give the same audio on the same device; `null` is a random seed.
 * @throws IllegalArgumentException if [voice] and [speakerReference] are both set, [voice] or [language] is blank or
 *   contains a NUL character, or [seed] is negative.
 */
@ExperimentalKggmlApi
public data class SpeechOptions(
    val voice: String? = null,
    val speakerReference: SpeakerReference? = null,
    val language: String? = null,
    val seed: Int? = null,
) {
    init {
        require(voice == null || speakerReference == null) { "set voice or speakerReference, not both" }
        require(voice == null || isName(voice)) { "voice must not be blank or contain a NUL character" }
        require(language == null || isName(language)) { "language must not be blank or contain a NUL character" }
        require(seed == null || seed >= 0) { "seed must not be negative, was $seed" }
    }

    private fun isName(value: String): Boolean = value.isNotBlank() && '\u0000' !in value
}

/**
 * A mono recording of one speaker for voice cloning: a few seconds of clean speech, at most
 * [MAX_SECONDS] seconds. It is resampled natively to the model's rate. The samples are not copied: do not modify them
 * while a [SpeechSynthesizer.speak] flow that uses them is collected.
 *
 * Experimental: new in 0.7.0.
 *
 * @property samples mono PCM in `[-1, 1]`, not empty.
 * @property sampleRate samples per second, in `1_000..384_000`.
 * @throws IllegalArgumentException if [samples] is empty or longer than [MAX_SECONDS], or [sampleRate] is out of range.
 */
@ExperimentalKggmlApi
public class SpeakerReference(public val samples: FloatArray, public val sampleRate: Int) {
    init {
        require(sampleRate in MIN_SAMPLE_RATE..MAX_SAMPLE_RATE) {
            "sampleRate must be in $MIN_SAMPLE_RATE..$MAX_SAMPLE_RATE Hz, was $sampleRate"
        }
        require(samples.isNotEmpty()) { "samples must not be empty" }
        require(samples.size <= MAX_SECONDS.toLong() * sampleRate) { "a speaker reference is at most $MAX_SECONDS s long" }
    }

    /** Content equality: the same samples and rate. */
    override fun equals(other: Any?): Boolean =
        other is SpeakerReference && other.sampleRate == sampleRate && other.samples.contentEquals(samples)

    /** Hash of the samples and rate. */
    override fun hashCode(): Int = samples.contentHashCode() * 31 + sampleRate

    /** The size and rate, without the samples. */
    override fun toString(): String = "SpeakerReference(${samples.size} samples, $sampleRate Hz)"

    /** Limits of a [SpeakerReference]. */
    public companion object {
        /** Longest recording, in seconds. */
        public const val MAX_SECONDS: Int = 30

        private const val MIN_SAMPLE_RATE = 1_000
        private const val MAX_SAMPLE_RATE = 384_000
    }
}
