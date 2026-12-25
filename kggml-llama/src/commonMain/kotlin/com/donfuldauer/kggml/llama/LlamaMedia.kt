package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * One media item of a multimodal prompt: an image ([LlamaImage]), an audio clip ([LlamaAudio]) or a video
 * ([LlamaVideo]), passed to [LlamaEngine.generate] with media or in [ChatMessage.media].
 *
 * Experimental: multimodal input follows libmtmd, whose API and marker conventions are still changing upstream.
 */
@ExperimentalKggmlApi
public sealed interface LlamaMedia

/**
 * An audio clip for a projector with an audio encoder ([LlamaEngine.supportsAudio]): audio-language models such as
 * Qwen2-Audio, Qwen2.5-Omni, Ultravox, Voxtral, Gemma 4 or Granite Speech.
 *
 * Clips live in memory only: the samples or bytes are held by reference (never copied by Kotlin, never written to a
 * temporary file) and must not be modified until the `generate` collection has started evaluating. Natively, the clip
 * is converted once to what the projector expects: 16-bit samples are scaled by 1 / 32768, channels are averaged to
 * mono and the clip is resampled to [LlamaEngine.audioSampleRate]. A mono float clip at that rate is used as is.
 *
 * **Cost.** The audio encoder works in 30 s chunks: every started chunk is one full encoder pass and adds the
 * projector's tokens per chunk to the context, however short the clip. Give clips longer than a few seconds a larger
 * [LlamaContextConfig.contextLength].
 *
 * Equality is by content (samples / bytes, rate and channels); [toString] prints sizes only.
 *
 * Experimental: audio input follows libmtmd, whose API and marker conventions are still changing upstream.
 */
@ExperimentalKggmlApi
public sealed class LlamaAudio : LlamaMedia {
    /**
     * Interleaved float PCM in `[-1, 1]`.
     *
     * @property samples interleaved samples: `frames * channels` values, not empty.
     * @property sampleRate samples per second and channel, in `1_000..384_000`.
     * @property channels channels per frame, in `1..8`.
     * @throws IllegalArgumentException if a value is out of range or [samples] is not a whole number of frames.
     */
    public class Pcm(public val samples: FloatArray, public val sampleRate: Int, public val channels: Int = 1) : LlamaAudio() {
        init {
            requirePcm(samples.size, sampleRate, channels)
        }

        /** Content equality: the same samples, rate and channels. */
        override fun equals(other: Any?): Boolean = other is Pcm && other.sampleRate == sampleRate &&
            other.channels == channels && other.samples.contentEquals(samples)

        /** Hash of the samples, rate and channels. */
        override fun hashCode(): Int = (samples.contentHashCode() * 31 + sampleRate) * 31 + channels

        /** The format and size, without the samples. */
        override fun toString(): String = "LlamaAudio.Pcm(${samples.size} samples, $sampleRate Hz, $channels ch)"
    }

    /**
     * Interleaved signed 16-bit PCM, scaled by 1 / 32768 natively.
     *
     * @property samples interleaved samples: `frames * channels` values, not empty.
     * @property sampleRate samples per second and channel, in `1_000..384_000`.
     * @property channels channels per frame, in `1..8`.
     * @throws IllegalArgumentException if a value is out of range or [samples] is not a whole number of frames.
     */
    public class Pcm16(public val samples: ShortArray, public val sampleRate: Int, public val channels: Int = 1) : LlamaAudio() {
        init {
            requirePcm(samples.size, sampleRate, channels)
        }

        /** Content equality: the same samples, rate and channels. */
        override fun equals(other: Any?): Boolean = other is Pcm16 && other.sampleRate == sampleRate &&
            other.channels == channels && other.samples.contentEquals(samples)

        /** Hash of the samples, rate and channels. */
        override fun hashCode(): Int = (samples.contentHashCode() * 31 + sampleRate) * 31 + channels

        /** The format and size, without the samples. */
        override fun toString(): String = "LlamaAudio.Pcm16(${samples.size} samples, $sampleRate Hz, $channels ch)"
    }

    /**
     * A complete WAV, MP3 or FLAC file in memory, decoded natively with miniaudio (never written to disk). AAC / M4A /
     * Opus are not supported: decode them with the platform (`MediaCodec`, `AVAudioFile`) and pass [Pcm] or [Pcm16].
     *
     * @property bytes the encoded file contents, not empty.
     * @throws IllegalArgumentException if [bytes] is empty.
     */
    public class Encoded(public val bytes: ByteArray) : LlamaAudio() {
        init {
            require(bytes.isNotEmpty()) { "encoded audio bytes must not be empty" }
        }

        /** Content equality: the same bytes. */
        override fun equals(other: Any?): Boolean = other is Encoded && other.bytes.contentEquals(bytes)

        /** Hash of the bytes. */
        override fun hashCode(): Int = bytes.contentHashCode()

        /** The encoded size, without the bytes. */
        override fun toString(): String = "LlamaAudio.Encoded(${bytes.size} bytes)"
    }

    /** This clip as the bridges pass it (the samples or bytes by reference). */
    internal fun toRawAudio(): RawMedia = when (this) {
        is Pcm -> RawMedia(RawMedia.KIND_AUDIO_PCM_F32, 0, 0, sampleRate, channels, samples)
        is Pcm16 -> RawMedia(RawMedia.KIND_AUDIO_PCM_S16, 0, 0, sampleRate, channels, samples)
        is Encoded -> RawMedia(RawMedia.KIND_AUDIO_ENCODED, 0, 0, 0, 0, bytes)
    }

    private companion object {
        private const val MIN_SAMPLE_RATE = 1_000
        private const val MAX_SAMPLE_RATE = 384_000
        private const val MAX_CHANNELS = 8

        fun requirePcm(size: Int, sampleRate: Int, channels: Int) {
            require(sampleRate in MIN_SAMPLE_RATE..MAX_SAMPLE_RATE) {
                "sampleRate must be in $MIN_SAMPLE_RATE..$MAX_SAMPLE_RATE Hz, was $sampleRate"
            }
            require(channels in 1..MAX_CHANNELS) { "channels must be in 1..$MAX_CHANNELS, was $channels" }
            require(size > 0) { "samples must not be empty" }
            require(size % channels == 0) { "samples must hold whole frames: $size samples for $channels channels" }
        }
    }
}

/**
 * `kggml_llama_media`: one media item as the bridges pass it. [data] is the caller's array, read in place (pinned or
 * copied natively only for the tokenize call, never copied by Kotlin): a `ByteArray` for images and encoded audio, a
 * `FloatArray` for [KIND_AUDIO_PCM_F32], a `ShortArray` for [KIND_AUDIO_PCM_S16], a [LlamaMultimodalVideo] of the
 * frames' arrays for [KIND_VIDEO_RGB].
 */
internal class RawMedia(val kind: Int, val width: Int, val height: Int, val sampleRate: Int, val channels: Int, val data: Any) {
    companion object {
        const val KIND_IMAGE_RGB: Int = 0
        const val KIND_IMAGE_ENCODED: Int = 1
        const val KIND_AUDIO_PCM_F32: Int = 2
        const val KIND_AUDIO_PCM_S16: Int = 3
        const val KIND_AUDIO_ENCODED: Int = 4
        const val KIND_VIDEO_RGB: Int = 5
    }
}

/** This media item as the bridges pass it (the arrays by reference). */
internal fun LlamaMedia.toRaw(): RawMedia = when (this) {
    is LlamaImage -> toRawImage()
    is LlamaAudio -> toRawAudio()
    is LlamaVideo -> toRawVideo()
}
