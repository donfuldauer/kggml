package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * A video for a projector with vision input ([LlamaEngine.supportsVideo]), given as frames the app has decoded: Kggml
 * bundles no video codec, so take the frames from the platform (`MediaMetadataRetriever` / `MediaCodec`,
 * `AVAssetImageGenerator`).
 *
 * libmtmd marks the frames as one video, adds the timestamps the model expects and, for models with a temporal merge
 * (Qwen2-VL and later, LFM3-VL), encodes consecutive frames in pairs, which costs the tokens of one image per pair.
 * Other vision models see every frame as an image, with a timestamp every five seconds.
 *
 * Experimental: video input follows libmtmd, whose API and prompt conventions are still changing upstream.
 */
@ExperimentalKggmlApi
public sealed class LlamaVideo : LlamaMedia {
    /**
     * Raw RGB frames in presentation order, evenly spaced at [fps].
     *
     * The pixels are held by reference (never copied by Kotlin, never written to a temporary file) and must not be
     * modified until the `generate` collection has started evaluating; the list itself is copied.
     *
     * **Sampling.** Pass 1 to 2 frames per second, already scaled down to about the size the model should see. Models
     * with a sampling rate of their own (Qwen3-VL and LFM3-VL: 2 frames per second, at least 4 frames) skip frames
     * of a denser video and scale the frames themselves; every other model gets every frame, each at its full token
     * cost. A video may have at most 768 frames, or fewer if the model samples fewer (LFM3-Omni: 384): more fail the
     * generation with an [com.donfuldauer.kggml.core.InvalidInputException] that names the cap.
     *
     * Equality is by content; [toString] prints sizes only.
     *
     * @param frames the frames, not empty and all of the same width and height.
     * @property fps frames per second of [frames] (not of the file they were taken from), in `0.001..1000`.
     * @throws IllegalArgumentException if [frames] is empty or of mixed sizes, or [fps] is out of range.
     */
    @Suppress("MemberNameEqualsClassName") // The property is the constructor argument callers name: Frames(frames, fps).
    public class Frames(frames: List<LlamaImage.Rgb>, public val fps: Float) : LlamaVideo() {
        /** The frames in presentation order. */
        public val frames: List<LlamaImage.Rgb> = frames.toList()

        init {
            require(this.frames.isNotEmpty()) { "frames must not be empty" }
            require(fps in MIN_FPS..MAX_FPS) { "fps must be in $MIN_FPS..$MAX_FPS, was $fps" }
            val first = this.frames.first()
            this.frames.forEachIndexed { i, frame ->
                require(frame.width == first.width && frame.height == first.height) {
                    "all frames must have the same size: frame $i is ${frame.width}x${frame.height}, frame 0 is " +
                        "${first.width}x${first.height}"
                }
            }
        }

        /** Content equality: the same frames and rate. */
        override fun equals(other: Any?): Boolean = other is Frames && other.fps == fps && other.frames == frames

        /** Hash of the frames and rate. */
        override fun hashCode(): Int = frames.hashCode() * 31 + fps.hashCode()

        /** The number of frames, their size and rate, without the pixels. */
        override fun toString(): String =
            "LlamaVideo.Frames(${frames.size} frames, ${frames.first().width}x${frames.first().height}, $fps fps)"
    }

    /** This video as the bridges pass it (the pixels by reference). */
    internal fun toRawVideo(): RawMedia = when (this) {
        is Frames -> {
            val video = LlamaMultimodalVideo(frames.map { it.pixels }, fps)
            RawMedia(RawMedia.KIND_VIDEO_RGB, frames.first().width, frames.first().height, 0, 0, video)
        }
    }

    private companion object {
        private const val MIN_FPS = 0.001f
        private const val MAX_FPS = 1000f
    }
}
