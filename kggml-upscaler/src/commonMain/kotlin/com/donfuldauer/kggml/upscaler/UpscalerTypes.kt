package com.donfuldauer.kggml.upscaler

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceException

/**
 * Construction options of an [ImageUpscaler]. Validated on construction; invalid values throw
 * [IllegalArgumentException].
 *
 * @property tileSize the input tile edge in pixels. An image larger than one tile is upscaled tile by tile (tiles
 *   overlap by a quarter and are blended), which bounds the compute buffer, reports [UpscaleEvent.Progress] per tile
 *   and lets an abort take effect at the next tile. [NO_TILING] runs the whole image as one graph: no progress and no
 *   abort midway, and a compute buffer that grows with the image. Otherwise in [MIN_TILE_SIZE]..[MAX_TILE_SIZE].
 * @property gpuDevice index among the GPU devices of the selected kind (Metal / Vulkan / OpenCL).
 * @property allowBackendFallback when the requested backend is unavailable, fall back along
 *   [com.donfuldauer.kggml.core.ComputeBackend.fallback] (eventually the CPU) instead of failing.
 */
@ExperimentalKggmlApi
public data class ImageUpscalerOptions(
    val tileSize: Int = DEFAULT_TILE_SIZE,
    val gpuDevice: Int = 0,
    val allowBackendFallback: Boolean = true,
) {
    init {
        require(tileSize == NO_TILING || tileSize in MIN_TILE_SIZE..MAX_TILE_SIZE) {
            "tileSize must be $NO_TILING (no tiling) or in $MIN_TILE_SIZE..$MAX_TILE_SIZE, was $tileSize"
        }
        require(gpuDevice >= 0) { "gpuDevice must be >= 0, was $gpuDevice" }
    }

    /** Constants of [ImageUpscalerOptions]. */
    public companion object {
        /** Default [tileSize] (stable-diffusion.cpp's default). */
        public const val DEFAULT_TILE_SIZE: Int = 128

        /** [tileSize] that runs the whole image as one graph. */
        public const val NO_TILING: Int = 0

        /** Smallest [tileSize] other than [NO_TILING]. */
        public const val MIN_TILE_SIZE: Int = 16

        /** Largest [tileSize]. */
        public const val MAX_TILE_SIZE: Int = 2048
    }
}

/**
 * An 8-bit RGB image: packed bytes, row-major, top row first, no row padding, `width * height * 3` bytes. The input
 * and the output of [ImageUpscaler]. A `DiffusionImage` of `kggml-diffusion` with 3 channels converts without a copy:
 * `UpscalerImage(image.width, image.height, image.pixels)`.
 *
 * @property width image width in pixels.
 * @property height image height in pixels.
 * @property pixels `width * height * 3` bytes (R, G, B per pixel).
 */
@ExperimentalKggmlApi
public class UpscalerImage(
    public val width: Int,
    public val height: Int,
    public val pixels: ByteArray,
) {
    init {
        require(width > 0 && height > 0) { "width / height must be > 0, was ${width}x$height" }
        require(pixels.size.toLong() == width.toLong() * height * CHANNELS) {
            "pixels has ${pixels.size} bytes, expected ${width.toLong() * height * CHANNELS} (${width}x${height}x$CHANNELS, " +
                "RGB; drop an alpha channel first)"
        }
    }

    /** Byte offset of pixel ([x], [y]) in [pixels]. */
    public fun offsetOf(x: Int, y: Int): Int {
        require(x in 0 until width && y in 0 until height) { "($x, $y) is outside ${width}x$height" }
        return (y * width + x) * CHANNELS
    }

    /** Images are equal when their dimensions and pixel bytes are equal. */
    override fun equals(other: Any?): Boolean =
        other is UpscalerImage && width == other.width && height == other.height && pixels.contentEquals(other.pixels)

    /** Hash of the dimensions and pixel bytes, consistent with [equals]. */
    override fun hashCode(): Int = (width * 31 + height) * 31 + pixels.contentHashCode()

    /** The dimensions, without the pixel bytes. */
    override fun toString(): String = "UpscalerImage(${width}x$height)"

    /** Constants of [UpscalerImage]. */
    public companion object {
        /** Bytes per pixel (RGB). */
        public const val CHANNELS: Int = 3
    }
}

/** Events of one [ImageUpscaler.upscale] collection. */
@ExperimentalKggmlApi
public sealed interface UpscaleEvent {
    /**
     * Progress of a tiled upscale: [tile] is `0` when the first tile starts, then `1..`[totalTiles] after each
     * completed tile. Cancellation takes effect at these tile boundaries. Not reported for an image that fits one
     * tile, or with [ImageUpscalerOptions.NO_TILING].
     *
     * @property tile completed tiles, `0..`[totalTiles].
     * @property totalTiles number of tiles.
     * @property secondsPerTile stable-diffusion.cpp's timing estimate (`0` when unknown).
     */
    public data class Progress(val tile: Int, val totalTiles: Int, val secondsPerTile: Float) : UpscaleEvent {
        init {
            require(totalTiles >= 0) { "totalTiles must be >= 0, was $totalTiles" }
            require(tile in 0..totalTiles) { "tile must be in 0..$totalTiles, was $tile" }
        }
    }

    /**
     * The upscaled image (`width * scale x height * scale`). This is the last event.
     *
     * @property image the upscaled image.
     */
    public data class Completed(val image: UpscalerImage) : UpscaleEvent

    /**
     * A typed failure. It is terminal: no event follows it and the flow then completes normally.
     *
     * @property exception the typed failure.
     */
    public data class Error(val exception: InferenceException) : UpscaleEvent
}

/**
 * Version information of the native upscaler library.
 *
 * @property moduleVersion version of the Kggml upscaler wrapper (`kggml_upscaler`).
 * @property stableDiffusionCppVersion version of the stable-diffusion.cpp sources the upscaler is built from.
 * @property stableDiffusionCppCommit upstream stable-diffusion.cpp commit the library is pinned to (see `NOTICE`).
 */
@ExperimentalKggmlApi
public data class UpscalerNativeInfo(
    val moduleVersion: String,
    val stableDiffusionCppVersion: String,
    val stableDiffusionCppCommit: String,
)
