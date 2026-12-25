package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * Image preprocessing for [DiffusionEngine] inputs. The functions are stateless, need no engine or model and may be
 * called from any thread.
 *
 * Experimental: new in 0.7.0.
 */
@ExperimentalKggmlApi
public object DiffusionImages {
    /** Default `highThreshold` and `lowThreshold` of [cannyEdges] (stable-diffusion.cpp's defaults). */
    public const val DEFAULT_CANNY_THRESHOLD: Float = 0.08f

    /** Default brightness of weak edges in [cannyEdges]. */
    public const val DEFAULT_CANNY_WEAK: Float = 0.8f

    /** Default brightness of strong edges in [cannyEdges]. */
    public const val DEFAULT_CANNY_STRONG: Float = 1.0f

    /**
     * The edges of [image] (Canny edge detection), white on black: the control image a Canny ControlNet expects
     * ([DiffusionControl]). The result has the size of [image]; [image] is not changed. The same input gives the same
     * edges.
     *
     * Runs on the calling thread, on the CPU, and takes time in proportion to the number of pixels: call it from a
     * background dispatcher, and scale a photo to the size of the request first.
     *
     * The thresholds are relative to the image's strongest gradient, and the border of the image counts as one: a
     * bright picture has a strong gradient to the black outside, so faint edges inside it need lower thresholds.
     *
     * @param image an RGB (3 channels) image, at most [DiffusionGenerationParams.MAX_DIMENSION] pixels per side.
     * @param highThreshold gradients from this fraction of the strongest one on are strong edges, in `0..1`.
     * @param lowThreshold the threshold of weak edges, in `0..1`, as a fraction **of the high threshold**; a weak edge is
     *   kept only when it touches a strong one.
     * @param weak brightness that marks a weak edge while edges are traced, above 0 and below [strong]. Kept edges are
     *   drawn with [strong].
     * @param strong brightness of the edges in the result, at most 1 (white).
     * @param inverse black edges on white instead.
     * @throws IllegalArgumentException when [image] is not RGB or too large, or a value is out of range.
     */
    @Suppress("LongParameterList") // stable-diffusion.cpp's Canny settings, all optional
    public fun cannyEdges(
        image: DiffusionImage,
        highThreshold: Float = DEFAULT_CANNY_THRESHOLD,
        lowThreshold: Float = DEFAULT_CANNY_THRESHOLD,
        weak: Float = DEFAULT_CANNY_WEAK,
        strong: Float = DEFAULT_CANNY_STRONG,
        inverse: Boolean = false,
    ): DiffusionImage {
        val params = RawCannyParams(highThreshold, lowThreshold, weak, strong, inverse)
        return cannyEdges(image, params, DiffusionBridgeHolder.platform)
    }

    internal fun cannyEdges(image: DiffusionImage, params: RawCannyParams, bridges: DiffusionBridgeHolder): DiffusionImage {
        requireRgb("image", image)
        require(params.highThreshold in 0f..1f) { "highThreshold must be in 0..1, was ${params.highThreshold}" }
        require(params.lowThreshold in 0f..1f) { "lowThreshold must be in 0..1, was ${params.lowThreshold}" }
        require(params.weak > 0f && params.weak < params.strong && params.strong <= 1f) {
            "weak and strong must satisfy 0 < weak < strong <= 1, were ${params.weak} and ${params.strong}"
        }
        val bridge = bridges.get()
        val out = ByteArray(image.pixels.size)
        bridge.check(bridge.cannyEdges(RawImageInput.of(image), params, out), "Canny edge detection")
        return DiffusionImage(image.width, image.height, image.channels, out)
    }
}
