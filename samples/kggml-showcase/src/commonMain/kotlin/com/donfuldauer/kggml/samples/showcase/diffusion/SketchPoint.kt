package com.donfuldauer.kggml.samples.showcase.diffusion

import androidx.compose.ui.geometry.Offset
import com.donfuldauer.kggml.diffusion.DiffusionImage
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max

/** A point of a sketch, as fractions of its width and height (`0..1`), so it fits every image size. */
data class SketchPoint(val x: Float, val y: Float)

private object SketchRaster {
    /** Line width of a sketch, as a fraction of the longer side of the image (4 px at 512 px). */
    const val LINE_WIDTH = 1f / 128f

    /** Bytes per pixel of an RGB image. */
    const val RGB_CHANNELS = 3

    /** From the corner of a pixel to its centre. */
    const val HALF_PIXEL = 0.5f
}

/** Line width of a sketch drawn at [width] x [height], in the same unit. */
internal fun sketchLineWidth(width: Float, height: Float): Float = max(width, height) * SketchRaster.LINE_WIDTH

/**
 * Draws [strokes] as white lines on black, like the edge and scribble images ControlNets are trained on: a
 * [width] x [height] RGB image for `DiffusionControl`. A stroke of one point is a dot.
 */
fun rasterizeSketch(strokes: List<List<SketchPoint>>, width: Int, height: Int): DiffusionImage {
    val pixels = ByteArray(width * height * SketchRaster.RGB_CHANNELS)
    val radius = max(sketchLineWidth(width.toFloat(), height.toFloat()) / 2f, SketchRaster.HALF_PIXEL)
    for (stroke in strokes) {
        val points = stroke.map { Offset(it.x * width, it.y * height) }
        points.singleOrNull()?.let { drawSegment(pixels, width, height, it, it, radius) }
        points.zipWithNext { from, to -> drawSegment(pixels, width, height, from, to, radius) }
    }
    return DiffusionImage(width, height, SketchRaster.RGB_CHANNELS, pixels)
}

/** Sets every pixel whose centre is within [radius] of the segment [from]..[to]. */
private fun drawSegment(pixels: ByteArray, width: Int, height: Int, from: Offset, to: Offset, radius: Float) {
    val delta = to - from
    val lengthSquared = delta.getDistanceSquared()
    val columns = pixelRange(minOf(from.x, to.x) - radius, maxOf(from.x, to.x) + radius, width)
    for (y in pixelRange(minOf(from.y, to.y) - radius, maxOf(from.y, to.y) + radius, height)) {
        for (x in columns) {
            val p = Offset(x + SketchRaster.HALF_PIXEL, y + SketchRaster.HALF_PIXEL) - from
            val along = if (lengthSquared == 0f) 0f else ((p.x * delta.x + p.y * delta.y) / lengthSquared).coerceIn(0f, 1f)
            if (hypot(p.x - along * delta.x, p.y - along * delta.y) <= radius) {
                val first = (y * width + x) * SketchRaster.RGB_CHANNELS
                pixels.fill(-1, first, first + SketchRaster.RGB_CHANNELS)
            }
        }
    }
}

private fun pixelRange(from: Float, to: Float, size: Int): IntRange =
    floor(from).toInt().coerceAtLeast(0)..ceil(to).toInt().coerceAtMost(size - 1)
