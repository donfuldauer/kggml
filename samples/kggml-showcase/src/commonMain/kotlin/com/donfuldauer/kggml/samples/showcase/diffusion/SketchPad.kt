package com.donfuldauer.kggml.samples.showcase.diffusion

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.input.pointer.pointerInput
import com.donfuldauer.kggml.diffusion.DiffusionImage
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max

/** A point of a sketch, as fractions of its width and height (`0..1`), so it fits every image size. */
data class SketchPoint(val x: Float, val y: Float)

/** Line width of a sketch, as a fraction of the longer side of the image (4 px at 512 px). */
const val SKETCH_LINE_WIDTH: Float = 1f / 128f

/**
 * Draws [strokes] as white lines on black, like the edge and scribble images ControlNets are trained on: a
 * [width] x [height] RGB image for `DiffusionControl`. A stroke of one point is a dot.
 */
fun rasterizeSketch(strokes: List<List<SketchPoint>>, width: Int, height: Int): DiffusionImage {
    val pixels = ByteArray(width * height * 3)
    val radius = max(max(width, height) * SKETCH_LINE_WIDTH / 2f, 0.5f)
    for (stroke in strokes) {
        val points = stroke.map { Offset(it.x * width, it.y * height) }
        points.singleOrNull()?.let { drawSegment(pixels, width, height, it, it, radius) }
        points.zipWithNext { from, to -> drawSegment(pixels, width, height, from, to, radius) }
    }
    return DiffusionImage(width, height, 3, pixels)
}

/** Sets every pixel whose centre is within [radius] of the segment [from]..[to]. */
private fun drawSegment(pixels: ByteArray, width: Int, height: Int, from: Offset, to: Offset, radius: Float) {
    val delta = to - from
    val lengthSquared = delta.getDistanceSquared()
    val columns = pixelRange(minOf(from.x, to.x) - radius, maxOf(from.x, to.x) + radius, width)
    for (y in pixelRange(minOf(from.y, to.y) - radius, maxOf(from.y, to.y) + radius, height)) {
        for (x in columns) {
            val p = Offset(x + 0.5f, y + 0.5f) - from
            val along = if (lengthSquared == 0f) 0f else ((p.x * delta.x + p.y * delta.y) / lengthSquared).coerceIn(0f, 1f)
            if (hypot(p.x - along * delta.x, p.y - along * delta.y) <= radius) {
                pixels.fill(-1, (y * width + x) * 3, (y * width + x) * 3 + 3)
            }
        }
    }
}

private fun pixelRange(from: Float, to: Float, size: Int): IntRange =
    floor(from).toInt().coerceAtLeast(0)..ceil(to).toInt().coerceAtMost(size - 1)

/** A black pad to draw [strokes] on with a finger or the mouse; each finished stroke goes to [onStroke]. */
@Composable
fun SketchPad(strokes: List<List<SketchPoint>>, onStroke: (List<SketchPoint>) -> Unit, enabled: Boolean, modifier: Modifier = Modifier) {
    var current by remember { mutableStateOf<List<SketchPoint>>(emptyList()) }
    val finish by rememberUpdatedState(onStroke)
    val input = if (enabled) {
        Modifier.pointerInput(Unit) {
            fun point(at: Offset) = SketchPoint((at.x / size.width).coerceIn(0f, 1f), (at.y / size.height).coerceIn(0f, 1f))
            detectDragGestures(
                onDragStart = { current = listOf(point(it)) },
                onDragCancel = { current = emptyList() },
                onDragEnd = {
                    finish(current)
                    current = emptyList()
                },
            ) { change, _ ->
                change.consume()
                current = current + point(change.position)
            }
        }
    } else {
        Modifier
    }
    Canvas(modifier.background(Color.Black).then(input)) {
        for (stroke in strokes) drawStroke(stroke)
        drawStroke(current)
    }
}

private fun DrawScope.drawStroke(stroke: List<SketchPoint>) {
    val lineWidth = max(size.width, size.height) * SKETCH_LINE_WIDTH
    val points = stroke.map { Offset(it.x * size.width, it.y * size.height) }
    points.singleOrNull()?.let { drawCircle(Color.White, lineWidth / 2f, it) }
    points.zipWithNext { from, to -> drawLine(Color.White, from, to, lineWidth, StrokeCap.Round) }
}
