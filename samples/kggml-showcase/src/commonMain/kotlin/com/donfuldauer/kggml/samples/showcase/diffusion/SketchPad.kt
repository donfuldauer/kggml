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
    val lineWidth = sketchLineWidth(size.width, size.height)
    val points = stroke.map { Offset(it.x * size.width, it.y * size.height) }
    points.singleOrNull()?.let { drawCircle(Color.White, lineWidth / 2f, it) }
    points.zipWithNext { from, to -> drawLine(Color.White, from, to, lineWidth, StrokeCap.Round) }
}
