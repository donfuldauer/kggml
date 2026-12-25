package com.donfuldauer.kggml.samples.showcase.diffusion

import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.sizeIn
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.donfuldauer.kggml.samples.showcase.formatDecimal
import com.donfuldauer.kggml.samples.showcase.pixelsToImageBitmap

/**
 * "Sketch / edges" (#419): an optional ControlNet file and, once it is set, the control image: lines drawn on a pad, or
 * the edges of the current result.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ControlNetControls(
    state: DiffusionStudioState,
    actions: DiffusionStudioController,
    editable: Boolean,
    modifier: Modifier = Modifier,
) {
    Column(modifier, verticalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedTextField(
            value = state.controlNetPath,
            onValueChange = actions::setControlNetPath,
            label = { Text("ControlNet file (optional, for a sketch / edges)") },
            singleLine = true,
            enabled = editable,
            modifier = Modifier.fillMaxWidth().testTag(DiffusionStudioTags.CONTROL_NET_PATH),
        )
        if (state.controlNetPath.isBlank()) return@Column
        Text(
            when {
                state.edges != null -> "Control image: edges of a result"
                state.sketch.isEmpty() -> "Draw a sketch the picture should follow"
                else -> "Control image: your sketch"
            },
            style = MaterialTheme.typography.bodySmall,
            modifier = Modifier.testTag(DiffusionStudioTags.CONTROL_INFO),
        )
        ControlImage(state, actions, editable)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(
                onClick = actions::useResultEdges,
                enabled = state.canUseEdges,
                modifier = Modifier.testTag(DiffusionStudioTags.USE_EDGES),
            ) { Text("Use the result's edges") }
            OutlinedButton(
                onClick = actions::clearControl,
                enabled = editable && (state.edges != null || state.sketch.isNotEmpty()),
                modifier = Modifier.testTag(DiffusionStudioTags.CLEAR_CONTROL),
            ) { Text("Clear") }
        }
        ControlStrength(state, actions, editable)
    }
}

@Composable
private fun ControlImage(state: DiffusionStudioState, actions: DiffusionStudioController, editable: Boolean) {
    val edges = state.edges
    if (edges != null) {
        val bitmap = remember(edges) { pixelsToImageBitmap(edges.width, edges.height, edges.channels, edges.pixels) }
        Image(
            bitmap = bitmap,
            contentDescription = "Edges of the result",
            contentScale = ContentScale.Fit,
            modifier = Modifier.sizeIn(maxWidth = 256.dp, maxHeight = 256.dp).testTag(DiffusionStudioTags.EDGES),
        )
    } else {
        val ratio = state.width.coerceAtLeast(1).toFloat() / state.height.coerceAtLeast(1)
        SketchPad(
            strokes = state.sketch,
            onStroke = actions::addSketchStroke,
            enabled = editable,
            modifier = Modifier.widthIn(max = 256.dp).fillMaxWidth().aspectRatio(ratio)
                .semantics { contentDescription = "Sketch pad" }
                .testTag(DiffusionStudioTags.SKETCH),
        )
    }
}

@Composable
private fun ControlStrength(state: DiffusionStudioState, actions: DiffusionStudioController, editable: Boolean) {
    val sliderState = remember {
        SliderState(value = state.controlStrength, trackRange = 0f..DiffusionStudioController.MAX_CONTROL_STRENGTH)
    }
    LaunchedEffect(state.controlStrength) { sliderState.value = state.controlStrength }
    Column {
        Text(
            "Control strength: ${formatDecimal(state.controlStrength.toDouble(), 2)}",
            modifier = Modifier.testTag(DiffusionStudioTags.CONTROL_STRENGTH_LABEL),
        )
        Slider(
            state = sliderState,
            onValueChange = {
                val normalized = DiffusionStudioController.normalizeControlStrength(it)
                sliderState.value = normalized
                actions.setControlStrength(normalized)
            },
            enabled = editable,
            modifier = Modifier.fillMaxWidth().testTag(DiffusionStudioTags.CONTROL_STRENGTH),
        )
    }
}
