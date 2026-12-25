package com.donfuldauer.kggml.samples.showcase.diffusion

import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.sizeIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderState
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.donfuldauer.kggml.samples.showcase.BackendChips
import com.donfuldauer.kggml.samples.showcase.DeviceProfileToggle
import com.donfuldauer.kggml.samples.showcase.ErrorCard
import com.donfuldauer.kggml.samples.showcase.SectionTitle
import com.donfuldauer.kggml.samples.showcase.ShowcaseDestination
import com.donfuldauer.kggml.samples.showcase.Stepper
import com.donfuldauer.kggml.samples.showcase.appliedConfigLine
import com.donfuldauer.kggml.samples.showcase.displayName
import com.donfuldauer.kggml.samples.showcase.formatDecimal
import com.donfuldauer.kggml.samples.showcase.models.ModelChoice
import com.donfuldauer.kggml.samples.showcase.models.ModelPathPicker
import com.donfuldauer.kggml.samples.showcase.models.ModelSlot
import com.donfuldauer.kggml.samples.showcase.pixelsToImageBitmap

/** Test tags of the Diffusion Image Studio controls. */
object DiffusionStudioTags {
    const val MODEL_PATH = "sd-model-path"
    const val BACKEND = "sd-backend"
    const val PROMPT = "sd-prompt"
    const val NEGATIVE_PROMPT = "sd-negative"
    const val STEPS = "sd-steps"
    const val STEPS_LABEL = "sd-steps-label"
    const val CFG = "sd-cfg"
    const val CFG_LABEL = "sd-cfg-label"
    const val SEED = "sd-seed"
    const val RANDOM_SEED = "sd-random-seed"
    const val LIVE_PREVIEW = "sd-live-preview"
    const val RANDOMIZE = "sd-randomize"
    const val GENERATE = "sd-generate"
    const val REFINE = "sd-refine"
    const val REFINE_STRENGTH = "sd-refine-strength"
    const val REFINE_STRENGTH_LABEL = "sd-refine-strength-label"
    const val LORA_PATH = "sd-lora-path"
    const val LORA_WEIGHT = "sd-lora-weight"
    const val LORA_WEIGHT_LABEL = "sd-lora-weight-label"
    const val CONTROL_NET_PATH = "sd-control-net-path"
    const val CONTROL_INFO = "sd-control-info"
    const val SKETCH = "sd-sketch"
    const val EDGES = "sd-edges"
    const val USE_EDGES = "sd-use-edges"
    const val CLEAR_CONTROL = "sd-clear-control"
    const val CONTROL_STRENGTH = "sd-control-strength"
    const val CONTROL_STRENGTH_LABEL = "sd-control-strength-label"
    const val UPSCALE = "sd-upscale"
    const val UPSCALE_MODEL = "sd-upscale-model"
    const val CANCEL = "sd-cancel"
    const val ACTIVITY = "sd-activity"
    const val PROGRESS = "sd-progress"
    const val PROGRESS_LABEL = "sd-progress-label"
    const val IMAGE = "sd-image"
    const val PREVIEW_IMAGE = "sd-preview-image"
    const val IMAGE_INFO = "sd-image-info"
    const val EXPORT_PATH = "sd-export-path"
    const val EXPORT = "sd-export"
    const val STATUS = "sd-status"
    const val ERROR = "sd-error"

    const val WIDTH = "sd-width"
    const val HEIGHT = "sd-height"
    const val SIZE_PROBLEM = "sd-size-problem"
    const val SNAP_SIZE = "sd-snap-size"
    const val DEVICE_PROFILE = "sd-device-profile"
    const val ACTIVE = "sd-active"
    const val APPLIED_CONFIG = "sd-applied-config"
    const val FALLBACK_REASON = "sd-fallback-reason"

    fun size(size: Int) = "sd-size-$size"
}

@Composable
fun DiffusionStudioScreen(controller: DiffusionStudioController, modelChoices: List<ModelChoice> = emptyList()) {
    val state by controller.state.collectAsState()
    DiffusionStudioContent(state, controller, modelChoices)
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun DiffusionStudioContent(
    state: DiffusionStudioState,
    actions: DiffusionStudioController,
    /** Downloaded diffusion models to offer next to the custom path. */
    modelChoices: List<ModelChoice> = emptyList(),
) {
    val destination = ShowcaseDestination.DIFFUSION_STUDIO
    val editable = !state.isBusy
    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp).testTag(destination.screenTag),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(destination.title, style = MaterialTheme.typography.headlineSmall)
        Text(destination.summary, style = MaterialTheme.typography.bodyMedium)

        ModelPathPicker(
            title = "Model",
            fieldLabel = "Diffusion model (.gguf / .safetensors / .ckpt)",
            slot = ModelSlot.DIFFUSION,
            choices = modelChoices,
            path = state.modelPath,
            enabled = editable,
            fieldTag = DiffusionStudioTags.MODEL_PATH,
            onPathChange = actions::setModelPath,
            onChoose = { actions.useModel(it.path, it.diffusionPreset) },
        )
        BackendChips(state.backend, DiffusionStudioTags.BACKEND, editable, actions::setBackend)
        DeviceProfileToggle(state.useDeviceProfile, DiffusionStudioTags.DEVICE_PROFILE, editable, actions::setUseDeviceProfile)
        LoadedEngineLines(state)

        OutlinedTextField(
            value = state.prompt,
            onValueChange = actions::setPrompt,
            label = { Text("Prompt") },
            enabled = editable,
            modifier = Modifier.fillMaxWidth().testTag(DiffusionStudioTags.PROMPT),
        )
        OutlinedTextField(
            value = state.negativePrompt,
            onValueChange = actions::setNegativePrompt,
            label = { Text("Negative prompt") },
            enabled = editable,
            modifier = Modifier.fillMaxWidth().testTag(DiffusionStudioTags.NEGATIVE_PROMPT),
        )

        val stepsSliderState = remember {
            SliderState(
                value = state.steps.toFloat(),
                steps = DiffusionStudioController.MAX_STEPS - 2,
                trackRange = 1f..DiffusionStudioController.MAX_STEPS.toFloat(),
            )
        }
        LaunchedEffect(state.steps) { stepsSliderState.value = state.steps.toFloat() }
        Text("Sampling steps: ${state.steps}", modifier = Modifier.testTag(DiffusionStudioTags.STEPS_LABEL))
        Slider(
            state = stepsSliderState,
            onValueChange = {
                val rounded = kotlin.math.round(it).toInt()
                stepsSliderState.value = rounded.toFloat()
                actions.setSteps(rounded)
            },
            enabled = editable,
            modifier = Modifier.fillMaxWidth().testTag(DiffusionStudioTags.STEPS),
        )
        val cfgSliderState = remember {
            SliderState(
                value = state.cfgScale,
                trackRange = 1f..DiffusionStudioController.MAX_CFG,
            )
        }
        LaunchedEffect(state.cfgScale) { cfgSliderState.value = state.cfgScale }
        Text("CFG scale: ${formatDecimal(state.cfgScale.toDouble(), 1)}", modifier = Modifier.testTag(DiffusionStudioTags.CFG_LABEL))
        Slider(
            state = cfgSliderState,
            onValueChange = {
                val normalized = DiffusionStudioController.normalizeCfgScale(it)
                cfgSliderState.value = normalized
                actions.setCfgScale(normalized)
            },
            enabled = editable,
            modifier = Modifier.fillMaxWidth().testTag(DiffusionStudioTags.CFG),
        )
        Text("Size")
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            DiffusionStudioController.SIZES.forEach { size ->
                FilterChip(
                    selected = state.size == size,
                    onClick = { actions.setSize(size) },
                    enabled = editable,
                    label = { Text("$size×$size") },
                    modifier = Modifier.testTag(DiffusionStudioTags.size(size)),
                )
            }
        }
        val step = state.sizeMultiple.coerceAtLeast(DiffusionStudioController.SIZE_STEP)
        Stepper(
            label = "Width",
            valueText = state.width.toString(),
            tag = DiffusionStudioTags.WIDTH,
            enabled = editable,
            onDecrement = { actions.setWidth((state.width - step).coerceAtLeast(state.sizeMultiple)) },
            onIncrement = { actions.setWidth((state.width + step).coerceAtMost(DiffusionStudioController.MAX_SIZE)) },
        )
        Stepper(
            label = "Height",
            valueText = state.height.toString(),
            tag = DiffusionStudioTags.HEIGHT,
            enabled = editable,
            onDecrement = { actions.setHeight((state.height - step).coerceAtLeast(state.sizeMultiple)) },
            onIncrement = { actions.setHeight((state.height + step).coerceAtMost(DiffusionStudioController.MAX_SIZE)) },
        )
        state.sizeProblem?.let { problem ->
            Text(problem, color = MaterialTheme.colorScheme.error, modifier = Modifier.testTag(DiffusionStudioTags.SIZE_PROBLEM))
            OutlinedButton(onClick = actions::snapSize, enabled = editable, modifier = Modifier.testTag(DiffusionStudioTags.SNAP_SIZE)) {
                Text("Snap to multiples of ${state.sizeMultiple}")
            }
        }

        LoraControls(state, actions, editable)
        ControlNetControls(state, actions, editable)

        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedTextField(
                value = state.seedText,
                onValueChange = actions::setSeedText,
                label = { Text("Seed") },
                singleLine = true,
                enabled = editable && !state.randomSeed,
                modifier = Modifier.weight(1f).testTag(DiffusionStudioTags.SEED),
            )
            OutlinedButton(
                onClick = actions::randomizeSeed,
                enabled = editable,
                modifier = Modifier.testTag(DiffusionStudioTags.RANDOMIZE),
            ) {
                Text("Randomize")
            }
        }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Switch(
                checked = state.randomSeed,
                onCheckedChange = actions::setRandomSeed,
                enabled = editable,
                modifier = Modifier.testTag(DiffusionStudioTags.RANDOM_SEED),
            )
            Text("New random seed for every image")
        }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Switch(
                checked = state.livePreview,
                onCheckedChange = actions::setLivePreview,
                enabled = editable,
                // The label is a sibling Text: name the switch itself for screen readers.
                modifier = Modifier.semantics { contentDescription = "Live preview while denoising" }
                    .testTag(DiffusionStudioTags.LIVE_PREVIEW),
            )
            Text("Live preview while denoising")
        }

        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = actions::generate, enabled = state.canGenerate, modifier = Modifier.testTag(DiffusionStudioTags.GENERATE)) {
                Text("Generate")
            }
            OutlinedButton(onClick = actions::cancel, enabled = state.canCancel, modifier = Modifier.testTag(DiffusionStudioTags.CANCEL)) {
                Text("Cancel")
            }
        }
        Text(state.activity.label, style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag(DiffusionStudioTags.ACTIVITY))
        state.progress?.let { progress ->
            LinearProgressIndicator(progress = {
                progress.fraction
            }, modifier = Modifier.fillMaxWidth().testTag(DiffusionStudioTags.PROGRESS))
            Text(
                progress.label +
                    if (progress.secondsPerStep > 0f) " · ${formatDecimal(progress.secondsPerStep.toDouble(), 2)} s/step" else "",
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag(DiffusionStudioTags.PROGRESS_LABEL),
            )
        }
        state.preview?.let { preview ->
            val bitmap = remember(preview) {
                pixelsToImageBitmap(preview.image.width, preview.image.height, preview.image.channels, preview.image.pixels)
            }
            Image(
                bitmap = bitmap,
                contentDescription = "Live preview, step ${preview.step} of ${preview.totalSteps}",
                contentScale = ContentScale.Fit,
                modifier = Modifier.sizeIn(maxWidth = 256.dp, maxHeight = 256.dp).testTag(DiffusionStudioTags.PREVIEW_IMAGE),
            )
        }
        state.upscaleProgress?.let { progress ->
            LinearProgressIndicator(progress = {
                progress.fraction
            }, modifier = Modifier.fillMaxWidth().testTag(DiffusionStudioTags.PROGRESS))
            Text(
                progress.label +
                    if (progress.secondsPerTile > 0f) " · ${formatDecimal(progress.secondsPerTile.toDouble(), 2)} s/tile" else "",
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag(DiffusionStudioTags.PROGRESS_LABEL),
            )
        }
        state.status?.let { Text(it, style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag(DiffusionStudioTags.STATUS)) }
        state.error?.let { ErrorCard(it, DiffusionStudioTags.ERROR) }

        state.result?.let { result ->
            SectionTitle("Result")
            val bitmap = remember(result) {
                pixelsToImageBitmap(result.image.width, result.image.height, result.image.channels, result.image.pixels)
            }
            Image(
                bitmap = bitmap,
                contentDescription = "Generated image: ${result.prompt}",
                contentScale = ContentScale.Fit,
                modifier = Modifier.sizeIn(maxWidth = 512.dp, maxHeight = 512.dp).testTag(DiffusionStudioTags.IMAGE),
            )
            Text(
                "${result.image.width}×${result.image.height} · seed ${result.seed} · ${result.steps} steps · " +
                    "CFG ${formatDecimal(result.cfgScale.toDouble(), 1)}" +
                    result.refinedWithStrength?.let { " · refined at strength ${formatDecimal(it.toDouble(), 2)}" }.orEmpty() +
                    result.upscaledBy?.let { " · upscaled ×$it" }.orEmpty(),
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag(DiffusionStudioTags.IMAGE_INFO),
            )
            RefineControls(state, actions)
            UpscaleControls(state, actions)
            OutlinedTextField(
                value = state.exportPath,
                onValueChange = actions::setExportPath,
                label = { Text("Export PNG to") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth().testTag(DiffusionStudioTags.EXPORT_PATH),
            )
            Button(onClick = actions::export, enabled = state.canExport, modifier = Modifier.testTag(DiffusionStudioTags.EXPORT)) {
                Text("Export PNG")
            }
        }
    }
}

/**
 * Image-to-image "Refine": the current result becomes the init image of a new generation with the same prompt, seed
 * and step controls; the strength says how far it is noised (low values stay close to it).
 */
@Composable
private fun RefineControls(state: DiffusionStudioState, actions: DiffusionStudioController) {
    val strengthState = remember {
        SliderState(
            value = state.refineStrength,
            trackRange = DiffusionStudioController.MIN_REFINE_STRENGTH..1f,
        )
    }
    LaunchedEffect(state.refineStrength) { strengthState.value = state.refineStrength }
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text(
            "Refine strength: ${formatDecimal(state.refineStrength.toDouble(), 2)}",
            modifier = Modifier.testTag(DiffusionStudioTags.REFINE_STRENGTH_LABEL),
        )
        Slider(
            state = strengthState,
            onValueChange = {
                val normalized = DiffusionStudioController.normalizeStrength(it)
                strengthState.value = normalized
                actions.setRefineStrength(normalized)
            },
            enabled = !state.isBusy,
            modifier = Modifier.fillMaxWidth().testTag(DiffusionStudioTags.REFINE_STRENGTH),
        )
        Button(onClick = actions::refine, enabled = state.canRefine, modifier = Modifier.testTag(DiffusionStudioTags.REFINE)) {
            Text("Refine this image")
        }
    }
}

/**
 * "Upscale ×N" of the current result with the installed ESRGAN model (`kggml-upscaler`); shown only when an upscaler
 * model is installed. The upscaled image replaces the result, so "Export PNG" saves it.
 */
@Composable
private fun UpscaleControls(state: DiffusionStudioState, actions: DiffusionStudioController) {
    val path = state.upscalerPath ?: return
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Button(onClick = actions::upscale, enabled = state.canUpscale, modifier = Modifier.testTag(DiffusionStudioTags.UPSCALE)) {
            Text("Upscale" + state.upscaleFactor?.let { " ×$it" }.orEmpty())
        }
        Text(
            "Upscaler: ${path.substringAfterLast('/').substringAfterLast('\\')}",
            style = MaterialTheme.typography.bodySmall,
            modifier = Modifier.testTag(DiffusionStudioTags.UPSCALE_MODEL),
        )
    }
}

/** The loaded engine: backend and device, the configuration it runs with, and why it fell back to another backend. */
@Composable
private fun LoadedEngineLines(state: DiffusionStudioState) {
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        state.loadedBackend?.let {
            Text(
                "Active: ${it.displayName()}" + state.deviceName?.let { name -> " on $name" }.orEmpty() +
                    " (GPU ${if (state.usesGpu) "on" else "off"})" +
                    state.dimensionMultiple?.let { multiple -> " · sizes in multiples of $multiple" }.orEmpty(),
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag(DiffusionStudioTags.ACTIVE),
            )
        }
        val requested = state.requestedConfig
        val applied = state.appliedConfig
        if (requested != null && applied != null) {
            Text(
                appliedConfigLine(requested, applied),
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag(DiffusionStudioTags.APPLIED_CONFIG),
            )
        }
        state.fallbackReason?.let { reason ->
            Text(
                "Fallback: $reason",
                color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag(DiffusionStudioTags.FALLBACK_REASON),
            )
        }
    }
}

/** Optional LoRA file and its strength (#411): applied to every generation while the path is set. */
@Composable
private fun LoraControls(state: DiffusionStudioState, actions: DiffusionStudioController, editable: Boolean) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedTextField(
            value = state.loraPath,
            onValueChange = actions::setLoraPath,
            label = { Text("LoRA file (optional, .safetensors / .gguf)") },
            singleLine = true,
            enabled = editable,
            modifier = Modifier.fillMaxWidth().testTag(DiffusionStudioTags.LORA_PATH),
        )
        if (state.loraPath.isNotBlank()) LoraStrength(state, actions, editable)
    }
}

@Composable
private fun LoraStrength(state: DiffusionStudioState, actions: DiffusionStudioController, editable: Boolean) {
    val max = DiffusionStudioController.MAX_LORA_WEIGHT
    val sliderState = remember { SliderState(value = state.loraWeight, trackRange = -max..max) }
    LaunchedEffect(state.loraWeight) { sliderState.value = state.loraWeight }
    Column {
        Text(
            "LoRA strength: ${formatDecimal(state.loraWeight.toDouble(), 2)}",
            modifier = Modifier.testTag(DiffusionStudioTags.LORA_WEIGHT_LABEL),
        )
        Slider(
            state = sliderState,
            onValueChange = {
                val normalized = DiffusionStudioController.normalizeLoraWeight(it)
                sliderState.value = normalized
                actions.setLoraWeight(normalized)
            },
            enabled = editable,
            modifier = Modifier.fillMaxWidth().testTag(DiffusionStudioTags.LORA_WEIGHT),
        )
    }
}
