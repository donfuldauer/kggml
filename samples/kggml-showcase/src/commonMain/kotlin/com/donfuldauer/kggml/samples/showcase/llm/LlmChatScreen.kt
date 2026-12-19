package com.donfuldauer.kggml.samples.showcase.llm

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.ChatMessage
import com.donfuldauer.kggml.llama.ChatRole
import com.donfuldauer.kggml.llama.KvCacheType
import com.donfuldauer.kggml.llama.LlamaAudio
import com.donfuldauer.kggml.samples.showcase.BackendChips
import com.donfuldauer.kggml.samples.showcase.DeviceProfileToggle
import com.donfuldauer.kggml.samples.showcase.ErrorCard
import com.donfuldauer.kggml.samples.showcase.InfoCard
import com.donfuldauer.kggml.samples.showcase.SectionTitle
import com.donfuldauer.kggml.samples.showcase.ShowcaseDestination
import com.donfuldauer.kggml.samples.showcase.Stepper
import com.donfuldauer.kggml.samples.showcase.appliedConfigLine
import com.donfuldauer.kggml.samples.showcase.displayName
import com.donfuldauer.kggml.samples.showcase.formatDecimal
import com.donfuldauer.kggml.samples.showcase.models.ModelChoice
import com.donfuldauer.kggml.samples.showcase.models.ModelPathPicker
import com.donfuldauer.kggml.samples.showcase.models.ModelSlot
import com.donfuldauer.kggml.samples.showcase.models.ResidentState
import com.donfuldauer.kggml.samples.showcase.whisper.CaptureFormat

/** Panels of the LLM screen below the model controls. */
enum class LlmPanel(val label: String) {
    CHAT("Chat"),
    STRUCTURED("Structured output"),
    EMBEDDINGS("Embeddings"),
    VISION("Vision"),
    SCORING("Token scoring"),
}

/** Test tags of the LLM Chat, Structured Output & Vision controls. */
object LlmChatTags {
    const val MODEL_PATH = "llm-model-path"
    const val PROJECTOR_PATH = "llm-projector-path"
    const val SYSTEM_PROMPT = "llm-system-prompt"
    const val CHAT_TEMPLATE = "llm-chat-template"
    const val JINJA = "llm-jinja"
    const val COPY_MODEL_TEMPLATE = "llm-jinja-copy"
    const val TEMPLATE_VARIABLES = "llm-template-variables"
    const val TEMPLATE_PROBLEM = "llm-template-problem"
    const val SHOW_PROMPT = "llm-show-prompt"
    const val HIDE_PROMPT = "llm-hide-prompt"
    const val RENDERED_PROMPT = "llm-rendered-prompt"
    const val RENDERED_PROMPT_NOTE = "llm-rendered-prompt-note"
    const val DEVICE_PROFILE = "llm-device-profile"
    const val APPLIED_CONFIG = "llm-applied-config"
    const val FALLBACK_REASON = "llm-fallback-reason"
    const val BACKEND = "llm-backend"
    const val THREADS = "llm-threads"
    const val GPU_LAYERS = "llm-gpu-layers"
    const val MAX_TOKENS = "llm-max-tokens"

    /** Prefix of the KV cache type chips: `llm-kv-cache-f16`, `-q8_0`, `-q4_0`. */
    const val KV_CACHE = "llm-kv-cache"
    const val LOAD = "llm-load"
    const val LOADED = "llm-loaded"
    const val ACTIVITY = "llm-activity"
    const val CANCEL = "llm-cancel"
    const val STATUS = "llm-status"
    const val ERROR = "llm-error"

    const val DRAFT = "llm-draft"
    const val SEND = "llm-send"
    const val CLEAR = "llm-clear"
    const val STREAMING = "chat-streaming"
    const val SAVE_SNAPSHOT = "llm-save-snapshot"
    const val ATTACH_AUDIO = "llm-attach-audio"
    const val AUDIO_CLIP = "llm-audio-clip"
    const val AUDIO_REMOVE = "llm-audio-remove"
    const val CONTEXT_SHIFT = "llm-context-shift"

    /** The switch of the tools demo (#408). */
    const val TOOLS = "llm-tools"

    const val SCHEMA = "llm-schema"
    const val SCHEMA_ERROR = "llm-schema-error"
    const val EXTRACT_INPUT = "llm-extract-input"
    const val EXTRACT = "llm-extract"
    const val EXTRACT_OUTPUT = "llm-extract-output"
    const val VALIDATION = "llm-validation"

    const val EMBED_A = "llm-embed-a"
    const val EMBED_B = "llm-embed-b"
    const val EMBED = "llm-embed"
    const val SIMILARITY = "llm-similarity"

    const val GALLERY = "llm-gallery"
    const val CAMERA = "llm-camera"
    const val IMAGE_PATH = "llm-image-path"
    const val IMAGE_LOAD = "llm-image-load"
    const val IMAGE = "llm-image"
    const val VISION_QUESTION = "llm-vision-question"
    const val ANALYZE = "llm-analyze"
    const val VISION_ANSWER = "llm-vision-answer"

    const val SCORE_CONTEXT = "llm-score-context"
    const val SCORE_TEXT = "llm-score-text"
    const val SCORE_TOP_K = "llm-score-top-k"
    const val SCORE_LAST_REPLY = "llm-score-last-reply"
    const val SCORE = "llm-score"
    const val SCORE_SUMMARY = "llm-score-summary"

    fun panel(panel: LlmPanel) = "llm-tab-${panel.name.lowercase()}"
    fun message(index: Int) = "chat-msg-$index"

    /** The collapsible thinking block of a message ([message] index), or of the reply streaming in ([STREAMING]). */
    fun reasoning(owner: String) = "$owner-reasoning"

    /** The toggle of a [reasoning] block. */
    fun reasoningToggle(owner: String) = "$owner-reasoning-toggle"
    fun snapshotRestore(id: Int) = "snapshot-$id-restore"
    fun snapshotDelete(id: Int) = "snapshot-$id-delete"
    fun snapshot(id: Int) = "snapshot-$id"
    fun templateChoice(choice: TemplateChoice) = "llm-template-${choice.name.lowercase()}"
    fun builtinTemplate(name: String) = "llm-builtin-$name"
    fun thinking(mode: ThinkingMode) = "llm-thinking-${mode.name.lowercase()}"
    fun scoredToken(index: Int) = "llm-scored-$index"
}

@Composable
fun LlmChatScreen(
    controller: LlmChatController,
    resident: ResidentState,
    modelChoices: List<ModelChoice> = emptyList(),
    projectorChoices: List<ModelChoice> = emptyList(),
) {
    val state by controller.state.collectAsState()
    LlmChatContent(
        state = state,
        residentKeys = resident.entries.map { it.key }.toSet(),
        modelChoices = modelChoices,
        projectorChoices = projectorChoices,
        canPickFromGallery = controller.canPickFromGallery,
        canCapture = controller.canCapture,
        actions = controller,
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun LlmChatContent(
    state: LlmChatState,
    residentKeys: Set<String>,
    /** Downloaded LLMs (and vision projectors) to offer next to the custom paths. */
    modelChoices: List<ModelChoice> = emptyList(),
    projectorChoices: List<ModelChoice> = emptyList(),
    canPickFromGallery: Boolean,
    canCapture: Boolean,
    actions: LlmChatController,
) {
    val destination = ShowcaseDestination.LLM_CHAT
    var panelName by rememberSaveable { mutableStateOf(LlmPanel.CHAT.name) }
    val panel = LlmPanel.valueOf(panelName)
    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp).testTag(destination.screenTag),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(destination.title, style = MaterialTheme.typography.headlineSmall)
        Text(destination.summary, style = MaterialTheme.typography.bodyMedium)

        ModelControls(state, residentKeys, modelChoices, projectorChoices, actions)

        Text(state.activity.label, style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag(LlmChatTags.ACTIVITY))
        OutlinedButton(onClick = actions::cancel, enabled = state.isBusy, modifier = Modifier.testTag(LlmChatTags.CANCEL)) {
            Text("Cancel")
        }
        state.status?.let { Text(it, style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag(LlmChatTags.STATUS)) }
        state.error?.let { ErrorCard(it, LlmChatTags.ERROR) }

        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            LlmPanel.entries.forEach { entry ->
                FilterChip(
                    selected = entry == panel,
                    onClick = { panelName = entry.name },
                    label = { Text(entry.label) },
                    modifier = Modifier.testTag(LlmChatTags.panel(entry)),
                )
            }
        }
        when (panel) {
            LlmPanel.CHAT -> ChatPanel(state, actions)
            LlmPanel.STRUCTURED -> StructuredPanel(state, actions)
            LlmPanel.EMBEDDINGS -> EmbeddingsPanel(state, actions)
            LlmPanel.VISION -> VisionPanel(state, canPickFromGallery, canCapture, actions)
            LlmPanel.SCORING -> ScoringPanel(state, actions)
        }
    }
}

@Composable
private fun ModelControls(
    state: LlmChatState,
    residentKeys: Set<String>,
    modelChoices: List<ModelChoice>,
    projectorChoices: List<ModelChoice>,
    actions: LlmChatController,
) {
    val editable = !state.isBusy
    ModelPathPicker(
        title = "Model",
        fieldLabel = "GGUF model",
        slot = ModelSlot.LLM,
        choices = modelChoices,
        path = state.modelPath,
        enabled = editable,
        fieldTag = LlmChatTags.MODEL_PATH,
        onPathChange = actions::setModelPath,
        // A vision LLM brings its projector along when that is downloaded too.
        onChoose = { actions.useModel(it.path, it.projectorPath) },
    )
    ModelPathPicker(
        title = "Vision projector (optional)",
        fieldLabel = "Vision projector (mmproj GGUF, optional)",
        slot = ModelSlot.VISION_PROJECTOR,
        choices = projectorChoices,
        path = state.projectorPath,
        enabled = editable,
        fieldTag = LlmChatTags.PROJECTOR_PATH,
        onPathChange = actions::setProjectorPath,
        onChoose = { actions.useProjector(it.path) },
    )
    OutlinedTextField(
        value = state.systemPrompt,
        onValueChange = actions::setSystemPrompt,
        label = { Text("System prompt") },
        enabled = editable,
        modifier = Modifier.fillMaxWidth().testTag(LlmChatTags.SYSTEM_PROMPT),
    )
    TemplateControls(state, actions)
    Text("Compute backend", fontWeight = FontWeight.Bold)
    BackendChips(state.backend, LlmChatTags.BACKEND, editable, actions::setBackend)
    DeviceProfileToggle(state.useDeviceProfile, LlmChatTags.DEVICE_PROFILE, editable, actions::setUseDeviceProfile)
    Stepper(
        label = "CPU threads",
        valueText = if (state.cpuThreads == BackendConfig.AUTO_THREADS) "Auto" else state.cpuThreads.toString(),
        tag = LlmChatTags.THREADS,
        enabled = editable,
        onDecrement = { actions.setCpuThreads(if (state.cpuThreads <= 1) BackendConfig.AUTO_THREADS else state.cpuThreads - 1) },
        onIncrement = { actions.setCpuThreads(if (state.cpuThreads == BackendConfig.AUTO_THREADS) 1 else state.cpuThreads + 1) },
    )
    Stepper(
        label = "GPU layers",
        valueText = when {
            state.backend == ComputeBackend.CPU_ONLY -> "0 (CPU)"
            state.gpuLayers == BackendConfig.ALL_GPU_LAYERS -> "All"
            else -> state.gpuLayers.toString()
        },
        tag = LlmChatTags.GPU_LAYERS,
        enabled = editable && state.backend != ComputeBackend.CPU_ONLY,
        onDecrement = {
            actions.setGpuLayers(
                if (state.gpuLayers ==
                    BackendConfig.ALL_GPU_LAYERS
                ) {
                    GPU_LAYER_STEP * 8
                } else {
                    (state.gpuLayers - GPU_LAYER_STEP).coerceAtLeast(0)
                },
            )
        },
        onIncrement = {
            actions.setGpuLayers(
                if (state.gpuLayers ==
                    BackendConfig.ALL_GPU_LAYERS
                ) {
                    BackendConfig.ALL_GPU_LAYERS
                } else {
                    state.gpuLayers + GPU_LAYER_STEP
                },
            )
        },
    )
    KvCacheChips(state, editable, actions)
    Stepper(
        label = "Max tokens",
        valueText = state.maxTokens.toString(),
        tag = LlmChatTags.MAX_TOKENS,
        enabled = editable,
        onDecrement = { actions.setMaxTokens(state.maxTokens / 2) },
        onIncrement = { actions.setMaxTokens(state.maxTokens * 2) },
    )
    Button(onClick = actions::loadModel, enabled = editable && state.hasModel, modifier = Modifier.testTag(LlmChatTags.LOAD)) {
        Text(if (state.loaded == null) "Load model" else "Reload with these settings")
    }
    val loaded = state.loaded
    InfoCard(LlmChatTags.LOADED) {
        if (loaded == null) {
            Text("Model not loaded (loads on first use)")
        } else {
            val threads = if (loaded.config.cpuThreads == BackendConfig.AUTO_THREADS) "auto" else loaded.config.cpuThreads.toString()
            val layers = if (loaded.config.gpuLayers == BackendConfig.ALL_GPU_LAYERS) "all" else loaded.config.gpuLayers.toString()
            Text(
                "${loaded.description} · ${loaded.backend.displayName()}" + loaded.deviceName?.let { " on $it" }.orEmpty() +
                    " (GPU ${if (loaded.usesGpu) "on" else "off"})",
                fontWeight = FontWeight.Medium,
            )
            val vision = if (loaded.supportsVision) "yes" else "no"
            val audio = if (loaded.supportsAudio) "yes" else "no"
            Text(
                "threads $threads · GPU layers $layers · context ${loaded.contextLength} · vision $vision · audio $audio",
                style = MaterialTheme.typography.bodySmall,
            )
            Text(
                when {
                    loaded.key !in residentKeys -> "Evicted from memory: reloads on next use"
                    state.needsReload -> "Settings changed: reloads on next use"
                    else -> "Resident"
                },
                style = MaterialTheme.typography.bodySmall,
            )
        }
    }
    loaded?.let {
        Text(
            appliedConfigLine(it.config, it.appliedConfig),
            style = MaterialTheme.typography.bodySmall,
            modifier = Modifier.testTag(LlmChatTags.APPLIED_CONFIG),
        )
        it.fallbackReason?.let { reason ->
            Text(
                "Fallback: $reason",
                color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag(LlmChatTags.FALLBACK_REASON),
            )
        }
    }
}

private const val GPU_LAYER_STEP = 4

/** KV cache storage of keys and values (#295): F16 (default), or 8-bit / 4-bit blocks for longer contexts. */
@OptIn(ExperimentalKggmlApi::class)
@Composable
private fun KvCacheChips(state: LlmChatState, editable: Boolean, actions: LlmChatController) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text("KV cache", fontWeight = FontWeight.Bold)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            KvCacheType.entries.forEach { type ->
                FilterChip(
                    selected = state.kvCache == type,
                    onClick = { actions.setKvCache(type) },
                    enabled = editable,
                    label = { Text(type.name) },
                    modifier = Modifier.testTag("${LlmChatTags.KV_CACHE}-${type.name.lowercase()}"),
                )
            }
        }
        if (state.kvCache != KvCacheType.F16) {
            Text(
                "Keys and values in ${if (state.kvCache == KvCacheType.Q8_0) "8" else "4"}-bit blocks: less memory per " +
                    "token, flash attention on, model head sizes must be multiples of 32",
                style = MaterialTheme.typography.bodySmall,
            )
        }
    }
}

/** "Continue when the context is full": chat turns shift the context (#290) instead of stopping. */
@Composable
private fun ContextShiftSwitch(state: LlmChatState, actions: LlmChatController) {
    val label = "Continue when the context is full (drops the oldest exchanges)"
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Switch(
            checked = state.continueWhenFull,
            onCheckedChange = actions::setContinueWhenFull,
            enabled = !state.isBusy,
            // The label next to it is a sibling: name the switch itself for accessibility services.
            modifier = Modifier.testTag(LlmChatTags.CONTEXT_SHIFT).semantics { contentDescription = label },
        )
        Text(label)
    }
}

@OptIn(ExperimentalKggmlApi::class)
@Composable
private fun ChatPanel(state: LlmChatState, actions: LlmChatController) {
    SectionTitle("Conversation")
    if (state.messages.isEmpty() && state.streaming == null) {
        Text("Say hello to start a multi-turn conversation.", style = MaterialTheme.typography.bodySmall)
    }
    state.messages.forEachIndexed { index, message -> MessageBubble(message, LlmChatTags.message(index)) }
    state.streaming?.let { text ->
        Card(
            modifier = Modifier.fillMaxWidth().semantics(mergeDescendants = true) {}.testTag(LlmChatTags.STREAMING),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.secondaryContainer),
        ) {
            Column(Modifier.padding(12.dp)) {
                Text("Assistant (streaming)", style = MaterialTheme.typography.labelSmall)
                // Open while the model is still thinking, so the thinking is visible as it streams.
                state.streamingReasoning?.let { ReasoningBlock(it, LlmChatTags.STREAMING, initiallyExpanded = text.isEmpty()) }
                if (text.isNotEmpty() || state.streamingReasoning == null) Text(text.ifEmpty { "…" }, fontStyle = FontStyle.Italic)
            }
        }
    }
    OutlinedTextField(
        value = state.draft,
        onValueChange = actions::setDraft,
        label = { Text("Message") },
        modifier = Modifier.fillMaxWidth().testTag(LlmChatTags.DRAFT),
    )
    AudioAttachment(state, actions)
    ContextShiftSwitch(state, actions)
    ToolsSwitch(state, actions)
    FlowRowButtons {
        Button(onClick = actions::send, enabled = state.canSend, modifier = Modifier.testTag(LlmChatTags.SEND)) { Text("Send") }
        OutlinedButton(onClick = actions::clearConversation, enabled = !state.isBusy, modifier = Modifier.testTag(LlmChatTags.CLEAR)) {
            Text("Clear")
        }
        OutlinedButton(
            onClick = actions::saveSnapshot,
            enabled = state.canSaveSnapshot,
            modifier = Modifier.testTag(LlmChatTags.SAVE_SNAPSHOT),
        ) {
            Text("Save KV snapshot")
        }
    }
    if (state.snapshots.isNotEmpty()) SectionTitle("KV-cache snapshots")
    state.snapshots.forEach { snapshot ->
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(snapshot.label, modifier = Modifier.testTag(LlmChatTags.snapshot(snapshot.id)))
                FlowRowButtons {
                    OutlinedButton(
                        onClick = { actions.restoreSnapshot(snapshot.id) },
                        enabled = !state.isBusy,
                        modifier = Modifier.testTag(LlmChatTags.snapshotRestore(snapshot.id)),
                    ) { Text("Restore") }
                    OutlinedButton(onClick = {
                        actions.deleteSnapshot(snapshot.id)
                    }, modifier = Modifier.testTag(LlmChatTags.snapshotDelete(snapshot.id))) {
                        Text("Delete")
                    }
                }
            }
        }
    }
}

/** "Tools": the model may call the demo's calculator and clock (#408). */
@Composable
private fun ToolsSwitch(state: LlmChatState, actions: LlmChatController) {
    val label = "Tools: let the model call a calculator and a clock (needs a Jinja chat template)"
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Switch(
            checked = state.toolsEnabled,
            onCheckedChange = actions::setToolsEnabled,
            enabled = !state.isBusy,
            modifier = Modifier.testTag(LlmChatTags.TOOLS).semantics { contentDescription = label },
        )
        Text(label)
    }
}

@OptIn(ExperimentalKggmlApi::class)
@Composable
private fun MessageBubble(message: ChatMessage, tag: String) {
    val user = message.role == ChatRole.USER
    Card(
        modifier = Modifier.fillMaxWidth().semantics(mergeDescendants = true) {}.testTag(tag),
        colors = CardDefaults.cardColors(
            containerColor = if (user) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant,
        ),
    ) {
        Column(Modifier.padding(12.dp)) {
            val author = when (message.role) {
                ChatRole.USER -> "You"
                ChatRole.TOOL -> "Tool result"
                else -> "Assistant"
            }
            Text(author, style = MaterialTheme.typography.labelSmall)
            message.media.filterIsInstance<LlamaAudio.Pcm>().forEach { clip ->
                val durationMs = CaptureFormat(clip.sampleRate, clip.channels).durationMs(clip.samples.size)
                Text(audioClipLabel(durationMs), style = MaterialTheme.typography.bodySmall, fontStyle = FontStyle.Italic)
            }
            message.reasoning?.takeIf { it.isNotBlank() }?.let { ReasoningBlock(it, tag, initiallyExpanded = false) }
            if (message.content.isNotBlank()) Text(message.content.trim())
            message.toolCalls.forEach { call ->
                Text(
                    "Calls ${call.name}(${call.argumentsJson})",
                    style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
                )
            }
        }
    }
}

@Composable
private fun StructuredPanel(state: LlmChatState, actions: LlmChatController) {
    SectionTitle("JSON-schema constrained extraction")
    Text(
        "The schema is compiled to a GBNF grammar, so every sampled token keeps the output valid JSON for it.",
        style = MaterialTheme.typography.bodySmall,
    )
    OutlinedTextField(
        value = state.schema,
        onValueChange = actions::setSchema,
        label = { Text("JSON schema") },
        textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
        modifier = Modifier.fillMaxWidth().heightIn(min = 120.dp).testTag(LlmChatTags.SCHEMA),
    )
    state.schemaError?.let { Text(it, color = MaterialTheme.colorScheme.error, modifier = Modifier.testTag(LlmChatTags.SCHEMA_ERROR)) }
    OutlinedTextField(
        value = state.extractionInput,
        onValueChange = actions::setExtractionInput,
        label = { Text("Text to extract from") },
        modifier = Modifier.fillMaxWidth().testTag(LlmChatTags.EXTRACT_INPUT),
    )
    Button(
        onClick = actions::extract,
        enabled = state.canExtract && state.schemaError == null,
        modifier = Modifier.testTag(LlmChatTags.EXTRACT),
    ) {
        Text("Extract JSON")
    }
    OutlinedTextField(
        value = state.extractionOutput,
        onValueChange = actions::setExtractionOutput,
        label = { Text("Output (editable, validated live)") },
        textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
        enabled = state.activity != ChatActivity.EXTRACTING,
        modifier = Modifier.fillMaxWidth().heightIn(min = 80.dp).testTag(LlmChatTags.EXTRACT_OUTPUT),
    )
    val validation = state.validation
    val color = when (validation) {
        is JsonValidation.Valid -> MaterialTheme.colorScheme.primary
        is JsonValidation.Invalid, is JsonValidation.SchemaViolation -> MaterialTheme.colorScheme.error
        else -> MaterialTheme.colorScheme.onSurfaceVariant
    }
    Text(validation.message, color = color, modifier = Modifier.testTag(LlmChatTags.VALIDATION))
}

@Composable
private fun EmbeddingsPanel(state: LlmChatState, actions: LlmChatController) {
    SectionTitle("Embedding similarity")
    OutlinedTextField(
        value = state.embedTextA,
        onValueChange = actions::setEmbedTextA,
        label = { Text("Text A") },
        modifier = Modifier.fillMaxWidth().testTag(LlmChatTags.EMBED_A),
    )
    OutlinedTextField(
        value = state.embedTextB,
        onValueChange = actions::setEmbedTextB,
        label = { Text("Text B") },
        modifier = Modifier.fillMaxWidth().testTag(LlmChatTags.EMBED_B),
    )
    Button(onClick = actions::compareEmbeddings, enabled = state.canEmbed, modifier = Modifier.testTag(LlmChatTags.EMBED)) {
        Text("Compare")
    }
    state.similarity?.let { similarity ->
        Text(
            "Cosine similarity: ${formatDecimal(similarity.toDouble(), 4)} (${state.embeddingDimensions} dimensions)",
            fontWeight = FontWeight.Medium,
            modifier = Modifier.testTag(LlmChatTags.SIMILARITY),
        )
    }
}

@Composable
private fun VisionPanel(state: LlmChatState, canPickFromGallery: Boolean, canCapture: Boolean, actions: LlmChatController) {
    SectionTitle("Image understanding (libmtmd)")
    Text(
        "Images stay in memory: camera / library photos and files are passed to the projector as encoded bytes, " +
            "never written to a temporary file.",
        style = MaterialTheme.typography.bodySmall,
    )
    if (canPickFromGallery || canCapture) {
        FlowRowButtons {
            if (canPickFromGallery) {
                OutlinedButton(
                    onClick = actions::pickFromGallery,
                    enabled = !state.isBusy,
                    modifier = Modifier.testTag(LlmChatTags.GALLERY),
                ) {
                    Text("Photo library")
                }
            }
            if (canCapture) {
                OutlinedButton(
                    onClick = actions::captureFromCamera,
                    enabled = !state.isBusy,
                    modifier = Modifier.testTag(LlmChatTags.CAMERA),
                ) {
                    Text("Camera")
                }
            }
        }
    }
    OutlinedTextField(
        value = state.imagePath,
        onValueChange = actions::setImagePath,
        label = { Text("Image file (PNG / JPEG / …)") },
        singleLine = true,
        modifier = Modifier.fillMaxWidth().testTag(LlmChatTags.IMAGE_PATH),
    )
    OutlinedButton(
        onClick = actions::loadImageFromPath,
        enabled = !state.isBusy && state.imagePath.isNotBlank(),
        modifier = Modifier.testTag(LlmChatTags.IMAGE_LOAD),
    ) { Text("Load image into memory") }
    Text(state.image?.label ?: "No image attached", modifier = Modifier.testTag(LlmChatTags.IMAGE))
    OutlinedTextField(
        value = state.visionQuestion,
        onValueChange = actions::setVisionQuestion,
        label = { Text("Question") },
        modifier = Modifier.fillMaxWidth().testTag(LlmChatTags.VISION_QUESTION),
    )
    Button(onClick = actions::analyzeImage, enabled = state.canAnalyzeImage, modifier = Modifier.testTag(LlmChatTags.ANALYZE)) {
        Text("Analyze image")
    }
    if (state.visionAnswer.isNotEmpty()) {
        Text(state.visionAnswer, modifier = Modifier.testTag(LlmChatTags.VISION_ANSWER))
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun FlowRowButtons(content: @Composable () -> Unit) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) { content() }
}
