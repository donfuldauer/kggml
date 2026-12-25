package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceTimings
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.llama.ChatEvent
import com.donfuldauer.kggml.llama.ChatMessage
import com.donfuldauer.kggml.llama.ChatOptions
import com.donfuldauer.kggml.llama.ChatRole
import com.donfuldauer.kggml.llama.ChatTemplate
import com.donfuldauer.kggml.llama.ContextShift
import com.donfuldauer.kggml.llama.GenerationOptions
import com.donfuldauer.kggml.llama.KvCacheType
import com.donfuldauer.kggml.llama.LlamaAudio
import com.donfuldauer.kggml.llama.LlamaGrammar
import com.donfuldauer.kggml.llama.LlamaImage
import com.donfuldauer.kggml.samples.showcase.describe
import com.donfuldauer.kggml.samples.showcase.formatBytes
import com.donfuldauer.kggml.samples.showcase.formatDecimal
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import com.donfuldauer.kggml.samples.showcase.whisper.AudioCapture
import com.donfuldauer.kggml.samples.showcase.whisper.AudioGate
import com.donfuldauer.kggml.samples.showcase.whisper.CaptureFormat
import com.donfuldauer.kggml.samples.showcase.whisper.recordClip
import kotlin.math.sqrt
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.DurationUnit
import kotlin.time.TimeSource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** What the chat screen is currently doing. */
enum class ChatActivity(val label: String) {
    IDLE("Idle"),
    LOADING_MODEL("Loading model…"),
    GENERATING("Generating…"),
    EXTRACTING("Extracting JSON…"),
    EMBEDDING("Computing embeddings…"),
    ANALYZING_IMAGE("Analyzing image…"),
    SNAPSHOT("Saving / restoring KV cache…"),
    RENDERING_PROMPT("Rendering prompt…"),
    SCORING("Scoring tokens…"),
}

/** Properties of the loaded engine shown on screen. */
data class LoadedChatModel(
    val key: String,
    val backend: ComputeBackend,
    val usesGpu: Boolean,
    val supportsVision: Boolean,
    val contextLength: Int,
    val description: String,
    val config: BackendConfig,
    /** The GGUF's chat template (`LlamaEngine.chatTemplate`); without one the screen falls back to builtin ChatML. */
    val modelTemplate: String? = null,
    /** What the engine runs with (`InferenceEngine.backendConfig`, device profile applied). */
    val appliedConfig: BackendConfig = config,
    /** Why [backend] is not the requested backend (`InferenceEngine.backendFallbackReason`). */
    val fallbackReason: String? = null,
    /** The GPU the engine runs on (`InferenceEngine.activeDeviceName`). */
    val deviceName: String? = null,
    /** The projector has an audio encoder (`LlamaEngine.supportsAudio`): the chat can attach recorded clips. */
    val supportsAudio: Boolean = false,
) {
    /** The GGUF carries a chat template; without one the screen chats with llama.cpp's builtin ChatML format. */
    val hasChatTemplate: Boolean get() = modelTemplate != null
}

/** A saved KV-cache session plus the conversation it belongs to. */
@OptIn(ExperimentalKggmlApi::class)
class SessionSnapshot(val id: Int, val modelKey: String, val messages: List<ChatMessage>, val bytes: ByteArray) {
    val label: String get() = "#$id · ${messages.size} message(s) · ${formatBytes(bytes.size.toLong())}"
}

/** An image attached to the VLM panel, held in memory only. */
class AttachedImage(val bytes: ByteArray, val source: String) {
    val label: String get() = "${imageFormatOf(bytes)} · ${formatBytes(bytes.size.toLong())} · $source"
}

/**
 * A microphone clip recorded for the next chat message, held in memory only: interleaved float PCM at the capture's
 * sample rate and channel count, which libmtmd downmixes and resamples to the projector's rate.
 */
@OptIn(ExperimentalKggmlApi::class)
class AttachedAudio(val clip: LlamaAudio.Pcm) {
    /** Length of the clip in milliseconds. */
    val durationMs: Long get() = CaptureFormat(clip.sampleRate, clip.channels).durationMs(clip.samples.size)

    val label: String get() = audioClipLabel(durationMs)
}

/** `Audio clip (12.3 s)`: how a recorded clip is shown, pending and in a sent message. */
fun audioClipLabel(durationMs: Long): String = "Audio clip (${clipSeconds(durationMs)})"

/** [durationMs] as seconds with one decimal: `12.3 s`. */
fun clipSeconds(durationMs: Long): String =
    "${formatDecimal(durationMs / LlmChatController.MS_PER_SECOND.toDouble(), 1)} s"

/** View state of the LLM Chat, Structured Output & Vision screen. */
@OptIn(ExperimentalKggmlApi::class)
data class LlmChatState(
    val modelPath: String = "",
    val projectorPath: String = "",
    val systemPrompt: String = DEFAULT_SYSTEM_PROMPT,
    val backend: ComputeBackend = ComputeBackend.AUTO,
    /** [BackendConfig.AUTO_THREADS] or `1..`. */
    val cpuThreads: Int = BackendConfig.AUTO_THREADS,
    /** [BackendConfig.ALL_GPU_LAYERS] or `0..`. */
    val gpuLayers: Int = BackendConfig.ALL_GPU_LAYERS,
    val maxTokens: Int = 256,
    /** `BackendConfig.useDeviceProfile` of the next load. */
    val useDeviceProfile: Boolean = true,
    /** Which chat template renders every conversation, with its variables. */
    val templates: ChatTemplateSettings = ChatTemplateSettings(),
    /** llama.cpp's builtin chat formats, read once a model is loaded. */
    val builtinTemplates: List<String> = listOf(ChatTemplateSettings.FALLBACK_BUILTIN_TEMPLATE),
    /** The last "Show rendered prompt" result with what it was rendered from, `null` when hidden. */
    val renderedPromptSnapshot: RenderedPrompt? = null,
    /** Chat turns shift the context instead of stopping when it is full ([ChatOptions.contextShift], #290). */
    val continueWhenFull: Boolean = true,
    /** The model may call the demo's calculator and clock ([ShowcaseTools], `ChatOptions.tools`, #408). */
    val toolsEnabled: Boolean = false,
    /** KV cache storage of keys and values (#295); F16 is the engine's default. */
    val kvCache: KvCacheType = KvCacheType.F16,
    val loaded: LoadedChatModel? = null,
    /** The conversation without the system prompt: [ChatRole.USER] and [ChatRole.ASSISTANT] turns. */
    val messages: List<ChatMessage> = emptyList(),
    /** Changes whenever [messages] are replaced (cleared or restored): the same index is another message then. */
    val conversation: Int = 0,
    /** Assistant text streaming in, `null` when no reply is being generated. */
    val streaming: String? = null,
    /** A reasoning model's thinking streaming in before its answer (#407), `null` when there is none. */
    val streamingReasoning: String? = null,
    val draft: String = "",
    val snapshots: List<SessionSnapshot> = emptyList(),
    val schema: String = DEFAULT_SCHEMA,
    val extractionInput: String = DEFAULT_EXTRACTION_INPUT,
    val extractionOutput: String = "",
    val validation: JsonValidation = JsonValidation.Empty,
    val embedTextA: String = "The cat sat on the mat.",
    val embedTextB: String = "A kitten is resting on a rug.",
    val similarity: Float? = null,
    val embeddingDimensions: Int? = null,
    val imagePath: String = "",
    val image: AttachedImage? = null,
    /** A microphone is available to record audio clips for the chat. */
    val micAvailable: Boolean = false,
    /** The speech feature uses the microphone or the speaker ([LlmChatController.setVoiceActive]). */
    val voiceActive: Boolean = false,
    /** Length of the clip being recorded in milliseconds, `null` when not recording. */
    val recordingMs: Long? = null,
    /** The recorded clip the next chat message carries, `null` without one. */
    val audio: AttachedAudio? = null,
    val visionQuestion: String = "Describe this image in one sentence.",
    val visionAnswer: String = "",
    val scoreContext: String = LlmChatController.DEFAULT_SCORE_CONTEXT,
    val scoreText: String = LlmChatController.DEFAULT_SCORE_TEXT,
    val scoreTopK: Int = LlmChatController.DEFAULT_SCORE_TOP_K,
    val scoreSnapshot: ScoreSnapshot? = null,
    val activity: ChatActivity = ChatActivity.IDLE,
    val status: String? = null,
    val error: String? = null,
) {
    val isBusy: Boolean get() = activity != ChatActivity.IDLE

    val hasModel: Boolean get() = modelPath.isNotBlank()
    val isRecordingAudio: Boolean get() = recordingMs != null

    /** Neither at work nor recording. */
    val isIdle: Boolean get() = !isBusy && !isRecordingAudio

    /** A clip or a text can be sent, once a running recording has stopped. */
    val canSend: Boolean
        get() = canAsk && (draft.isNotBlank() || audio != null)

    /** A question from elsewhere than the message field can be asked ([LlmChatController.ask]). */
    val canAsk: Boolean get() = isIdle && hasModel && templates.problem == null

    /** "Attach audio" starts a recording: a free microphone and a loaded model whose projector takes audio. */
    val canRecordAudio: Boolean
        get() = isIdle && !voiceActive && micAvailable && loaded?.supportsAudio == true
    val canExtract: Boolean
        get() = !isBusy && hasModel && schema.isNotBlank() && extractionInput.isNotBlank() && templates.problem == null
    val canEmbed: Boolean get() = !isBusy && hasModel && embedTextA.isNotBlank() && embedTextB.isNotBlank()
    val canAnalyzeImage: Boolean
        get() = !isBusy && hasModel && image != null && visionQuestion.isNotBlank() && templates.problem == null
    val canSaveSnapshot: Boolean get() = !isBusy && loaded != null && messages.isNotEmpty()
    val canRenderPrompt: Boolean get() = !isBusy && hasModel && templates.problem == null

    /** What a rendered prompt depends on: once any of it changes, the shown prompt is out of date. */
    val promptInputs: PromptInputs get() = PromptInputs(systemPrompt, draft, messages, selectedModelKey, templates)

    /** The rendered prompt while it still matches [promptInputs], `null` when hidden or out of date. */
    val renderedPrompt: String? get() = renderedPromptSnapshot?.takeIf { it.inputs == promptInputs }?.text

    /** The last score while the engine that computed it is still the selected one, `null` otherwise. */
    val textScore: TextScore? get() = scoreSnapshot?.takeIf { it.modelKey == selectedModelKey }?.score

    val canScore: Boolean get() = !isBusy && hasModel && scoreText.isNotBlank()
    val schemaError: String? get() = schemaProblem(schema)

    /** The configuration the next load uses. */
    val requestedConfig: BackendConfig
        get() = if (backend == ComputeBackend.CPU_ONLY) {
            BackendConfig(backend = backend, gpuLayers = 0, cpuThreads = cpuThreads, useDeviceProfile = useDeviceProfile)
        } else {
            BackendConfig(backend = backend, gpuLayers = gpuLayers, cpuThreads = cpuThreads, useDeviceProfile = useDeviceProfile)
        }

    /** What the next load opens: the selected files, [requestedConfig] and [kvCache]. */
    val requestedSpec: ChatModelSpec
        get() = ChatModelSpec(modelPath.trim(), projectorPath.trim().ifEmpty { null }, requestedConfig, kvCache)

    /** The key of the engine the next operation uses ([requestedSpec]). */
    val selectedModelKey: String
        get() = requestedSpec.key

    /** The loaded engine was created with a different file or configuration than currently selected. */
    val needsReload: Boolean get() = loaded != null && loaded.key != selectedModelKey
}

/** The inputs of a rendered prompt: system prompt, draft, conversation, selected model and template settings. */
@OptIn(ExperimentalKggmlApi::class)
data class PromptInputs(
    val systemPrompt: String,
    val draft: String,
    val messages: List<ChatMessage>,
    val modelKey: String,
    val templates: ChatTemplateSettings,
)

/** A prompt "Show rendered prompt" rendered ([text]) and the [inputs] it was rendered from. */
data class RenderedPrompt(val text: String, val inputs: PromptInputs)

/** A [score] and the key of the engine that computed it ([ChatModelSpec.key]). */
data class ScoreSnapshot(val score: TextScore, val modelKey: String)

const val DEFAULT_SYSTEM_PROMPT: String = "You are a concise, helpful assistant running fully on-device."

const val DEFAULT_SCHEMA: String = """{
  "type": "object",
  "properties": {
    "name": { "type": "string" },
    "age": { "type": "integer" },
    "city": { "type": "string" }
  },
  "required": ["name", "age", "city"]
}"""

const val DEFAULT_EXTRACTION_INPUT: String = "Maria is 34 years old and lives in Lisbon, where she works as an architect."

/**
 * State holder of the LLM screen: multi-turn streaming chat, compute controls, KV-cache snapshots, JSON-schema
 * constrained extraction with live validation, embedding similarity and VLM image analysis. All public methods must
 * be called on [scope]'s thread (the UI thread); model loading and file reads run on [ioDispatcher]. The engine is
 * leased from [residents] for every operation, so an OS low-memory signal can evict it while the screen is idle
 * (it is reloaded on the next use). [timeSource] times chat replies for the status line ([GenerationTiming]): a
 * monotonic clock in the app, the test scheduler's virtual clock in tests.
 *
 * Every prompt is a conversation for [ChatModel.chat]: the engine renders it with the template of
 * [LlmChatState.templates] (by default the model's own, or llama.cpp's builtin ChatML when the GGUF has none), so the
 * screen needs no knowledge of model families' formats.
 */
@OptIn(ExperimentalKggmlApi::class)
class LlmChatController(
    private val scope: CoroutineScope,
    private val factory: ChatModelFactory,
    private val residents: ResidentModels,
    private val ioDispatcher: CoroutineDispatcher,
    private val imageSource: ImageSource = NoImageSource,
    /** The microphone of "Attach audio" (the recorder of the Whisper Studio), `null` without one. */
    private val audioCapture: AudioCapture? = null,
    private val readFile: (String) -> ByteArray = { error("file access unavailable") },
    initialModelPath: String = "",
    /** Sampler seed of chat replies; `null` (the app) draws a random one per reply, tests pin it. */
    private val chatSeed: Long? = null,
    initialBackend: ComputeBackend = ComputeBackend.AUTO,
    private val timeSource: TimeSource = TimeSource.Monotonic,
    /** The current date and time the clock tool of the tools demo (#408) reports. */
    now: () -> String = { kotlin.time.Clock.System.now().toString() },
    private val audioGate: AudioGate = AudioGate(),
) : AutoCloseable {
    private val showcaseTools = ShowcaseTools(now)

    private val mutableState = MutableStateFlow(
        LlmChatState(backend = initialBackend, modelPath = initialModelPath, micAvailable = audioCapture != null),
    )
    val state: StateFlow<LlmChatState> = mutableState.asStateFlow()

    val canPickFromGallery: Boolean get() = imageSource.canPickFromGallery
    val canCapture: Boolean get() = imageSource.canCapture

    private var job: Job? = null
    private var recordingJob: Job? = null
    private var recordingStop: CompletableDeferred<Unit>? = null
    private var nextSnapshotId = 1
    private var closed = false

    /**
     * The engine's KV cache holds no prompt: it was just loaded or its session cleared. Only then does a chat turn
     * evaluate its whole prompt (with [GenerationOptions.reusePromptCache] a later one evaluates just the suffix after
     * the cached prefix), so only then does the status line show the prefill. Any generation or session restore
     * fills the cache; embeddings run in a separate context and leave it alone.
     */
    private var promptCacheEmpty = false

    fun setModelPath(path: String) = mutableState.update { it.copy(modelPath = path) }
    fun setProjectorPath(path: String) = mutableState.update { it.copy(projectorPath = path) }
    fun setSystemPrompt(text: String) = mutableState.update { it.copy(systemPrompt = text) }
    fun setDraft(text: String) = mutableState.update { it.copy(draft = text) }
    fun setBackend(backend: ComputeBackend) = mutableState.update { it.copy(backend = backend) }

    /** Sets the CPU thread count ([BackendConfig.AUTO_THREADS] = automatic); takes effect on the next (re)load. */
    fun setCpuThreads(threads: Int) = mutableState.update {
        it.copy(cpuThreads = if (threads < 1) BackendConfig.AUTO_THREADS else threads.coerceAtMost(MAX_THREADS))
    }

    /** Sets the GPU-offloaded layers ([BackendConfig.ALL_GPU_LAYERS] = all); takes effect on the next (re)load. */
    fun setGpuLayers(layers: Int) = mutableState.update {
        it.copy(gpuLayers = if (layers < 0) BackendConfig.ALL_GPU_LAYERS else layers.coerceAtMost(MAX_GPU_LAYERS))
    }

    fun setMaxTokens(tokens: Int) = mutableState.update { it.copy(maxTokens = tokens.coerceIn(16, 4096)) }
    fun setContinueWhenFull(enabled: Boolean) = mutableState.update { it.copy(continueWhenFull = enabled) }

    /** Offers the model the demo's calculator and clock from the next turn on (#408). */
    fun setToolsEnabled(enabled: Boolean) = mutableState.update { it.copy(toolsEnabled = enabled) }

    /** Sets the KV cache type of keys and values (#295); takes effect on the next (re)load. */
    @OptIn(ExperimentalKggmlApi::class)
    fun setKvCache(type: KvCacheType) = mutableState.update { it.copy(kvCache = type) }

    /** Sets `BackendConfig.useDeviceProfile`; takes effect on the next (re)load. */
    fun setUseDeviceProfile(enabled: Boolean) = mutableState.update { it.copy(useDeviceProfile = enabled) }

    /** Template changes apply to the next prompt; a shown rendered prompt is hidden, since it no longer matches. */
    fun setTemplateChoice(choice: TemplateChoice) = updateTemplates { it.copy(choice = choice) }
    fun setBuiltinTemplate(name: String) = updateTemplates { it.copy(builtinName = name) }
    fun setJinjaTemplate(source: String) = updateTemplates { it.copy(jinjaSource = source) }
    fun setThinking(mode: ThinkingMode) = updateTemplates { it.copy(thinking = mode) }
    fun setTemplateVariables(json: String) = updateTemplates { it.copy(variablesJson = json) }

    /** Starts a custom Jinja template from the loaded model's own one. */
    fun copyModelTemplate() {
        val source = mutableState.value.loaded?.modelTemplate ?: return
        updateTemplates { it.copy(choice = TemplateChoice.JINJA, jinjaSource = source) }
    }

    fun setScoreContext(text: String) = mutableState.update { it.copy(scoreContext = text, scoreSnapshot = null) }
    fun setScoreText(text: String) = mutableState.update { it.copy(scoreText = text, scoreSnapshot = null) }
    fun setScoreTopK(topK: Int) = mutableState.update {
        val clamped = topK.coerceIn(1, MAX_SCORE_TOP_K)
        if (clamped == it.scoreTopK) it else it.copy(scoreTopK = clamped, scoreSnapshot = null)
    }

    /** Fills the scoring inputs with the last exchange: the user message as context, the reply as the text. */
    fun useLastReplyForScoring() {
        val messages = mutableState.value.messages
        val reply = messages.lastOrNull { it.role == ChatRole.ASSISTANT } ?: return
        val question = messages.take(messages.lastIndexOf(reply)).lastOrNull { it.role == ChatRole.USER }
        mutableState.update { it.copy(scoreContext = question?.content.orEmpty(), scoreText = reply.content, scoreSnapshot = null) }
    }

    fun setSchema(schema: String) = mutableState.update { it.copy(schema = schema, validation = validateJson(it.extractionOutput, schema)) }
    fun setExtractionInput(text: String) = mutableState.update { it.copy(extractionInput = text) }

    /** Edits the extraction output by hand; it is validated live like streamed output. */
    fun setExtractionOutput(
        text: String,
    ) = mutableState.update { it.copy(extractionOutput = text, validation = validateJson(text, it.schema)) }

    fun setEmbedTextA(text: String) = mutableState.update { it.copy(embedTextA = text, similarity = null) }
    fun setEmbedTextB(text: String) = mutableState.update { it.copy(embedTextB = text, similarity = null) }
    fun setImagePath(path: String) = mutableState.update { it.copy(imagePath = path) }
    fun setVisionQuestion(text: String) = mutableState.update { it.copy(visionQuestion = text) }

    /**
     * Selects a model file (from the Model Manager or the model picker) with its own vision projector, if it has one.
     * A projector only works with the model it was made for (libmtmd rejects any other), so the previous one is never
     * carried over: without [projectorPath] the projector is cleared.
     */
    fun useModel(path: String, projectorPath: String? = null) = mutableState.update {
        it.copy(modelPath = path, projectorPath = projectorPath.orEmpty())
    }

    fun useProjector(path: String) = mutableState.update { it.copy(projectorPath = path) }

    /** Loads (or reloads with the current backend / threads / GPU layers) the model right away. */
    fun loadModel() {
        if (mutableState.value.isBusy || !mutableState.value.hasModel) return
        launchWork(ChatActivity.LOADING_MODEL) { withModel { } }
    }

    /** Sends the draft (with the recorded audio clip, if one is attached) as a user turn and streams the assistant reply. */
    fun send() {
        val current = mutableState.value
        if (!current.canSend) return
        val text = current.draft.trim()
        // The clip rides on the user message; libmtmd converts it in memory (no file is written).
        val media = listOfNotNull(current.audio?.clip)
        mutableState.update { it.copy(draft = "", audio = null) }
        submit(ChatMessage.user(text, media))
    }

    /**
     * Asks [question] as a user turn; the message being written and its attached clip stay for the next [send]. Returns
     * `false`, and changes nothing, when the chat cannot answer now ([LlmChatState.canAsk]).
     */
    fun ask(question: String): Boolean {
        if (closed || !mutableState.value.canAsk || question.isBlank()) return false
        submit(ChatMessage.user(question.trim()))
        return true
    }

    /** Tells the chat that speech uses the microphone or the speaker: no audio clip is recorded meanwhile. */
    fun setVoiceActive(active: Boolean) = mutableState.update { it.copy(voiceActive = active) }

    private fun submit(message: ChatMessage) {
        mutableState.update { it.copy(messages = it.messages + message, status = null) }
        launchWork(ChatActivity.GENERATING) {
            withModel { model ->
                // Each round streams one reply; a reply with tool calls is answered with the tools' results and the
                // model goes on (#408), up to ShowcaseTools.MAX_ROUNDS rounds.
                var round = 0
                while (respond(model, tools = round < ShowcaseTools.MAX_ROUNDS)) round++
            }
        }
    }

    /**
     * Streams one assistant reply to the conversation and appends it; with [tools] (and the switch on) the model may
     * call the demo's tools, whose results are appended too. Returns `true` when it called tools, so the model answers
     * again with their results.
     */
    @OptIn(ExperimentalKggmlApi::class)
    private suspend fun respond(model: ChatModel, tools: Boolean): Boolean {
        val state = mutableState.value
        // A turn cancelled or failed before any reply text left its user message unanswered (it stays on screen);
        // strict templates (Gemma, Mistral) reject two user turns in a row, so the model never sees it.
        val conversation = withSystemPrompt(state.systemPrompt, turnsFor(model, state.messages))
        val chatOptions = state.chatOptionsFor(model).let {
            if (state.continueWhenFull) it.copy(contextShift = ContextShift.DEFAULT) else it
        }.let {
            // Tool calls need a Jinja template (the model's or a custom one): builtin formats render no tools.
            if (tools && state.toolsEnabled && it.template !is ChatTemplate.Builtin) it.copy(tools = showcaseTools.tools) else it
        }
        val reply = StringBuilder()
        val reasoning = StringBuilder()
        var parsed: ChatMessage? = null
        mutableState.update { it.copy(activity = ChatActivity.GENERATING, streaming = "", streamingReasoning = null) }
        val wholePrompt = promptCacheEmpty
        promptCacheEmpty = false
        try {
            // Tokenized before the clock starts, so it is not counted in the time to first token. Counted only
            // when the whole prompt is evaluated: a later turn's TTFT covers just the uncached suffix.
            val promptTokens = if (wholePrompt) model.countTokens(conversation, chatOptions) else null
            val result = model.chatEvents(conversation, generationOptions(state), chatOptions)
                .streamInto(reply, reasoning, onMessage = { parsed = it }) { text, thinking ->
                    mutableState.update { it.copy(streaming = text.trim(), streamingReasoning = thinking?.trim()) }
                }
            val timing = result.timingLabel(promptTokens)
            val dropped = droppedLabel(model.chatDroppedMessages)
            mutableState.update { it.copy(status = "${result.tokens} token(s), stopped: ${result.reason.label()}$timing$dropped") }
        } finally {
            // Kept as generated (not trimmed): the next turn re-renders it, and the same text keeps the shared
            // prefix with the KV cache as long as possible. The end-of-turn token is never emitted. The thinking
            // stays on the message: the template decides whether the next turn sees it.
            val message = parsed ?: ChatMessage.assistant(reply.toString(), reasoning.toString().ifEmpty { null })
            val answered = message.content.isNotBlank() || !message.reasoning.isNullOrBlank() || message.toolCalls.isNotEmpty()
            mutableState.update {
                it.copy(
                    streaming = null,
                    streamingReasoning = null,
                    messages = if (answered) it.messages + message else it.messages,
                )
            }
        }
        val calls = parsed?.toolCalls.orEmpty()
        if (calls.isEmpty()) return false
        // The app runs the tools: the SDK only parses the calls. Each result answers its call by id.
        val results = calls.map { ChatMessage.tool(it.id, showcaseTools.run(it)) }
        mutableState.update { it.copy(messages = it.messages + results) }
        return true
    }

    /** "Attach audio": starts recording a clip, or stops the running recording. */
    fun toggleAudioRecording() = if (mutableState.value.isRecordingAudio) stopAudioRecording() else startAudioRecording()

    /**
     * Records a clip from the microphone for the next message until [stopAudioRecording], at most
     * [MAX_AUDIO_CLIP_SECONDS] (it stops by itself there). The clip replaces an attached one.
     */
    fun startAudioRecording() {
        val capture = audioCapture
        if (closed || !mutableState.value.canRecordAudio || capture == null) return
        audioGate.acquire(AudioGate.CHAT_RECORDING)?.let { reason ->
            mutableState.update { it.copy(error = reason) }
            return
        }
        val stop = CompletableDeferred<Unit>()
        recordingStop = stop
        mutableState.update { it.copy(recordingMs = 0, error = null) }
        recordingJob = scope.launch {
            try {
                val format = capture.prepare()
                val clip = record(capture, format, stop)
                mutableState.update {
                    if (clip == null) {
                        it.copy(error = "No audio was recorded")
                    } else {
                        it.copy(audio = clip, status = "Recorded ${clip.label}: sent with the next message")
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                mutableState.update { it.copy(error = "Microphone unavailable: ${t.describe()}") }
            } finally {
                if (recordingStop === stop) recordingStop = null
                mutableState.update { it.copy(recordingMs = null) }
            }
        }
        val _ = recordingJob?.invokeOnCompletion { audioGate.release(AudioGate.CHAT_RECORDING) }
    }

    /** Stops the running recording; the clip recorded so far is attached. */
    fun stopAudioRecording() {
        recordingStop?.complete(Unit)
    }

    /** Removes the attached audio clip. */
    fun clearAudio() = mutableState.update { it.copy(audio = null) }

    /** Abandons the running operation (generation is aborted natively through the engine's abort callback). */
    fun cancel() {
        job?.cancel()
    }

    /** Clears the conversation and the engine's KV cache. */
    fun clearConversation() {
        if (mutableState.value.isBusy) return
        mutableState.update {
            it.copy(
                messages = emptyList(),
                conversation = it.conversation + 1,
                streaming = null,
                status = "Conversation cleared",
                error = null,
            )
        }
        if (mutableState.value.loaded == null) return
        launchWork(ChatActivity.SNAPSHOT) {
            withModel {
                it.clearSession()
                promptCacheEmpty = true
            }
        }
    }

    /** Saves the KV cache of the conversation as an in-memory snapshot. */
    fun saveSnapshot() {
        if (!mutableState.value.canSaveSnapshot) return
        launchWork(ChatActivity.SNAPSHOT) {
            withModel { model ->
                val bytes = model.saveSession()
                val snapshot = SessionSnapshot(nextSnapshotId++, model.spec.key, mutableState.value.messages, bytes)
                mutableState.update { it.copy(snapshots = it.snapshots + snapshot, status = "Saved snapshot ${snapshot.label}") }
            }
        }
    }

    /** Restores snapshot [id]: the KV cache and the conversation it was taken from. */
    fun restoreSnapshot(id: Int) {
        val snapshot = mutableState.value.snapshots.firstOrNull { it.id == id } ?: return
        if (mutableState.value.isBusy) return
        launchWork(ChatActivity.SNAPSHOT) {
            withModel { model ->
                model.restoreSession(snapshot.bytes)
                // Only once it succeeded: a rejected session (another model or KV cache type) leaves the cache as it was.
                promptCacheEmpty = false
                mutableState.update {
                    it.copy(
                        messages = snapshot.messages,
                        conversation = it.conversation + 1,
                        status = "Restored snapshot ${snapshot.label}",
                    )
                }
            }
        }
    }

    fun deleteSnapshot(id: Int) = mutableState.update { state -> state.copy(snapshots = state.snapshots.filterNot { it.id == id }) }

    /** Runs a JSON-schema constrained generation (GBNF compiled from the schema) over the extraction input. */
    fun extract() {
        val current = mutableState.value
        if (!current.canExtract) return
        current.schemaError?.let { problem ->
            mutableState.update { it.copy(error = problem) }
            return
        }
        val grammar = try {
            LlamaGrammar.jsonSchema(current.schema)
        } catch (e: IllegalArgumentException) {
            mutableState.update { it.copy(error = "Unsupported schema: ${e.message}") }
            return
        } catch (e: InvalidInputException) {
            // The schema-to-GBNF converter rejects valid JSON it cannot express (e.g. `pattern`) with this type.
            mutableState.update { it.copy(error = "Unsupported schema: ${e.message}") }
            return
        }
        mutableState.update { it.copy(extractionOutput = "", validation = JsonValidation.Empty) }
        launchWork(ChatActivity.EXTRACTING) {
            withModel { model ->
                mutableState.update { it.copy(activity = ChatActivity.EXTRACTING) }
                val instruction = "Extract the data described by this JSON schema from the text. Reply with JSON only.\n\n" +
                    "Schema:\n${current.schema}\n\nText:\n${current.extractionInput}"
                val conversation = listOf(ChatMessage.system(EXTRACTION_SYSTEM_PROMPT), ChatMessage.user(instruction))
                val options = GenerationOptions(maxTokens = current.maxTokens, temperature = 0f, grammar = grammar)
                val output = StringBuilder()
                promptCacheEmpty = false
                model.chat(conversation, options, current.chatOptionsFor(model)).streamInto(output) { text ->
                    mutableState.update { it.copy(extractionOutput = text, validation = validateJson(text, it.schema)) }
                }
                val validation = mutableState.value.validation
                mutableState.update { it.copy(status = "Extraction finished: ${validation.message}") }
            }
        }
    }

    /** Embeds both texts and shows their cosine similarity. */
    fun compareEmbeddings() {
        val current = mutableState.value
        if (!current.canEmbed) return
        launchWork(ChatActivity.EMBEDDING) {
            withModel { model ->
                mutableState.update { it.copy(activity = ChatActivity.EMBEDDING) }
                val a = model.embed(current.embedTextA)
                val b = model.embed(current.embedTextB)
                mutableState.update {
                    // Like a score: the similarity of texts the fields no longer hold is dropped.
                    val unchanged = it.embedTextA == current.embedTextA && it.embedTextB == current.embedTextB
                    if (unchanged) it.copy(similarity = cosineSimilarity(a, b), embeddingDimensions = a.size) else it
                }
            }
        }
    }

    /** Reads the image at [LlmChatState.imagePath] into memory. */
    fun loadImageFromPath() {
        val path = mutableState.value.imagePath.trim()
        if (path.isEmpty() || mutableState.value.isBusy) return
        scope.launch {
            try {
                val bytes = withContext(ioDispatcher) { readFile(path) }
                attach(bytes, path.substringAfterLast('/').substringAfterLast('\\'))
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                mutableState.update { it.copy(error = "Cannot read image: ${t.describe()}") }
            }
        }
    }

    fun pickFromGallery() = acquireImage("Photo library") { imageSource.pickFromGallery() }

    fun captureFromCamera() = acquireImage("Camera") { imageSource.capture() }

    /** Attaches encoded image [bytes] (kept in memory only). */
    fun attachImage(bytes: ByteArray, source: String) = attach(bytes, source)

    fun clearImage() = mutableState.update { it.copy(image = null, visionAnswer = "") }

    /** Asks the VLM about the attached image (single turn; the image never touches the file system). */
    fun analyzeImage() {
        val current = mutableState.value
        val image = current.image ?: return
        if (!current.canAnalyzeImage) return
        mutableState.update { it.copy(visionAnswer = "") }
        launchWork(ChatActivity.ANALYZING_IMAGE) {
            withModel { model ->
                if (!model.supportsVision) {
                    throw IllegalStateException("This model has no vision projector: set the mmproj path and reload")
                }
                mutableState.update { it.copy(activity = ChatActivity.ANALYZING_IMAGE) }
                // The image is decoded in memory by libmtmd; the template places its marker in the user turn.
                val question = ChatMessage.user(current.visionQuestion, listOf(LlamaImage.Encoded(image.bytes)))
                val answer = StringBuilder()
                promptCacheEmpty = false
                val result = model.chat(listOf(question), generationOptions(current), current.chatOptionsFor(model))
                    .streamInto(answer) { text ->
                        // Another image (or none) may be attached by now: this answer does not describe it.
                        mutableState.update { if (it.image === image) it.copy(visionAnswer = text.trim()) else it }
                    }
                mutableState.update {
                    val status = "Image analyzed: ${result.tokens} token(s)"
                    if (it.image === image) it.copy(visionAnswer = answer.toString().trim(), status = status) else it
                }
            }
        }
    }

    /**
     * Shows the prompt the template renders for the conversation (system prompt first, the draft as the next user turn,
     * or [LlmChatController.SAMPLE_USER_MESSAGE] when there is nothing to send yet): what [send] would evaluate, except
     * that a turn that no longer fits the context drops the oldest messages first ([LlmChatState.continueWhenFull]).
     * The prompt stays shown only while its inputs ([LlmChatState.promptInputs]) are unchanged.
     */
    fun showRenderedPrompt() {
        val current = mutableState.value
        if (!current.canRenderPrompt) return
        launchWork(ChatActivity.RENDERING_PROMPT) {
            withModel { model ->
                mutableState.update { it.copy(activity = ChatActivity.RENDERING_PROMPT) }
                val state = mutableState.value
                // The engine that renders: the selection may already name another model while this one was loading.
                val renderedBy = checkNotNull(state.loaded).key
                val pending = state.draft.trim().ifEmpty { if (state.messages.isEmpty()) LlmChatController.SAMPLE_USER_MESSAGE else "" }
                val turns = turnsFor(model, state.messages + listOfNotNull(pending.ifEmpty { null }?.let(ChatMessage::user)))
                val prompt = model.formatChat(withSystemPrompt(state.systemPrompt, turns), state.chatOptionsFor(model))
                mutableState.update {
                    it.copy(
                        renderedPromptSnapshot = RenderedPrompt(prompt, state.promptInputs.copy(modelKey = renderedBy)),
                        status = "Rendered prompt: ${prompt.length} characters, ${turns.size} turn(s)",
                    )
                }
            }
        }
    }

    fun hideRenderedPrompt() = mutableState.update { it.copy(renderedPromptSnapshot = null) }

    /**
     * Scores [LlmChatState.scoreText] after [LlmChatState.scoreContext] in one teacher-forced pass
     * ([ChatModel.scoreText], `LlamaEngine.score`): no sampling, the log-probability of every token and the model's
     * own top choices there. It replaces the KV cache, so the next chat turn evaluates its whole prompt again.
     */
    fun score() {
        val current = mutableState.value
        if (!current.canScore) return
        mutableState.update { it.copy(scoreSnapshot = null) }
        launchWork(ChatActivity.SCORING) {
            withModel { model ->
                mutableState.update { it.copy(activity = ChatActivity.SCORING) }
                promptCacheEmpty = false
                val scoredBy = checkNotNull(mutableState.value.loaded).key
                val score = model.scoreText(current.scoreContext, current.scoreText, current.scoreTopK)
                mutableState.update {
                    // The inputs stay editable while scoring runs: a score of text the fields no longer hold is dropped.
                    val unchanged = it.scoreContext == current.scoreContext && it.scoreText == current.scoreText &&
                        it.scoreTopK == current.scoreTopK
                    if (unchanged) it.copy(scoreSnapshot = ScoreSnapshot(score, scoredBy), status = "Scored ${score.summary}") else it
                }
            }
        }
    }

    override fun close() {
        if (closed) return
        closed = true
        job?.cancel()
        recordingJob?.cancel()
        mutableState.value.loaded?.let { residents.remove(it.key) }
    }

    // ----------------------------------------------------------------------------------------------------------

    private fun updateTemplates(change: (ChatTemplateSettings) -> ChatTemplateSettings) =
        mutableState.update { it.copy(templates = change(it.templates)) }

    private fun attach(bytes: ByteArray, source: String) {
        if (bytes.isEmpty()) {
            mutableState.update { it.copy(error = "The image is empty") }
            return
        }
        mutableState.update { it.copy(image = AttachedImage(bytes, source), visionAnswer = "", error = null) }
    }

    /**
     * Collects microphone chunks until [stop] completes, the capture ends or [MAX_AUDIO_CLIP_SECONDS] are recorded,
     * metering the length on the way; `null` when not a single frame arrived.
     */
    private suspend fun record(capture: AudioCapture, format: CaptureFormat, stop: CompletableDeferred<Unit>): AttachedAudio? {
        val samples = recordClip(capture, format, stop, MAX_AUDIO_CLIP_SECONDS) { ms ->
            mutableState.update { it.copy(recordingMs = ms) }
        } ?: return null
        return AttachedAudio(LlamaAudio.Pcm(samples, format.sampleRate, format.channels))
    }

    private fun acquireImage(source: String, pick: suspend () -> ByteArray?) {
        if (mutableState.value.isBusy) return
        scope.launch {
            try {
                pick()?.let { attach(it, source) }
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                mutableState.update { it.copy(error = "$source unavailable: ${t.describe()}") }
            }
        }
    }

    // Replies stop on the model's end-of-turn token (chat stops on every end-of-generation token and never emits it),
    // so no stop sequences are needed.
    private fun generationOptions(state: LlmChatState) = GenerationOptions(
        maxTokens = state.maxTokens,
        temperature = 0.7f,
        // A light penalty keeps a small model from looping on one phrase (the usual llama.cpp chat setting).
        repeatPenalty = CHAT_REPEAT_PENALTY,
        seed = chatSeed,
    )

    /**
     * @property firstTokenAt time from the start of the generation to the first [TokenEvent.Token], `null` without one.
     * @property lastTokenAt time from the start of the generation to the last [TokenEvent.Token].
     * @property engineTimings the timings [TokenEvent.Completed] reported (#413), `null` when it reported none.
     */
    private class StreamResult(
        val tokens: Int,
        val reason: StopReason?,
        val firstTokenAt: Duration?,
        val lastTokenAt: Duration?,
        val engineTimings: InferenceTimings?,
    ) {
        fun timing(promptTokens: Int?): GenerationTiming? = firstTokenAt?.let { first ->
            GenerationTiming(promptTokens, tokens, first, (lastTokenAt ?: first) - first)
        }

        /** ` · <timing>` for the status line: the engine's own timings (#413), else the wall clock, else empty. */
        fun timingLabel(promptTokens: Int?): String =
            (engineTimings?.generationLabel() ?: timing(promptTokens)?.label)?.let { " · $it" }.orEmpty()
    }

    /**
     * Collects a chat event stream: the answer into [sink], the thinking into [reasoning], reporting both as they grow
     * ([onText]; the thinking `null` while there is none) and the parsed message ([onMessage]); an in-band error is
     * rethrown. Its token count is the reply's; the timing runs from the first to the last delta.
     */
    private suspend fun kotlinx.coroutines.flow.Flow<ChatEvent>.streamInto(
        sink: StringBuilder,
        reasoning: StringBuilder,
        onMessage: (ChatMessage) -> Unit,
        onText: (String, String?) -> Unit,
    ): StreamResult {
        var tokens = 0
        var reason: StopReason? = null
        var engineTimings: InferenceTimings? = null
        val start = timeSource.markNow()
        var firstTokenAt: Duration? = null
        var lastTokenAt: Duration? = null
        fun delta(builder: StringBuilder, text: String) {
            val now = start.elapsedNow()
            if (firstTokenAt == null) firstTokenAt = now
            lastTokenAt = now
            tokens++ // A delta per decoded piece; Completed replaces the count with the reply's token count.
            builder.append(text)
            onText(sink.toString(), reasoning.takeIf { it.isNotEmpty() }?.toString())
        }
        collect { event ->
            when (event) {
                is ChatEvent.ReasoningDelta -> delta(reasoning, event.text)
                is ChatEvent.ContentDelta -> delta(sink, event.text)
                // Shown with the message once the reply completes (it carries every call).
                is ChatEvent.ToolCallParsed -> Unit
                is ChatEvent.Completed -> {
                    tokens = event.reply.tokenCount
                    reason = event.reply.stopReason
                    engineTimings = event.reply.timings
                    onMessage(event.reply.message)
                }
                is ChatEvent.Error -> throw event.exception
            }
        }
        return StreamResult(tokens, reason, firstTokenAt, lastTokenAt, engineTimings)
    }

    /**
     * Collects a token stream into [sink], reporting the accumulated text; an in-band error is rethrown. The flow is
     * cold, so the generation starts when it is collected here: the clock starts with the collection.
     */
    private suspend fun kotlinx.coroutines.flow.Flow<TokenEvent>.streamInto(
        sink: StringBuilder,
        onText: (String) -> Unit,
    ): StreamResult {
        var tokens = 0
        var reason: StopReason? = null
        var engineTimings: InferenceTimings? = null
        val start = timeSource.markNow()
        var firstTokenAt: Duration? = null
        var lastTokenAt: Duration? = null
        collect { event ->
            when (event) {
                is TokenEvent.Token -> {
                    val now = start.elapsedNow()
                    if (firstTokenAt == null) firstTokenAt = now
                    lastTokenAt = now
                    tokens++
                    sink.append(event.text)
                    onText(sink.toString())
                }
                is TokenEvent.Completed -> {
                    reason = event.stopReason
                    engineTimings = event.timings
                }
                is TokenEvent.Error -> throw event.exception
            }
        }
        return StreamResult(tokens, reason, firstTokenAt, lastTokenAt, engineTimings)
    }

    private fun launchWork(initial: ChatActivity, block: suspend () -> Unit) {
        if (closed) return
        mutableState.update { it.copy(activity = initial, error = null) }
        val work = scope.launch {
            try {
                block()
            } catch (e: CancellationException) {
                mutableState.update { it.copy(status = "Cancelled") }
                throw e
            } catch (t: Throwable) {
                mutableState.update { it.copy(error = t.describe() + projectorHint(t, it.projectorPath)) }
            }
        }
        job = work
        // Not a `finally`: a cancel() right after this call ends the job before its body has started.
        val _ = work.invokeOnCompletion { mutableState.update { it.copy(activity = ChatActivity.IDLE) } }
    }

    /**
     * Leases the engine for the current file and configuration, loading it on [ioDispatcher] when it is not resident
     * (first use, a changed configuration, or after an eviction), and runs [block] with it.
     */
    private suspend fun withModel(block: suspend (ChatModel) -> Unit) {
        val state = mutableState.value
        val spec = state.requestedSpec
        val previous = state.loaded
        if (previous != null && previous.key != spec.key) {
            // Configuration changed (backend / threads / GPU layers / KV cache / files): free the old engine's native memory
            // (closeAndAwait) before the new one loads, so the two models are never resident together.
            mutableState.update { it.copy(loaded = null) }
            residents.removeAndAwait(previous.key)
        }
        var reloaded = false
        val lease = residents.lease(spec.key) {
            reloaded = true
            mutableState.update { it.copy(activity = ChatActivity.LOADING_MODEL) }
            var opened: ChatModel? = null
            val model = try {
                withContext(ioDispatcher) { factory.open(spec).also { opened = it } }
            } catch (e: CancellationException) {
                opened?.close()
                throw e
            }
            if (closed) {
                model.close()
                throw CancellationException("LLM screen closed")
            }
            promptCacheEmpty = true
            model to model.estimatedBytes
        }
        try {
            val model = lease.resource
            mutableState.update {
                it.copy(
                    loaded = loadedModel(spec, model),
                    builtinTemplates = if (reloaded) model.builtinTemplates else it.builtinTemplates,
                    status = when {
                        !reloaded -> it.status
                        previous?.key == spec.key -> "Model was evicted from memory and has been reloaded"
                        else -> "Loaded ${model.description}"
                    },
                )
            }
            block(model)
        } finally {
            lease.close()
            // close() cannot remove an engine this work still leased: it is removed here.
            if (closed) residents.remove(spec.key) else residents.refresh()
        }
    }

    private fun loadedModel(spec: ChatModelSpec, model: ChatModel) = LoadedChatModel(
        spec.key,
        model.activeBackend,
        model.usesGpu,
        model.supportsVision,
        model.contextLength,
        model.description,
        spec.config,
        modelTemplate = model.chatTemplate,
        appliedConfig = model.appliedConfig,
        fallbackReason = model.backendFallbackReason,
        deviceName = model.activeDeviceName,
        supportsAudio = model.supportsAudio,
    )

    companion object {
        const val MAX_THREADS: Int = 32
        const val MAX_GPU_LAYERS: Int = 200
        const val MAX_SCORE_TOP_K: Int = 10

        /** Longest audio clip "Attach audio" records; the recording stops by itself there. */
        const val MAX_AUDIO_CLIP_SECONDS: Int = 30

        /** Milliseconds per second. */
        const val MS_PER_SECOND: Long = 1000

        /** The alternatives listed per scored token until the user picks another number. */
        const val DEFAULT_SCORE_TOP_K: Int = 3

        /** The scoring panel's starting context and text: a sentence every model should find unsurprising. */
        const val DEFAULT_SCORE_CONTEXT: String = "The capital of France is"
        const val DEFAULT_SCORE_TEXT: String = " Paris, and the capital of Italy is Rome."

        /** The user message "Show rendered prompt" adds when the conversation and the draft are empty. */
        const val SAMPLE_USER_MESSAGE: String = "Hello!"
        private const val EXTRACTION_SYSTEM_PROMPT = "You convert text into JSON that matches a given schema."
    }
}

/**
 * Timings of one generation, as the status line shows them:
 * `prefill 512 tok in 0.9 s (568.9 tok/s) · decode 38.2 tok/s · TTFT 0.9 s`.
 *
 * @property promptTokens tokens of the prompt ([ChatModel.countTokens]) when the whole prompt was evaluated, `null`
 *   when unknown or only an uncached suffix was (the prefill part is then left out).
 * @property generatedTokens number of [TokenEvent.Token]s, n.
 * @property timeToFirstToken from the start of the generation to the first token (TTFT); it covers the prefill.
 * @property decodeSpan from the first token to the last one: decode tok/s = (n - 1) / span.
 */
data class GenerationTiming(
    val promptTokens: Int?,
    val generatedTokens: Int,
    val timeToFirstToken: Duration,
    val decodeSpan: Duration,
) {
    /** Prompt tokens per second of the prefill (prompt tokens / TTFT), `null` when unknown or TTFT is zero. */
    val prefillTokensPerSecond: Double?
        get() = promptTokens?.let { perSecond(it, timeToFirstToken) }

    /** Generated tokens per second after the first one, `null` with fewer than two tokens or a zero span. */
    val decodeTokensPerSecond: Double?
        get() = if (generatedTokens < 2) null else perSecond(generatedTokens - 1, decodeSpan)

    val label: String
        get() = buildList {
            val ttft = formatSeconds(timeToFirstToken)
            if (promptTokens != null) {
                add("prefill $promptTokens tok in $ttft" + prefillTokensPerSecond?.let { " (${formatDecimal(it, 1)} tok/s)" }.orEmpty())
            }
            decodeTokensPerSecond?.let { add("decode ${formatDecimal(it, 1)} tok/s") }
            add("TTFT $ttft")
        }.joinToString(" · ")

    private companion object {
        fun perSecond(count: Int, time: Duration): Double? {
            val seconds = time.toDouble(DurationUnit.SECONDS)
            return if (seconds > 0) count / seconds else null
        }

        fun formatSeconds(time: Duration): String = "${formatDecimal(time.toDouble(DurationUnit.SECONDS), 1)} s"
    }
}

/**
 * The engine-measured timings of one generation (#413) as the status line shows them:
 * `prompt 512 tok in 0.9 s (568.9 tok/s) · decode 38.2 tok/s · TTFT 0.9 s`. The prompt part counts only the tokens the
 * engine evaluated (a later chat turn reuses the cached prefix); parts without a value are left out.
 */
@OptIn(ExperimentalKggmlApi::class)
fun InferenceTimings.generationLabel(): String = buildList {
    if (promptTokens > 0) {
        add(
            "prompt $promptTokens tok in ${formatMs(promptMs)}" +
                promptTokensPerSecond?.let { " (${formatDecimal(it, 1)} tok/s)" }.orEmpty(),
        )
    }
    generationTokensPerSecond?.let { add("decode ${formatDecimal(it, 1)} tok/s") }
    timeToFirstTokenMs?.let { add("TTFT ${formatMs(it)}") }
}.joinToString(" · ")

/** [ms] milliseconds as seconds with one decimal, e.g. `0.9 s`. */
private fun formatMs(ms: Double): String = "${formatDecimal(ms.milliseconds.toDouble(DurationUnit.SECONDS), 1)} s"

/** Cosine similarity of two embeddings (`0` when either is all zeros). */
fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
    require(a.size == b.size) { "embedding sizes differ: ${a.size} != ${b.size}" }
    var dot = 0.0
    var na = 0.0
    var nb = 0.0
    for (i in a.indices) {
        dot += a[i] * b[i]
        na += a[i] * a[i]
        nb += b[i] * b[i]
    }
    if (na == 0.0 || nb == 0.0) return 0f
    return (dot / (sqrt(na) * sqrt(nb))).toFloat()
}

private fun StopReason?.label(): String = when (this) {
    StopReason.END_OF_GENERATION -> "end of generation"
    StopReason.MAX_TOKENS -> "max tokens"
    StopReason.STOP_SEQUENCE -> "stop sequence"
    StopReason.CONTEXT_FULL -> "context full"
    null -> "unknown"
}

/**
 * What to do about a vision projector that did not load: libmtmd refuses a projector made for another model (its
 * embedding width differs from the text model's), and the native message cannot tell that apart from a broken file.
 */
internal fun projectorHint(failure: Throwable, projectorPath: String): String =
    if (failure is ModelLoadException && projectorPath.isNotBlank() && failure.message.orEmpty().contains("projector")) {
        "\n\nA vision projector (mmproj) only works with the model it was made for, e.g. SmolVLM's projector with the " +
            "SmolVLM model. Pick the matching model (the picker fills in its projector), or clear the projector for " +
            "text-only chat. If they do match, the projector file may be incomplete: delete it and download it again."
    } else {
        ""
    }

/** Repetition penalty of chat and vision replies; structured extraction runs without one (JSON repeats quotes). */
internal const val CHAT_REPEAT_PENALTY = 1.1f

/**
 * The template options of every chat with [model] ([ChatTemplateSettings.chatOptions]): by default its own template,
 * or llama.cpp's builtin ChatML format when the GGUF has none (the engine would otherwise report the missing template
 * as an error).
 */
@OptIn(ExperimentalKggmlApi::class)
internal fun LlmChatState.chatOptionsFor(model: ChatModel): ChatOptions = templates.chatOptions(model.chatTemplate)

/** The status-line note for [count] messages a shifting chat discarded (#290), empty for none. */
internal fun droppedLabel(count: Int): String = when (count) {
    0 -> ""
    1 -> " · 1 earlier message dropped"
    else -> " · $count earlier messages dropped"
}

/** [messages] behind a [ChatRole.SYSTEM] message with [systemPrompt], or [messages] alone when it is blank. */
@OptIn(ExperimentalKggmlApi::class)
internal fun withSystemPrompt(systemPrompt: String, messages: List<ChatMessage>): List<ChatMessage> =
    if (systemPrompt.isBlank()) messages else listOf(ChatMessage.system(systemPrompt.trim())) + messages

/**
 * [messages] without every [ChatRole.USER] message that the next message follows as another user turn: a send
 * cancelled or failed before the first reply token leaves its user message unanswered, and strict chat templates
 * (Gemma, Mistral) reject consecutive user turns. A nonblank partial reply is an answer and keeps its user turn.
 */
@OptIn(ExperimentalKggmlApi::class)
internal fun withoutUnansweredTurns(messages: List<ChatMessage>): List<ChatMessage> =
    messages.filterIndexed { index, message ->
        message.role != ChatRole.USER || messages.getOrNull(index + 1)?.role != ChatRole.USER
    }
