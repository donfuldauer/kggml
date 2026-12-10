package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.AbortGate
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceEngine
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.SerialExecutor
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import com.donfuldauer.kggml.runtime.BackendFallbackTracker
import com.donfuldauer.kggml.runtime.BackendOutcome
import com.donfuldauer.kggml.runtime.DeviceProfiles
import com.donfuldauer.kggml.runtime.KggmlRuntime
import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicLong
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.plusAssign
import kotlinx.coroutines.InternalCoroutinesApi
import kotlinx.coroutines.channels.ProducerScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.job

/**
 * Loads a GGUF model with llama.cpp and returns a ready [LlamaEngine].
 *
 * The model and its KV-cache context are created on the new engine's own dedicated thread. [backendConfig] is
 * enforced at load time:
 *
 * - [ComputeBackend.CPU_ONLY] hands llama.cpp an *empty* device list, so no GPU backend is ever created: weights,
 *   KV cache and compute stay on the CPU (Accelerate / NEON on Apple, legal in the iOS background).
 * - [ComputeBackend.GPU_METAL] / [ComputeBackend.GPU_VULKAN] offload [BackendConfig.gpuLayers] layers
 *   ([BackendConfig.ALL_GPU_LAYERS] = all) to the [LlamaEngineOptions.gpuDevice]-th device of that kind.
 * - [ComputeBackend.NPU_COREML] is not supported by llama.cpp; with [LlamaEngineOptions.allowBackendFallback] it
 *   falls back to Metal / CPU, otherwise loading fails with
 *   [com.donfuldauer.kggml.core.BackendUnavailableException].
 * - [ComputeBackend.AUTO] picks the first available of Metal, OpenCL, Vulkan, CPU, except on Android, where it
 *   always picks the CPU (see [LlamaAutoPolicy]); an explicit `GPU_OPENCL` or `GPU_VULKAN` request still uses that
 *   GPU there. On the iOS simulator Metal is
 *   unavailable (its Metal device makes llama.cpp generate garbage), so `AUTO` resolves to the CPU there and an
 *   explicit `GPU_METAL` falls back to it, or fails with [com.donfuldauer.kggml.core.BackendUnavailableException]
 *   when [LlamaEngineOptions.allowBackendFallback] is `false`.
 *
 * [BackendConfig.cpuThreads] sets the generation and prompt threads ([BackendConfig.AUTO_THREADS] = performance
 * cores), [BackendConfig.useFlashAttention] llama.cpp's flash attention (`null`: llama.cpp's automatic choice,
 * `LLAMA_FLASH_ATTN_TYPE_AUTO`, which turns it on wherever the backend supports it, the CPU included), and
 * [BackendConfig.useMmap] whether the GGUF file is memory-mapped. Flash attention on and off round differently (on the
 * CPU, flash attention accumulates in F32 and is the more precise of the two), so greedy decoding may pick a different
 * token where the two best candidates are nearly tied, and the outputs differ from there on (#311).
 *
 * With [LlamaEngineOptions.projectorPath] a multimodal projector (libmtmd) is loaded as well, on the backend the model
 * runs on, enabling image prompts (see [LlamaEngine.generate] with images). If the GPU refuses the projector weights,
 * the load fails with [com.donfuldauer.kggml.core.BackendUnavailableException], or, with
 * [LlamaEngineOptions.allowBackendFallback], the model and projector are loaded again on the next backend (the CPU).
 *
 * With [BackendConfig.useDeviceProfile] (the default), the settings left on automatic are first filled from Kggml's
 * measured profile for this device, when one exists; the engine's `backendConfig` shows the result.
 *
 * @throws com.donfuldauer.kggml.core.ModelLoadException if the file is missing or not a loadable GGUF model, or
 *   the projector is missing or does not match the model.
 * @throws com.donfuldauer.kggml.core.BackendUnavailableException if the backend is unavailable and fallback is off.
 * @throws com.donfuldauer.kggml.core.OutOfMemoryException if the weights, the projector weights or the KV cache cannot be
 *   allocated.
 * @throws com.donfuldauer.kggml.core.NativeFailureException if the native libraries cannot be loaded.
 */
public suspend fun LlamaEngine(
    modelPath: String,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    contextConfig: LlamaContextConfig = LlamaContextConfig.DEFAULT,
    options: LlamaEngineOptions = LlamaEngineOptions(),
): LlamaEngine = LlamaEngine.open(
    modelPath = modelPath,
    backendConfig = DeviceProfiles.apply(DeviceProfiles.LLAMA, backendConfig),
    contextConfig = contextConfig,
    options = options,
    bridges = LlamaBridgeHolder.platform,
    availableBackends = { platformAvailableBackends() },
    dispatcherFactory = SerialDispatcherFactory.Default,
    autoPolicy = platformLlamaAutoPolicy(),
    diagnostics = BackendDiagnostics.Runtime,
)

/**
 * The native `flash_attn` value for [config]: `1` on, `0` off, `-1` (`LLAMA_FLASH_ATTN_TYPE_AUTO`) when
 * [BackendConfig.useFlashAttention] is `null`, letting llama.cpp decide per device.
 */
internal fun flashAttentionMode(config: BackendConfig): Int = when (config.useFlashAttention) {
    true -> 1
    false -> 0
    null -> -1
}

/** Backends llama.cpp can use on this device: the runtime's GPU backends (llama.cpp has no Core ML path). */
internal fun platformAvailableBackends(): Set<ComputeBackend> = KggmlRuntime.availableBackends() - ComputeBackend.NPU_COREML

/**
 * Which backends [ComputeBackend.AUTO] may pick for llama.cpp. Explicitly requested backends are not affected.
 */
internal enum class LlamaAutoPolicy {
    /** The first available of [ComputeBackend.AUTO_PREFERENCE_ORDER] (Apple platforms, JVM desktop). */
    BEST_AVAILABLE,

    /**
     * Always [ComputeBackend.CPU_ONLY] (Android, issue #245). Measured on a Snapdragon 8 Gen 1 (Galaxy S22+, Adreno
     * 730), Qwen2.5-0.5B-Instruct Q4_K_M with a 1,180-token prompt and 24 greedy tokens took 16.4 s on ggml's OpenCL
     * backend against 12.5 s on the CPU, and the first OpenCL load spent 26.3 s compiling kernels (4.2 s on later
     * loads). Whisper's OpenCL and Vulkan runs on the same phone were slower than the CPU too (issue #160).
     * Two of ggml's Adreno image kernels also gave wrong decode attention products for head dim 128 with a GQA ratio
     * of 4 or 8 there (issue #343); they are now off, and `AUTO` stays off OpenCL at least until that fix is verified
     * on a device. (Qwen2.5-0.5B's greedy text on OpenCL leaving the CPU's at its third token is a 0.04-logit near-tie,
     * not a broken kernel: issues #312, #339.)
     */
    CPU,
    ;

    /** Why this policy keeps [ComputeBackend.AUTO] off an available accelerator (`backendFallbackReason`), if it does. */
    val autoReason: String?
        get() = when (this) {
            BEST_AVAILABLE -> null
            CPU ->
                "AUTO prefers the CPU for llama on Android (faster than ggml's OpenCL backend, #245, " +
                    "whose Adreno kernel fix is not yet verified on a device, #343)"
        }

    /** The backends [ComputeBackend.AUTO] may resolve to, given the backends [available] on this device. */
    fun autoCandidates(available: Set<ComputeBackend>): Set<ComputeBackend> = when (this) {
        BEST_AVAILABLE -> available
        CPU -> setOf(ComputeBackend.CPU_ONLY)
    }
}

/** This platform's [LlamaAutoPolicy]: [LlamaAutoPolicy.CPU] on Android, otherwise [LlamaAutoPolicy.BEST_AVAILABLE]. */
internal expect fun platformLlamaAutoPolicy(): LlamaAutoPolicy

/** What a successful [LlamaEngine] load produced; replaced as a whole, read through one atomic reference. */
private class LlamaLoaded(
    val outcome: BackendOutcome,
    val usesGpu: Boolean,
    val info: LlamaModelInfo,
    val contextLength: Int,
    val supportsVision: Boolean,
    val chatTemplate: String?,
    val supportsContextShift: Boolean,
) {
    val backend: ComputeBackend get() = outcome.backend
}

/** What [LlamaEngine]'s single decode path evaluates: a prompt, its images, and how to tokenize it. */
private class PromptInput(
    val text: String,
    val images: List<LlamaImage>,
    val addSpecial: Boolean,
    val parseSpecial: Boolean,
    /** Prepend one media marker per image when [text] has none ([LlamaEngine.generate]); a rendered chat has them. */
    val prependMarkers: Boolean,
    /** The conversation of a [LlamaEngine.chat] with [ChatOptions.contextShift], for turn-aligned shifting. */
    val chat: ChatShiftState? = null,
) {
    /** [text] for libmtmd: with one [marker] per image (each on its own line) prepended if it has none and may get them. */
    fun textWithMarkers(marker: String): String = if (!prependMarkers || text.contains(marker)) {
        text
    } else {
        buildString {
            repeat(images.size) { append(marker).append('\n') }
            append(text)
        }
    }

    companion object {
        /** A [LlamaEngine.generate] prompt, tokenized as [options] say. */
        fun raw(prompt: String, images: List<LlamaImage>, options: GenerationOptions): PromptInput =
            PromptInput(prompt, images, options.addSpecialTokens, options.parseSpecialTokens, prependMarkers = true)

        /** A rendered [LlamaEngine.chat] prompt: BOS as the vocabulary requires, control tokens parsed, markers in place. */
        fun chat(rendered: RenderedChat, state: ChatShiftState? = null): PromptInput =
            PromptInput(rendered.text, rendered.images, addSpecial = true, parseSpecial = true, prependMarkers = false, chat = state)
    }
}

/**
 * The conversation a shifting [LlamaEngine.chat] holds in the KV cache (#290). [turnAligned] turns `false` after a
 * token-level fallback shift, after which the cache no longer matches any rendering of the conversation.
 */
private class ChatShiftState(
    var conversation: ChatConversation,
    val options: ChatOptions,
    /** The tokens of the leading SYSTEM messages rendered alone, or `null` (none, or the template failed). */
    val systemTokens: IntArray?,
) {
    var turnAligned: Boolean = true
}

/** The context shifting of one generation: the call's [ContextShift] and its prompt length (for [ContextShift.KEEP_PROMPT]). */
private class GenerationShift(val shift: ContextShift, val promptLength: Int, val chat: ChatShiftState?) {
    /** The tokens generated and decoded so far (only recorded for a chat, which compares them against renderings). */
    val reply: SessionTokens? = if (chat != null) SessionTokens() else null
}

/**
 * llama.cpp text-generation engine: streaming generation, KV-cache sessions, grammar / JSON-schema constrained
 * decoding and embeddings.
 *
 * Create instances with the [LlamaEngine] factory function. Engines are ordinary objects — never singletons — and
 * any number of them (with the same or different models and backends) can coexist and run concurrently: each owns
 * its native model, KV-cache context and a dedicated single-threaded dispatcher ([SerialExecutor]) that serializes
 * loading, every inference call and the native release in [close].
 *
 * **Session.** The engine keeps one conversation in its KV cache: the tokens of the last prompt and of everything
 * generated after it. A new [generate] reuses the longest common token prefix with that session
 * ([GenerationOptions.reusePromptCache]), so continuing a conversation only evaluates the new text.
 * [saveSession] / [restoreSession] serialize that KV cache to a `ByteArray` and back, on this or another engine
 * with the same model.
 *
 * **Images.** With a projector ([LlamaEngineOptions.projectorPath]) prompts may carry in-memory [LlamaImage]s
 * (vision-language models such as LLaVA, Gemma 3, Qwen-VL or SmolVLM): see [generate] with images.
 *
 * **Chat.** [chat] takes a list of [ChatMessage]s instead of a prompt and renders it with the model's chat template
 * (or an override, [ChatOptions.template]); the rendered prompt then takes the same path as [generate].
 *
 * **Cancellation** is cooperative and prompt: cancelling the collector of [generate] sets the native abort flag
 * that llama.cpp polls inside every ggml graph computation (`llama_set_abort_callback`), so a running decode stops
 * within one graph step. The engine stays usable afterwards.
 */
public class LlamaEngine internal constructor(
    /** Path of the loaded GGUF model. */
    public val modelPath: String,
    /** The backend configuration this engine was loaded with. */
    override val backendConfig: BackendConfig,
    /** The KV-cache configuration this engine was created with. */
    public val contextConfig: LlamaContextConfig,
    /** LLM-specific construction options. */
    public val options: LlamaEngineOptions,
    private val bridges: LlamaBridgeHolder,
    private val availableBackends: () -> Set<ComputeBackend>,
    dispatcherFactory: SerialDispatcherFactory,
    private val autoPolicy: LlamaAutoPolicy,
    private val diagnostics: BackendDiagnostics,
) : InferenceEngine {

    private val executor = SerialExecutor("kggml-llama-${nextInstanceId.addAndFetch(1)}", dispatcherFactory)
    private val loaded = AtomicReference<LlamaLoaded?>(null)
    private val closed = AtomicBoolean(false)
    private val abortGate = AbortGate()

    /** [generate] collections between entering and leaving the engine thread (see [close]). */
    private val activeGenerations = AtomicInt(0)

    // Native handles and session state: only touched on the executor thread.
    private var model: Long = 0L
    private var context: Long = 0L
    private var embeddingContext: Long = 0L
    private var projector: Long = 0L

    /** Parsed chat templates of [model]: created lazily, freed in [freeAll] before the model. */
    private val chatTemplates = ChatTemplateCache()

    /**
     * Sampler of the generation in progress, freed exactly once (via `exchange`) by the generation itself or by
     * [freeAll] if the engine closes first: after close the generation may resume off the engine thread.
     */
    private val activeSampler = AtomicLong(0L)
    private var fingerprint = SessionCodec.Fingerprint(0, 0, 0)

    /** Tokens currently held in sequence 0 of the KV cache. */
    private val session = SessionTokens()

    /** The messages a shifting [chat] discarded from the front of its conversation (engine thread; #290). */
    private var droppedPrefix: List<ChatMessage> = emptyList()
    private val droppedCount = AtomicInt(0)

    /** Whether the "cannot shift" warning was logged (once per engine). */
    private val shiftWarned = AtomicBoolean(false)

    private fun loadedState(): LlamaLoaded = loaded.load() ?: error("LlamaEngine is not loaded")

    /** The backend llama.cpp actually runs on (never [ComputeBackend.AUTO]). */
    override val activeBackend: ComputeBackend
        get() = loadedState().backend

    /**
     * Why [activeBackend] is not the requested backend, or `null` (see [InferenceEngine.backendFallbackReason]).
     *
     * Experimental: a free-text diagnostic that is likely to become a structured type before 1.0.
     */
    @ExperimentalKggmlApi
    override val backendFallbackReason: String?
        get() = loadedState().outcome.fallbackReason

    /** The GPU llama.cpp offloads to, or `null` on the CPU (see [InferenceEngine.activeDeviceName]). */
    override val activeDeviceName: String?
        get() = loadedState().outcome.deviceName

    /** `true` if at least one GPU device was handed to llama.cpp; always `false` for [ComputeBackend.CPU_ONLY]. */
    public val usesGpu: Boolean
        get() = loadedState().usesGpu

    /** Static properties of the loaded model. */
    public val modelInfo: LlamaModelInfo
        get() = loadedState().info

    /** Effective context window in tokens (llama.cpp may round [LlamaContextConfig.contextLength] up). */
    public val contextLength: Int
        get() = loadedState().contextLength

    /**
     * `true` if a projector ([LlamaEngineOptions.projectorPath]) with vision input is loaded: images are accepted.
     *
     * Experimental: vision input follows libmtmd, whose API and marker conventions are still changing upstream.
     */
    @ExperimentalKggmlApi
    public val supportsVision: Boolean
        get() = loadedState().supportsVision

    /**
     * The model's `tokenizer.chat_template` (Jinja source, or a builtin format's name such as llama.cpp's
     * `"mistral-v7-tekken"` for GGUFs without one), or `null` if the GGUF has none. Read at load; [chat] renders with
     * it by default ([ChatTemplate.Model]).
     * Experimental: the chat API (#289) is new and may still change.
     */
    @ExperimentalKggmlApi
    public val chatTemplate: String?
        get() = loadedState().chatTemplate

    /**
     * `true` if the loaded model and context can shift ([ContextShift]): `false` for M-RoPE vision models (Qwen2-VL and
     * later) and recurrent or hybrid models (Mamba, RWKV, Jamba, Granite-H, LFM2), on which a shifting generation ends
     * with [StopReason.CONTEXT_FULL]. Read once at load.
     *
     * Experimental: context shifting (#290) is new and may still change.
     */
    @ExperimentalKggmlApi
    public val supportsContextShift: Boolean
        get() = loadedState().supportsContextShift

    /**
     * How many messages at the start of the conversation (after the SYSTEM messages) [chat] with
     * [ChatOptions.contextShift] discarded to fit the context, `0` when none: the next [chat] that passes the full
     * history, starting with those messages, renders it without them, so the KV cache is reused. Readable from any
     * thread. Reset by [clearSession], [restoreSession], [score], any [generate], and a [chat] without
     * [ChatOptions.contextShift], with [GenerationOptions.reusePromptCache] `false`, or whose messages do not start with
     * the discarded ones. Not part of [saveSession]: store it next to a saved session and pass the shortened list after
     * restoring.
     *
     * Experimental: context shifting (#290) is new and may still change.
     */
    @ExperimentalKggmlApi
    public val chatDroppedMessages: Int
        get() = droppedCount.load()

    /** Number of tokens (KV-cache positions, including image embeddings) currently held in the session. */
    public val sessionTokenCount: Int
        get() = session.size

    /** `true` once [close] has been called. */
    override val isClosed: Boolean
        get() = closed.load()

    /** `true` while a generation or embedding is executing native code on this engine. */
    public val isGenerating: Boolean
        get() = abortGate.isArmed

    /**
     * Streams the continuation of [prompt] as a cold `Flow` of [TokenEvent]s. Each collection runs one generation on
     * the engine thread (collections and other calls on the same engine are serialized).
     *
     * Events, in order:
     * - [TokenEvent.Token] — one per generated token, with its incrementally decoded text. Multi-byte UTF-8 characters
     *   split across tokens are held back until complete, so a token's text may be empty. End-of-generation tokens
     *   are not emitted.
     * - [TokenEvent.Completed] — the last event, with the [StopReason].
     * - [TokenEvent.Error] — a typed [InferenceException] (invalid prompt or grammar, native failure,
     *   [abortActiveGeneration], or [close] of the engine, reported as [InferenceCancelledException]). It is terminal:
     *   no event follows it and the flow then **completes normally**.
     *
     * Cancelling the collector aborts a running decode through llama.cpp's abort callback and throws
     * `CancellationException` as usual; the session keeps every token that was fully evaluated.
     *
     * @throws IllegalStateException immediately if the engine is closed.
     */
    public fun generate(prompt: String, options: GenerationOptions = GenerationOptions.DEFAULT): Flow<TokenEvent> =
        generation(options, null) { textInput(prompt, options) }

    /**
     * [generate] that shifts the context instead of stopping with [StopReason.CONTEXT_FULL] (see [ContextShift]): when
     * the KV cache is full, the positions after [ContextShift.keepTokens] (plus BOS) or the whole prompt
     * ([ContextShift.KEEP_PROMPT]) lose their oldest [ContextShift.discardFraction] and generation continues. Token
     * indices keep counting across shifts and [GenerationOptions.maxTokens] counts generated tokens, so with
     * [GenerationOptions.UNLIMITED] the flow only ends on an end-of-generation token, a stop sequence or cancellation.
     * On a model that cannot shift ([supportsContextShift] `false`) or a session holding images it ends with
     * `CONTEXT_FULL` as [generate] does, and a warning is logged once per engine. A prompt that does not fit the
     * context is still an [InvalidInputException].
     *
     * Experimental: context shifting (#290) is new and may still change.
     *
     * @throws IllegalStateException immediately if the engine is closed.
     */
    @ExperimentalKggmlApi
    public fun generate(prompt: String, options: GenerationOptions, contextShift: ContextShift): Flow<TokenEvent> =
        generation(options, contextShift) { textInput(prompt, options) }

    /** A text [generate] prompt; every [generate] resets [chatDroppedMessages]. */
    private fun textInput(prompt: String, options: GenerationOptions): PromptInput {
        setDroppedPrefix(emptyList())
        return PromptInput.raw(prompt, emptyList(), options)
    }

    /**
     * Streams the continuation of a multimodal [prompt] with in-memory [images], like [generate] without images.
     * Requires a projector ([LlamaEngineOptions.projectorPath], [supportsVision]); without one the flow reports
     * [InvalidInputException].
     *
     * [prompt] marks where each image goes with [MEDIA_MARKER], one marker per image, in order (inside the model's
     * chat template, if it uses one). A prompt without any marker gets one marker per image prepended, each on its own
     * line. libmtmd wraps [LlamaImage.Rgb] pixels and decodes [LlamaImage.Encoded] files **in memory** (the bytes are
     * pinned zero-copy just for preprocessing; no temporary files), encodes them with the projector and evaluates
     * them with the text into the KV cache; generation then proceeds as for text.
     *
     * An image prompt always starts a new session (image embeddings are not token ids, so there is no prefix to
     * reuse) and a later text-only [generate] does not reuse it either. [saveSession] / [restoreSession] work as
     * usual. The repetition penalty only considers generated tokens. Cancellation aborts the text decodes inside
     * llama.cpp and is checked between image encodes (a single image encode runs to completion).
     *
     * An empty [images] list is the same as [generate] without images.
     *
     * Reported as [TokenEvent.Error] with [InvalidInputException]: no projector, a marker / image count mismatch, an
     * image libmtmd cannot decode, or a prompt (text + image embeddings) that does not fit the context.
     *
     * Experimental: vision input follows libmtmd, whose API and marker conventions are still changing upstream.
     *
     * @throws IllegalStateException immediately if the engine is closed.
     */
    @ExperimentalKggmlApi
    public fun generate(
        prompt: String,
        images: List<LlamaImage>,
        options: GenerationOptions = GenerationOptions.DEFAULT,
    ): Flow<TokenEvent> = images.toList().let { attached ->
        generation(options, null) {
            setDroppedPrefix(emptyList())
            PromptInput.raw(prompt, attached, options)
        }
    }

    /**
     * Streams the assistant's reply to the conversation [messages], rendered with [ChatOptions.template] (by default
     * the model's own [chatTemplate]) and the template's generation prompt. Events, cancellation, [abortActiveGeneration],
     * [close] and the session behave exactly as for [generate].
     *
     * - **History.** The app owns the conversation and passes all of it on every call; the engine keeps no chat state
     *   besides the session. The rendered prompt reuses the longest common token prefix with the session
     *   ([GenerationOptions.reusePromptCache]): the reply's end-of-turn token is never decoded, so after appending the
     *   reply as [ChatRole.ASSISTANT] and a new [ChatRole.USER] message, normally only the end-of-turn marker and the
     *   new turn are evaluated. A template that renders earlier turns differently (e.g. one dropping the reasoning of
     *   older assistant turns), or a reply whose text tokenizes differently from the sampled tokens, ends the shared
     *   prefix earlier: the rest is re-evaluated, which is correct, only slower. To continue later, [saveSession] after
     *   a turn, then [restoreSession] and call [chat] with the full history.
     * - **Messages.** [messages] must not be empty and must end with a [ChatRole.USER] message; [ChatRole.SYSTEM]
     *   messages are only allowed at the start. A template without a system role gets the system text merged into the
     *   first user message.
     * - **Stopping.** Generation stops on the model's end-of-generation tokens (every common end-of-turn token), which
     *   are not emitted; [GenerationOptions.stopSequences] still apply.
     * - **Special tokens.** The rendered prompt is tokenized with BOS as the vocabulary requires and with control-token
     *   text parsed; [GenerationOptions.addSpecialTokens] and [GenerationOptions.parseSpecialTokens] are ignored.
     *   Control-token text inside a message's content is parsed as a control token too, so do not pass untrusted text
     *   that could contain such markers.
     * - **Images.** [ChatMessage.images] need a projector with vision ([supportsVision]). A message's content holds one
     *   [MEDIA_MARKER] per image, or none (one marker per image is then prepended, without a separator). A
     *   conversation with images is evaluated like [generate] with images: it starts a new session, so every turn
     *   re-encodes its images.
     *
     * Reported as a terminal [TokenEvent.Error] with [InvalidInputException]: invalid messages, a model without a chat
     * template (use [ChatTemplate.Builtin] or [ChatTemplate.Jinja]), a template that does not parse or raises an error
     * itself or exceeds the template engine's execution budget (#335: a template that loops too long or builds huge
     * values, as only a hostile one does), an unknown builtin name, invalid [ChatOptions.templateVariablesJson], or the
     * errors of [generate]. Rendering is not abortable, but the budget bounds it (it is brief and runs before any
     * decode).
     * - **Long conversations.** With [ChatOptions.contextShift] the context never ends the reply as long as the model
     *   can shift ([supportsContextShift]): when it fills, the oldest whole exchanges (a USER message and the replies
     *   after it) are discarded from the KV cache, never the leading SYSTEM messages or the current turn, and a
     *   conversation longer than the context is trimmed the same way before generating. [chatDroppedMessages] then
     *   counts the discarded messages; keep passing the full history, the engine skips them. A template that renders
     *   the shortened conversation differently from the cache (e.g. one merging the system prompt into the first user
     *   turn) falls back to a token-level shift after the system messages, and the next call re-evaluates from there.
     *   Without it, a conversation that does not fit is an [InvalidInputException] and a full context ends the reply
     *   with [StopReason.CONTEXT_FULL]. A conversation with images is trimmed but not shifted while generating.
     * Experimental: the chat API (#289) is new and may still change.
     * @throws IllegalStateException immediately if the engine is closed.
     */
    @ExperimentalKggmlApi
    public fun chat(
        messages: List<ChatMessage>,
        options: GenerationOptions = GenerationOptions.DEFAULT,
        chatOptions: ChatOptions = ChatOptions.DEFAULT,
    ): Flow<TokenEvent> {
        val conversation = messages.toList()
        return generation(options, chatOptions.contextShift) { bridge -> chatInput(bridge, conversation, options, chatOptions) }
    }

    /**
     * The prompt of a [chat] of [messages]: rendered as is, or, with [ChatOptions.contextShift], without the messages
     * discarded earlier ([droppedPrefix]) and trimmed to fit the context (#290).
     */
    private fun chatInput(
        bridge: NativeLlamaBridge,
        messages: List<ChatMessage>,
        options: GenerationOptions,
        chatOptions: ChatOptions,
    ): PromptInput {
        val shift = chatOptions.contextShift
        if (shift == null || !options.reusePromptCache) setDroppedPrefix(emptyList())
        if (shift == null) {
            return PromptInput.chat(renderChat(bridge, ChatRenderRequest(messages, chatOptions, true, requireUserLast = true)))
        }
        chatRuleViolation(messages, requireUserLast = true)?.let { throw InvalidInputException(it) }
        val system = messages.takeWhile { it.role == ChatRole.SYSTEM }
        val others = messages.subList(system.size, messages.size)
        val prefix = droppedPrefix
        val reusable = prefix.size < others.size && others.subList(0, prefix.size) == prefix
        if (!reusable) setDroppedPrefix(emptyList())
        val conversation = ChatConversation.of(system + others.subList(droppedPrefix.size, others.size))
        val systemTokens = if (system.isEmpty()) null else chatTokens(bridge, system, chatOptions, generationPrompt = false)
        var last: Pair<List<ChatMessage>, RenderedChat>? = null
        val measure = { candidate: List<ChatMessage> ->
            val rendered = renderChat(bridge, ChatRenderRequest(candidate, chatOptions, true, requireUserLast = true))
            last = candidate to rendered
            promptPositions(bridge, PromptInput.chat(rendered))
        }
        val fitted = ChatHistoryTrimmer(measure, { null })
            .fit(conversation, contextLength, shift.discardFraction, systemTokens?.size ?: 0)
        if (fitted.dropped.isNotEmpty()) setDroppedPrefix(droppedPrefix + fitted.dropped)
        val rendered = last?.takeIf { it.first == fitted.messages }?.second
            ?: renderChat(bridge, ChatRenderRequest(fitted.messages, chatOptions, true, requireUserLast = true))
        return PromptInput.chat(rendered, ChatShiftState(ChatConversation.of(fitted.messages), chatOptions, systemTokens))
    }

    /**
     * The tokens [chat] evaluates for [messages] rendered with [chatOptions], or `null` when the template fails or the
     * conversation has images (#290: a failure only makes a turn-aligned shift fall back).
     */
    private fun chatTokens(
        bridge: NativeLlamaBridge,
        messages: List<ChatMessage>,
        chatOptions: ChatOptions,
        generationPrompt: Boolean,
    ): IntArray? = try {
        val rendered = renderChat(bridge, ChatRenderRequest(messages, chatOptions, generationPrompt, requireUserLast = false))
        if (rendered.images.isEmpty()) tokenizeOnThread(rendered.text, addSpecial = true, parseSpecial = true) else null
    } catch (_: InferenceException) {
        null
    }

    /** KV positions [prompt] needs: its token count, or for images the text tokens plus image embeddings. */
    private fun promptPositions(bridge: NativeLlamaBridge, prompt: PromptInput): Int {
        if (prompt.images.isEmpty()) return tokenizeOnThread(prompt.text, prompt.addSpecial, prompt.parseSpecial).size
        val chunks = tokenizeMultimodal(bridge, prompt)
        try {
            val info = bridge.mtmdChunksInfo(chunks)
            bridge.check(info.status, "kggml_llama_mtmd_chunks_info")
            return info.positions
        } finally {
            bridge.mtmdChunksFree(chunks)
        }
    }

    /** Replaces [droppedPrefix] and publishes its size ([chatDroppedMessages]). Engine thread. */
    private fun setDroppedPrefix(messages: List<ChatMessage>) {
        droppedPrefix = messages
        droppedCount.store(messages.size)
    }

    /**
     * Runs [chat] to completion and returns the reply.
     * Experimental: the chat API (#289) is new and may still change.
     * @throws InferenceException for the failure a [TokenEvent.Error] would report.
     * @throws IllegalStateException if the engine is closed.
     */
    @ExperimentalKggmlApi
    public suspend fun chatText(
        messages: List<ChatMessage>,
        options: GenerationOptions = GenerationOptions.DEFAULT,
        chatOptions: ChatOptions = ChatOptions.DEFAULT,
    ): GenerationResult = chat(messages, options, chatOptions).collectResult()

    /**
     * Returns the prompt [chat] would evaluate for [messages] (after BOS / EOS stripping, media markers in place),
     * without generating. Runs on the engine thread, serialized with every other call. Unlike [chat], the last message
     * may have any role; [addGenerationPrompt] `false` renders without the template's generation prompt.
     * Experimental: the chat API (#289) is new and may still change.
     * @throws InvalidInputException for the message and template failures [chat] reports.
     * @throws IllegalStateException if the engine is closed.
     */
    @ExperimentalKggmlApi
    public suspend fun formatChat(
        messages: List<ChatMessage>,
        chatOptions: ChatOptions = ChatOptions.DEFAULT,
        addGenerationPrompt: Boolean = true,
    ): String {
        val request = ChatRenderRequest(messages.toList(), chatOptions, addGenerationPrompt, requireUserLast = false)
        return serial { renderChat(bridges.get(), request).text }
    }

    /** Renders [request] on the engine thread with the cached templates of [model] ([ChatTemplateCache.render]). */
    private fun renderChat(bridge: NativeLlamaBridge, request: ChatRenderRequest): RenderedChat =
        chatTemplates.render(bridge, model, loadedState().chatTemplate != null, request)

    /**
     * One collection of the single decode path ([runGeneration]); [input] runs first on the engine thread, so its
     * failures are reported in-band.
     */
    private fun generation(
        options: GenerationOptions,
        contextShift: ContextShift?,
        input: (NativeLlamaBridge) -> PromptInput,
    ): Flow<TokenEvent> {
        check(!isClosed) { "LlamaEngine is closed" }
        return channelFlow {
            // A generation suspends on the engine thread (in send()) while the collector is slow. close() must not shut
            // that thread down underneath it: on Kotlin/Native the terminated worker would never resume the producer
            // and the flow would hang. So the last generation to leave shuts the executor down instead (see close()).
            activeGenerations += 1
            try {
                serial { runGeneration(input, options, contextShift, this@channelFlow) }
            } finally {
                if (activeGenerations.addAndFetch(-1) == 0 && isClosed) shutDownExecutor()
            }
        }
    }

    /**
     * Runs [generate] to completion and returns the generated text.
     *
     * @throws InferenceException for the failure a [TokenEvent.Error] would report.
     * @throws IllegalStateException if the engine is closed.
     */
    public suspend fun generateText(prompt: String, options: GenerationOptions = GenerationOptions.DEFAULT): GenerationResult =
        generateText(prompt, emptyList(), options)

    /**
     * Runs the shifting [generate] (with [contextShift]) to completion and returns the generated text.
     *
     * Experimental: context shifting (#290) is new and may still change.
     *
     * @throws InferenceException for the failure a [TokenEvent.Error] would report.
     * @throws IllegalStateException if the engine is closed.
     */
    @ExperimentalKggmlApi
    public suspend fun generateText(prompt: String, options: GenerationOptions, contextShift: ContextShift): GenerationResult =
        generate(prompt, options, contextShift).collectResult()

    /**
     * Runs the multimodal [generate] (with [images]) to completion and returns the generated text.
     *
     * Experimental: vision input follows libmtmd, whose API and marker conventions are still changing upstream.
     *
     * @throws InferenceException for the failure a [TokenEvent.Error] would report.
     * @throws IllegalStateException if the engine is closed.
     */
    @ExperimentalKggmlApi
    public suspend fun generateText(
        prompt: String,
        images: List<LlamaImage>,
        options: GenerationOptions = GenerationOptions.DEFAULT,
    ): GenerationResult = generate(prompt, images, options).collectResult()

    /**
     * Tokenizes UTF-8 [text] with the model's vocabulary.
     *
     * @param addSpecial add BOS/EOS as the model requires.
     * @param parseSpecial parse control tokens written as text.
     */
    public suspend fun tokenize(text: String, addSpecial: Boolean = false, parseSpecial: Boolean = false): IntArray =
        serial { tokenizeOnThread(text, addSpecial, parseSpecial) }

    /** Concatenates the pieces of [tokens] and decodes them as UTF-8. */
    public suspend fun detokenize(tokens: IntArray, renderSpecial: Boolean = false): String = serial {
        val bridge = bridges.get()
        tokens.map { piece(bridge, it, renderSpecial) }.concatenate().decodeToString()
    }

    /**
     * Computes the embedding of [text] on a dedicated embedding context (created on first use, separate from the
     * generation session, so embeddings never disturb it). The vector is pooled with
     * [LlamaContextConfig.embeddingPooling] (for causal LMs usually the last token's hidden state).
     *
     * @param normalize L2-normalize the vector (unit length), e.g. for cosine similarity.
     * @throws InvalidInputException if [text] is empty or longer than [LlamaContextConfig.embeddingContextLength]
     *   tokens.
     */
    public suspend fun embed(text: String, normalize: Boolean = true): FloatArray = serial {
        val bridge = bridges.get()
        val tokens = tokenizeOnThread(text, addSpecial = true, parseSpecial = false)
        if (tokens.isEmpty()) throw InvalidInputException("text produced no tokens")
        val limit = contextConfig.embeddingContextLength
        if (tokens.size > limit) {
            throw InvalidInputException("text is ${tokens.size} tokens, longer than embeddingContextLength ($limit)")
        }
        val ctx = ensureEmbeddingContext(bridge)
        bridge.check(bridge.memoryClear(ctx), "kggml_llama_memory_clear")
        val status = abortable(bridge, ctx) { bridge.decode(ctx, tokens, 0, tokens.size, 0, 0, true) }
        throwOnFailure(bridge, status, "kggml_llama_decode")
        val result = bridge.embeddings(ctx, 0, normalize)
        bridge.check(result.status, "kggml_llama_get_embeddings")
        result.values
    }

    /**
     * Teacher-forced scoring (#347): evaluates [tokens] on the generation context in one pass and returns the model's
     * next-token distribution after each prefix `tokens[0, i)` for `i` in `firstScored..tokens.size`, from the raw
     * logits (no sampler, temperature, penalties or grammar). Each [TokenScores] row holds the natural-log probability
     * of the token that follows in [tokens] (none for the last row, which predicts the token after the sequence), the
     * [topK] most likely tokens, and the log-probabilities of the row's [queries], e.g. another run's top tokens, so
     * two distributions can be compared (KL divergence, perplexity).
     *
     * The tokens replace the session: afterwards it holds [tokens] (a following [generate] whose prompt starts with
     * them reuses their KV cache), and an aborted or failed call leaves it empty. Cancellation and
     * [abortActiveGeneration] stop the evaluation like a generation.
     *
     * Experimental: new in 0.3 (#347) for backend accuracy checks; its shape may still change.
     *
     * @param tokens the sequence, e.g. a prompt's [tokenize]d tokens followed by a continuation; at most
     *   [contextLength] tokens.
     * @param firstScored the first position whose distribution is reported (`1..tokens.size`): the prompt's length to
     *   score only the continuation.
     * @param topK how many of the most likely tokens to report per row (`0..`[LlamaModelInfo.vocabularySize]).
     * @param queries empty, or one array per row (`tokens.size - firstScored + 1` of them), all of the same size, of
     *   token ids whose log-probabilities to report.
     * @throws InvalidInputException if an argument is out of range or a token id is not in the vocabulary.
     */
    @ExperimentalKggmlApi
    public suspend fun score(
        tokens: IntArray,
        firstScored: Int = 1,
        topK: Int = 0,
        queries: List<IntArray> = emptyList(),
    ): TokenScores = serial {
        val bridge = bridges.get()
        loadedState().info.scoringError(tokens, firstScored, topK, queries, contextLength)?.let {
            throw InvalidInputException(it)
        }
        val width = queries.firstOrNull()?.size ?: 0
        setDroppedPrefix(emptyList())
        clearSessionOnThread(bridge)
        val result =
            abortable(bridge, context) {
                bridge.score(context, RawScoreRequest(tokens, SEQ, firstScored, topK, queries.flatten(width), width))
            }
        if (result.status != LlamaStatus.OK) {
            // The error first: the cleanup's native call would replace the thread-local diagnostic.
            val failure = runCatching { throwOnFailure(bridge, result.status, "kggml_llama_score") }.exceptionOrNull()
            bestEffort { clearSessionOnThread(bridge) } // drop a partially evaluated batch
            throw failure ?: error("kggml_llama_score failed with ${result.status}")
        }
        session.set(tokens.copyOf(), tokens.size)
        result.toTokenScores(firstScored, topK, width)
    }

    /**
     * Serializes the session (token history + KV cache of the conversation) after all queued work.
     *
     * Experimental: the snapshot is llama.cpp's state format, which changes with upstream bumps.
     *
     * @return an opaque blob for [restoreSession] on an engine with the same model and a context at least as large.
     */
    @ExperimentalKggmlApi
    public suspend fun saveSession(): ByteArray = serial {
        val bridge = bridges.get()
        val state = bridge.stateSave(context, SEQ)
        bridge.check(state.status, "kggml_llama_state_save")
        SessionCodec.encode(fingerprint, session.snapshot(), state.bytes)
    }

    /**
     * Replaces the session with one saved by [saveSession]. A following [generate] whose prompt starts with the
     * restored tokens only evaluates the remainder.
     *
     * Experimental: the snapshot is llama.cpp's state format, which changes with upstream bumps.
     *
     * @throws InvalidInputException if [session] is corrupt, belongs to a different model, or does not fit this
     *   engine's context. A container rejected before reaching llama.cpp leaves the current session untouched; if
     *   llama.cpp rejects the KV-cache payload, the session is empty afterwards.
     */
    @ExperimentalKggmlApi
    public suspend fun restoreSession(session: ByteArray): Unit = serial {
        val bridge = bridges.get()
        val decoded = SessionCodec.decode(session)
        if (decoded.fingerprint != fingerprint) {
            throw InvalidInputException("session was saved with a different model (${decoded.fingerprint} != $fingerprint)")
        }
        if (decoded.tokens.size >= contextLength) {
            throw InvalidInputException("session holds ${decoded.tokens.size} tokens; the context fits $contextLength")
        }
        setDroppedPrefix(emptyList())
        clearSessionOnThread(bridge)
        try {
            bridge.check(bridge.stateLoad(context, SEQ, decoded.nativeState), "kggml_llama_state_load")
            val posMax = bridge.memorySeqPosMax(context, SEQ)
            bridge.check(posMax.status, "kggml_llama_memory_seq_pos_max")
            if (posMax.value + 1 != decoded.tokens.size) {
                throw InvalidInputException("session KV cache holds ${posMax.value + 1} positions, token history ${decoded.tokens.size}")
            }
            this.session.set(decoded.tokens, decoded.tokens.size)
        } catch (failure: Throwable) {
            runCatching { clearSessionOnThread(bridge) }.onFailure(failure::addSuppressed)
            throw failure
        }
    }

    /** Empties the session (KV cache and token history). */
    public suspend fun clearSession(): Unit = serial {
        setDroppedPrefix(emptyList())
        clearSessionOnThread(bridges.get())
    }

    /**
     * Requests the native abort of the generation or embedding currently executing, if any; a [generate] flow then
     * ends with a terminal [TokenEvent.Error] ([InferenceCancelledException]). Safe from any thread. Queued calls
     * are not affected.
     *
     * @return `true` if a running call was signalled.
     */
    @IgnorableReturnValue
    public fun abortActiveGeneration(): Boolean = abortGate.fire { bridges.get().requestAbort(it) }

    /**
     * Closes the engine: aborts a running generation, rejects queued and future calls with [IllegalStateException],
     * frees the sampler, contexts and model on the engine thread, and stops that thread. Idempotent and safe from any
     * thread.
     */
    override fun close() {
        if (!closed.compareAndSet(expectedValue = false, newValue = true)) return
        abortActiveGeneration()
        // With a generation in flight, its collector shuts the executor down when the generation leaves the engine
        // thread (it observes the abort or isClosed at its next native call or suspension point).
        if (activeGenerations.load() == 0) shutDownExecutor()
    }

    /**
     * [close]s the engine and suspends until its native memory has been freed on the engine thread (after a running
     * call has been aborted and left native code). Idempotent; cancelling the caller stops the wait, not the release.
     * See [InferenceEngine.closeAndAwait].
     */
    override suspend fun closeAndAwait() {
        close()
        executor.awaitReleased()
    }

    /** Frees every native object on the engine thread after queued work, then stops it. Idempotent. */
    private fun shutDownExecutor() = executor.close(release = ::freeAll)

    /**
     * Runs [block] on the engine thread, serialized with every other call. Calls still queued when the engine closes
     * fail with [IllegalStateException] instead of touching native state that is about to be released.
     */
    private suspend fun <T> serial(block: suspend () -> T): T = executor.execute {
        check(!isClosed) { "LlamaEngine is closed" }
        block()
    }

    // ------------------------------------------------------------------------------------------------------
    // Executor-thread internals
    // ------------------------------------------------------------------------------------------------------

    internal suspend fun start() {
        try {
            executor.execute { load() }
        } catch (failure: Throwable) {
            close()
            throw failure
        }
    }

    private fun load() {
        val bridge = bridges.get()
        val available = availableBackends()
        val auto = backendConfig.backend == ComputeBackend.AUTO
        val candidates = if (auto) autoPolicy.autoCandidates(available) else available
        var backend = ComputeBackend.resolve(backendConfig.backend, candidates, options.allowBackendFallback)
        val fallback = BackendFallbackTracker(backendConfig.backend, diagnostics)
        fallback.resolved(backend, available, if (auto) autoPolicy.autoReason else null)
        while (true) {
            val result = bridge.modelLoad(
                modelPath,
                RawModelParams(
                    backend = LlamaBackendKind.of(backend),
                    gpuLayers = backendConfig.effectiveGpuLayers(backend),
                    gpuDevice = options.gpuDevice,
                    useMmap = backendConfig.useMmap,
                    useMlock = options.useMlock,
                ),
            )
            val next = backend.fallback
            if (result.status == LlamaStatus.OK) {
                if (adopt(bridge, result.handle, backend, fallback, mayFallBack = options.allowBackendFallback && next != null)) {
                    return
                }
                // The context failed its load-time GPU warm-up (#223): try the next backend.
                backend = next ?: error("adopt() falls back only when a next backend exists")
                continue
            }
            if (result.status != LlamaStatus.BACKEND_UNAVAILABLE || !options.allowBackendFallback || next == null) {
                throw bridge.nativeError(result.status, "kggml_llama_model_load", backend)
            }
            fallback.failed(backend, bridge::lastError) // the thread-local message of the failed load
            backend = next
        }
    }

    /**
     * Takes ownership of [newModel], creates its context (and projector) and publishes the loaded state. Returns
     * `false`, with everything freed, when [mayFallBack] and the context create reports `BACKEND_UNAVAILABLE`: a GPU
     * context whose load-time warm-up failed (#223), e.g. a compute pipeline the driver cannot build, or a projector
     * whose weights the GPU refused (#276).
     */
    private fun adopt(
        bridge: NativeLlamaBridge,
        newModel: Long,
        requested: ComputeBackend,
        fallback: BackendFallbackTracker,
        mayFallBack: Boolean,
    ): Boolean {
        model = newModel
        try {
            val raw = bridge.modelInfo(newModel)
            bridge.check(raw.status, "kggml_llama_model_get_info", requested)
            if (!raw.hasDecoder) throw InvalidInputException("model cannot generate text (no decoder)")
            val template = bridge.modelChatTemplateOrNull(newModel, requested)
            val info = raw.toModelInfo(bridge.modelDescription(newModel))
            val created = bridge.contextCreate(
                newModel,
                contextParams(contextConfig.contextLength, contextConfig.batchSize, embeddings = false),
            )
            // A GPU context that failed its warm-up (#223) or a projector the GPU refused (#276): try the next backend.
            val adopted = created.status != LlamaStatus.BACKEND_UNAVAILABLE || !mayFallBack
            if (adopted) {
                bridge.check(created.status, "kggml_llama_context_create", requested)
                context = created.handle
            } else {
                fallback.failed(requested, bridge::lastError) // the thread-local message of the failed context create
            }
            val nCtx = if (adopted) bridge.contextSize(context) else null
            nCtx?.let { bridge.check(it.status, "kggml_llama_context_n_ctx", requested) }
            val canShift = if (adopted) bridge.contextCanShift(context) else null
            canShift?.let { bridge.check(it.status, "kggml_llama_context_can_shift", requested) }
            val backend = LlamaBackendKind.toComputeBackend(raw.backend) ?: requested
            val vision = when (val path = options.projectorPath) {
                null -> false
                else -> if (adopted) loadProjector(bridge, path, backend, fallback, mayFallBack) else null
            }
            if (nCtx != null && vision != null) {
                fingerprint = SessionCodec.Fingerprint(raw.vocabularySize, raw.embeddingSize, raw.layerCount)
                loaded.store(
                    LlamaLoaded(
                        outcome = fallback.outcome(backend, options.gpuDevice),
                        usesGpu = raw.usesGpu,
                        info = info,
                        contextLength = nCtx.value,
                        supportsVision = vision,
                        chatTemplate = template,
                        supportsContextShift = canShift?.value == 1,
                    ),
                )
            } else {
                freeAll()
            }
            return nCtx != null && vision != null
        } catch (failure: Throwable) {
            freeAll()
            throw failure
        }
    }

    /**
     * Loads the libmtmd projector for [model] on [backend]; returns whether it accepts images, or `null` when
     * [mayFallBack] and the load reports `BACKEND_UNAVAILABLE` (the GPU refused the projector weights, #276).
     */
    private fun loadProjector(
        bridge: NativeLlamaBridge,
        path: String,
        backend: ComputeBackend,
        fallback: BackendFallbackTracker,
        mayFallBack: Boolean,
    ): Boolean? {
        val created = bridge.mtmdInit(model, path, projectorParams(backendConfig, options, backend))
        if (created.status == LlamaStatus.BACKEND_UNAVAILABLE && mayFallBack) {
            fallback.failed(backend, bridge::lastError) // the thread-local message of the refused projector
            return null
        }
        bridge.check(created.status, "kggml_llama_mtmd_init", backend)
        projector = created.handle
        val caps = bridge.mtmdCaps(projector)
        bridge.check(caps.status, "kggml_llama_mtmd_get_caps", backend)
        return caps.vision
    }

    private fun contextParams(length: Int, batch: Int, embeddings: Boolean): RawContextParams =
        llamaContextParams(backendConfig, contextConfig, length, batch, embeddings)

    private fun ensureEmbeddingContext(bridge: NativeLlamaBridge): Long {
        if (embeddingContext != 0L) return embeddingContext
        val length = contextConfig.embeddingContextLength
        // n_batch = n_ubatch = the whole window: pooled (non-causal) embeddings need the input in one micro-batch.
        val created = bridge.contextCreate(model, contextParams(length, length, embeddings = true))
        bridge.check(created.status, "kggml_llama_context_create (embeddings)", activeBackend)
        embeddingContext = created.handle
        return embeddingContext
    }

    private fun freeAll() {
        // No abort may reach a context once it is freed (a generation suspended in `send` keeps the gate armed).
        abortGate.disarm()
        val bridge = runCatching { bridges.get() }.getOrNull() ?: return
        activeSampler.exchange(0L).let { if (it != 0L) bridge.samplerFree(it) }
        // Chat templates are created from the model: freed before it, like every other child object.
        chatTemplates.free(bridge)
        if (embeddingContext != 0L) bridge.contextFree(embeddingContext)
        if (context != 0L) bridge.contextFree(context)
        if (projector != 0L) bridge.mtmdFree(projector)
        if (model != 0L) bridge.modelFree(model)
        embeddingContext = 0L
        context = 0L
        projector = 0L
        model = 0L
        session.set(IntArray(0), 0)
    }

    private fun tokenizeOnThread(text: String, addSpecial: Boolean, parseSpecial: Boolean): IntArray {
        val bridge = bridges.get()
        val result = bridge.tokenize(model, text.encodeToByteArray(), addSpecial, parseSpecial)
        bridge.check(result.status, "kggml_llama_tokenize")
        return result.tokens
    }

    private fun piece(bridge: NativeLlamaBridge, token: Int, special: Boolean): ByteArray {
        val result = bridge.tokenToPiece(model, token, special)
        bridge.check(result.status, "kggml_llama_token_to_piece")
        return result.bytes
    }

    /**
     * Drops KV-cache positions `>= length` and the matching token history. Also used after a failed decode, whose
     * partially evaluated batch sits in the KV cache beyond the tracked session.
     */
    private fun truncateSession(bridge: NativeLlamaBridge, length: Int) {
        bridge.check(bridge.memorySeqRemove(context, SEQ, length, -1), "kggml_llama_memory_seq_rm")
        session.truncate(length)
    }

    private fun clearSessionOnThread(bridge: NativeLlamaBridge) {
        bridge.check(bridge.memoryClear(context), "kggml_llama_memory_clear")
        session.clear()
    }

    /**
     * The single decode path of [generate] and [chat]: builds the prompt with [input], evaluates it (reusing the
     * session prefix for text) and streams the generated tokens into [out]. Every [InferenceException] is reported
     * in-band as a terminal [TokenEvent.Error].
     */
    private suspend fun runGeneration(
        input: (NativeLlamaBridge) -> PromptInput,
        options: GenerationOptions,
        contextShift: ContextShift?,
        out: ProducerScope<TokenEvent>,
    ) {
        val bridge = bridges.get()
        var chunks = 0L
        try {
            val prompt = input(bridge)
            val nCtx = contextLength
            var promptTokens = IntArray(0)
            if (prompt.images.isEmpty()) {
                promptTokens = tokenizeOnThread(prompt.text, prompt.addSpecial, prompt.parseSpecial)
                if (promptTokens.isEmpty()) throw InvalidInputException("prompt produced no tokens")
                if (promptTokens.size >= nCtx) {
                    throw InvalidInputException("prompt is ${promptTokens.size} tokens; the context fits $nCtx (incl. output)")
                }
            } else {
                chunks = tokenizeMultimodal(bridge, prompt)
                val info = bridge.mtmdChunksInfo(chunks)
                bridge.check(info.status, "kggml_llama_mtmd_chunks_info")
                if (info.positions >= nCtx) {
                    throw InvalidInputException(
                        "prompt with ${info.images} image(s) needs ${info.positions} positions; the context fits $nCtx (incl. output)",
                    )
                }
            }
            val created = bridge.samplerCreate(model, options.toRaw())
            bridge.check(created.status, "kggml_llama_sampler_create")
            activeSampler.store(created.handle)
            val sampler = created.handle

            abortable(bridge, context) {
                if (chunks != 0L) {
                    // The chunks hold the preprocessed images: release them as soon as they are in the KV cache.
                    val evaluated = chunks
                    chunks = 0L
                    evaluateMultimodal(bridge, evaluated)
                } else {
                    evaluatePrompt(bridge, promptTokens, options)
                    if (options.repeatPenalty != 1f) {
                        val from = maxOf(0, promptTokens.size - options.repeatLastN)
                        for (i in from until promptTokens.size) {
                            bridge.check(
                                bridge.samplerAccept(sampler, promptTokens[i], false),
                                "kggml_llama_sampler_accept",
                            )
                        }
                    }
                }
                val shift = contextShift?.let { GenerationShift(it, promptTokens.size, prompt.chat) }
                generateTokens(bridge, sampler, options, nCtx, shift, out)
            }
        } catch (e: InferenceException) {
            out.send(TokenEvent.Error(e))
        } finally {
            if (chunks != 0L) bridge.mtmdChunksFree(chunks)
            activeSampler.exchange(0L).let { if (it != 0L) bridge.samplerFree(it) }
        }
    }

    /** Tokenizes a multimodal prompt (images preprocessed in memory) and returns the chunks handle. */
    private fun tokenizeMultimodal(bridge: NativeLlamaBridge, prompt: PromptInput): Long {
        if (projector == 0L) {
            throw InvalidInputException("this LlamaEngine has no multimodal projector; set LlamaEngineOptions.projectorPath")
        }
        if (!loadedState().supportsVision) throw InvalidInputException("the loaded projector does not accept images")
        val text = prompt.textWithMarkers(bridge.mtmdDefaultMarker())
        val result = bridge.mtmdTokenize(projector, text, prompt.images.map { it.toRaw() }, prompt.addSpecial, prompt.parseSpecial)
        bridge.check(result.status, "kggml_llama_mtmd_tokenize")
        return result.handle
    }

    /**
     * Starts a new session with [chunks] (text + images), leaving the logits of the last prompt token readable, and
     * frees [chunks]. Image positions have no token id: the session records them as [IMAGE_POSITION], which never
     * matches a prompt token, so no later prompt reuses them as a prefix.
     */
    private suspend fun evaluateMultimodal(bridge: NativeLlamaBridge, chunks: Long) {
        val result = try {
            clearSessionOnThread(bridge)
            bridge.mtmdEvalChunks(projector, context, chunks, 0, SEQ, true)
        } finally {
            bridge.mtmdChunksFree(chunks)
        }
        if (result.status != LlamaStatus.OK) {
            bestEffort { clearSessionOnThread(bridge) } // drop partially evaluated chunks
            throwOnFailure(bridge, result.status, "kggml_llama_mtmd_eval_chunks")
        }
        session.set(IntArray(maxOf(result.value, 16)) { IMAGE_POSITION }, result.value)
    }

    /** Evaluates the part of [tokens] not already in the session, leaving the logits of the last token readable. */
    private suspend fun evaluatePrompt(bridge: NativeLlamaBridge, tokens: IntArray, options: GenerationOptions) {
        var keep = if (options.reusePromptCache) session.commonPrefix(tokens) else 0
        // At least the last prompt token is re-evaluated: its logits are not part of the KV cache.
        if (keep == tokens.size) keep--
        if (keep == 0) {
            clearSessionOnThread(bridge)
        } else if (keep < session.length) {
            truncateSession(bridge, keep)
        }
        val status = bridge.decode(context, tokens, keep, tokens.size - keep, keep, SEQ, true)
        if (status != LlamaStatus.OK) {
            bestEffort { truncateSession(bridge, keep) } // drop a partially evaluated batch
            throwOnFailure(bridge, status, "kggml_llama_decode")
        }
        session.append(tokens, keep, tokens.size - keep)
    }

    private suspend fun generateTokens(
        bridge: NativeLlamaBridge,
        sampler: Long,
        options: GenerationOptions,
        nCtx: Int,
        shift: GenerationShift?,
        out: ProducerScope<TokenEvent>,
    ) {
        val decoder = Utf8StreamDecoder()
        val text = StringBuilder()
        val maxStop = options.stopSequences.maxOfOrNull { it.length } ?: 0
        val one = IntArray(1)
        var produced = 0
        while (true) {
            currentCoroutineContext().ensureActive()
            if (options.maxTokens != GenerationOptions.UNLIMITED && produced >= options.maxTokens) {
                return out.send(TokenEvent.Completed(produced, StopReason.MAX_TOKENS))
            }
            val sampled = bridge.samplerSample(sampler, context)
            bridge.check(sampled.status, "kggml_llama_sampler_sample")
            val token = sampled.value
            if (bridge.tokenIsEog(model, token)) return out.send(TokenEvent.Completed(produced, StopReason.END_OF_GENERATION))

            val pieceText = decoder.decode(piece(bridge, token, options.renderSpecialTokens))
            out.send(TokenEvent.Token(produced, token, pieceText))
            produced++
            // While `send` was suspended the engine thread was free: close() may have released every native handle.
            if (isClosed) throw InferenceCancelledException("LlamaEngine was closed during generation")
            if (maxStop > 0) {
                val searchFrom = maxOf(0, text.length - maxStop + 1)
                text.append(pieceText)
                if (options.stopSequences.any { text.indexOf(it, searchFrom) >= 0 }) {
                    return out.send(TokenEvent.Completed(produced, StopReason.STOP_SEQUENCE))
                }
                if (text.length > STOP_WINDOW + maxStop) text.deleteRange(0, text.length - maxStop)
            }
            if (session.length >= nCtx && !shiftContext(bridge, shift, nCtx)) {
                return out.send(TokenEvent.Completed(produced, StopReason.CONTEXT_FULL))
            }

            one[0] = token
            var status = bridge.decode(context, one, 0, 1, session.length, SEQ, true)
            if (status == LlamaStatus.BUFFER_TOO_SMALL) {
                // No free KV slot: drop the failed batch, then shift and retry the token once (#290).
                bestEffort { truncateSession(bridge, session.length) }
                if (!shiftContext(bridge, shift, nCtx)) return out.send(TokenEvent.Completed(produced, StopReason.CONTEXT_FULL))
                status = bridge.decode(context, one, 0, 1, session.length, SEQ, true)
                if (status == LlamaStatus.BUFFER_TOO_SMALL) {
                    bestEffort { truncateSession(bridge, session.length) }
                    return out.send(TokenEvent.Completed(produced, StopReason.CONTEXT_FULL))
                }
            }
            if (status != LlamaStatus.OK) {
                bestEffort { truncateSession(bridge, session.length) }
                throwOnFailure(bridge, status, "kggml_llama_decode")
            }
            session.append(one, 0, 1)
            shift?.reply?.append(one, 0, 1)
        }
    }

    /**
     * Makes room in a full context (#290): discards positions as [shift] says, from the KV cache and the session.
     * Returns `false`, with nothing changed, when the generation does not shift ([shift] `null`), the model cannot or
     * the session holds images (both logged once per engine), or nothing is left to discard.
     */
    private fun shiftContext(bridge: NativeLlamaBridge, shift: GenerationShift?, nCtx: Int): Boolean {
        if (shift == null) return false
        val loaded = loadedState()
        val unsupported = when {
            !loaded.supportsContextShift -> "the model's memory cannot shift (M-RoPE, recurrent or hybrid model)"
            session.containsValue(IMAGE_POSITION) -> "the session holds images"
            else -> null
        }
        if (unsupported != null) {
            if (shiftWarned.compareAndSet(expectedValue = false, newValue = true)) {
                diagnostics.log("kggml-llama: context shifting is off for this generation, $unsupported; it ends with CONTEXT_FULL")
            }
            return false
        }
        val length = session.length
        val bos = if (length > 0 && session[0] == loaded.info.bosToken) 1 else 0
        val fraction = shift.shift.discardFraction
        val chat = shift.chat
        val reply = shift.reply
        val turn = if (chat != null && chat.turnAligned && reply != null) {
            ChatHistoryTrimmer({ 0 }, { chatTokens(bridge, it, chat.options, generationPrompt = true) })
                .shift(chat.conversation, session.snapshot(), length, reply.snapshot(), fraction)
        } else {
            null
        }
        val keep = when {
            chat == null -> shift.shift.keepFor(shift.promptLength, bos)
            else -> chat.systemTokens?.takeIf { it.isNotEmpty() && session.commonPrefix(it) == it.size }?.size ?: bos
        }
        val plan = turn?.plan ?: tokenShiftPlan(length, keep, bos, fraction, nCtx) ?: return false
        bridge.check(bridge.memorySeqShift(context, SEQ, plan.keep, plan.discard), "kggml_llama_memory_seq_shift")
        session.remove(plan.keep, plan.discard)
        if (chat != null) {
            if (turn != null) {
                chat.conversation = ChatConversation.of(turn.messages)
                setDroppedPrefix(droppedPrefix + turn.dropped)
            } else {
                // The cache now holds a cut inside a message: no rendering matches it any more.
                chat.turnAligned = false
                setDroppedPrefix(emptyList())
            }
        }
        return true
    }

    /**
     * Runs [call] on context [ctx] with the native abort wired to the calling coroutine's job: cancelling it (or
     * [abortActiveGeneration] / [close]) makes llama.cpp stop at its next abort poll. The abort latch is cleared once
     * on entry and stays armed for the whole call, so an abort landing between two decodes is not lost.
     */
    private suspend inline fun <T> abortable(bridge: NativeLlamaBridge, ctx: Long, call: () -> T): T {
        val job = currentCoroutineContext().job
        bridge.clearAbort(ctx)
        abortGate.arm(ctx)
        // onCancelling = true: the handler must run while this thread is still blocked in native code.
        @OptIn(InternalCoroutinesApi::class)
        val registration = job.invokeOnCompletion(onCancelling = true, invokeImmediately = true) { cause ->
            if (cause != null) abortActiveGeneration()
        }
        try {
            return call()
        } finally {
            registration.dispose()
            abortGate.disarm()
        }
    }

    /** Throws the right exception for a non-OK [status]. Must run right after the native call. */
    private suspend fun throwOnFailure(bridge: NativeLlamaBridge, status: Int, operation: String) {
        if (status == LlamaStatus.OK) return
        val error = bridge.nativeError(status, operation, activeBackend)
        if (status == LlamaStatus.CANCELLED) {
            currentCoroutineContext().ensureActive() // caller cancelled -> CancellationException
            if (isClosed) throw InferenceCancelledException("LlamaEngine was closed during generation", error)
        }
        throw error
    }

    /** Constants and factory functions of [LlamaEngine]. */
    public companion object {
        /**
         * Stands for one image in a multimodal prompt (libmtmd's default media marker).
         *
         * Experimental: vision input follows libmtmd, whose API and marker conventions are still changing upstream.
         */
        @ExperimentalKggmlApi
        public const val MEDIA_MARKER: String = "<__media__>"

        /** Session entry of a KV-cache position that holds an image embedding (never a valid token id). */
        private const val IMAGE_POSITION = -1
        private const val SEQ = 0
        private const val STOP_WINDOW = 4096
        private val nextInstanceId = AtomicInt(0)

        /**
         * Names accepted by [ChatTemplate.Builtin]: llama.cpp's built-in chat formats (`llama_chat_builtin_templates`),
         * e.g. `chatml`, `gemma`, `llama3`.
         *
         * Experimental: the chat API (#289) is new and may still change.
         *
         * @throws com.donfuldauer.kggml.core.NativeFailureException if the native libraries cannot be loaded.
         */
        @ExperimentalKggmlApi
        public fun builtinChatTemplates(): List<String> = LlamaBridgeHolder.platform.get().chatBuiltinTemplates()

        /** Version information of the loaded native llama library. */
        public fun nativeInfo(): LlamaNativeInfo = nativeInfo(LlamaBridgeHolder.platform.get())

        internal fun nativeInfo(bridge: NativeLlamaBridge): LlamaNativeInfo = LlamaNativeInfo(
            moduleVersion = bridge.moduleVersion(),
            llamaCppVersion = bridge.upstreamVersion(),
            llamaCppCommit = bridge.upstreamCommit(),
            systemInfo = bridge.systemInfo(),
        )

        internal suspend fun open(
            modelPath: String,
            backendConfig: BackendConfig,
            contextConfig: LlamaContextConfig,
            options: LlamaEngineOptions,
            bridges: LlamaBridgeHolder,
            availableBackends: () -> Set<ComputeBackend>,
            dispatcherFactory: SerialDispatcherFactory,
            autoPolicy: LlamaAutoPolicy = LlamaAutoPolicy.BEST_AVAILABLE,
            diagnostics: BackendDiagnostics = BackendDiagnostics.Runtime,
        ): LlamaEngine {
            require(modelPath.isNotEmpty()) { "modelPath must not be empty" }
            val engine = LlamaEngine(
                modelPath,
                backendConfig,
                contextConfig,
                options,
                bridges,
                availableBackends,
                dispatcherFactory,
                autoPolicy,
                diagnostics,
            )
            engine.start()
            return engine
        }
    }
}

/** The native context parameters of a [LlamaEngine] context of [length] tokens (the embedding context when [embeddings]). */
private fun llamaContextParams(
    backendConfig: BackendConfig,
    contextConfig: LlamaContextConfig,
    length: Int,
    batch: Int,
    embeddings: Boolean,
): RawContextParams {
    val threads = if (backendConfig.cpuThreads == BackendConfig.AUTO_THREADS) 0 else backendConfig.cpuThreads
    return RawContextParams(
        contextLength = length,
        batchSize = batch,
        microBatchSize = if (embeddings) batch else contextConfig.microBatchSize,
        maxSequences = 1,
        threads = threads,
        batchThreads = threads,
        flashAttention = flashAttentionMode(backendConfig),
        embeddings = embeddings,
        pooling = if (embeddings) contextConfig.embeddingPooling.nativeValue else LlamaPooling.MODEL_DEFAULT.nativeValue,
    )
}

/** The libmtmd parameters of a projector on [backend] for an engine built with [config] and [options]. */
private fun projectorParams(config: BackendConfig, options: LlamaEngineOptions, backend: ComputeBackend): RawMtmdParams =
    RawMtmdParams(
        backend = LlamaBackendKind.of(backend),
        threads = if (config.cpuThreads == BackendConfig.AUTO_THREADS) 0 else config.cpuThreads,
        flashAttention = flashAttentionMode(config),
        imageMinTokens = options.imageMinTokens,
        imageMaxTokens = options.imageMaxTokens,
        warmup = false,
    )

/** The public [LlamaModelInfo] of a `kggml_llama_model_get_info()` result and the model's [description]. */
private fun RawModelInfo.toModelInfo(description: String): LlamaModelInfo = LlamaModelInfo(
    description = description,
    vocabularySize = vocabularySize,
    trainContextLength = trainContextLength,
    embeddingSize = embeddingSize,
    layerCount = layerCount,
    parameterCount = parameterCount,
    sizeBytes = sizeBytes,
    bosToken = bos,
    eosToken = eos,
    hasEncoder = hasEncoder,
)

/** The bytes of every array, in order, in one array. */
private fun List<ByteArray>.concatenate(): ByteArray {
    val out = ByteArray(sumOf { it.size })
    var p = 0
    for (b in this) {
        b.copyInto(out, p)
        p += b.size
    }
    return out
}

/** Collects a generation flow into its [GenerationResult]; a [TokenEvent.Error] is thrown. */
private suspend fun Flow<TokenEvent>.collectResult(): GenerationResult {
    val text = StringBuilder()
    val tokens = ArrayList<Int>()
    var reason: StopReason? = null
    collect { event ->
        when (event) {
            is TokenEvent.Token -> {
                text.append(event.text)
                tokens += event.tokenId
            }
            is TokenEvent.Completed -> reason = event.stopReason
            is TokenEvent.Error -> throw event.exception
        }
    }
    return GenerationResult(text.toString(), tokens.toIntArray(), reason ?: error("generation ended without completion"))
}

/**
 * Runs a best-effort cleanup step (dropping a partially evaluated batch from the KV cache) whose own failure must not
 * replace the outcome being reported to the caller.
 */
private inline fun bestEffort(cleanup: () -> Unit) {
    val _ = runCatching(cleanup)
}
