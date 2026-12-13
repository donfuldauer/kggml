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
import com.donfuldauer.kggml.core.TokenLogprobs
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
 * runs on, enabling image prompts (see [LlamaEngine.generate] with images). Projectors need the multimodal add-on
 * (`com.donfuldauer:kggml-llama-multimodal`, installed with `LlamaMultimodal.install()`); without it the engine fails
 * with [com.donfuldauer.kggml.core.InvalidInputException] before the model loads. If the GPU refuses the projector weights,
 * the load fails with [com.donfuldauer.kggml.core.BackendUnavailableException], or, with
 * [LlamaEngineOptions.allowBackendFallback], the model and projector are loaded again on the next backend (the CPU).
 *
 * With [BackendConfig.useDeviceProfile] (the default), the settings left on automatic are first filled from Kggml's
 * measured profile for this device, when one exists; the engine's `backendConfig` shows the result.
 *
 * The KV cache is stored as F16; see the overload with a [KvCacheConfig] for 8-bit or 4-bit caches.
 *
 * @throws com.donfuldauer.kggml.core.ModelLoadException if the file is missing or not a loadable GGUF model, or
 *   the projector is missing or does not match the model.
 * @throws com.donfuldauer.kggml.core.InvalidInputException if a projector is set without the multimodal add-on
 *   installed.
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
 * [LlamaEngine] factory with a [kvCache] storage configuration; otherwise identical to the factory without it.
 *
 * A quantized [KvCacheConfig.valueType] needs flash attention: [BackendConfig.useFlashAttention] `null` lets llama.cpp
 * turn it on, and a device profile that would turn it off (see [BackendConfig.useDeviceProfile]) is not applied to
 * that setting. Every context the engine creates for generation uses [kvCache], also after a backend fallback; the
 * context of [LlamaEngine.embed] stays F16.
 *
 * Experimental (#295): llama.cpp marks the KV cache types experimental.
 *
 * @param modelPath path of the GGUF model.
 * @param kvCache the KV cache storage types, see [LlamaEngine.kvCacheConfig].
 * @param backendConfig compute backend settings.
 * @param contextConfig context window and batch settings.
 * @param options LLM-specific construction options.
 * @throws IllegalArgumentException if [KvCacheConfig.valueType] is quantized and [BackendConfig.useFlashAttention] is
 *   `false`.
 * @throws InvalidInputException if the model cannot use the types (a head size that is not a multiple of the block
 *   size, or unequal types on an MLA model).
 * @throws com.donfuldauer.kggml.core.ModelLoadException as the factory without [kvCache].
 * @throws com.donfuldauer.kggml.core.BackendUnavailableException as the factory without [kvCache].
 * @throws com.donfuldauer.kggml.core.OutOfMemoryException as the factory without [kvCache].
 * @throws com.donfuldauer.kggml.core.NativeFailureException as the factory without [kvCache].
 */
@ExperimentalKggmlApi
public suspend fun LlamaEngine(
    modelPath: String,
    kvCache: KvCacheConfig,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    contextConfig: LlamaContextConfig = LlamaContextConfig.DEFAULT,
    options: LlamaEngineOptions = LlamaEngineOptions(),
): LlamaEngine {
    requireFlashAttentionFor(kvCache, backendConfig)
    return LlamaEngine.open(
        modelPath = modelPath,
        backendConfig = kvCacheProfiled(kvCache, DeviceProfiles.apply(DeviceProfiles.LLAMA, backendConfig)),
        contextConfig = contextConfig,
        options = options,
        bridges = LlamaBridgeHolder.platform,
        availableBackends = { platformAvailableBackends() },
        dispatcherFactory = SerialDispatcherFactory.Default,
        autoPolicy = platformLlamaAutoPolicy(),
        diagnostics = BackendDiagnostics.Runtime,
        kvCache = kvCache,
    )
}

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
    /** The effective context window and whether it can shift (#290). */
    val window: ContextWindow,
    override val supportsVision: Boolean,
    val chatTemplate: String?,
) : LoadedModelView {
    val backend: ComputeBackend get() = outcome.backend
    override val contextLength: Int get() = window.length
    override val supportsContextShift: Boolean get() = window.canShift
    override val bosToken: Int get() = info.bosToken
    override val modelHasTemplate: Boolean get() = chatTemplate != null
}

/** What [LlamaEngine]'s single decode path evaluates: a prompt, its images, and how to tokenize it. */
internal class PromptInput(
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
    /** The KV cache storage types of the generation context (F16 from the factory without `kvCache`). Experimental (#295). */
    @property:ExperimentalKggmlApi
    public val kvCacheConfig: KvCacheConfig = KvCacheConfig.DEFAULT,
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

    /** The LoRA adapters of [LlamaEngineOptions.loraAdapters] (#296), in order; freed in [freeAll] after the contexts. */
    private var loras: LongArray = LongArray(0)

    /** [RawLoraInfo.identity] of each adapter in [loras]. */
    private var loraIdentities: LongArray = LongArray(0)

    /** The adapters' current scales, readable from any thread ([loraScales]). */
    private val currentLoraScales = AtomicReference(options.loraAdapters.map { it.scale })

    /** [LoraDigest] of the active adapters, part of every saved session. */
    private var adapterDigest: Long = 0L

    /** Parsed chat templates of [model]: created lazily, freed in [freeAll] before the model. */
    private val chatTemplates = ChatTemplateCache()

    /**
     * Sampler of the generation in progress, freed exactly once (via `exchange`) by the generation itself or by
     * [freeAll] if the engine closes first: after close the generation may resume off the engine thread.
     */
    private val activeSampler = AtomicLong(0L)

    /** Log-probabilities of the sampled tokens (#298), with a cache of the alternatives' pieces; cleared in [freeAll]. */
    private val logprobReader = LogprobReader()
    private var fingerprint = SessionCodec.Fingerprint(0, 0, 0)

    /** Tokens currently held in sequence 0 of the KV cache. */
    private val session = SessionTokens()

    private val shifting = EngineContextShift(
        LlamaShiftHost(bridges, chatTemplates, session, diagnostics) { ShiftHandles(model, context, projector, loadedState()) },
    )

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

    /** `true` if the loaded model and context can shift ([ContextShift], which lists the exceptions). Experimental (#290). */
    @ExperimentalKggmlApi
    public val supportsContextShift: Boolean
        get() = loadedState().supportsContextShift

    /**
     * Messages after the SYSTEM messages that [chat] with [ChatOptions.contextShift] discarded, `0` when none (see
     * [ChatOptions.contextShift]); readable from any thread. Experimental (#290).
     */
    @ExperimentalKggmlApi
    public val chatDroppedMessages: Int
        get() = shifting.droppedMessages

    /**
     * The current scale of each adapter of [LlamaEngineOptions.loraAdapters], in order (initially their
     * [LlamaLoraAdapter.scale]); readable from any thread. Experimental (#296).
     */
    @ExperimentalKggmlApi
    public val loraScales: List<Float>
        get() = currentLoraScales.load()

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
        generation(options, null) { PromptInput.raw(prompt, emptyList(), options).also { shifting.reset() } }

    /**
     * [generate] that shifts the context instead of stopping with [StopReason.CONTEXT_FULL], as [contextShift] says.
     * Experimental (#290). @throws IllegalStateException immediately if the engine is closed.
     */
    @ExperimentalKggmlApi
    public fun generate(prompt: String, options: GenerationOptions, contextShift: ContextShift): Flow<TokenEvent> =
        generation(options, contextShift) { PromptInput.raw(prompt, emptyList(), options).also { shifting.reset() } }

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
        generation(options, null) { PromptInput.raw(prompt, attached, options).also { shifting.reset() } }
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
     * - **Long conversations.** [ChatOptions.contextShift] discards the oldest whole exchanges instead of stopping with
     *   [StopReason.CONTEXT_FULL] or rejecting a conversation that does not fit (#290).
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
        return generation(options, chatOptions.contextShift) { shifting.chatPrompt(conversation, options, chatOptions) }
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
    ): GenerationResult = chat(messages, options, chatOptions).collectResult(options)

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
        input: suspend (NativeLlamaBridge) -> PromptInput,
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

    /** Runs the shifting [generate] to completion (experimental, #290); throws as [generateText] without it. */
    @ExperimentalKggmlApi
    public suspend fun generateText(prompt: String, options: GenerationOptions, contextShift: ContextShift): GenerationResult =
        generate(prompt, options, contextShift).collectResult(options)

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
    ): GenerationResult = generate(prompt, images, options).collectResult(options)

    /**
     * Tokenizes UTF-8 [text] with the model's vocabulary.
     *
     * @param addSpecial add BOS/EOS as the model requires.
     * @param parseSpecial parse control tokens written as text.
     */
    public suspend fun tokenize(text: String, addSpecial: Boolean = false, parseSpecial: Boolean = false): IntArray =
        serial { bridges.get().tokenizeText(model, text, addSpecial, parseSpecial) }

    /** Concatenates the pieces of [tokens] and decodes them as UTF-8. */
    public suspend fun detokenize(tokens: IntArray, renderSpecial: Boolean = false): String = serial {
        val bridge = bridges.get()
        tokens.map { bridge.piece(model, it, renderSpecial) }.concatenate().decodeToString()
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
        val tokens = bridge.tokenizeText(model, text, addSpecial = true, parseSpecial = false)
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
     * The evaluation runs in `llama_decode()` calls of at most [LlamaContextConfig.batchSize] tokens and, with
     * [LlamaContextConfig.maxOutputs] set, at most that many scored rows each (#395): a small cap means more, narrower
     * calls, which is slower for long spans and gives the rows that [LlamaContextConfig.batchSize] `= maxOutputs` would
     * (logits of quantized models vary slightly with the batch width).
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
        shifting.reset()
        clearSessionOnThread(bridge)
        val result =
            abortable(bridge, context) {
                bridge.score(context, RawScoreRequest(tokens, SESSION_SEQ, firstScored, topK, queries.flatten(width), width))
            }
        if (result.status != LlamaStatus.OK) {
            // drop a partially evaluated batch
            throwAfterCleanup(bridge, result.status, "kggml_llama_score") { clearSessionOnThread(bridge) }
        }
        session.set(tokens.copyOf(), tokens.size)
        result.toTokenScores(firstScored, topK, width)
    }

    /**
     * Serializes the session (token history + KV cache of the conversation) after all queued work.
     *
     * Experimental: the snapshot is llama.cpp's state format, which changes with upstream bumps.
     *
     * @return an opaque blob for [restoreSession] on an engine with the same model, the same [kvCacheConfig] and a
     *   context at least as large.
     */
    @ExperimentalKggmlApi
    public suspend fun saveSession(): ByteArray = serial {
        val bridge = bridges.get()
        val state = bridge.stateSave(context, SESSION_SEQ)
        bridge.check(state.status, "kggml_llama_state_save")
        SessionCodec.encode(fingerprint, SessionCodec.CacheTypes.of(kvCacheConfig), session.snapshot(), state.bytes, adapterDigest)
    }

    /**
     * Replaces the session with one saved by [saveSession]. A following [generate] whose prompt starts with the
     * restored tokens only evaluates the remainder.
     *
     * Experimental: the snapshot is llama.cpp's state format, which changes with upstream bumps.
     *
     * A session is tied to the KV cache types ([kvCacheConfig]) of the engine that saved it: one saved with other types
     * is rejected before the current session is touched. So are its active LoRA adapters (#296): a session saved with
     * other adapter files or [loraScales] (adapters at scale `0` do not count) is rejected; the same adapter file at
     * another path is the same adapter.
     *
     * @throws InvalidInputException if [session] is corrupt, belongs to a different model, other KV cache types or
     *   other active LoRA adapters, or
     *   does not fit this engine's context. A container rejected before reaching llama.cpp leaves the current session untouched; if
     *   llama.cpp rejects the KV-cache payload, the session is empty afterwards.
     */
    @ExperimentalKggmlApi
    public suspend fun restoreSession(session: ByteArray): Unit = serial {
        val bridge = bridges.get()
        val decoded = SessionCodec.decode(session)
        if (decoded.fingerprint != fingerprint) {
            throw InvalidInputException("session was saved with a different model (${decoded.fingerprint} != $fingerprint)")
        }
        decoded.requireCacheTypes(SessionCodec.CacheTypes.of(kvCacheConfig))
        if (decoded.adapterDigest != adapterDigest) {
            throw InvalidInputException("session was saved with different LoRA adapters or scales")
        }
        if (decoded.tokens.size > contextLength) {
            throw InvalidInputException("session holds ${decoded.tokens.size} tokens; the context fits $contextLength")
        }
        shifting.reset()
        clearSessionOnThread(bridge)
        try {
            bridge.check(bridge.stateLoad(context, SESSION_SEQ, decoded.nativeState), "kggml_llama_state_load")
            val posMax = bridge.memorySeqPosMax(context, SESSION_SEQ)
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

    /**
     * Sets the scale of every adapter of [LlamaEngineOptions.loraAdapters] (index-aligned with it; `0` disables an
     * adapter without unloading it, negative values subtract it), on the generation context and the [embed] context.
     * Runs on the engine thread after queued work. When the set of active adapters or one of their scales changes, the
     * session (KV cache and token history) is cleared, because its keys and values were computed with the old weights:
     * the next [generate] evaluates its whole prompt. Setting the current scales again keeps the session.
     *
     * Experimental (#296).
     *
     * @throws IllegalArgumentException if [scales] has another size than [LlamaEngineOptions.loraAdapters] or a value
     *   that is not finite.
     * @throws IllegalStateException if the engine is closed.
     */
    @ExperimentalKggmlApi
    public suspend fun setLoraScales(scales: List<Float>) {
        val adapters = options.loraAdapters.size
        require(scales.size == adapters) { "expected $adapters scales (one per LoRA adapter), got ${scales.size}" }
        scales.forEachIndexed { i, scale -> require(scale.isFinite()) { "scale $i must be finite, was $scale" } }
        val requested = scales.toList()
        serial { applyLoraScales(bridges.get(), requested) }
    }

    /** Empties the session (KV cache and token history). */
    public suspend fun clearSession(): Unit = serial { clearSessionOnThread(bridges.get()).also { shifting.reset() } }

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
        // A projector needs the multimodal add-on (#450): fail before the model loads.
        if (options.projectorPath != null && !bridge.mtmdAvailable()) throw LlamaAddons.multimodalMissing()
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
            loadLoras(bridge, newModel, requested)
            val template = bridge.modelChatTemplateOrNull(newModel, requested)
            val info = raw.toModelInfo(bridge.modelDescription(newModel))
            val created = bridge.contextCreate(
                newModel,
                llamaContextParams(backendConfig, contextConfig, contextConfig.contextLength, contextConfig.batchSize, kvCacheConfig),
            )
            // A GPU context that failed its warm-up (#223) or a projector the GPU refused (#276): try the next backend.
            val adopted = created.status != LlamaStatus.BACKEND_UNAVAILABLE || !mayFallBack
            if (adopted) {
                bridge.check(created.status, "kggml_llama_context_create", requested)
                context = created.handle
                setLorasOn(bridge, context, currentLoraScales.load())
            } else {
                fallback.failed(requested, bridge::lastError) // the thread-local message of the failed context create
            }
            val nCtx = if (adopted) bridge.contextSize(context) else null
            nCtx?.let { bridge.check(it.status, "kggml_llama_context_n_ctx", requested) }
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
                        window = ContextWindow(nCtx.value, bridge.contextCanShift(context, requested)),
                        supportsVision = vision,
                        chatTemplate = template,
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
            fallback.failed(backend, bridge::mtmdLastError) // the thread-local message of the refused projector
            return null
        }
        bridge.check(created.status, "kggml_llama_mtmd_init", backend)
        projector = created.handle
        val caps = bridge.mtmdCaps(projector)
        bridge.check(caps.status, "kggml_llama_mtmd_get_caps", backend)
        return caps.vision
    }

    private fun ensureEmbeddingContext(bridge: NativeLlamaBridge): Long {
        if (embeddingContext != 0L) return embeddingContext
        val length = contextConfig.embeddingContextLength
        // n_batch = n_ubatch = the whole window: pooled (non-causal) embeddings need the input in one micro-batch.
        val created = bridge.contextCreate(model, llamaContextParams(backendConfig, contextConfig, length, length, kvCache = null))
        bridge.check(created.status, "kggml_llama_context_create (embeddings)", activeBackend)
        embeddingContext = created.handle
        // A fine-tuned embedder's adapter applies to embed() too (#296).
        setLorasOn(bridge, embeddingContext, currentLoraScales.load())
        return embeddingContext
    }

    /**
     * Loads [LlamaEngineOptions.loraAdapters] for [newModel] (#296). [loras] holds every loaded handle as it goes, so
     * [freeAll] frees them when a later one fails. An adapter failure is never a backend failure: it does not fall back.
     */
    private fun loadLoras(bridge: NativeLlamaBridge, newModel: Long, backend: ComputeBackend) {
        val adapters = options.loraAdapters
        loras = LongArray(adapters.size)
        loraIdentities = LongArray(adapters.size)
        adapters.forEachIndexed { i, adapter ->
            val loaded = bridge.loraLoad(newModel, adapter.path)
            bridge.check(loaded.status, "kggml_llama_lora_load", backend)
            loras[i] = loaded.handle
            val info = bridge.loraInfo(loaded.handle)
            bridge.check(info.status, "kggml_llama_lora_get_info", backend)
            loraIdentities[i] = info.identity
        }
        adapterDigest = LoraDigest.of(loraIdentities, currentLoraScales.load())
    }

    /** Sets [loras] with [scales] on [ctx]; nothing without adapters. */
    private fun setLorasOn(bridge: NativeLlamaBridge, ctx: Long, scales: List<Float>) {
        if (loras.isEmpty()) return
        bridge.check(bridge.contextSetLoras(ctx, loras, scales.toFloatArray()), "kggml_llama_context_set_loras")
    }

    /** [setLoraScales] on the engine thread: applies [scales] to both contexts, clearing the session if they changed. */
    private fun applyLoraScales(bridge: NativeLlamaBridge, scales: List<Float>) {
        val previous = currentLoraScales.load()
        if (loras.isEmpty() || LoraDigest.active(previous) == LoraDigest.active(scales)) {
            currentLoraScales.store(scales) // the same active adapters and scales: the session stays valid
            return
        }
        try {
            setLorasOn(bridge, context, scales)
            if (embeddingContext != 0L) setLorasOn(bridge, embeddingContext, scales)
        } catch (failure: Throwable) {
            // Best effort back to the previous weights; the session is dropped either way.
            runCatching {
                setLorasOn(bridge, context, previous)
                if (embeddingContext != 0L) setLorasOn(bridge, embeddingContext, previous)
            }.onFailure(failure::addSuppressed)
            runCatching { clearSessionOnThread(bridge) }.onFailure(failure::addSuppressed)
            throw failure
        }
        currentLoraScales.store(scales)
        adapterDigest = LoraDigest.of(loraIdentities, scales)
        // Keys and values in the KV cache were computed with the previous weights.
        shifting.reset()
        clearSessionOnThread(bridge)
    }

    private fun freeAll() {
        // No abort may reach a context once it is freed (a generation suspended in `send` keeps the gate armed).
        abortGate.disarm()
        val bridge = runCatching { bridges.get() }.getOrNull() ?: return
        activeSampler.exchange(0L).let { if (it != 0L) bridge.samplerFree(it) }
        logprobReader.clear()
        // Chat templates are created from the model: freed before it, like every other child object.
        chatTemplates.free(bridge)
        if (embeddingContext != 0L) bridge.contextFree(embeddingContext)
        if (context != 0L) bridge.contextFree(context)
        if (projector != 0L) bridge.mtmdFree(projector)
        // After every context they were set on, before their model (#296).
        loras.forEach { if (it != 0L) bridge.loraFree(it) }
        loras = LongArray(0)
        if (model != 0L) bridge.modelFree(model)
        embeddingContext = 0L
        context = 0L
        projector = 0L
        model = 0L
        session.set(IntArray(0), 0)
    }

    /**
     * Drops KV-cache positions `>= length` and the matching token history. Also used after a failed decode, whose
     * partially evaluated batch sits in the KV cache beyond the tracked session.
     *
     * The memory of a recurrent or hybrid model (Mamba, RWKV, Qwen3.5, ...) keeps no state per position, so it refuses
     * to remove the end of a sequence (`KGGML_STATUS_INVALID_ARGUMENT`, nothing changed) unless the cut is within the
     * few rollback states it may keep. Then the whole session is cleared instead (#388): read [session]'s length
     * afterwards for what is left.
     */
    private fun truncateSession(bridge: NativeLlamaBridge, length: Int) {
        val status = bridge.memorySeqRemove(context, SESSION_SEQ, length, -1)
        if (status == LlamaStatus.INVALID_ARGUMENT) return clearSessionOnThread(bridge)
        bridge.check(status, "kggml_llama_memory_seq_rm")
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
        input: suspend (NativeLlamaBridge) -> PromptInput,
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
                promptTokens = bridge.tokenizeText(model, prompt.text, prompt.addSpecial, prompt.parseSpecial)
                if (promptTokens.isEmpty()) throw InvalidInputException("prompt produced no tokens")
                if (promptTokens.size >= nCtx) {
                    throw InvalidInputException("prompt is ${promptTokens.size} tokens; the context fits $nCtx (incl. output)")
                }
            } else {
                chunks = bridge.tokenizeMultimodal(projector, loadedState().supportsVision, prompt)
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
                    acceptPromptHistory(bridge, sampler, promptTokens, options)
                }
                val shift = shifting.begin(contextShift, promptTokens.size, prompt.chat)
                generateTokens(bridge, sampler, options, shift, out)
            }
        } catch (e: InferenceException) {
            out.send(TokenEvent.Error(e))
        } finally {
            if (chunks != 0L) bridge.mtmdChunksFree(chunks)
            activeSampler.exchange(0L).let { if (it != 0L) bridge.samplerFree(it) }
        }
    }

    /**
     * Starts a new session with [chunks] (text + images), leaving the logits of the last prompt token readable, and
     * frees [chunks]. Image positions have no token id: the session records them as [IMAGE_POSITION], which never
     * matches a prompt token, so no later prompt reuses them as a prefix.
     */
    private suspend fun evaluateMultimodal(bridge: NativeLlamaBridge, chunks: Long) {
        val result = try {
            clearSessionOnThread(bridge)
            bridge.mtmdEvalChunks(projector, context, chunks, 0, SESSION_SEQ, true)
        } finally {
            bridge.mtmdChunksFree(chunks)
        }
        if (result.status != LlamaStatus.OK) {
            // drop partially evaluated chunks
            throwAfterCleanup(bridge, result.status, "kggml_llama_mtmd_eval_chunks") { clearSessionOnThread(bridge) }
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
            keep = session.length // 0 if the model's memory could not drop the diverging tail (#388)
        }
        val status = bridge.decode(context, tokens, keep, tokens.size - keep, keep, SESSION_SEQ, true)
        if (status != LlamaStatus.OK) {
            // drop a partially evaluated batch
            throwAfterCleanup(bridge, status, "kggml_llama_decode") { truncateSession(bridge, keep) }
        }
        session.append(tokens, keep, tokens.size - keep)
    }

    private suspend fun generateTokens(
        bridge: NativeLlamaBridge,
        sampler: Long,
        options: GenerationOptions,
        shift: GenerationShift?,
        out: ProducerScope<TokenEvent>,
    ) {
        val nCtx = contextLength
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

            val pieceText = decoder.decode(bridge.piece(model, token, options.renderSpecialTokens))
            out.send(TokenEvent.Token(produced, token, pieceText, logprobReader.readIfRequested(bridge, model, sampler, options)))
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
            one[0] = token
            var failure: InferenceException? = null
            // The diagnostic is read before decodeNext's cleanup replaces it (#387).
            val status = shifting.decodeNext(one, shift, nCtx) { failure = bridge.nativeError(it, "kggml_llama_decode", activeBackend) }
            if (status == LlamaStatus.BUFFER_TOO_SMALL) return out.send(TokenEvent.Completed(produced, StopReason.CONTEXT_FULL))
            if (status != LlamaStatus.OK) {
                bestEffort { truncateSession(bridge, session.length) }
                throwNativeError(status, failure ?: bridge.nativeError(status, "kggml_llama_decode", activeBackend))
            }
        }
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
        // close() sets the flag before it fires the gate: a close() that fired while the gate was not armed yet (or
        // whose request clearAbort just erased) is seen here, so the call is cancelled rather than run (#387).
        if (isClosed) bridge.requestAbort(ctx)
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

    /** Constants and factory functions of [LlamaEngine]. */
    public companion object {
        /**
         * Stands for one image in a multimodal prompt (libmtmd's default media marker).
         *
         * Experimental: vision input follows libmtmd, whose API and marker conventions are still changing upstream.
         */
        @ExperimentalKggmlApi
        public const val MEDIA_MARKER: String = "<__media__>"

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
            kvCache: KvCacheConfig = KvCacheConfig.DEFAULT,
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
                kvCache,
            )
            engine.start()
            return engine
        }
    }
}

/**
 * The native context parameters of a [LlamaEngine] context of [length] tokens: the generation context with the
 * [kvCache] types, or the embedding context (F16) when [kvCache] is `null`.
 */
private fun llamaContextParams(
    backendConfig: BackendConfig,
    contextConfig: LlamaContextConfig,
    length: Int,
    batch: Int,
    kvCache: KvCacheConfig?,
): RawContextParams {
    val embeddings = kvCache == null
    val cache = kvCache ?: KvCacheConfig.DEFAULT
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
        keyCacheType = cache.keyType.ggmlTypeId,
        valueCacheType = cache.valueType.ggmlTypeId,
        // The embedding context outputs every token of its batch: the cap applies to the generation context only.
        maxOutputs = if (embeddings) 0 else contextConfig.maxOutputs ?: 0,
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

/**
 * Collects a generation flow into its [GenerationResult], with the tokens' log-probabilities when [options] asked for
 * them; a [TokenEvent.Error] is thrown.
 */
private suspend fun Flow<TokenEvent>.collectResult(options: GenerationOptions): GenerationResult {
    val text = StringBuilder()
    val tokens = ArrayList<Int>()
    val logprobs = if (options.sampler.topLogprobs > 0) ArrayList<TokenLogprobs>() else null
    var reason: StopReason? = null
    collect { event ->
        when (event) {
            is TokenEvent.Token -> {
                text.append(event.text)
                tokens += event.tokenId
                if (logprobs != null) logprobs += event.logprobs ?: error("token ${event.index} has no log-probabilities")
            }
            is TokenEvent.Completed -> reason = event.stopReason
            is TokenEvent.Error -> throw event.exception
        }
    }
    return GenerationResult(
        text.toString(),
        tokens.toIntArray(),
        reason ?: error("generation ended without completion"),
        logprobs,
    )
}

/**
 * Runs a best-effort cleanup step (dropping a partially evaluated batch from the KV cache) whose own failure must not
 * replace the outcome being reported to the caller.
 */
private inline fun bestEffort(cleanup: () -> Unit) {
    val _ = runCatching(cleanup)
}
