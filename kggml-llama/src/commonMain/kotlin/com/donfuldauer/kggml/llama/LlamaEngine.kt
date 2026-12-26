package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.AbortGate
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceEngine
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelSource
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.SerialExecutor
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import com.donfuldauer.kggml.runtime.BackendOutcome
import com.donfuldauer.kggml.runtime.DeviceProfiles
import com.donfuldauer.kggml.runtime.KggmlRuntime
import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.plusAssign
import kotlin.jvm.JvmName
import kotlin.time.DurationUnit
import kotlin.time.TimeSource
import kotlin.time.measureTime
import kotlinx.coroutines.InternalCoroutinesApi
import kotlinx.coroutines.channels.ProducerScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.emptyFlow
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
 * runs on, enabling media prompts (see [LlamaEngine.generate] with media). Projectors need the multimodal add-on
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
 * @throws IllegalArgumentException if [modelPath] is empty or contains a NUL character.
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
): LlamaEngine {
    requireModelPath(modelPath)
    return LlamaEngine(ModelSource.Path(modelPath), backendConfig, contextConfig, options)
}

/**
 * [LlamaEngine] factory with a [kvCache] storage configuration; otherwise identical to the factory without it.
 *
 * A quantized [KvCacheConfig.valueType] needs flash attention: [BackendConfig.useFlashAttention] `null` lets llama.cpp
 * turn it on, and a device profile that would turn it off (see [BackendConfig.useDeviceProfile]) is not applied to
 * that setting. Every context the engine creates for generation uses [kvCache], also after a backend fallback; the
 * contexts of [LlamaEngine.embed] and [LlamaEngine.rerank] stay F16.
 *
 * Experimental (#295): llama.cpp marks the KV cache types experimental.
 *
 * @param modelPath path of the GGUF model.
 * @param kvCache the KV cache storage types, see [LlamaEngine.kvCacheConfig].
 * @param backendConfig compute backend settings.
 * @param contextConfig context window and batch settings.
 * @param options LLM-specific construction options.
 * @throws IllegalArgumentException if [KvCacheConfig.valueType] is quantized and [BackendConfig.useFlashAttention] is
 *   `false`, or if [modelPath] is empty or contains a NUL character.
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
    requireModelPath(modelPath)
    return LlamaEngine(ModelSource.Path(modelPath), backendConfig, contextConfig, options, kvCache)
}

/**
 * [LlamaEngine] factory for a model that is not a file of its own: a part of an open file ([ModelSource.FileDescriptor],
 * e.g. an uncompressed Android asset or a document of the Storage Access Framework) or an array ([ModelSource.Bytes]).
 * Otherwise identical to the factories with a path.
 *
 * **Memory.** With [BackendConfig.useMmap] (the default) a file descriptor is memory-mapped like a path when the model's
 * tensor data starts at a multiple of 32 bytes in the file, which is always so for a file of its own. Inside an APK
 * uncompressed assets are aligned to 4 bytes only, so most models there are read into memory instead: the weights then
 * count as the app's own memory, which the system cannot page out, and a warning is logged. For a large model prefer a
 * document, or copy the asset to a file and load its path. [LlamaEngineOptions.useMlock] together with an offset also
 * reads into memory. A [ModelSource.Bytes] is always copied.
 *
 * **Lifetime.** [source] is used only until this function returns or throws, including the second load of a backend
 * fallback; a mapping stays valid after its descriptor is closed.
 *
 * The projector, LoRA adapters and draft model of [options] are still loaded from paths, and one file of a split GGUF
 * cannot be loaded from a source.
 *
 * Experimental (#418).
 *
 * @param source where to read the GGUF model.
 * @param backendConfig compute backend settings.
 * @param contextConfig context window and batch settings.
 * @param options LLM-specific construction options.
 * @param kvCache the KV cache storage types, see [LlamaEngine.kvCacheConfig].
 * @throws IllegalArgumentException if [KvCacheConfig.valueType] is quantized and [BackendConfig.useFlashAttention] is
 *   `false`.
 * @throws com.donfuldauer.kggml.core.ModelLoadException if the source cannot be read, is truncated or is not a loadable
 *   GGUF model, or the projector is missing or does not match the model.
 * @throws InvalidInputException if [source] is a file descriptor on Windows, a projector is set without the multimodal
 *   add-on installed, or the model cannot use the types of [kvCache].
 * @throws com.donfuldauer.kggml.core.BackendUnavailableException if the backend is unavailable and fallback is off.
 * @throws com.donfuldauer.kggml.core.OutOfMemoryException if the weights, the projector weights or the KV cache cannot be
 *   allocated.
 * @throws com.donfuldauer.kggml.core.NativeFailureException if the native libraries cannot be loaded.
 */
@ExperimentalKggmlApi
public suspend fun LlamaEngine(
    source: ModelSource,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    contextConfig: LlamaContextConfig = LlamaContextConfig.DEFAULT,
    options: LlamaEngineOptions = LlamaEngineOptions(),
    kvCache: KvCacheConfig = KvCacheConfig.DEFAULT,
): LlamaEngine {
    requireFlashAttentionFor(kvCache, backendConfig)
    return LlamaEngine.open(
        modelPath = source.pathOrEmpty(),
        backendConfig = kvCacheProfiled(kvCache, DeviceProfiles.apply(DeviceProfiles.LLAMA, backendConfig)),
        contextConfig = contextConfig,
        options = options,
        bridges = LlamaBridgeHolder.platform,
        availableBackends = { platformAvailableBackends() },
        dispatcherFactory = SerialDispatcherFactory.Default,
        autoPolicy = platformLlamaAutoPolicy(),
        diagnostics = BackendDiagnostics.Runtime,
        kvCache = kvCache,
        source = source,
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
    val base: LoadedModel,
    /** The effective context window and whether it can shift (#290). */
    val window: ContextWindow,
) : LoadedModelView {
    val outcome: BackendOutcome get() = base.outcome
    val info: LlamaModelInfo get() = base.info
    override val chatTemplate: String? get() = base.chatTemplate
    override val supportsVision: Boolean get() = base.caps.vision
    override val supportsAudio: Boolean get() = base.caps.audio

    /** The audio encoder's sample rate when [supportsAudio], else `null`. */
    val audioSampleRate: Int? get() = base.caps.audioSampleRate.takeIf { supportsAudio && it > 0 }

    override val contextLength: Int get() = window.length
    override val supportsContextShift: Boolean get() = window.canShift
    override val bosToken: Int get() = info.bosToken
}

/** What [LlamaEngine]'s single decode path evaluates: a prompt, its media (images, audio), and how to tokenize it. */
internal class PromptInput(
    val text: String,
    val media: List<LlamaMedia>,
    val addSpecial: Boolean,
    val parseSpecial: Boolean,
    /** Prepend one media marker per item when [text] has none ([LlamaEngine.generate]); a rendered chat has them. */
    val prependMarkers: Boolean,
    /** The conversation of a [LlamaEngine.chat] with [ChatOptions.contextShift], for turn-aligned shifting. */
    val chat: ChatShiftState? = null,
) {
    /** The sampler constraints of a chat with tools (#408), applied to the generation from this prompt. */
    var constraints: ToolConstraints? = null
        private set

    /** [text] for libmtmd: with one [marker] per media item (each on its own line, in order) prepended if it has none and may. */
    fun textWithMarkers(marker: String): String = if (!prependMarkers || text.contains(marker)) {
        text
    } else {
        buildString {
            repeat(media.size) { append(marker).append('\n') }
            append(text)
        }
    }

    companion object {
        /** A [LlamaEngine.generate] prompt, tokenized as [options] say. */
        fun raw(prompt: String, media: List<LlamaMedia>, options: GenerationOptions): PromptInput =
            PromptInput(prompt, media, options.addSpecialTokens, options.parseSpecialTokens, prependMarkers = true)

        /** A rendered [LlamaEngine.chat] prompt: BOS as the vocabulary requires, control tokens parsed, markers in place. */
        fun chat(rendered: RenderedChat, state: ChatShiftState? = null): PromptInput =
            PromptInput(rendered.text, rendered.media, addSpecial = true, parseSpecial = true, prependMarkers = false, chat = state)
                .apply { constraints = rendered.constraints }
    }
}

/**
 * llama.cpp text-generation engine: streaming generation, KV-cache sessions, grammar / JSON-schema constrained
 * decoding and embeddings.
 *
 * Create instances with the [LlamaEngine] factory function. Engines are ordinary objects — never singletons — and
 * any number of them (with the same or different models and backends) can coexist and run concurrently: each owns
 * its native model, KV-cache context and a dedicated single-threaded dispatcher ([SerialExecutor]) that serializes
 * loading, every inference call and the native release in [close]. Engines created with [LlamaModel.newEngine]
 * (experimental) share one loaded model instead of owning a copy each.
 *
 * **Session.** The engine keeps one conversation in its KV cache: the tokens of the last prompt and of everything
 * generated after it. A new [generate] reuses the longest common token prefix with that session
 * ([GenerationOptions.reusePromptCache]), so continuing a conversation only evaluates the new text.
 * [saveSession] / [restoreSession] serialize that KV cache to a `ByteArray` and back, on this or another engine
 * with the same model.
 *
 * **Several sequences.** [generateBatch] and [generateContinuations] (experimental) generate up to
 * [LlamaContextConfig.maxSequences] texts at once in the same context, apart from the session.
 *
 * **Images and audio.** With a projector ([LlamaEngineOptions.projectorPath]) prompts may carry in-memory [LlamaImage]s
 * (vision-language models such as LLaVA, Gemma 3, Qwen-VL or SmolVLM, [supportsVision]) and [LlamaAudio] clips
 * (audio-language models such as Qwen2-Audio, Ultravox or Voxtral, [supportsAudio]): see [generate] with images or
 * with media. A vision projector also takes a [LlamaVideo] of frames the app has decoded ([supportsVideo]).
 *
 * **Chat.** [chat] takes a list of [ChatMessage]s instead of a prompt and renders it with the model's chat template
 * (or an override, [ChatOptions.template]); the rendered prompt then takes the same path as [generate].
 *
 * **Cancellation** is cooperative and prompt: cancelling the collector of [generate] sets the native abort flag
 * that llama.cpp polls inside every ggml graph computation (`llama_set_abort_callback`), so a running decode stops
 * within one graph step. The engine stays usable afterwards.
 */
public class LlamaEngine internal constructor(
    /** Path of the loaded GGUF model; empty when it was loaded from another [ModelSource] than a path. */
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
    /** The clock of [loadMs] and of every generation's [com.donfuldauer.kggml.core.InferenceTimings] (#413). */
    private val timeSource: TimeSource = TimeSource.Monotonic,
    /** Where to load this engine's own model from (#418); `null` with [shared]. */
    source: ModelSource? = null,
    /** The model of a [LlamaModel] (#415) with a reference this engine owns, or `null` to load one of its own. */
    shared: LoadedModel? = null,
) : InferenceEngine {

    private val executor = SerialExecutor("kggml-llama-${nextInstanceId.addAndFetch(1)}", dispatcherFactory)
    private val loaded = AtomicReference<LlamaLoaded?>(null)

    /** What [loadOwnModel] loads; dropped once loaded, so that a [ModelSource.Bytes] does not stay in memory. */
    private val pendingSource = AtomicReference(source)
    private val closed = AtomicBoolean(false)
    private val abortGate = AbortGate()

    /** [generate] collections between entering and leaving the engine thread (see [close]). */
    private val activeGenerations = AtomicInt(0)

    /** [loadMs]: written once on the engine thread before the factory returns. */
    private val loadTime = AtomicReference(0.0)

    // Native handles and session state: only touched on the executor thread.

    /** The model this engine holds a reference to, from the start when it is shared; released in [freeAll]. */
    private var base: LoadedModel? = shared
    private val model: Long get() = base?.handle ?: 0L
    private val projector: Long get() = base?.projector ?: 0L
    private var context: Long = 0L

    /** The context of [embed]. */
    private val embeddingContext = LlamaPooledContext(contextConfig.embeddingPooling.nativeValue)

    /** The context of [rerank] (#416). */
    private val rankContext = LlamaPooledContext(POOLING_RANK)

    /** The LoRA adapters of [LlamaEngineOptions.loraAdapters] (#296) at this engine's scales; the model owns them. */
    private val loras = LlamaLoras(options.loraAdapters, { longArrayOf(context, embeddingContext.handle, rankContext.handle) }) {
        clearSessionOnThread(it).also { shifting.reset() }
    }

    /** The draft model of [LlamaEngineOptions.draftModel] (#299); freed in [freeAll]. */
    private val draft = LlamaDraft(options.draftModel)

    /** Parsed chat templates of [model]: created lazily, freed in [freeAll] before the model. */
    private val chatTemplates = ChatTemplateCache()

    /** The samplers of the generation in progress, freed by the generation itself or by [freeAll] if the engine closes first. */
    private val samplers = ActiveSamplers()

    /** Log-probabilities of the sampled tokens (#298), with a cache of the alternatives' pieces; cleared in [freeAll]. */
    private val logprobReader = LogprobReader()

    /** Tokens currently held in sequence 0 of the KV cache. */
    private val session = SessionTokens()

    private val shifting = EngineContextShift(
        LlamaShiftHost(bridges, chatTemplates, session, diagnostics) { ShiftHandles(model, context, projector, loadedState()) },
    )

    /** This engine's state as its [TokenLoop]s see it. */
    private val loopHost = object : TokenLoopHost {
        override val engine: LlamaEngine get() = this@LlamaEngine
        override val model: Long get() = this@LlamaEngine.model
        override val context: Long get() = this@LlamaEngine.context
        override val contextLength: Int get() = this@LlamaEngine.contextLength
        override val contextCells: Int get() = loadedState().window.cells
        override val session: SessionTokens get() = this@LlamaEngine.session
        override val shifting: EngineContextShift get() = this@LlamaEngine.shifting
        override val draft: LlamaDraft get() = this@LlamaEngine.draft
        override val logprobs: LogprobReader get() = logprobReader

        override fun truncateSession(bridge: NativeLlamaBridge, length: Int) = this@LlamaEngine.truncateSession(bridge, length)
    }

    private fun loadedState(): LlamaLoaded = loaded.load() ?: error("LlamaEngine is not loaded")

    /** The backend llama.cpp actually runs on (never [ComputeBackend.AUTO]). */
    override val activeBackend: ComputeBackend
        get() = loadedState().outcome.backend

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
        get() = loadedState().base.usesGpu

    /** Static properties of the loaded model. */
    public val modelInfo: LlamaModelInfo
        get() = loadedState().info

    /**
     * Effective context window in tokens: [LlamaContextConfig.contextLength], which llama.cpp may round up, but no more
     * than the positions the model has embeddings for (models with absolute positions, e.g. 1024 for GPT-2).
     */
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
     * `true` if a [LlamaVideo] is accepted: a projector ([LlamaEngineOptions.projectorPath]) with vision input is
     * loaded. It does not tell whether the model was trained on video: one that was not sees the frames as a series of
     * images with timestamps in between.
     *
     * Experimental: video input follows libmtmd, whose API and prompt conventions are still changing upstream.
     */
    @ExperimentalKggmlApi
    public val supportsVideo: Boolean
        get() = loadedState().supportsVision

    /**
     * `true` if a projector ([LlamaEngineOptions.projectorPath]) with an audio encoder for regular prompts is loaded:
     * [LlamaAudio] clips are accepted. `false` without a projector, for vision-only projectors, and for projectors whose
     * audio input is stream-only (realtime transcription models) or a voice reference of a speech-output model.
     *
     * Experimental: audio input follows libmtmd, whose API and marker conventions are still changing upstream.
     */
    @ExperimentalKggmlApi
    public val supportsAudio: Boolean
        get() = loadedState().supportsAudio

    /**
     * The sample rate (Hz) the projector's audio encoder expects, to which every [LlamaAudio] clip is resampled (16 000
     * for the Whisper-style encoders), or `null` without [supportsAudio].
     *
     * Experimental: audio input follows libmtmd, whose API and marker conventions are still changing upstream.
     */
    @ExperimentalKggmlApi
    public val audioSampleRate: Int?
        get() = loadedState().audioSampleRate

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
        get() = loras.scales

    /**
     * Speculative-decoding counters since the engine loaded or the last [resetSpeculativeStats], `null` without
     * [LlamaEngineOptions.draftModel]. Cumulative over every generation; readable from any thread (a snapshot, never
     * blocking). Experimental (#299).
     */
    @ExperimentalKggmlApi
    public val speculativeStats: LlamaSpeculativeStats?
        get() = draft.stats

    /**
     * How long loading the model took, in milliseconds: the model, its context (with the GPU warm-up and any backend
     * fallback), the projector and the draft model, measured on the engine thread. Readable from any thread. For an engine of
     * [LlamaModel.newEngine] it covers the engine's own context and draft model only ([LlamaModel.loadMs] has the rest).
     *
     * Experimental (#413): timing statistics may change.
     */
    @ExperimentalKggmlApi
    public val loadMs: Double get() = loadTime.load()

    /** Resets [speculativeStats] to zero; a no-op without a draft model. Any thread. Experimental (#299). */
    @ExperimentalKggmlApi
    public fun resetSpeculativeStats(): Unit = draft.reset()

    /** Number of tokens (KV-cache positions, including media embeddings) currently held in the session. */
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
        generation(options, null, ::tokenEvents) { PromptInput.raw(prompt, emptyList(), options).also { shifting.reset() } }

    /**
     * [generate] that shifts the context instead of stopping with [StopReason.CONTEXT_FULL], as [contextShift] says.
     * Experimental (#290). @throws IllegalStateException immediately if the engine is closed.
     */
    @ExperimentalKggmlApi
    public fun generate(prompt: String, options: GenerationOptions, contextShift: ContextShift): Flow<TokenEvent> =
        generation(options, contextShift, ::tokenEvents) { PromptInput.raw(prompt, emptyList(), options).also { shifting.reset() } }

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
    ): Flow<TokenEvent> = generate(prompt = prompt, media = images, options = options)

    /**
     * Streams the continuation of a multimodal [prompt] with in-memory [media]: images ([LlamaImage], needing
     * [supportsVision]), audio clips ([LlamaAudio], needing [supportsAudio]) and videos ([LlamaVideo], needing
     * [supportsVideo]), in marker order. Events, session, cancellation and markers behave as for [generate] with
     * images: [prompt] holds one [MEDIA_MARKER] per item, in the order of [media]; a prompt without any marker gets one
     * marker per item prepended in that order, each on its own
     * line. An empty [media] list is the same as [generate] without media.
     *
     * **Audio.** libmtmd converts each clip in memory to mono float PCM at [audioSampleRate] (16-bit scaling, channel
     * average, resampling; WAV / MP3 / FLAC bytes are decoded with miniaudio, never written to disk) and encodes it in
     * 30 s chunks: every started chunk is a full encoder pass and adds the projector's tokens per chunk to the context,
     * so give clips longer than a few seconds a larger [LlamaContextConfig.contextLength]. Cancellation is checked
     * between chunks: one 30 s chunk (like one image) is encoded without interruption, which bounds how long a cancel
     * takes. The session holds the clip's positions as media, like an image's.
     *
     * **Video.** A [LlamaVideo] is one item with one marker, whatever its number of frames. Its frames are preprocessed
     * together before anything is evaluated, without a cancellation check; after that cancellation is checked between
     * frames (or pairs of frames, for models that merge them). It has no soundtrack: pass that as a [LlamaAudio] of its
     * own to a model that also takes audio.
     *
     * Reported as [TokenEvent.Error] with [InvalidInputException]: no projector; an image without [supportsVision],
     * a clip without [supportsAudio] or a video without [supportsVideo] (the message names the media index); a marker /
     * media count mismatch; undecodable bytes (including audio bytes in [LlamaImage.Encoded]); a clip shorter than 2
     * samples after conversion; a video with more frames than the model takes (the message names the cap); a prompt
     * that does not fit the context.
     *
     * Experimental: multimodal input follows libmtmd, whose API and marker conventions are still changing upstream.
     *
     * @throws IllegalStateException immediately if the engine is closed.
     */
    @ExperimentalKggmlApi
    @JvmName("generateMedia")
    public fun generate(
        prompt: String,
        media: List<LlamaMedia>,
        options: GenerationOptions = GenerationOptions.DEFAULT,
    ): Flow<TokenEvent> = media.toList().let { attached ->
        generation(options, null, ::tokenEvents) { PromptInput.raw(prompt, attached, options).also { shifting.reset() } }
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
     * - **Messages.** [messages] must not be empty and must end with a [ChatRole.USER] message, or with a
     *   [ChatRole.ASSISTANT] message to continue (#407, "prefill": the app starts the reply, e.g. `{"name": "`, and the
     *   model continues it; the template's generation prompt is rendered, then the message's content, with no end of
     *   turn; a reasoning block the generation prompt opens is closed, empty, before the content). A template
     *   whose generation prompt is empty cannot continue a message ([InvalidInputException]), nor can a continued
     *   message carry [ChatMessage.reasoning]. [ChatRole.SYSTEM] messages are only allowed at the start. A template
     *   without a system role gets the system text merged into the first user message.
     * - **Reasoning.** Everything the model writes is a [TokenEvent.Token], its reasoning (`<think>...</think>`, ...)
     *   included; [ChatOptions.reasoning] is ignored. [chatEvents] separates reasoning from the answer.
     *   [ChatMessage.reasoning] of earlier assistant messages is passed to the template as `reasoning_content`.
     * - **Stopping.** Generation stops on the model's end-of-generation tokens (every common end-of-turn token), which
     *   are not emitted; [GenerationOptions.stopSequences] still apply.
     * - **Special tokens.** The rendered prompt is tokenized with BOS as the vocabulary requires and with control-token
     *   text parsed; [GenerationOptions.addSpecialTokens] and [GenerationOptions.parseSpecialTokens] are ignored.
     *   Control-token text inside a message's content is parsed as a control token too, so do not pass untrusted text
     *   that could contain such markers.
     * - **Media.** [ChatMessage.media] need a projector that accepts them: images [supportsVision], audio clips
     *   [supportsAudio], videos [supportsVideo]. A message's content holds one [MEDIA_MARKER] per item, or none (one
     *   marker per item is then prepended in order, without a separator). A conversation with media is evaluated like
     *   [generate] with media: it starts a new session, so every turn re-encodes its media.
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
        return generation(options, chatOptions.contextShift, ::tokenEvents) { shifting.chatPrompt(conversation, options, chatOptions) }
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
     * Streams the assistant's reply to the conversation [messages] as [ChatEvent]s (#407): the model's reasoning
     * ([ChatEvent.ReasoningDelta]) separated from its answer ([ChatEvent.ContentDelta]), then [ChatEvent.Completed] with
     * the parsed [ChatReply] or [ChatEvent.Error]. Messages, history, the prompt cache, stopping, media, context shifting,
     * cancellation and [close] behave as for [chat].
     *
     * [ChatOptions.reasoning] chooses the parsing:
     * - [ChatReasoning.PARSE] (the default) and [ChatReasoning.HIDE] need the agent add-on
     *   ([LlamaAddons.AGENT_COORDINATE], `LlamaAgent.install()`; without it a terminal [ChatEvent.Error] with
     *   [InvalidInputException] names it). The conversation is then rendered by llama.cpp's chat layer (as llama-server
     *   renders it), and the reply is parsed incrementally with the format that layer finds for the template (Qwen3 and
     *   DeepSeek-R1 `<think>` blocks, gpt-oss channels, ...). A template with no reasoning markers gives only content.
     *   [ChatTemplate.Builtin] formats are rendered by Kggml and not parsed: the reply is all content. Deltas are never
     *   retracted, and the reasoning starts at its first non-whitespace character; [ChatEvent.Completed] carries the
     *   authoritative message (a reply cut off inside its markers, by [GenerationOptions.maxTokens] or a stop sequence,
     *   keeps what was parsed).
     * - [ChatReasoning.RAW]: no parsing, as [chat]: every token's text is a [ChatEvent.ContentDelta].
     *
     * A continued ASSISTANT message (prefill) is part of the reply's [ChatMessage.content] but of no delta.
     *
     * **Tool calling (#408).** With [ChatOptions.tools] (PARSE or HIDE, the agent add-on, a Jinja template) the tools are
     * described to the model as its template does it, and the reply's tool calls are parsed for its format (Qwen3 /
     * Hermes `<tool_call>`, Llama 3.x JSON, Mistral `[TOOL_CALLS]`, gpt-oss, ...): each finished call is a
     * [ChatEvent.ToolCallParsed], and [ChatReply]'s [ChatMessage.toolCalls] lists them all (the call markup is not part
     * of the content). Generation stays free until the model starts a call; from the format's call marker on it is
     * constrained by a grammar built from the tools' schemas, so the arguments are valid JSON for the schema (a lazy
     * grammar; [ToolChoice.Required] and [ToolChoice.Named] constrain from the first token). The app runs the tools
     * itself: append the reply, then one [ChatMessage.tool] per call, and call again. Reported as [InvalidInputException]:
     * tools together with [GenerationOptions.grammar], invalid tools or tool choices (at most
     * [ChatTool.MAX_TOOLS] tools, schemas of at most [ChatTool.MAX_SCHEMA_LENGTH] characters that llama.cpp can turn
     * into a grammar), and tools, TOOL messages or tool calls in the history with [ChatReasoning.RAW], [chat],
     * [chatText], [formatChat] or a [ChatTemplate.Builtin] format. Without the add-on they fail like PARSE does.
     * Experimental: the chat API (#289) is new and may still change.
     * @throws IllegalStateException immediately if the engine is closed.
     */
    @ExperimentalKggmlApi
    public fun chatEvents(
        messages: List<ChatMessage>,
        options: GenerationOptions = GenerationOptions.DEFAULT,
        chatOptions: ChatOptions = ChatOptions.DEFAULT,
    ): Flow<ChatEvent> {
        val conversation = messages.toList()
        val parse = chatOptions.reasoning != ChatReasoning.RAW
        val sink = { out: ProducerScope<ChatEvent> -> ChatEventSink.of(bridges.get(), chatOptions, conversation, chatTemplates, out) }
        return generation(options, chatOptions.contextShift, sink) { shifting.chatPrompt(conversation, options, chatOptions, parse) }
    }

    /**
     * Runs [chatEvents] to completion and returns the parsed reply.
     * Experimental: the chat API (#289) is new and may still change.
     * @throws InferenceException for the failure a [ChatEvent.Error] would report.
     * @throws IllegalStateException if the engine is closed.
     */
    @ExperimentalKggmlApi
    public suspend fun chatReply(
        messages: List<ChatMessage>,
        options: GenerationOptions = GenerationOptions.DEFAULT,
        chatOptions: ChatOptions = ChatOptions.DEFAULT,
    ): ChatReply = chatEvents(messages, options, chatOptions).awaitReply()

    /**
     * Returns the prompt [chat] would evaluate for [messages] (after BOS / EOS stripping, media markers in place),
     * without generating. Runs on the engine thread, serialized with every other call. Unlike [chat], the last message
     * may have any role; [addGenerationPrompt] `false` renders without the template's generation prompt. With it, a
     * final ASSISTANT message is continued, as [chat] continues it. Rendered by Kggml's own renderer, as [chat] and
     * [ChatReasoning.RAW] render (a parsed [chatEvents] renders with the agent add-on, as llama-server does).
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
        chatTemplates.render(bridge, model, loadedState().chatTemplate, request)

    /**
     * One collection of the single decode path ([runGeneration]); [input] runs first on the engine thread, so its
     * failures are reported in-band. The decode reads a [snapshot] of [options], taken (and validated) here. The events
     * go through the [TokenSink] that [sink] makes for the flow's channel on the engine thread ([tokenEvents] as they
     * are; [chatEvents] parses them into [ChatEvent]s).
     */
    private fun <E> generation(
        options: GenerationOptions,
        contextShift: ContextShift?,
        sink: (ProducerScope<E>) -> TokenSink,
        input: suspend (NativeLlamaBridge) -> PromptInput,
    ): Flow<E> {
        check(!isClosed) { "LlamaEngine is closed" }
        val snapshot = options.snapshot()
        return streaming { channel -> runGeneration(input, snapshot, contextShift, sink(channel)) }
    }

    /** A flow whose every collection runs [block] on the engine thread, sending its events into the channel. */
    private fun <E> streaming(block: suspend (ProducerScope<E>) -> Unit): Flow<E> = channelFlow {
        // A generation suspends on the engine thread (in send()) while the collector is slow. close() must not shut
        // that thread down underneath it: on Kotlin/Native the terminated worker would never resume the producer
        // and the flow would hang. So the last generation to leave shuts the executor down instead (see close()).
        activeGenerations += 1
        try {
            serial(reconcile = false) { block(this@channelFlow) }
        } finally {
            if (activeGenerations.addAndFetch(-1) == 0 && isClosed) shutDownExecutor()
        }
    }

    /**
     * Streams the continuations of several independent [prompts] at once (#421): every step decodes one token of each in
     * a single `llama_decode()` call, which a GPU runs in roughly the time of one sequence; a CPU gains less (the module
     * README has a measurement). Needs [LlamaContextConfig.maxSequences] of at least the number of prompts.
     *
     * Each event names its sequence, the index of its prompt; the events of one sequence are those [generate] would send,
     * ending with its own [TokenEvent.Completed] or [TokenEvent.Error]. The sequences are interleaved, and one that ends
     * early leaves the others running. The flow completes when all have ended.
     *
     * - [options] apply to every sequence on its own: its sampler state, grammar, [GenerationOptions.stopSequences] and
     *   [GenerationOptions.maxTokens]. Sequence `i` samples with [GenerationOptions.seed] `+ i` (wrapping after
     *   [GenerationOptions.MAX_SEED]), or with a random seed of its own.
     * - Greedy output equals that of [generate] with the same prompt, up to floating-point differences of batched
     *   decoding, which can turn a near-tie between two tokens.
     * - The sequences share [LlamaContextConfig.contextLength]: the prompts plus everything generated. A prefix of 16
     *   tokens or more that all prompts have in common is evaluated and stored once. When the context is full, the
     *   sequences with the highest index stop with [StopReason.CONTEXT_FULL], and their space goes to the others. So does
     *   a sequence of [contextLength] tokens, which a model with absolute position embeddings can reach earlier.
     * - The engine's session is not used ([GenerationOptions.reusePromptCache] has no effect) and is empty afterwards, so
     *   save it first ([saveSession]) to continue it later. Only an empty list, or a batch rejected before anything is
     *   evaluated (e.g. prompts that do not fit), leaves it as it was. Batches never shift the context.
     * - A failure of one sequence (e.g. a grammar without an admissible token) ends that sequence. Anything else, a prompt
     *   that does not fit, a failed decode, [abortActiveGeneration] or [close], ends every unfinished one with the same
     *   [TokenEvent.Error].
     *
     * Experimental: new in 0.7 (#421).
     *
     * @param prompts at most [LlamaContextConfig.maxSequences] texts; the flow of an empty list is empty.
     * @throws IllegalArgumentException immediately if there are more prompts than [LlamaContextConfig.maxSequences].
     * @throws IllegalStateException immediately if the engine is closed.
     */
    @ExperimentalKggmlApi
    public fun generateBatch(prompts: List<String>, options: GenerationOptions = GenerationOptions.DEFAULT): Flow<BatchTokenEvent> {
        check(!isClosed) { "LlamaEngine is closed" }
        val texts = prompts.toList()
        require(texts.size <= contextConfig.maxSequences) {
            "${texts.size} sequences exceed LlamaContextConfig.maxSequences (${contextConfig.maxSequences})"
        }
        val snapshot = options.snapshot()
        return if (texts.isEmpty()) emptyFlow() else streaming { runBatch(texts, snapshot, it) }
    }

    /**
     * Streams [count] continuations of the same [prompt] at once (#421), e.g. to offer several answers or to vote among
     * them: [generateBatch] of [count] equal prompts, so the prompt is evaluated once and its KV cache shared by all.
     * With greedy [options] all continuations are the same.
     *
     * Experimental: new in 0.7 (#421).
     *
     * @param count the number of continuations, `1..`[LlamaContextConfig.maxSequences].
     * @throws IllegalArgumentException immediately if [count] is out of range.
     * @throws IllegalStateException immediately if the engine is closed.
     */
    @ExperimentalKggmlApi
    public fun generateContinuations(
        prompt: String,
        count: Int,
        options: GenerationOptions = GenerationOptions.DEFAULT,
    ): Flow<BatchTokenEvent> {
        require(count in 1..contextConfig.maxSequences) {
            "count must be in 1..${contextConfig.maxSequences} (LlamaContextConfig.maxSequences), was $count"
        }
        return generateBatch(List(count) { prompt }, options)
    }

    /**
     * Runs [generateBatch] to completion and returns one result per prompt, in order. Experimental (#421).
     *
     * @throws InferenceException for the first [TokenEvent.Error] of any sequence, which stops the others: collect
     *   [generateBatch] to keep their output.
     * @throws IllegalArgumentException if there are more prompts than [LlamaContextConfig.maxSequences].
     * @throws IllegalStateException if the engine is closed.
     */
    @ExperimentalKggmlApi
    public suspend fun generateTextBatch(
        prompts: List<String>,
        options: GenerationOptions = GenerationOptions.DEFAULT,
    ): List<GenerationResult> {
        val texts = prompts.toList()
        return generateBatch(texts, options).collectResults(texts.size, options)
    }

    /**
     * Runs [generateContinuations] to completion and returns the [count] results; throws as [generateTextBatch], and
     * [IllegalArgumentException] if [count] is out of range. Experimental (#421).
     */
    @ExperimentalKggmlApi
    public suspend fun generateTextContinuations(
        prompt: String,
        count: Int,
        options: GenerationOptions = GenerationOptions.DEFAULT,
    ): List<GenerationResult> = generateContinuations(prompt, count, options).collectResults(count, options)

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
     * Runs the multimodal [generate] with [media] (images, audio clips, videos) to completion and returns the generated
     * text.
     *
     * Experimental: multimodal input follows libmtmd, whose API and marker conventions are still changing upstream.
     *
     * @throws InferenceException for the failure a [TokenEvent.Error] would report.
     * @throws IllegalStateException if the engine is closed.
     */
    @ExperimentalKggmlApi
    @JvmName("generateTextMedia")
    public suspend fun generateText(
        prompt: String,
        media: List<LlamaMedia>,
        options: GenerationOptions = GenerationOptions.DEFAULT,
    ): GenerationResult = generate(prompt, media, options).collectResult(options)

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
     * @throws InvalidInputException if [text] produces no tokens (e.g. an empty text with a vocabulary that adds no
     *   BOS) or more than [LlamaContextConfig.embeddingContextLength], or more than a model with absolute position
     *   embeddings (BERT) has positions: its [LlamaModelInfo.trainContextLength].
     */
    public suspend fun embed(text: String, normalize: Boolean = true): FloatArray = serial {
        val bridge = bridges.get()
        val tokens = bridge.embeddingTokens(model, text, contextConfig.embeddingContextLength, loadedState().window.maxPositions)
        val ctx = ensureContext(bridge, embeddingContext, sequences = 1)
        bridge.check(bridge.memoryClear(ctx), "kggml_llama_memory_clear")
        val status = abortable(bridge, ctx) { bridge.decode(ctx, tokens, 0, tokens.size, 0, 0, true) }
        throwOnFailure(bridge, status, "kggml_llama_decode")
        val result = bridge.embeddings(ctx, 0, normalize)
        bridge.check(result.status, "kggml_llama_get_embeddings")
        result.values
    }

    /**
     * Computes the embeddings of [texts], in their order, like [embed] of each text but several texts per
     * `llama_decode()` call, which raises the throughput when indexing many short ones (modestly on a CPU; the module
     * README has a measurement). Consecutive texts share a batch while they hold at most
     * [LlamaContextConfig.embeddingContextLength] tokens together and are at most
     * [LlamaContextConfig.embeddingMaxSequences]: raise the former to batch more or longer texts.
     *
     * The vectors equal those of single calls up to floating-point differences (a quantized model's kernels can vary
     * slightly with the batch width). All texts are tokenized and checked before the first is evaluated. Cancellation and
     * [abortActiveGeneration] stop the running batch and discard the finished ones; other calls on this engine wait for
     * the whole list, so split a very large one to let them in between.
     *
     * Experimental: new in 0.7 (#417).
     *
     * @param normalize L2-normalize the vectors (unit length), e.g. for cosine similarity.
     * @return one vector per text; empty for an empty list.
     * @throws InvalidInputException if a text produces no tokens or too many (as in [embed] of one text); the message
     *   names its index.
     */
    @ExperimentalKggmlApi
    public suspend fun embed(texts: List<String>, normalize: Boolean = true): List<FloatArray> = serial {
        val maxPositions = loadedState().window.maxPositions
        evaluate(embeddingContext, texts, normalize, "embedding") { bridge, index, text ->
            bridge.embeddingTokens(model, text, contextConfig.embeddingContextLength, maxPositions, "texts[$index]")
        }
    }

    /**
     * Scores how relevant each of [documents] is to [query] with a cross-encoder reranker model
     * ([LlamaModelInfo.isReranker]; e.g. BGE, Jina or Qwen3 rerankers), which reads query and document together and is
     * more accurate than comparing [embed] vectors, but slower: use it to reorder the best hits of a vector search.
     *
     * Query and document are put in the model's own rerank template if its file has one, otherwise in llama.cpp's
     * default format, so the scores are those of llama.cpp's server. With a template, control tokens written in the
     * texts (e.g. `<|im_end|>`) act as control tokens: remove them from untrusted text.
     *
     * Several documents are scored per `llama_decode()` call, at most [LlamaContextConfig.embeddingMaxSequences] and
     * [LlamaContextConfig.embeddingContextLength] tokens together, on a context of their own (created on first use,
     * separate from the generation session). All pairs are tokenized and checked before the first is scored.
     * Cancellation and [abortActiveGeneration] stop the running batch and discard the finished ones.
     *
     * A classifier with several outputs ([LlamaModelInfo.classifierLabels]) ranks by its first one.
     *
     * Experimental: new in 0.7 (#416).
     *
     * @param topN return only the best [topN] documents, `null` for all. Every document is scored either way.
     * @return the documents' indices and scores, most relevant first (equal scores in the order of [documents]); empty
     *   for an empty list.
     * @throws InvalidInputException if the model is not a reranker, [topN] is less than 1, or the query and a document
     *   together have more tokens than [LlamaContextConfig.embeddingContextLength] or the model's
     *   [LlamaModelInfo.trainContextLength]; the message names the document's index. Nothing is truncated.
     */
    @ExperimentalKggmlApi
    public suspend fun rerank(query: String, documents: List<String>, topN: Int? = null): List<RerankResult> = serial {
        val limit = modelInfo.rerankLimit(contextConfig, topN)
        val utf8Query = query.encodeToByteArray()
        val values = evaluate(rankContext, documents, normalize = false, "reranking") { bridge, index, document ->
            bridge.rerankTokens(model, utf8Query, document, index, limit)
        }
        rankedResults(values.map { it.first() }, topN)
    }

    /**
     * Tokenizes all [texts] with [tokens], evaluates them in batches on [pooled] and returns the values of each, in
     * order; [what] names the call when it is aborted.
     */
    private suspend inline fun evaluate(
        pooled: LlamaPooledContext,
        texts: List<String>,
        normalize: Boolean,
        what: String,
        tokens: (NativeLlamaBridge, Int, String) -> IntArray,
    ): List<FloatArray> {
        val bridge = bridges.get()
        val inputs = texts.mapIndexed { index, text ->
            currentCoroutineContext().ensureActive()
            if (isClosed) throw InferenceCancelledException("LlamaEngine was closed while $what")
            tokens(bridge, index, text)
        }
        val batches = embeddingBatches(inputs, contextConfig.embeddingContextLength, contextConfig.embeddingMaxSequences)
        if (batches.isEmpty()) return emptyList()
        val ctx = ensureContext(bridge, pooled, if (batches.all { it.size == 1 }) 1 else contextConfig.embeddingMaxSequences)
        // Armed over all batches: an abort that lands between two native decodes stops the next one.
        return abortable(bridge, ctx) {
            val values = batches.flatMap { batch ->
                val status = bridge.embedBatch(ctx, batch.concatenate(), IntArray(batch.size) { batch[it].size })
                throwOnFailure(bridge, status, "kggml_llama_embed_batch")
                bridge.sequenceValues(ctx, batch.size, normalize)
            }
            bridge.throwIfAborted(ctx, what)
            values
        }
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
     * @throws com.donfuldauer.kggml.core.OutOfMemoryException if the session state cannot be copied out or is too large
     *   for a byte array (about 2 GiB).
     */
    @ExperimentalKggmlApi
    public suspend fun saveSession(): ByteArray = serial {
        val bridge = bridges.get()
        val state = bridge.stateSave(context, SESSION_SEQ)
        bridge.check(state.status, "kggml_llama_state_save")
        SessionCodec.encode(
            loadedState().base.fingerprint,
            SessionCodec.CacheTypes.of(kvCacheConfig),
            session.snapshot(),
            state.bytes,
            loras.digest,
        )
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
        val decoded = SessionCodec.decodeFor(
            session,
            loadedState().base.fingerprint,
            SessionCodec.CacheTypes.of(kvCacheConfig),
            loras.digest,
            contextLength,
        )
        shifting.reset()
        clearSessionOnThread(bridge)
        try {
            bridge.loadSessionState(context, decoded)
            this.session.set(decoded.tokens, decoded.tokens.size)
        } catch (failure: Throwable) {
            runCatching { clearSessionOnThread(bridge) }.onFailure(failure::addSuppressed)
            throw failure
        }
    }

    /**
     * Sets the scale of every adapter of [LlamaEngineOptions.loraAdapters] (index-aligned with it; `0` disables an
     * adapter without unloading it, negative values subtract it), on the generation context and the [embed] and
     * [rerank] contexts.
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
    public suspend fun setLoraScales(scales: List<Float>): Unit = loras.validate(scales).let { serial { loras.apply(bridges.get(), it) } }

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
    private suspend fun <T> serial(reconcile: Boolean = true, block: suspend () -> T): T = executor.execute {
        check(!isClosed) { "LlamaEngine is closed" }
        if (reconcile) loras.reconcile(bridges) // after a failed setLoraScales rollback (generations reconcile in-band)
        block()
    }

    // ------------------------------------------------------------------------------------------------------
    // Executor-thread internals
    // ------------------------------------------------------------------------------------------------------

    internal suspend fun start() {
        try {
            executor.execute { loadTime.store(timeSource.measureTime { load() }.toDouble(DurationUnit.MILLISECONDS)) }
        } catch (failure: Throwable) {
            close()
            throw failure
        }
    }

    private fun load() {
        val bridge = bridges.get()
        try {
            val base = base ?: loadOwnModel(bridge)
            if (context == 0L) {
                // A shared model runs on its backend for every engine: a context that fails there has no fallback.
                bridge.check(openContext(bridge, base.handle, base.loras), "kggml_llama_context_create", base.outcome.backend)
            }
            publish(bridge, base)
        } catch (failure: Throwable) {
            freeAll()
            throw failure
        }
    }

    /** Loads a model of this engine's own; its generation context is what tells whether a backend works. */
    private fun loadOwnModel(bridge: NativeLlamaBridge): LoadedModel {
        val probe = object : ProbeContext {
            override fun open(bridge: NativeLlamaBridge, model: ProbedModel, loras: LoadedLoras): Int =
                openContext(bridge, model.handle, loras)

            override fun discard(bridge: NativeLlamaBridge) = freeContext(bridge)
        }
        val source = checkNotNull(pendingSource.exchange(null)) { "no model to load" }
        return ModelLoader(source, backendConfig, options, availableBackends, autoPolicy, diagnostics)
            .load(bridge, probe)
            .also { base = it }
    }

    /** Creates the generation context on [model] with its adapters set and returns the native status of its creation. */
    private fun openContext(bridge: NativeLlamaBridge, model: Long, adapters: LoadedLoras): Int {
        val created = bridge.contextCreate(
            model,
            llamaContextParams(backendConfig, contextConfig, contextConfig.contextLength, contextConfig.batchSize, kvCacheConfig),
        )
        if (created.status == LlamaStatus.OK) {
            context = created.handle
            loras.bind(adapters)
            loras.setOn(bridge, context)
        }
        return created.status
    }

    /** Loads the draft model and publishes the state of the engine, whose generation context is on [base]. */
    private fun publish(bridge: NativeLlamaBridge, base: LoadedModel) {
        val backend = base.outcome.backend
        val size = bridge.contextSize(context)
        bridge.check(size.status, "kggml_llama_context_n_ctx", backend)
        loadDraft(bridge, backend, size.value)
        loaded.store(LlamaLoaded(base, ContextWindow(size.value, bridge.contextCanShift(context, backend), base.maxPositions)))
    }

    private fun freeContext(bridge: NativeLlamaBridge) {
        if (context != 0L) bridge.contextFree(context)
        context = 0L
    }

    /** Loads the draft model (#299) on the [backend] the model ended up on, with a context of [length] like the model's. */
    private fun loadDraft(bridge: NativeLlamaBridge, backend: ComputeBackend, length: Int) = draft.load(
        bridge,
        context,
        backend,
        RawModelParams(LlamaBackendKind.of(backend), 0, options.gpuDevice, backendConfig.useMmap, options.useMlock),
        llamaContextParams(backendConfig, contextConfig, length, contextConfig.batchSize, kvCacheConfig),
    )

    /** The native context of [pooled] ([embeddingContext] or [rankContext]) for batches of up to [sequences] sequences. */
    private fun ensureContext(bridge: NativeLlamaBridge, pooled: LlamaPooledContext, sequences: Int): Long =
        pooled.ensure(bridge, sequences) {
            // n_batch = n_ubatch = the whole window: pooled (non-causal) embeddings need the input in one micro-batch.
            val length = contextConfig.embeddingContextLength
            // A batch of `length` tokens never holds more sequences, and llama.cpp needs n_seq_max <= n_batch.
            val params = llamaContextParams(backendConfig, contextConfig, length, length, kvCache = null)
                .copy(maxSequences = minOf(sequences, length), pooling = pooled.pooling)
            val created = bridge.contextCreate(model, params)
            bridge.check(created.status, "kggml_llama_context_create (embeddings)", activeBackend)
            loras.adopt(bridge, created.handle) // a fine-tuned embedder's adapters apply too (#296)
        }

    private fun freeAll() {
        // No abort may reach a context once it is freed (a generation suspended in `send` keeps the gate armed).
        abortGate.disarm()
        try {
            runCatching { bridges.get() }.getOrNull()?.let(::freeOwn)
        } finally {
            // After every context: the last engine of a model (its only one, unless it is shared) frees it.
            base?.release()
            base = null
        }
    }

    /** Frees every native object of this engine; its model, which other engines may use too, stays. */
    private fun freeOwn(bridge: NativeLlamaBridge) {
        samplers.free(bridge)
        draft.freeLinks(bridge) // the speculative object and the draft context, before every other context (#299)
        logprobReader.clear()
        // Chat templates are created from the model: freed before it, like every other child object.
        chatTemplates.free(bridge)
        embeddingContext.free(bridge)
        rankContext.free(bridge)
        freeContext(bridge)
        draft.freeModel(bridge)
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
        requested: GenerationOptions,
        contextShift: ContextShift?,
        out: TokenSink,
    ) {
        val bridge = bridges.get()
        val clock = GenerationClock(timeSource)
        var chunks = 0L
        try {
            loras.reconcile(bridges)
            // Armed from the preparation on: an abort while the prompt is rendered, tokenized or its media preprocessed
            // stays latched, and the prompt's evaluation ends with it at once.
            abortable(bridge, context) {
                val prompt = input(bridge)
                val options = prompt.constraints?.applyTo(requested) ?: requested // a chat with tools (#408): their stops
                var promptTokens = IntArray(0)
                if (prompt.media.isEmpty()) {
                    promptTokens = bridge.textPromptTokens(model, prompt, contextLength)
                } else {
                    chunks = bridge.mediaPromptChunks(projector, loadedState(), prompt, contextLength)
                }
                val sampler = samplers.create(bridge, model, options.toRaw().let { prompt.constraints?.applyTo(it) ?: it })

                if (chunks != 0L) {
                    // The chunks hold the preprocessed media: release them as soon as they are in the KV cache.
                    val evaluated = chunks
                    chunks = 0L
                    clock.promptEvaluated(evaluateMultimodal(bridge, evaluated))
                } else {
                    val evaluated = evaluatePrompt(bridge, promptTokens, options)
                    acceptPromptHistory(bridge, sampler, promptTokens, options)
                    // Text prompts speculate (#299): the draft catches up with the session first.
                    if (draft.active) throwOnFailure(bridge, draft.sync(bridge, session.snapshot()), "kggml_llama_speculative_sync")
                    clock.promptEvaluated(evaluated)
                }
                val shift = shifting.begin(contextShift, promptTokens.size, prompt.chat)
                val emitter = TokenEmitter(loopHost, bridge, sampler, options, out, clock)
                TokenLoop(loopHost, bridge, emitter, options, shift, speculate = draft.active && prompt.media.isEmpty()).run()
            }
        } catch (e: InferenceException) {
            out.send(TokenEvent.Error(e), clock)
        } finally {
            if (chunks != 0L) bridge.mtmdChunksFree(chunks)
            samplers.free(bridge)
            out.release()
            // Renderings during the generation (context-shift alignment) leave a parser session nobody takes.
            if (!isClosed) chatTemplates.discardSession(bridge)
        }
    }

    /** One collection of [generateBatch]: like [runGeneration], with every failure reported in-band. */
    private suspend fun runBatch(prompts: List<String>, options: GenerationOptions, out: ProducerScope<BatchTokenEvent>) {
        val bridge = bridges.get()
        val work = WorkClock(timeSource)
        val sequences = prompts.indices.map { BatchSequence(it, out, work) }
        val loop = BatchLoop(loopHost, bridge, sequences, minOf(contextConfig.batchSize, loopHost.contextCells))
        var started = false // a batch rejected before its first decode leaves the session alone
        try {
            loras.reconcile(bridges)
            abortable(bridge, context) {
                loop.prepare(prompts, options, samplers)
                started = true
                shifting.reset()
                clearSessionOnThread(bridge)
                loop.run()
            }
        } catch (e: InferenceException) {
            loop.fail(e)
        } finally {
            samplers.free(bridge)
            // The sequences are nobody's session. Best effort: every later call that needs an empty cache clears it too.
            if (started && !isClosed) {
                val _ = runCatching { clearSessionOnThread(bridge) }
            }
        }
    }

    /**
     * Starts a new session with [chunks] (text + media), leaving the logits of the last prompt token readable, and
     * frees [chunks]. Media positions have no token id: the session records them as [MEDIA_POSITION], which never
     * matches a prompt token, so no later prompt reuses them as a prefix. Returns the number of positions evaluated.
     */
    private suspend fun evaluateMultimodal(bridge: NativeLlamaBridge, chunks: Long): Int {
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
        session.set(IntArray(maxOf(result.value, 16)) { MEDIA_POSITION }, result.value)
        return result.value
    }

    /**
     * Evaluates the part of [tokens] not already in the session, leaving the logits of the last token readable; returns
     * the number of tokens evaluated.
     */
    private suspend fun evaluatePrompt(bridge: NativeLlamaBridge, tokens: IntArray, options: GenerationOptions): Int {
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
        return tokens.size - keep
    }

    /**
     * Runs [call] on context [ctx] with the native abort wired to the calling coroutine's job: cancelling it (or
     * [abortActiveGeneration] / [close]) makes llama.cpp stop at its next abort poll. The abort latch is cleared once
     * on entry and stays armed for the whole call, so an abort landing between two decodes is not lost.
     */
    private suspend inline fun <T> abortable(bridge: NativeLlamaBridge, ctx: Long, call: () -> T): T =
        abortGate.armedFor(bridge, ctx, { isClosed }, call)

    /** Constants and factory functions of [LlamaEngine]. */
    public companion object {
        /**
         * Stands for one media item (image, audio clip or video) in a multimodal prompt (libmtmd's default media
         * marker).
         *
         * Experimental: multimodal input follows libmtmd, whose API and marker conventions are still changing upstream.
         */
        @ExperimentalKggmlApi
        public const val MEDIA_MARKER: String = "<__media__>"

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
        public fun nativeInfo(): LlamaNativeInfo = LlamaBridgeHolder.platform.get().nativeInfo()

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
            timeSource: TimeSource = TimeSource.Monotonic,
            source: ModelSource = ModelSource.Path(modelPath),
        ): LlamaEngine {
            requireOneSequenceFor(options.draftModel, contextConfig)
            val engine = LlamaEngine(
                modelPath,
                backendConfig,
                contextConfig,
                options.copy(loraAdapters = options.loraAdapters.toList()), // the caller may change theirs while it loads
                bridges,
                availableBackends,
                dispatcherFactory,
                autoPolicy,
                diagnostics,
                kvCache,
                timeSource,
                source,
            )
            engine.start()
            return engine
        }
    }
}

/** Rejects a [modelPath] that cannot name a file. */
internal fun requireModelPath(modelPath: String) {
    require(modelPath.isNotEmpty()) { "modelPath must not be empty" }
    require('\u0000' !in modelPath) { "modelPath must not contain NUL characters" }
}

/** The path of a [ModelSource.Path], or `""`: [LlamaEngine.modelPath]. */
internal fun ModelSource.pathOrEmpty(): String = (this as? ModelSource.Path)?.path.orEmpty()

/** Rejects a [draftModel] with a context of several sequences, which speculative decoding does not support. */
internal fun requireOneSequenceFor(draftModel: LlamaDraftModel?, contextConfig: LlamaContextConfig) {
    require(draftModel == null || contextConfig.maxSequences == 1) {
        "speculative decoding (LlamaEngineOptions.draftModel) needs LlamaContextConfig.maxSequences = 1"
    }
}

/**
 * The native context parameters of a [LlamaEngine] context of [length] tokens: the generation context with the
 * [kvCache] types, or the embedding context (F16) when [kvCache] is `null`.
 */
internal fun llamaContextParams(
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
        maxSequences = if (embeddings) 1 else contextConfig.maxSequences,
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
 * The body of `LlamaEngine.abortable`: runs [call] on context [ctx] with this gate armed for it and the calling
 * coroutine's job wired to its native abort. The abort latch is cleared once on entry and stays armed for the whole call.
 */
private suspend inline fun <T> AbortGate.armedFor(
    bridge: NativeLlamaBridge,
    ctx: Long,
    closed: () -> Boolean,
    call: () -> T,
): T {
    val job = currentCoroutineContext().job
    bridge.clearAbort(ctx)
    val arming = arm(ctx)
    // close() sets the flag before it fires the gate: a close() that fired while the gate was not armed yet (or
    // whose request clearAbort just erased) is seen here, so the call is cancelled rather than run (#387).
    if (closed()) bridge.requestAbort(ctx)
    // onCancelling = true: the handler must run while this thread is still blocked in native code.
    // Fires at this call's arming only: a handler still running after dispose() must not abort the next call.
    @OptIn(InternalCoroutinesApi::class)
    val registration = job.invokeOnCompletion(onCancelling = true, invokeImmediately = true) { cause ->
        if (cause != null) fire(arming) { bridge.requestAbort(it) }
    }
    try {
        return call()
    } finally {
        registration.dispose()
        disarm()
    }
}
