package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.ModelSource
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.SerialExecutor
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import com.donfuldauer.kggml.runtime.DeviceProfiles
import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicReference
import kotlin.time.DurationUnit
import kotlin.time.TimeSource
import kotlin.time.measureTime

/**
 * What a [LlamaModel] loads and how: the options of [LlamaEngineOptions] that belong to the weights, with the same
 * meaning and defaults.
 *
 * Experimental (#415).
 *
 * @property gpuDevice index among the GPU devices of the selected kind ([LlamaEngineOptions.gpuDevice]).
 * @property allowBackendFallback when the requested backend is unavailable, load on the next one instead of failing
 *   ([LlamaEngineOptions.allowBackendFallback]).
 * @property useMlock lock the model weights in RAM (`mlock`).
 * @property projectorPath multimodal projector GGUF, loaded once for all engines ([LlamaEngineOptions.projectorPath]);
 *   needs the add-on `com.donfuldauer:kggml-llama-multimodal`. `null` = text only.
 * @property imageMinTokens minimum embeddings per image ([LlamaEngineOptions.imageMinTokens]).
 * @property imageMaxTokens maximum embeddings per image ([LlamaEngineOptions.imageMaxTokens]).
 * @property loraAdapters LoRA adapters loaded once for all engines ([LlamaEngineOptions.loraAdapters]). Every engine
 *   starts with their [LlamaLoraAdapter.scale]s and has its own from there on ([LlamaEngine.setLoraScales]).
 */
@ExperimentalKggmlApi
public data class LlamaModelOptions(
    val gpuDevice: Int = 0,
    val allowBackendFallback: Boolean = true,
    val useMlock: Boolean = false,
    val projectorPath: String? = null,
    val imageMinTokens: Int = 0,
    val imageMaxTokens: Int = 0,
    val loraAdapters: List<LlamaLoraAdapter> = emptyList(),
) {
    init {
        val _ = toEngineOptions(draftModel = null) // the same rules, checked there
    }

    /** These options plus an engine's own [draftModel], as [LlamaEngine.options]. */
    internal fun toEngineOptions(draftModel: LlamaDraftModel?): LlamaEngineOptions = LlamaEngineOptions(
        gpuDevice = gpuDevice,
        allowBackendFallback = allowBackendFallback,
        useMlock = useMlock,
        projectorPath = projectorPath,
        imageMinTokens = imageMinTokens,
        imageMaxTokens = imageMaxTokens,
        loraAdapters = loraAdapters.toList(),
        draftModel = draftModel,
    )
}

/**
 * Loads the GGUF model at [modelPath] once, for any number of engines ([LlamaModel.newEngine]).
 *
 * [backendConfig] and [options] work as in the [LlamaEngine] factory: the backend is chosen, checked and, with
 * [LlamaModelOptions.allowBackendFallback], replaced by the next one here, for every engine of the model. On a GPU a
 * small context is created and freed for that check. With [BackendConfig.useDeviceProfile] the settings left on
 * automatic are filled from the device's profile.
 *
 * Experimental (#415).
 *
 * @throws IllegalArgumentException if [modelPath] is empty or contains a NUL character.
 * @throws com.donfuldauer.kggml.core.ModelLoadException if the model, the projector or a LoRA adapter cannot be loaded.
 * @throws com.donfuldauer.kggml.core.InvalidInputException if a projector is set without the multimodal add-on
 *   installed.
 * @throws com.donfuldauer.kggml.core.BackendUnavailableException if the backend is unavailable and fallback is off.
 * @throws com.donfuldauer.kggml.core.OutOfMemoryException if the weights cannot be allocated.
 * @throws com.donfuldauer.kggml.core.NativeFailureException if the native libraries cannot be loaded.
 */
@ExperimentalKggmlApi
public suspend fun LlamaModel(
    modelPath: String,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    options: LlamaModelOptions = LlamaModelOptions(),
): LlamaModel {
    requireModelPath(modelPath)
    return LlamaModel(ModelSource.Path(modelPath), backendConfig, options)
}

/**
 * Loads the GGUF model of [source] once, for any number of engines: the [LlamaModel] factory for a model that is not a
 * file of its own, such as an Android asset. See the `LlamaEngine` factory with a [ModelSource] for how a source is
 * read and what it costs.
 *
 * Experimental (#418).
 *
 * @throws com.donfuldauer.kggml.core.ModelLoadException if the source cannot be read, is truncated or is not a loadable
 *   GGUF model, or the projector or a LoRA adapter cannot be loaded.
 * @throws com.donfuldauer.kggml.core.InvalidInputException if [source] is a file descriptor on Windows, or a projector
 *   is set without the multimodal add-on installed.
 * @throws com.donfuldauer.kggml.core.BackendUnavailableException if the backend is unavailable and fallback is off.
 * @throws com.donfuldauer.kggml.core.OutOfMemoryException if the weights cannot be allocated.
 * @throws com.donfuldauer.kggml.core.NativeFailureException if the native libraries cannot be loaded.
 */
@ExperimentalKggmlApi
public suspend fun LlamaModel(
    source: ModelSource,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    options: LlamaModelOptions = LlamaModelOptions(),
): LlamaModel = LlamaModel.open(
    source = source,
    requestedConfig = backendConfig,
    backendConfig = DeviceProfiles.apply(DeviceProfiles.LLAMA, backendConfig),
    options = options,
    environment = LlamaEnvironment(
        bridges = LlamaBridgeHolder.platform,
        availableBackends = { platformAvailableBackends() },
        dispatcherFactory = SerialDispatcherFactory.Default,
        autoPolicy = platformLlamaAutoPolicy(),
        diagnostics = BackendDiagnostics.Runtime,
    ),
)

/** What a [LlamaModel] and its engines get from the platform; replaced in tests. */
internal class LlamaEnvironment(
    val bridges: LlamaBridgeHolder,
    val availableBackends: () -> Set<ComputeBackend>,
    val dispatcherFactory: SerialDispatcherFactory,
    val autoPolicy: LlamaAutoPolicy,
    val diagnostics: BackendDiagnostics,
    val timeSource: TimeSource = TimeSource.Monotonic,
)

/**
 * The weights of one GGUF model, shared by several [LlamaEngine]s: `N` engines need the memory of the weights (and of
 * the projector and LoRA adapters) once plus `N` contexts, instead of `N` copies.
 *
 * Create it with the [LlamaModel] factory function and engines with [newEngine]:
 *
 * ```
 * LlamaModel(path).use { model ->
 *     model.newEngine().use { chat ->
 *         model.newEngine(LlamaContextConfig(contextLength = 1024)).use { titles -> ... }
 *     }
 * }
 * ```
 *
 * **Independent engines.** Every engine has its own session, sampling, LoRA scales, embedding contexts and thread, and
 * is used and closed like one created with the [LlamaEngine] factory. Engines generate at the same time and share the
 * CPU cores or the GPU while they do, so each is slower than alone. They take turns in two cases: on the OpenCL
 * backend, which cannot compute for two contexts at once, every decode waits for the one running; and on every backend
 * one image or audio clip is encoded at a time per projector. Cancelling or closing an engine that waits ends the wait.
 *
 * **Lifetime.** The weights stay loaded until the model *and* every engine created from it are closed, in any order:
 * [close] only stops [newEngine] and gives up the model's own hold on them, so a model may be closed while its engines go
 * on.
 *
 * Experimental (#415).
 */
@ExperimentalKggmlApi
public class LlamaModel private constructor(
    /** Path of the loaded GGUF model; empty when it was loaded from another [ModelSource] than a path. */
    public val modelPath: String,
    source: ModelSource,
    /** The configuration as passed to the factory, before the device profile. */
    private val requestedConfig: BackendConfig,
    /** The backend configuration this model was loaded with; its engines use it too. */
    public val backendConfig: BackendConfig,
    /** The options this model was loaded with. */
    public val options: LlamaModelOptions,
    private val environment: LlamaEnvironment,
) : AutoCloseable {
    private val executor = SerialExecutor("kggml-llama-model-${nextInstanceId.addAndFetch(1)}", environment.dispatcherFactory)
    private val loaded = AtomicReference<LoadedModel?>(null)

    /** What [start] loads; dropped once loaded, so that a [ModelSource.Bytes] does not stay in memory. */
    private val pendingSource = AtomicReference<ModelSource?>(source)
    private val loadTime = AtomicReference(0.0)
    private val closed = AtomicBoolean(false)

    private fun loadedModel(): LoadedModel = loaded.load() ?: error("LlamaModel is not loaded")

    /** The backend the model and its engines run on (never [ComputeBackend.AUTO]). */
    public val activeBackend: ComputeBackend get() = loadedModel().outcome.backend

    /** Why [activeBackend] is not the requested backend, or `null` (see [LlamaEngine.backendFallbackReason]). */
    public val backendFallbackReason: String? get() = loadedModel().outcome.fallbackReason

    /** The GPU the model is offloaded to, or `null` on the CPU. */
    public val activeDeviceName: String? get() = loadedModel().outcome.deviceName

    /** Static properties of the model. */
    public val modelInfo: LlamaModelInfo get() = loadedModel().info

    /**
     * How long loading took, in milliseconds: the weights with any backend fallback, the LoRA adapters and the
     * projector. [LlamaEngine.loadMs] of an engine from [newEngine] is the time its own context took.
     */
    public val loadMs: Double get() = loadTime.load()

    /** `true` once [close] has been called. */
    public val isClosed: Boolean get() = closed.load()

    /**
     * Creates an engine on this model: its contexts are new, the weights are not loaded again. The engine's
     * [LlamaEngine.backendConfig] and [LlamaEngine.options] are this model's, with [cpuThreads] and [draftModel].
     *
     * The engine keeps the weights loaded until it is closed, also after [close]. A GPU that cannot create the context
     * fails this call: the model is loaded on its backend already, so there is no fallback to another one.
     *
     * @param contextConfig context window and batch settings of the engine.
     * @param kvCache the engine's KV cache storage types ([KvCacheConfig]).
     * @param draftModel draft model for speculative decoding ([LlamaEngineOptions.draftModel]), loaded for this engine
     *   alone; needs [LlamaContextConfig.maxSequences] `= 1`.
     * @param cpuThreads the engine's [BackendConfig.cpuThreads]; `null` = this model's. Engines that generate at the
     *   same time on the CPU are faster when their threads add up to no more than the performance cores.
     * @throws IllegalArgumentException if [draftModel] is set with several sequences, if [KvCacheConfig.valueType] is
     *   quantized and this model was loaded with [BackendConfig.useFlashAttention] `false`, or if [cpuThreads] is
     *   negative.
     * @throws IllegalStateException if this model is closed.
     * @throws com.donfuldauer.kggml.core.BackendUnavailableException if the GPU cannot run the context.
     * @throws com.donfuldauer.kggml.core.OutOfMemoryException if the KV cache cannot be allocated.
     * @throws com.donfuldauer.kggml.core.InvalidInputException if the model cannot use the types of [kvCache], or the
     *   draft model does not fit it.
     * @throws com.donfuldauer.kggml.core.ModelLoadException if the draft model cannot be loaded.
     */
    public suspend fun newEngine(
        contextConfig: LlamaContextConfig = LlamaContextConfig.DEFAULT,
        kvCache: KvCacheConfig = KvCacheConfig.DEFAULT,
        draftModel: LlamaDraftModel? = null,
        cpuThreads: Int? = null,
    ): LlamaEngine = newEngine(contextConfig, kvCache, draftModel, cpuThreads, environment.dispatcherFactory)

    /** [newEngine] with the engine's own [dispatcherFactory]. */
    internal suspend fun newEngine(
        contextConfig: LlamaContextConfig,
        kvCache: KvCacheConfig,
        draftModel: LlamaDraftModel?,
        cpuThreads: Int?,
        dispatcherFactory: SerialDispatcherFactory,
    ): LlamaEngine {
        requireFlashAttentionFor(kvCache, requestedConfig)
        requireOneSequenceFor(draftModel, contextConfig)
        val config = kvCacheProfiled(kvCache, backendConfig).let { if (cpuThreads == null) it else it.copy(cpuThreads = cpuThreads) }
        val shared = loadedModel()
        // retain() alone would still succeed on a closed model that another engine keeps loaded.
        check(!isClosed && shared.retain()) { "LlamaModel is closed" }
        var engine: LlamaEngine? = null
        try {
            engine = LlamaEngine(
                modelPath,
                config,
                contextConfig,
                options.toEngineOptions(draftModel),
                environment.bridges,
                environment.availableBackends,
                dispatcherFactory,
                environment.autoPolicy,
                environment.diagnostics,
                kvCache,
                environment.timeSource,
                shared = shared,
            )
        } finally {
            if (engine == null) shared.release() // no engine that would do it
        }
        engine.start() // closes the engine on a failure or cancellation, which releases its reference
        return engine
    }

    private suspend fun start() {
        var started = false
        try {
            executor.execute {
                val loader = ModelLoader(
                    checkNotNull(pendingSource.exchange(null)) { "already loaded" },
                    backendConfig,
                    options.toEngineOptions(draftModel = null),
                    environment.availableBackends,
                    environment.autoPolicy,
                    environment.diagnostics,
                )
                val bridge = environment.bridges.get()
                val probe = GpuProbe(backendConfig)
                val time = environment.timeSource.measureTime {
                    val model = loader.load(bridge, probe)
                    loaded.store(model)
                    probe.discard(bridge)
                }
                loadTime.store(time.toDouble(DurationUnit.MILLISECONDS))
            }
            started = true
        } finally {
            if (!started) close()
        }
    }

    /**
     * Closes the model: [newEngine] fails from now on, and the weights are freed as soon as no engine uses them, on
     * the thread of whichever closes last. Returns at once. Idempotent and safe from any thread.
     */
    override fun close() {
        if (!closed.compareAndSet(expectedValue = false, newValue = true)) return
        // While engines use the model, give it up here: an engine closed after this call is then the one that frees it.
        val released = loaded.load()?.releaseUnlessLast() == true
        executor.close { if (!released) loaded.load()?.release() }
    }

    /**
     * [close]s the model and suspends until its weights have been freed, which is after every engine created from it
     * has been closed: close the engines first, or from another coroutine. Idempotent; cancelling the caller stops the
     * wait, not the release.
     */
    public suspend fun closeAndAwait() {
        close()
        executor.awaitReleased()
        loaded.load()?.awaitFreed()
    }

    internal companion object {
        private val nextInstanceId = AtomicInt(0)

        suspend fun open(
            source: ModelSource,
            requestedConfig: BackendConfig,
            backendConfig: BackendConfig,
            options: LlamaModelOptions,
            environment: LlamaEnvironment,
        ): LlamaModel {
            // The model's own list of adapters: the caller may change theirs.
            val owned = options.copy(loraAdapters = options.loraAdapters.toList())
            val model = LlamaModel(source.pathOrEmpty(), source, requestedConfig, backendConfig, owned, environment)
            model.start()
            return model
        }
    }
}

/**
 * The [ProbeContext] of a [LlamaModel], which has no context of its own: the smallest one that still runs the load-time
 * warm-up (#223), on a GPU only, where that can fail.
 */
private class GpuProbe(private val backendConfig: BackendConfig) : ProbeContext {
    private var context = 0L

    override fun open(bridge: NativeLlamaBridge, model: ProbedModel, loras: LoadedLoras): Int {
        if (!model.usesGpu) return LlamaStatus.OK
        val config = LlamaContextConfig(contextLength = TOKENS, batchSize = TOKENS, microBatchSize = TOKENS)
        val created = bridge.contextCreate(
            model.handle,
            llamaContextParams(backendConfig, config, TOKENS, TOKENS, KvCacheConfig.DEFAULT),
        )
        if (created.status == LlamaStatus.OK) context = created.handle
        return created.status
    }

    override fun discard(bridge: NativeLlamaBridge) {
        if (context != 0L) bridge.contextFree(context)
        context = 0L
    }

    private companion object {
        const val TOKENS = 64
    }
}
