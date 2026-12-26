package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelSource
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import com.donfuldauer.kggml.runtime.BackendFallbackTracker
import com.donfuldauer.kggml.runtime.BackendOutcome
import kotlin.concurrent.atomics.AtomicInt
import kotlinx.coroutines.CompletableDeferred

/**
 * A loaded model with what is loaded for it once: its weights, LoRA adapters (#296) and projector. Owned by references
 * (#415): the [LlamaEngine] that loaded it for itself, or a [LlamaModel] and every engine it created. The last [release]
 * frees it, on the thread it is called on. Everything here is read-only once loaded, so engines read it from their own
 * threads; the native libraries take turns where a backend or the projector needs it.
 */
internal class LoadedModel(
    private val parts: ModelParts,
    raw: RawModelInfo,
    val outcome: BackendOutcome,
    val info: LlamaModelInfo,
    /** What the projector accepts (all `false` without one). */
    val caps: RawMtmdCaps,
    val chatTemplate: String?,
) {
    /** The native model. */
    val handle: Long get() = parts.model

    /** The native projector, `0` without one. */
    val projector: Long get() = parts.projector

    /** The native LoRA adapters. */
    val loras: LoadedLoras get() = parts.loras

    val usesGpu: Boolean = raw.usesGpu

    /** Positions the model has embeddings for, `0` = no limit (#559). */
    val maxPositions: Int = raw.maxPositions
    val fingerprint: SessionCodec.Fingerprint = SessionCodec.Fingerprint(raw.vocabularySize, raw.embeddingSize, raw.layerCount)

    private val references = AtomicInt(1)
    private val freed = CompletableDeferred<Unit>()

    /** Adds a reference; `false` if the last one is gone, so the model must not be used. */
    fun retain(): Boolean {
        while (true) {
            val count = references.load()
            if (count == 0) return false
            if (references.compareAndSet(count, count + 1)) return true
        }
    }

    /** Drops one reference; the last one frees the projector, the adapters and the model, after every context on them. */
    fun release() {
        if (references.addAndFetch(-1) != 0) return
        try {
            parts.free()
        } finally {
            val _ = freed.complete(Unit) // completed here only, by the last reference
        }
    }

    /** Drops one reference unless it is the last one, whose [release] frees the model; `true` if dropped. Never blocks. */
    fun releaseUnlessLast(): Boolean {
        while (true) {
            val count = references.load()
            if (count <= 1) return false
            if (references.compareAndSet(count, count - 1)) return true
        }
    }

    /** Suspends until the last [release] has freed the model. */
    suspend fun awaitFreed(): Unit = freed.await()
}

/** The native LoRA adapters of a model, in the order of [LlamaEngineOptions.loraAdapters]. */
internal class LoadedLoras(val handles: LongArray, val identities: LongArray) {
    companion object {
        val NONE = LoadedLoras(LongArray(0), LongArray(0))
    }
}

/** The native handles behind a [LoadedModel], filled in as they load so that [free] releases a partial load too. */
internal class ModelParts(val bridge: NativeLlamaBridge, val model: Long) {
    var projector: Long = 0L
    var loras: LoadedLoras = LoadedLoras.NONE
        private set

    /** Loads [adapters]. An adapter failure is never a backend failure: the caller does not fall back. */
    fun loadLoras(adapters: List<LlamaLoraAdapter>, backend: ComputeBackend) {
        val loading = LoadedLoras(LongArray(adapters.size), LongArray(adapters.size))
        loras = loading // holds each adapter as it goes: free() releases them when a later one fails
        adapters.forEachIndexed { i, adapter ->
            val loaded = bridge.loraLoad(model, adapter.path)
            bridge.check(loaded.status, "kggml_llama_lora_load", backend)
            loading.handles[i] = loaded.handle
            val info = bridge.loraInfo(loaded.handle)
            bridge.check(info.status, "kggml_llama_lora_get_info", backend)
            loading.identities[i] = info.identity
        }
    }

    /** Frees the projector, the adapters and the model, after every context they were used with. */
    fun free() {
        if (projector != 0L) bridge.mtmdFree(projector)
        projector = 0L
        loras.handles.forEach { if (it != 0L) bridge.loraFree(it) }
        loras = LoadedLoras.NONE
        bridge.modelFree(model)
    }
}

/**
 * The context a [ModelLoader] opens on a model to find out whether its backend works: a GPU context is warmed up when it
 * is created (#223), so a backend that cannot run the model is only found out there.
 */
internal interface ProbeContext {
    /** Opens the context on [model] and returns the native status of its creation; throws for any later failure. */
    fun open(bridge: NativeLlamaBridge, model: ProbedModel, loras: LoadedLoras): Int

    /** Frees what [open] opened, if anything: the model is about to be freed. */
    fun discard(bridge: NativeLlamaBridge)
}

/** A native model handle and whether the model runs on a GPU. */
internal class ProbedModel(val handle: Long, val usesGpu: Boolean)

/** The path of a [ModelSource.Path], or `""`: [LlamaEngine.modelPath]. */
internal fun ModelSource.pathOrEmpty(): String = (this as? ModelSource.Path)?.path.orEmpty()

/** Loads the model of [source] on the first backend that works, starting from the one [backendConfig] asks for. */
internal class ModelLoader(
    private val source: ModelSource,
    private val backendConfig: BackendConfig,
    private val options: LlamaEngineOptions,
    private val availableBackends: () -> Set<ComputeBackend>,
    private val autoPolicy: LlamaAutoPolicy,
    private val diagnostics: BackendDiagnostics,
) {
    /** Loads the model, its adapters and its projector; [probe] stays open on the result. Frees everything on a failure. */
    fun load(bridge: NativeLlamaBridge, probe: ProbeContext): LoadedModel {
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
                source,
                RawModelParams(
                    backend = LlamaBackendKind.of(backend),
                    gpuLayers = backendConfig.effectiveGpuLayers(backend),
                    gpuDevice = options.gpuDevice,
                    useMmap = backendConfig.useMmap,
                    useMlock = options.useMlock,
                ),
            )
            val next = backend.fallback.takeIf { options.allowBackendFallback }
            if (result.status == LlamaStatus.OK) {
                adopt(ModelParts(bridge, result.handle), backend, fallback, mayFallBack = next != null, probe)?.let { return it }
                // The context failed its load-time GPU warm-up (#223): try the next backend.
                backend = next ?: error("adopt() falls back only when a next backend exists")
                continue
            }
            if (result.status != LlamaStatus.BACKEND_UNAVAILABLE || next == null) {
                throw bridge.nativeError(result.status, "kggml_llama_model_load", backend)
            }
            fallback.failed(backend, bridge::lastError) // the thread-local message of the failed load
            backend = next
        }
    }

    /**
     * Takes ownership of the model in [parts], opens [probe] on it and loads its adapters and projector. Returns `null`, with
     * everything freed, when [mayFallBack] and the backend turns out not to work (`BACKEND_UNAVAILABLE`): a GPU context
     * whose load-time warm-up failed (#223), e.g. a compute pipeline the driver cannot build, or a projector whose
     * weights the GPU refused (#276).
     */
    private fun adopt(
        parts: ModelParts,
        requested: ComputeBackend,
        fallback: BackendFallbackTracker,
        mayFallBack: Boolean,
        probe: ProbeContext,
    ): LoadedModel? {
        val bridge = parts.bridge
        val model = parts.model
        var adopted: LoadedModel? = null
        try {
            val raw = bridge.modelInfo(model)
            bridge.check(raw.status, "kggml_llama_model_get_info", requested)
            if (!raw.hasDecoder) throw InvalidInputException("model cannot generate text (no decoder)")
            parts.loadLoras(options.loraAdapters, requested)
            val template = bridge.modelChatTemplateOrNull(model, requested)
            val info = raw.toModelInfo(bridge.modelDescription(model), bridge.classifier(model))
            val opened = probe.open(bridge, ProbedModel(model, raw.usesGpu), parts.loras)
            val backend = LlamaBackendKind.toComputeBackend(raw.backend) ?: requested
            val caps = if (opened == LlamaStatus.BACKEND_UNAVAILABLE && mayFallBack) {
                fallback.failed(requested, bridge::lastError) // the thread-local message of the failed context create
                null
            } else {
                bridge.check(opened, "kggml_llama_context_create", requested)
                loadProjector(parts, backend, fallback.takeIf { mayFallBack })
            }
            if (caps != null) {
                adopted = LoadedModel(parts, raw, fallback.outcome(backend, options.gpuDevice), info, caps, template)
            }
        } finally {
            if (adopted == null) {
                probe.discard(bridge)
                parts.free()
            }
        }
        return adopted
    }

    /** Loads the projector, if any, into [parts]; `null` when the GPU refused it and [fallback] has a next backend. */
    private fun loadProjector(parts: ModelParts, backend: ComputeBackend, fallback: BackendFallbackTracker?): RawMtmdCaps? {
        val path = options.projectorPath ?: return RawMtmdCaps(LlamaStatus.OK)
        val params = projectorParams(backendConfig, options, backend)
        return parts.bridge.loadProjector(parts.model, path, params, fallback) { parts.projector = it }
    }
}

/** The libmtmd parameters of a projector on [backend] for a model loaded with [config] and [options]. */
private fun projectorParams(config: BackendConfig, options: LlamaEngineOptions, backend: ComputeBackend): RawMtmdParams =
    RawMtmdParams(
        backend = LlamaBackendKind.of(backend),
        threads = if (config.cpuThreads == BackendConfig.AUTO_THREADS) 0 else config.cpuThreads,
        flashAttention = flashAttentionMode(config),
        imageMinTokens = options.imageMinTokens,
        imageMaxTokens = options.imageMaxTokens,
        warmup = false,
    )

/** The public [LlamaModelInfo] of a `kggml_llama_model_get_info()` result, the model's [description] and [classifier]. */
private fun RawModelInfo.toModelInfo(description: String, classifier: RawClassifier): LlamaModelInfo = LlamaModelInfo(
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
    isReranker = classifier.reranker,
    classifierLabels = classifier.labels,
)
