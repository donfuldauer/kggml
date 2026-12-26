package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.ModelSource
import kotlin.concurrent.atomics.AtomicReference

/**
 * A draft model for speculative decoding ([LlamaEngineOptions.draftModel], #299): a small model sharing the target's
 * tokenizer (e.g. Qwen2.5-0.5B-Instruct for Qwen2.5-7B-Instruct) proposes up to [maxDraftTokens] tokens per step by
 * greedy decoding, and the target checks them all in one batched decode with the generation's own sampler. Every
 * emitted token is still sampled from the target with the same history and the same random draws as plain decoding,
 * so the output is the target's own, with the same sampler settings, grammar, stop rules and seed, apart from the
 * floating-point differences between a batched and a single-token decode; it is only faster when drafts are accepted
 * ([LlamaEngine.speculativeStats]). Greedy and low-temperature settings accept the most drafts.
 *
 * The draft is loaded with the model, on the backend the model ended up on (after a fallback too), with the model's
 * threads, flash attention, `mmap` / `mlock` settings and KV cache types, and a context as long as the model's: it adds
 * its weights plus a full-length KV cache to the memory the engine needs. It never gets the model's LoRA adapters
 * ([LlamaEngineOptions.loraAdapters]); output stays exact, but fewer drafts may be accepted. Only text prompts use it:
 * image prompts decode plainly. A failing draft decode (e.g. out of GPU memory) only turns speculation off for the rest
 * of that generation.
 *
 * Creating the engine fails with [com.donfuldauer.kggml.core.ModelLoadException] when the draft file is missing or not
 * a model, and with [com.donfuldauer.kggml.core.InvalidInputException] when its vocabulary does not match the model's
 * (`"draft model vocabulary is incompatible with the target: <reason>"`, llama.cpp's checks: the same tokenizer type,
 * BOS / EOS, vocabulary sizes at most 128 apart, identical token texts) or when the model or the draft is a recurrent or
 * hybrid model (Mamba, RWKV, Qwen3.5 ...), whose memory cannot drop rejected drafts.
 *
 * Experimental: marked on its constructor, properties and companion members, not the class, because the stable
 * [LlamaEngineOptions] constructor names it (#293).
 *
 * @property path the draft model GGUF file; must not be empty or contain NUL characters.
 * @property maxDraftTokens tokens drafted per step, `1..`[MAX_DRAFT_TOKENS] (llama.cpp's default: 3).
 * @property minDraftProbability stop drafting when the draft's top-token probability falls below this, `0..1`
 *   (`0` = never).
 * @property gpuLayers layers of the draft offloaded to the GPU on a GPU backend ([BackendConfig.ALL_GPU_LAYERS] = all).
 */
public data class LlamaDraftModel @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi val path: String,
    @property:ExperimentalKggmlApi val maxDraftTokens: Int = DEFAULT_MAX_DRAFT_TOKENS,
    @property:ExperimentalKggmlApi val minDraftProbability: Float = 0f,
    @property:ExperimentalKggmlApi val gpuLayers: Int = BackendConfig.ALL_GPU_LAYERS,
) {
    init {
        require(path.isNotEmpty()) { "path must not be empty" }
        require('\u0000' !in path) { "path must not contain NUL characters" }
        require(maxDraftTokens in 1..MAX_DRAFT_TOKENS) { "maxDraftTokens must be in 1..$MAX_DRAFT_TOKENS, was $maxDraftTokens" }
        require(minDraftProbability in 0f..1f) { "minDraftProbability must be in 0..1, was $minDraftProbability" }
        require(gpuLayers >= BackendConfig.ALL_GPU_LAYERS) { "gpuLayers must be >= -1, was $gpuLayers" }
    }

    /** Limits of [LlamaDraftModel]. */
    public companion object {
        /** Upper bound of [maxDraftTokens] (`KGGML_LLAMA_SPECULATIVE_MAX_DRAFT`). */
        @ExperimentalKggmlApi
        public const val MAX_DRAFT_TOKENS: Int = 16

        /** The default [maxDraftTokens] (llama.cpp's). */
        @ExperimentalKggmlApi
        public const val DEFAULT_MAX_DRAFT_TOKENS: Int = 3
    }
}

/**
 * Cumulative speculative-decoding counters of one [LlamaEngine] ([LlamaEngine.speculativeStats], #299).
 *
 * @property steps verification steps: batched decodes of the target that checked at least one drafted token.
 * @property draftedTokens tokens the draft proposed.
 * @property acceptedTokens drafted tokens the target accepted.
 */
@ExperimentalKggmlApi
public data class LlamaSpeculativeStats(
    val steps: Long,
    val draftedTokens: Long,
    val acceptedTokens: Long,
) {
    /** [acceptedTokens] / [draftedTokens], or `0` before the first draft. */
    val acceptanceRate: Double
        get() = if (draftedTokens == 0L) 0.0 else acceptedTokens.toDouble() / draftedTokens
}

/**
 * The draft model of one [LlamaEngine] (#299): its native model, context and speculative object, and the counters.
 * Every method except [stats] and [reset] runs on the engine thread.
 */
internal class LlamaDraft(private val draft: LlamaDraftModel?) {
    private var model = 0L
    private var context = 0L
    private var spec = 0L
    private val counters = AtomicReference(if (draft == null) null else ZERO)

    /** Outputs of the last [step] (`out[0 until RawStepResult.count]`). */
    val out = IntArray(LlamaDraftModel.MAX_DRAFT_TOKENS + 1)

    /** `true` once the draft is loaded and linked to the target. */
    val active: Boolean get() = spec != 0L

    /** The counters, `null` without a draft model; readable from any thread. */
    val stats: LlamaSpeculativeStats? get() = counters.load()

    /** Zeroes the counters (any thread; no-op without a draft model). */
    fun reset() {
        if (draft != null) counters.store(ZERO)
    }

    /**
     * Loads the draft on [backend] (the target's resolved backend) and links a context of [params] to [target]. On a
     * failure everything loaded so far stays in the handles for [free]; the caller frees and rethrows.
     */
    fun load(bridge: NativeLlamaBridge, target: Long, backend: ComputeBackend, params: RawModelParams, contextParams: RawContextParams) {
        val draft = draft ?: return
        val gpuLayers = if (backend == ComputeBackend.CPU_ONLY) 0 else draft.gpuLayers
        val loaded = bridge.modelLoad(
            ModelSource.Path(draft.path),
            params.copy(backend = LlamaBackendKind.of(backend), gpuLayers = gpuLayers),
        )
        bridge.check(loaded.status, "kggml_llama_model_load (draft model)", backend)
        model = loaded.handle
        // The draft decodes one token at a time after its catch-up; its batch only needs room for a whole step.
        val created = bridge.contextCreate(
            model,
            contextParams.copy(batchSize = maxOf(contextParams.batchSize, LlamaDraftModel.MAX_DRAFT_TOKENS + 1), maxOutputs = 0),
        )
        bridge.check(created.status, "kggml_llama_context_create (draft model)", backend)
        context = created.handle
        val linked = bridge.speculativeCreate(target, context, draft.maxDraftTokens, draft.minDraftProbability)
        bridge.check(linked.status, "kggml_llama_speculative_create", backend)
        spec = linked.handle
    }

    /**
     * Hands the target's history to the draft after a prompt evaluation and returns the native status (CANCELLED on an
     * abort; a draft failure only turns drafting off).
     */
    fun sync(bridge: NativeLlamaBridge, history: IntArray): Int = bridge.speculativeSync(spec, history, history.size)

    /** One draft + verify step of [request] into [out]; counts it on success. */
    fun step(bridge: NativeLlamaBridge, sampler: Long, request: RawStepRequest): RawStepResult {
        val result = bridge.speculativeStep(spec, sampler, request, out)
        if (result.status == LlamaStatus.OK && result.drafted > 0) {
            // A compare-and-set loop: resetSpeculativeStats() may store ZERO from another thread meanwhile.
            var before = counters.load()
            while (before != null && !counters.compareAndSet(before, before.after(result))) before = counters.load()
        }
        return result
    }

    /** Frees the speculative object and the draft context: first thing in the engine's release, before its contexts. */
    fun freeLinks(bridge: NativeLlamaBridge) {
        if (spec != 0L) bridge.speculativeFree(spec)
        if (context != 0L) bridge.contextFree(context)
        spec = 0L
        context = 0L
    }

    /** Frees the draft model: after [freeLinks], next to the target model. */
    fun freeModel(bridge: NativeLlamaBridge) {
        if (model != 0L) bridge.modelFree(model)
        model = 0L
    }

    private companion object {
        val ZERO = LlamaSpeculativeStats(0, 0, 0)

        /** These counters plus one step that drafted [RawStepResult.drafted] tokens and accepted all but its last output. */
        fun LlamaSpeculativeStats.after(step: RawStepResult) =
            LlamaSpeculativeStats(steps + 1, draftedTokens + step.drafted, acceptedTokens + step.count - 1)
    }
}
