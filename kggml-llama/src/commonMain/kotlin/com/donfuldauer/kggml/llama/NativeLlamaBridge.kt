package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.ModelSource
import com.donfuldauer.kggml.core.NativeFailureException
import kotlin.concurrent.atomics.AtomicReference

/**
 * Raw, 1:1 view of the `kggml_llama.h` C ABI (text generation), plus the multimodal part (`kggml_llama_mtmd.h`, libmtmd)
 * of the add-on `kggml-llama-multimodal` (#450): its methods delegate to the add-on's [LlamaMultimodalBridge] when
 * `LlamaMultimodal.install()` registered it ([LlamaAddons]) and throw [LlamaAddons.multimodalMissing] otherwise.
 *
 * Implemented by the JNI bridge (Android, JVM Desktop), the Kotlin/Native cinterop bridge (iOS), and by fakes in
 * tests (which override the multimodal methods too). Methods return raw native values (status codes, opaque `Long`
 * handles); translation into Kotlin types and typed exceptions happens once, in [LlamaEngine].
 *
 * Token arrays are handed to [decode] **zero-copy**: the JNI bridge pins them with `GetPrimitiveArrayCritical`,
 * the iOS bridge with `usePinned`, and llama.cpp reads them in place. Text crosses as UTF-8 bytes. Media arrays
 * (image bytes, audio samples, video frames) of [mtmdTokenize] are pinned (iOS) or copied natively (JNI), only for that
 * call (libmtmd wraps / decodes / converts them in memory into the preprocessed chunks); nothing is ever written to a
 * temporary file.
 *
 * Contract: [lastError] must be called on the same thread, immediately after the failing call (the native
 * diagnostic message is thread-local). Every method taking a handle except [requestAbort] and [abortRequested]
 * must be called from the owning engine's serial dispatcher.
 */
internal interface NativeLlamaBridge {
    fun moduleVersion(): String

    fun upstreamVersion(): String

    fun upstreamCommit(): String

    fun systemInfo(): String

    fun statusName(status: Int): String

    fun lastError(): String

    // ---- model ----

    /** `kggml_llama_model_load()`, `_from_fd()` or `_from_buffer()`, by the kind of [source]; borrowed during the call. */
    fun modelLoad(source: ModelSource, params: RawModelParams): RawHandleResult

    fun modelFree(model: Long)

    fun modelInfo(model: Long): RawModelInfo

    fun modelDescription(model: Long): String

    fun tokenIsEog(model: Long, token: Int): Boolean

    fun tokenize(model: Long, utf8: ByteArray, addSpecial: Boolean, parseSpecial: Boolean): RawTokensResult

    /** Raw UTF-8 bytes of [token]; may end in the middle of a multi-byte character. */
    fun tokenToPiece(model: Long, token: Int, special: Boolean): RawBytesResult

    /** `kggml_llama_model_is_reranker()` and the labels of the model's classification head (#416). */
    fun classifier(model: Long): RawClassifier

    /** `kggml_llama_rerank_tokenize()`: UTF-8 [query] and [document] as one sequence in the model's pair format (#416). */
    fun rerankTokenize(model: Long, query: ByteArray, document: ByteArray): RawTokensResult

    // ---- context ----

    fun contextCreate(model: Long, params: RawContextParams): RawHandleResult

    fun contextFree(context: Long)

    fun contextSize(context: Long): RawIntResult

    /** Lock-free, any thread. */
    fun requestAbort(context: Long)

    fun clearAbort(context: Long)

    /** Lock-free, any thread. */
    fun abortRequested(context: Long): Boolean

    /** `kggml_llama_decode()` on `tokens[offset, offset + count)`, read in place. */
    fun decode(context: Long, tokens: IntArray, offset: Int, count: Int, pos0: Int, seqId: Int, logitsLast: Boolean): Int

    /** `kggml_llama_decode_batch()` of [batch] on [context] (#421); its outputs are numbered in token order from 0. */
    fun decodeBatch(context: Long, batch: RawSequenceBatch): Int

    /** Makes sequence [to] hold what [from] holds, sharing its KV-cache cells (`kggml_llama_memory_seq_cp`, #421). */
    fun memorySeqCopy(context: Long, from: Int, to: Int): Int

    /** `kggml_llama_score()` of [request] on [context]. */
    fun score(context: Long, request: RawScoreRequest): RawScoreResult

    fun memorySeqRemove(context: Long, seqId: Int, p0: Int, p1: Int): Int

    fun memoryClear(context: Long): Int

    fun memorySeqPosMax(context: Long, seqId: Int): RawIntResult

    /** [RawIntResult.value] is `1` if [memorySeqShift] is supported on [context] (`kggml_llama_context_can_shift`). */
    fun contextCanShift(context: Long): RawIntResult

    /** Removes positions `[nKeep, nKeep + nDiscard)` of [seqId] and moves the later ones down (`kggml_llama_memory_seq_shift`). */
    fun memorySeqShift(context: Long, seqId: Int, nKeep: Int, nDiscard: Int): Int

    /**
     * `kggml_llama_embed_batch()`: clears [context]'s memory and evaluates `sequenceLengths.size` sequences in one batch,
     * sequence `i` being the next `sequenceLengths[i]` of [tokens]; read each vector with [embeddings] (`seqId = i`).
     */
    fun embedBatch(context: Long, tokens: IntArray, sequenceLengths: IntArray): Int

    fun embeddings(context: Long, seqId: Int, normalize: Boolean): RawFloatsResult

    /** Serialized KV-cache state of [seqId] (`< 0` = whole context). */
    fun stateSave(context: Long, seqId: Int): RawBytesResult

    fun stateLoad(context: Long, seqId: Int, data: ByteArray): Int

    // ---- LoRA adapters (#296) ----

    /** `kggml_llama_lora_load()`: loads the adapter GGUF at [path] for [model] (header pre-check, then llama.cpp). */
    fun loraLoad(model: Long, path: String): RawHandleResult

    /** `kggml_llama_lora_free()`; `0` is a no-op. No context may still have the adapter set. */
    fun loraFree(lora: Long)

    /** `kggml_llama_lora_get_info()`. */
    fun loraInfo(lora: Long): RawLoraInfo

    /** `kggml_llama_context_set_loras()`: replaces [context]'s adapter set ([loras] with [scales], same size; empty clears it). */
    fun contextSetLoras(context: Long, loras: LongArray, scales: FloatArray): Int

    // ---- speculative decoding (#299) ----

    /** `kggml_llama_speculative_create()`: links [draft] to [target] ([maxDraft] tokens per step, `p_min` [minProbability]). */
    fun speculativeCreate(target: Long, draft: Long, maxDraft: Int, minProbability: Float): RawHandleResult

    /** `kggml_llama_speculative_free()`; `0` is a no-op. Before either context. */
    fun speculativeFree(spec: Long)

    /** `kggml_llama_speculative_sync()` with the target's history `tokens[0, count)`. */
    fun speculativeSync(spec: Long, tokens: IntArray, count: Int): Int

    /**
     * `kggml_llama_speculative_step()` of [request], at most [RawStepRequest.maxOut] outputs into [out] (its size is the
     * capacity, at least `KGGML_LLAMA_SPECULATIVE_MAX_DRAFT + 1`).
     */
    fun speculativeStep(spec: Long, sampler: Long, request: RawStepRequest, out: IntArray): RawStepResult

    // ---- sampler ----

    fun samplerCreate(model: Long, params: RawSamplerParams): RawHandleResult

    fun samplerFree(sampler: Long)

    /** Samples from output [output] of the last decode ([LAST_OUTPUT]: its last one). */
    fun samplerSample(sampler: Long, context: Long, output: Int = LAST_OUTPUT): RawIntResult

    fun samplerAccept(sampler: Long, token: Int, applyGrammar: Boolean): Int

    /** Accepts `tokens[offset, offset + count)` in order (`kggml_llama_sampler_accept_tokens`, #298). */
    fun samplerAcceptTokens(sampler: Long, tokens: IntArray, offset: Int, count: Int, applyGrammar: Boolean): Int

    /** Log-probabilities of sample [record] of the last sampling call, at most [capacity] alternatives (#298). */
    fun samplerLogprobs(sampler: Long, record: Int, capacity: Int): RawLogprobsResult

    fun samplerReset(sampler: Long): Int

    // ---- chat parsing: the kggml-llama-agent add-on (#407) ----

    /** The installed agent add-on, `null` when `LlamaAgent.install()` was not called. */
    fun agent(): LlamaAgentBridge? = LlamaAddons.agent

    // ---- multimodal (libmtmd): the kggml-llama-multimodal add-on (#450) ----

    /** The installed multimodal add-on, `null` when `LlamaMultimodal.install()` was not called. */
    fun multimodal(): LlamaMultimodalBridge? = LlamaAddons.multimodal

    /** Whether the multimodal add-on is installed: projectors and media prompts work. */
    fun mtmdAvailable(): Boolean = multimodal() != null

    /** The add-on's last error (`kggml_llama_mtmd_last_error`), read like [lastError]. */
    fun mtmdLastError(): String = multimodal()?.lastError().orEmpty()

    fun mtmdInit(model: Long, projectorPath: String, params: RawMtmdParams): RawHandleResult {
        val created = requireMultimodal().init(
            model,
            projectorPath,
            LlamaMultimodalParams(
                params.backend,
                params.threads,
                params.flashAttention,
                params.imageMinTokens,
                params.imageMaxTokens,
                params.warmup,
            ),
        )
        return RawHandleResult(created.status, created.handle)
    }

    fun mtmdFree(mtmd: Long) {
        multimodal()?.free(mtmd)
    }

    fun mtmdCaps(mtmd: Long): RawMtmdCaps =
        requireMultimodal().caps(mtmd).let { RawMtmdCaps(it.status, it.vision, it.audio, it.audioSampleRate) }

    /**
     * The media marker that stands for one media item in a multimodal prompt (`"<__media__>"`): libmtmd's, or the same
     * [LlamaEngine.MEDIA_MARKER] without the add-on (chat rendering counts markers even without media).
     */
    fun mtmdDefaultMarker(): String = multimodal()?.defaultMarker() ?: DEFAULT_MEDIA_MARKER

    /** Splits [prompt] at its media markers and preprocesses [media] in memory into a chunks handle. */
    fun mtmdTokenize(mtmd: Long, prompt: String, media: List<RawMedia>, addSpecial: Boolean, parseSpecial: Boolean): RawHandleResult {
        val converted = media.map { LlamaMultimodalMedia(it.kind, it.width, it.height, it.sampleRate, it.channels, it.data) }
        val tokenized = requireMultimodal().tokenize(mtmd, prompt, converted, addSpecial, parseSpecial)
        return RawHandleResult(tokenized.status, tokenized.handle)
    }

    fun mtmdChunksFree(chunks: Long) {
        multimodal()?.chunksFree(chunks)
    }

    fun mtmdChunksInfo(chunks: Long): RawChunksInfo =
        requireMultimodal().chunksInfo(chunks).let { RawChunksInfo(it.status, it.tokens, it.positions, it.media) }

    /** Encodes and evaluates [chunks] from position [nPast]; [RawIntResult.value] is the next position. */
    fun mtmdEvalChunks(mtmd: Long, context: Long, chunks: Long, nPast: Int, seqId: Int, logitsLast: Boolean): RawIntResult =
        requireMultimodal().evalChunks(mtmd, context, chunks, LlamaMultimodalPosition(nPast, seqId, logitsLast)).let {
            RawIntResult(it.status, it.nextPosition)
        }

    // ---- chat templates ----

    /** The model's `tokenizer.chat_template` ([RawStringResult.present] is `false` when the GGUF has none). */
    fun modelChatTemplate(model: Long): RawStringResult

    /**
     * Parses a chat template for [model]: [source] (UTF-8, passed with its exact length) or, when `null`, the model's
     * own template. [kind] is a [LlamaChatAbi] `KIND_*` value.
     */
    fun chatTemplateInit(model: Long, source: ByteArray?, kind: Int): RawHandleResult

    fun chatTemplateFree(template: Long)

    /** [RawIntResult.value] is `1` for a Jinja template, `0` for a llama.cpp builtin format. */
    fun chatTemplateIsJinja(template: Long): RawIntResult

    /**
     * Renders a conversation with [template] (`kggml_llama_chat_template_apply()` followed by
     * `kggml_llama_chat_template_result()`, so it renders once); [RawBytesResult.bytes] is the UTF-8 prompt.
     */
    fun chatTemplateApply(template: Long, request: RawChatRequest): RawBytesResult

    /** Names of llama.cpp's builtin chat templates (empty if they cannot be read). */
    fun chatBuiltinTemplates(): List<String>
}

/**
 * The arguments of `kggml_llama_chat_template_apply()`: [roles] holds a [LlamaChatAbi] `ROLE_*` value, [contents]
 * the UTF-8 content and [reasonings] the UTF-8 reasoning (`null`: none, #407) of each message (passed with their exact
 * lengths). [generation] is a [LlamaChatAbi] `GENERATION_*` value. [enableThinking] is `-1` (undefined), `0` or `1`;
 * [variablesJson] a UTF-8 JSON object or `null`.
 */
internal class RawChatRequest(
    val roles: IntArray,
    val contents: Array<ByteArray>,
    val reasonings: Array<ByteArray?>,
    val generation: Int,
    val enableThinking: Int,
    val variablesJson: ByteArray?,
) {
    /** Whether the rendering ends with (or continues) an assistant turn. */
    val addGenerationPrompt: Boolean get() = generation != LlamaChatAbi.GENERATION_NONE
}

/** Constants of the "Chat templates" section of `kggml_llama.h`. */
internal object LlamaChatAbi {
    const val ROLE_SYSTEM: Int = 0
    const val ROLE_USER: Int = 1
    const val ROLE_ASSISTANT: Int = 2

    /** Builtin if the source is a builtin name, otherwise Jinja. */
    const val KIND_AUTO: Int = 0

    /** The source must be a builtin name. */
    const val KIND_BUILTIN: Int = 1

    /** `KGGML_LLAMA_CHAT_GENERATION_NONE`: the conversation as it is. */
    const val GENERATION_NONE: Int = 0

    /** `KGGML_LLAMA_CHAT_GENERATION_PROMPT`: end with the opening of a new assistant turn. */
    const val GENERATION_PROMPT: Int = 1

    /** `KGGML_LLAMA_CHAT_GENERATION_CONTINUE`: continue the final assistant message (#407). */
    const val GENERATION_CONTINUE: Int = 2
}

/** `kggml_llama_mtmd_params`. */
internal data class RawMtmdParams(
    val backend: Int,
    val threads: Int,
    val flashAttention: Int,
    val imageMinTokens: Int,
    val imageMaxTokens: Int,
    val warmup: Boolean,
)

/** `kggml_llama_mtmd_get_caps()`. */
internal data class RawMtmdCaps(val status: Int, val vision: Boolean = false, val audio: Boolean = false, val audioSampleRate: Int = -1)

/** `kggml_llama_mtmd_chunks_info()`. */
internal data class RawChunksInfo(val status: Int, val tokens: Int = 0, val positions: Int = 0, val media: Int = 0)

/** `kggml_llama_model_params` (without the progress callback). */
internal data class RawModelParams(
    val backend: Int,
    val gpuLayers: Int,
    val gpuDevice: Int,
    val useMmap: Boolean,
    val useMlock: Boolean,
)

/** [NativeLlamaBridge.samplerSample]: the last output of the last decode. */
internal const val LAST_OUTPUT: Int = -1

/**
 * One `kggml_llama_decode_batch()` call: token `i` continues sequence `sequences[i]`, and its logits are an output when
 * `outputs[i]` is `1` (else `0`). All arrays have the same size.
 */
internal class RawSequenceBatch(val tokens: IntArray, val sequences: IntArray, val outputs: IntArray) {
    init {
        require(sequences.size == tokens.size && outputs.size == tokens.size) { "a batch needs a sequence and an output flag per token" }
    }
}

/**
 * `kggml_llama_context_params`; [keyCacheType] / [valueCacheType] are `type_k` / `type_v` (ggml type ids), [maxOutputs]
 * is `n_outputs_max` (`0` = `n_batch`).
 */
internal data class RawContextParams(
    val contextLength: Int,
    val batchSize: Int,
    val microBatchSize: Int,
    val maxSequences: Int,
    val threads: Int,
    val batchThreads: Int,
    val flashAttention: Int,
    val embeddings: Boolean,
    val pooling: Int,
    val keyCacheType: Int,
    val valueCacheType: Int,
    val maxOutputs: Int,
)

/** `kggml_llama_sampler_params`. [seed] carries the `uint32_t` bits. */
internal data class RawSamplerParams(
    val temperature: Float,
    val topK: Int,
    val topP: Float,
    val minP: Float,
    val repeatPenalty: Float,
    val repeatLastN: Int,
    val seed: Int,
    val grammar: String?,
    val grammarRoot: String?,
    // ---- #298: neutral defaults keep the classic chain ----
    val frequencyPenalty: Float = 0f,
    val presencePenalty: Float = 0f,
    val logitBias: Map<Int, Float> = emptyMap(),
    val dryMultiplier: Float = 0f,
    val dryBase: Float = 1.75f,
    val dryAllowedLength: Int = 2,
    val dryPenaltyLastN: Int = 64,
    /** `null` = llama.cpp's default breakers. */
    val drySequenceBreakers: List<String>? = null,
    val xtcProbability: Float = 0f,
    val xtcThreshold: Float = 0.1f,
    val typicalP: Float = 1f,
    val topNSigma: Float = 0f,
    val dynamicTemperatureRange: Float = 0f,
    val dynamicTemperatureExponent: Float = 1f,
    /** `KGGML_LLAMA_MIROSTAT_*`: 0 off, 1 v1, 2 v2. */
    val mirostat: Int = 0,
    val mirostatTau: Float = 5f,
    val mirostatEta: Float = 0.1f,
    val topLogprobs: Int = 0,
    // ---- #408: lazy tool-call grammars ----
    /** `grammar_lazy`: the grammar applies only from a trigger on. */
    val grammarLazy: Boolean = false,
    val grammarTriggerPatterns: List<String> = emptyList(),
    val grammarTriggerTokens: List<Int> = emptyList(),
    /** Tokens accepted into a non-lazy grammar at create and reset (the chat template's generation prompt). */
    val grammarPrefill: List<Int> = emptyList(),
) {
    internal companion object {
        const val MIROSTAT_OFF: Int = 0
        const val MIROSTAT_V1: Int = 1
        const val MIROSTAT_V2: Int = 2
    }
}

/**
 * `kggml_llama_sampler_get_logprobs()`: the sampled token's [logprob] and the alternatives ([tokens] with their
 * [logprobs], most likely first). [count] is the number of alternatives, also on `BUFFER_TOO_SMALL`.
 */
internal class RawLogprobsResult(
    val status: Int,
    val logprob: Float = 0f,
    val tokens: IntArray = IntArray(0),
    val logprobs: FloatArray = FloatArray(0),
    val count: Int = 0,
)

/** `kggml_llama_lora_info`: the path-independent [identity] of the adapter file, its tensor bytes and `adapter.lora.alpha`. */
internal data class RawLoraInfo(val status: Int, val identity: Long = 0L, val sizeBytes: Long = 0L, val alpha: Float = 0f)

/** `kggml_llama_model_info`; [maxPositions] is `n_pos_max`, `0` for a model without a limit of its own. */
internal data class RawModelInfo(
    val status: Int,
    val vocabularySize: Int = 0,
    val trainContextLength: Int = 0,
    val embeddingSize: Int = 0,
    val layerCount: Int = 0,
    val hasEncoder: Boolean = false,
    val hasDecoder: Boolean = false,
    val backend: Int = 0,
    val usesGpu: Boolean = false,
    val bos: Int = -1,
    val eos: Int = -1,
    val maxPositions: Int = 0,
    val sizeBytes: Long = 0,
    val parameterCount: Long = 0,
)

/**
 * The arguments of `kggml_llama_score()`: evaluate [tokens] as [seqId] from position 0 and report the next-token
 * distribution rows `firstScored .. tokens.size` ([queries] holds [queriesPerRow] ids per row, row by row). Callers
 * validate them ([firstScored] in `1..tokens.size`, [topK] >= 0, `queries.size == rows * queriesPerRow`).
 */
internal class RawScoreRequest(
    val tokens: IntArray,
    val seqId: Int,
    val firstScored: Int,
    val topK: Int,
    val queries: IntArray,
    val queriesPerRow: Int,
) {
    /** The number of rows: `tokens.size - firstScored + 1`. */
    val rows: Int get() = tokens.size - firstScored + 1
}

/** `kggml_llama_score()`: a status code plus its row-major outputs (empty unless [status] is OK). */
internal class RawScoreResult(
    val status: Int,
    val tokenLogProbabilities: FloatArray = FloatArray(0),
    val topTokens: IntArray = IntArray(0),
    val topLogProbabilities: FloatArray = FloatArray(0),
    val queryLogProbabilities: FloatArray = FloatArray(0),
) {
    companion object {
        /** An OK result with zeroed arrays sized for [rows] rows of [topK] top tokens and [queriesPerRow] queries. */
        fun allocate(rows: Int, topK: Int, queriesPerRow: Int): RawScoreResult = RawScoreResult(
            LlamaStatus.OK,
            FloatArray(rows),
            IntArray(rows * topK),
            FloatArray(rows * topK),
            FloatArray(rows * queriesPerRow),
        )
    }
}

/** The arguments of one `kggml_llama_speculative_step()`: continue from [pending] at position [nPast], at most [maxOut] outputs. */
internal data class RawStepRequest(val pending: Int, val nPast: Int, val maxOut: Int)

/** `kggml_llama_speculative_step()`: the status, the number of sampled tokens and of drafted tokens (`0`: a plain step). */
internal data class RawStepResult(val status: Int, val count: Int = 0, val drafted: Int = 0)

/** A status code plus one `int32_t` out-parameter. */
internal data class RawIntResult(val status: Int, val value: Int)

/** A status code plus an opaque handle (`0` unless [status] is OK). */
internal data class RawHandleResult(val status: Int, val handle: Long)

/** A status code plus an optional string ([present] is `false` when the native value is absent). */
internal data class RawStringResult(val status: Int, val present: Boolean = false, val value: String = "")

/** A status code plus token ids (empty unless [status] is OK). */
internal class RawTokensResult(val status: Int, val tokens: IntArray = IntArray(0))

/** A status code plus bytes (empty unless [status] is OK). */
internal class RawBytesResult(val status: Int, val bytes: ByteArray = ByteArray(0))

/** A status code plus floats (empty unless [status] is OK). */
internal class RawFloatsResult(val status: Int, val values: FloatArray = FloatArray(0))

/** `kggml_status` values used by the llama ABI. Codes 0..6 equal `NativeErrorCode`. */
internal object LlamaStatus {
    const val OK: Int = 0
    const val MODEL_LOAD_FAILED: Int = 1
    const val INVALID_ARGUMENT: Int = 2
    const val BACKEND_UNAVAILABLE: Int = 3
    const val OUT_OF_MEMORY: Int = 4
    const val CANCELLED: Int = 5
    const val NATIVE_FAILURE: Int = 6
    const val BUFFER_TOO_SMALL: Int = 101
}

/** `kggml_backend_kind` values, as consumed by `kggml_llama_model_params.backend`. */
internal object LlamaBackendKind {
    const val CPU: Int = 0
    const val METAL: Int = 1
    const val VULKAN: Int = 2
    const val COREML: Int = 3
    const val OPENCL: Int = 4

    fun of(backend: ComputeBackend): Int = when (backend) {
        ComputeBackend.CPU_ONLY -> CPU
        ComputeBackend.GPU_METAL -> METAL
        ComputeBackend.GPU_VULKAN -> VULKAN
        ComputeBackend.NPU_COREML -> COREML
        ComputeBackend.GPU_OPENCL -> OPENCL
        ComputeBackend.AUTO -> error("AUTO must be resolved before reaching native code")
    }

    fun toComputeBackend(kind: Int): ComputeBackend? = when (kind) {
        CPU -> ComputeBackend.CPU_ONLY
        METAL -> ComputeBackend.GPU_METAL
        VULKAN -> ComputeBackend.GPU_VULKAN
        COREML -> ComputeBackend.NPU_COREML
        OPENCL -> ComputeBackend.GPU_OPENCL
        else -> null
    }
}

/**
 * Creates the platform bridge, loading the native libraries if needed.
 *
 * @throws Throwable (typically `UnsatisfiedLinkError`) if the native library cannot be loaded.
 */
internal expect fun createPlatformLlamaBridge(): NativeLlamaBridge

/** libmtmd's default media marker (`mtmd_default_marker()`), [LlamaEngine.MEDIA_MARKER]. */
internal const val DEFAULT_MEDIA_MARKER: String = "<__media__>"

/** The installed multimodal add-on, or [LlamaAddons.multimodalMissing]. */
internal fun NativeLlamaBridge.requireMultimodal(): LlamaMultimodalBridge = multimodal() ?: throw LlamaAddons.multimodalMissing()

/** Version information of the native llama library behind this bridge ([LlamaEngine.nativeInfo]). */
internal fun NativeLlamaBridge.nativeInfo(): LlamaNativeInfo = LlamaNativeInfo(
    moduleVersion = moduleVersion(),
    llamaCppVersion = upstreamVersion(),
    llamaCppCommit = upstreamCommit(),
    systemInfo = systemInfo(),
)

/** Lazily creates the platform bridge once and translates load failures into [NativeFailureException]. */
internal class LlamaBridgeHolder(private val factory: () -> NativeLlamaBridge) {
    private val ref = AtomicReference<NativeLlamaBridge?>(null)

    fun get(): NativeLlamaBridge {
        ref.load()?.let { return it }
        val created = try {
            factory()
        } catch (e: InferenceException) {
            throw e
        } catch (t: Throwable) {
            throw NativeFailureException(
                message = "Failed to load the Kggml llama native library: ${t.message ?: t::class.simpleName}",
                cause = t,
            )
        }
        // Racing first calls may both create a bridge; they are stateless views of the same native library.
        return if (ref.compareAndSet(null, created)) created else ref.load() ?: created
    }

    companion object {
        val platform: LlamaBridgeHolder = LlamaBridgeHolder(::createPlatformLlamaBridge)
    }
}

/**
 * Builds the typed exception for a non-OK native [status], with status name and native diagnostic attached: the
 * multimodal add-on's ([NativeLlamaBridge.mtmdLastError]) for a `kggml_llama_mtmd_*` [operation], the agent add-on's for a
 * `kggml_llama_agent_*` one, the engine's otherwise.
 */
internal fun NativeLlamaBridge.nativeError(
    status: Int,
    operation: String,
    backend: ComputeBackend? = null,
): InferenceException {
    val detail = runCatching {
        when {
            operation.startsWith(MTMD_OPERATION_PREFIX) -> mtmdLastError()
            operation.startsWith(AGENT_OPERATION_PREFIX) -> agent()?.lastError().orEmpty()
            else -> lastError()
        }
    }.getOrDefault("")
    val name = runCatching { statusName(status) }.getOrDefault("KGGML_STATUS_$status")
    val message = buildString {
        append(operation).append(" failed: ").append(name).append(" (").append(status).append(')')
        if (detail.isNotEmpty()) append(": ").append(detail)
    }
    return InferenceException.fromNativeError(status, message, backend)
}

/** The C ABI prefix of the multimodal add-on's functions, whose errors [nativeError] reads from the add-on. */
private const val MTMD_OPERATION_PREFIX = "kggml_llama_mtmd_"

/** The C ABI prefix of the agent add-on's functions, whose errors [nativeError] reads from the add-on. */
private const val AGENT_OPERATION_PREFIX = "kggml_llama_agent_"

/** Throws [nativeError] unless [status] is OK. Must be called right after the native call. */
internal fun NativeLlamaBridge.check(status: Int, operation: String, backend: ComputeBackend? = null) {
    if (status != LlamaStatus.OK) throw nativeError(status, operation, backend)
}
