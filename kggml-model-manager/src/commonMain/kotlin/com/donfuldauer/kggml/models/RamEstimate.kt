package com.donfuldauer.kggml.models

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * Pre-load estimate of the peak memory an engine needs for a model, computed from the header only.
 *
 * All values are estimates for planning (refusing a load on a device that is too small, choosing a context size);
 * the real numbers depend on the backend, its buffer alignment, and runtime options.
 *
 * @property weightsBytes tensor data. With `useMmap` these pages are file-backed and can be reclaimed by the OS, but
 *   they still count toward the resident footprint while the model is used.
 * @property kvCacheBytes the context memory: the key/value cache (self-attention, plus cross-attention for Whisper)
 *   and, for recurrent and hybrid LLMs, the per-sequence recurrent state of their recurrent layers.
 * @property computeBytes scratch / compute graph buffers (heuristic).
 * @property overheadBytes fixed context, tokenizer and allocator overhead (heuristic).
 */
public data class PeakRamEstimate(
    val weightsBytes: Long,
    val kvCacheBytes: Long,
    val computeBytes: Long,
    val overheadBytes: Long,
) {
    /** Sum of all components. */
    val totalBytes: Long get() = checkedAdd(checkedAdd(weightsBytes, kvCacheBytes), checkedAdd(computeBytes, overheadBytes))
}

/**
 * Options for [estimateLlmPeakRam].
 *
 * @property contextLength KV cache length in tokens; `null` uses `min(model context, 4096)` like `LlamaContextConfig`'s
 *   default, `0` uses the full training context.
 * @property batchSize logical batch size (`n_batch`, `LlamaContextConfig.batchSize`), which sizes the logits and
 *   activation buffers: llama.cpp reserves its compute buffer for a full batch of logits rows, also when only one
 *   row is read (generation), unless [maxOutputs] caps it.
 * @property kvCacheElementBytes approximate bytes per KV cache element (2 for the default F16 cache). Quantized caches
 *   are sized per block, not per element: use the [estimateLlmPeakRam] overload taking `keyCacheType` /
 *   `valueCacheType` for them, which ignores this value.
 * @property flashAttention with flash attention the `n_head x n_batch x n_ctx` attention score matrix is not
 *   materialized.
 * @property maxOutputs the engine's output-row cap (`LlamaContextConfig.maxOutputs`, llama.cpp's `n_outputs_max`), or
 *   `null` (default) for none: the logits term is then `n_vocab x min(n_batch, maxOutputs) x 4` bytes instead of a
 *   full batch. Ignored for encoder-decoder architectures (`t5`, `t5encoder`, `eagle3`, `dflash`), which llama.cpp
 *   runs with a full batch of outputs. Must be >= 1. Experimental: follows the experimental engine option (#395).
 *   Reading it requires `@OptIn(ExperimentalKggmlApi::class)`; passing it to the constructor or to `copy` uses
 *   experimental API too.
 */
public data class LlmRamEstimateOptions(
    val contextLength: Long? = null,
    val batchSize: Long = 512,
    val kvCacheElementBytes: Double = 2.0,
    val flashAttention: Boolean = false,
    @IntroducedAt("0.4.0") @property:ExperimentalKggmlApi val maxOutputs: Long? = null,
) {
    init {
        require(contextLength == null || contextLength >= 0) { "contextLength must be >= 0" }
        require(batchSize > 0) { "batchSize must be > 0" }
        require(kvCacheElementBytes > 0 && kvCacheElementBytes.isFinite()) { "kvCacheElementBytes must be > 0" }
        require(maxOutputs == null || maxOutputs >= 1) { "maxOutputs must be >= 1 (null = batchSize)" }
    }

    /** Constants and factory functions of [LlmRamEstimateOptions]. */
    public companion object {
        /** Context cap applied when [contextLength] is `null`. */
        public const val DEFAULT_CONTEXT_CAP: Long = 4096
    }
}

private const val MIB = 1024L * 1024L
private const val F32_BYTES = 4L
private const val F16_BYTES = 2L

private const val MINIMAX_01 = "minimax-01"
private const val INKLING2 = "inkling2"
private const val INKLING2_LOOP = "inkling2_loop"
private const val ZAYA1 = "zaya1"
private const val NANBEIGE = "nanbeige"
private const val GEMMA3N = "gemma3n"
private const val GEMMA4 = "gemma4"

/** Leading layers of a `gemma3n` model that keep a KV cache (`n_layer_kv_from_start`, fixed in llama.cpp). */
private const val GEMMA3N_KV_LAYERS = 20L

/** Hybrid architectures whose layers each keep both a KV cache and a recurrent (state-space or convolution) state. */
private val PARALLEL_HYBRID_ARCHITECTURES = setOf("falcon-h1", INKLING2, INKLING2_LOOP, ZAYA1)

/** Architectures llama.cpp runs with an encoder (`llama_model_has_encoder`): `n_outputs_max` stays `n_batch`. */
private val ENCODER_ARCHITECTURES = setOf("t5", "t5encoder", "eagle3", "dflash")

/**
 * Estimates the peak RAM needed to run the LLM described by [header] with llama.cpp.
 *
 * - weights: [GgufModelHeader.tensorDataBytes];
 * - KV cache: `n_ctx * (key_length + value_length) * kvCacheElementBytes` per KV head of every attention layer, that
 *   is `n_layer * n_ctx * n_head_kv * (key_length + value_length) * kvCacheElementBytes` for a plain transformer,
 *   plus the recurrent state of recurrent and hybrid models (see below);
 * - compute: logits (`n_vocab * n_outputs * 4`: the compute buffer llama.cpp reserves for `n_outputs` output rows,
 *   a full batch unless [LlmRamEstimateOptions.maxOutputs] caps it),
 *   activations (`n_embd * n_batch * 4 * 8`), and without flash attention the attention scores
 *   (`n_head * n_batch * n_ctx * 4`, with `n_batch` capped at `n_ctx`);
 * - overhead: 64 MiB.
 *
 * Hybrid models keep a KV cache only for their attention layers, like llama.cpp: the recurrent layers are those
 * `<arch>.attention.recurrent_layers` marks, else all but every `<arch>.full_attention_interval`-th layer (default 4
 * for the `qwen3next` / `qwen35` / `qwen35moe` / `qwen4exp` architectures, 8 for `minimax-01`), else those with
 * zero KV heads in a per-layer `<arch>.attention.head_count_kv` array (whose other entries size their layer's KV
 * cache), and every layer of a model without attention heads but with a recurrent state (Mamba, RWKV);
 * `nextn_predict_layers` trailing layers are never recurrent. Each recurrent layer adds one sequence's F32 state from
 * the `<arch>.ssm.*` keys (`(conv_kernel - 1) * (inner_size + 2 * group_count * state_size) + state_size * inner_size`
 * elements), the `wkv.head_size` / `token_shift_count` keys (RWKV), `shortconv.l_cache` (LFM2) or the attention head
 * size (`minimax-01` linear attention: `key_length * key_length * head_count` elements). Recurrent layers of other kinds
 * count no state. Every layer of a `falcon-h1`, `inkling2`, `inkling2_loop` or `zaya1` model keeps both a KV cache and
 * a recurrent state.
 *
 * Looped models run layers several times with the same weights but a cache of its own for every pass: `nanbeige` runs
 * all layers `num_loops` times, `inkling2_loop` runs layers `loop.start` until `loop.end` `loop.count` times.
 *
 * The last `attention.shared_kv_layers` layers of a `gemma4` model and all but the first 20 of a `gemma3n` model read
 * the KV cache of an earlier layer and count none of their own.
 *
 * Missing hyper-parameters (non-LLM GGUF files such as CLIP projectors or diffusion models) count as zero, so the
 * estimate degrades to the weights plus overhead.
 *
 * @throws ModelFormatException if a hyper-parameter is negative or the estimate overflows a [Long] (a corrupt header).
 */
public fun estimateLlmPeakRam(header: GgufModelHeader, options: LlmRamEstimateOptions = LlmRamEstimateOptions()): PeakRamEstimate {
    val nCtx = llmContextLength(header, options)
    val layout = LlmLayerLayout.of(header)
    val headWidth = checkedAdd(header.keyLength ?: 0L, header.valueLength ?: 0L)
    val kvElements = layout.kvLayers.entries.fold(0L) { acc, (heads, layers) ->
        checkedAdd(acc, checkedMultiply(checkedMultiply(layers, nCtx), checkedMultiply(heads, headWidth)))
    }
    val kvBytesExact = kvElements * options.kvCacheElementBytes
    // Double.toLong() saturates at Long.MAX_VALUE instead of failing: a product that does not fit is a corrupt header.
    if (kvBytesExact >= Long.MAX_VALUE.toDouble()) {
        throw ModelFormatException("size overflow ($kvElements KV cache elements * ${options.kvCacheElementBytes} bytes)")
    }
    val kvBytes = checkedAdd(kvBytesExact.toLong(), layout.recurrentStateBytes)
    return llmPeakRam(header, options, nCtx, kvBytes, attentionScores = !options.flashAttention)
}

/**
 * [estimateLlmPeakRam] for a KV cache of [keyCacheType] keys and [valueCacheType] values (llama.cpp `type_k` /
 * `type_v`): each cache row is sized with the type's block layout (`n_head_kv * head_size` elements, rounded up to
 * whole blocks), so the KV cache is `n_layer * n_ctx * (row_bytes(type_k, n_head_kv * key_length) +
 * row_bytes(type_v, n_head_kv * value_length))` over the attention layers (hybrid models as in the other overload,
 * whose recurrent state is F32 whatever the cache types). A quantized [valueCacheType] implies flash attention, so the
 * attention-score buffer is not counted; [LlmRamEstimateOptions.kvCacheElementBytes] is ignored. With
 * [GgmlType.F16] for both types the result equals the other overload's with `kvCacheElementBytes = 2.0`.
 *
 * @param header the parsed GGUF header of the model.
 * @param options context length, batch size and flash attention; its `kvCacheElementBytes` is ignored.
 * @param keyCacheType element type of the key cache.
 * @param valueCacheType element type of the value cache; defaults to [keyCacheType].
 * @return the estimate, with the KV cache sized for the given types.
 * @throws IllegalArgumentException if a type is not one of [GgmlType.F16], [GgmlType.Q8_0], [GgmlType.Q4_0] (the
 *   types `KvCacheType` offers), or a quantized type's block size does not divide the model's head size
 *   ([GgufModelHeader.keyLength] / [GgufModelHeader.valueLength], including their `n_embd / n_head` default; not
 *   checked when the head size is unknown): the engine would reject that configuration.
 * @throws ModelFormatException if a hyper-parameter is negative or the estimate overflows a [Long] (a corrupt header).
 */
@ExperimentalKggmlApi
public fun estimateLlmPeakRam(
    header: GgufModelHeader,
    options: LlmRamEstimateOptions = LlmRamEstimateOptions(),
    keyCacheType: GgmlType,
    valueCacheType: GgmlType = keyCacheType,
): PeakRamEstimate {
    val keyLength = header.keyLength
    val valueLength = header.valueLength
    requireKvCacheType(keyCacheType, "keyCacheType", keyLength, "key")
    requireKvCacheType(valueCacheType, "valueCacheType", valueLength, "value")
    val nCtx = llmContextLength(header, options)
    val layout = LlmLayerLayout.of(header)
    val kvCacheBytes = layout.kvLayers.entries.fold(0L) { acc, (heads, layers) ->
        val rowBytes = checkedAdd(
            kvRowBytes(keyCacheType, checkedMultiply(heads, keyLength ?: 0L)),
            kvRowBytes(valueCacheType, checkedMultiply(heads, valueLength ?: 0L)),
        )
        checkedAdd(acc, checkedMultiply(checkedMultiply(layers, nCtx), rowBytes))
    }
    val kvBytes = checkedAdd(kvCacheBytes, layout.recurrentStateBytes)
    val attentionScores = !options.flashAttention && !valueCacheType.isQuantized
    return llmPeakRam(header, options, nCtx, kvBytes, attentionScores)
}

/**
 * Which layers of an LLM keep a KV cache and how many KV heads each has, and the recurrent state of the others (of
 * every layer for [PARALLEL_HYBRID_ARCHITECTURES]), mirroring llama.cpp's `llama_hparams::is_recr`, `n_embd_r` and
 * `n_embd_s`.
 *
 * @property kvLayers attention layers grouped by KV head count: heads -> number of layers.
 * @property recurrentStateBytes F32 recurrent state of one sequence over every recurrent layer.
 */
private class LlmLayerLayout(val kvLayers: Map<Long, Long>, val recurrentStateBytes: Long) {
    companion object {
        fun of(header: GgufModelHeader): LlmLayerLayout {
            val keys = LayoutKeys(header)
            val blockCount = header.blockCount ?: 0L
            val loop = keys.layerLoop(blockCount)
            val cacheLayers = loop?.cacheLayers ?: blockCount
            val headsKv = header.headCountKv ?: 0L
            val stateBytes = checkedMultiply(keys.recurrentStateElements(), F32_BYTES)
            val pattern = RecurrentPattern.of(keys, allRecurrent = headsKv == 0L && stateBytes > 0)
            val parallel = keys.architecture in PARALLEL_HYBRID_ARCHITECTURES
            // Closed form for models whose layers are all alike, and for block counts no real model has (a corrupt
            // header, which the size arithmetic then reports instead of a per-layer loop running for ever).
            if (pattern == null || cacheLayers !in 0..MAX_PER_LAYER_BLOCKS) {
                val kvLayers = mapOf(headsKv to keys.ownKvLayers(cacheLayers))
                return LlmLayerLayout(kvLayers, if (parallel) checkedMultiply(cacheLayers, stateBytes) else 0L)
            }
            return ofLayers(keys, pattern, cacheLayers, stateBytes) { il -> loop?.physicalLayer(il) ?: il }
        }

        /**
         * The layout of a model whose layers differ, or have per-layer keys, counted layer by layer; [physicalLayer]
         * maps each of the [cacheLayers] to the layer of the file it runs.
         */
        private fun ofLayers(
            keys: LayoutKeys,
            pattern: RecurrentPattern,
            cacheLayers: Long,
            stateBytes: Long,
            physicalLayer: (Long) -> Long,
        ): LlmLayerLayout {
            val parallel = keys.architecture in PARALLEL_HYBRID_ARCHITECTURES
            val trunkLayers = cacheLayers - minOf(keys.nonNegative("nextn_predict_layers"), cacheLayers)
            val ownKvLayers = keys.ownKvLayers(cacheLayers)
            val kvLayers = LinkedHashMap<Long, Long>()
            var recurrentLayers = 0L
            for (il in 0 until cacheLayers) {
                val physical = physicalLayer(il)
                val heads = keys.kvHeads(physical)
                if (heads < 0) throw ModelFormatException("negative KV head count $heads in layer $il")
                val recurrent = parallel || (il < trunkLayers && pattern.isRecurrent(physical, heads))
                if (recurrent) recurrentLayers++
                val keepsKv = (parallel || !recurrent) && il < ownKvLayers
                if (keepsKv && heads > 0) kvLayers[heads] = (kvLayers[heads] ?: 0L) + 1
            }
            return LlmLayerLayout(kvLayers, checkedMultiply(recurrentLayers, stateBytes))
        }
    }
}

/**
 * Layers [start] until [end] of a [blockCount]-layer model run [passes] times. The passes share the weights, but
 * llama.cpp appends a cache layer for every further one.
 */
private class LayerLoop(private val blockCount: Long, private val start: Long, private val end: Long, private val passes: Long) {
    init {
        if (passes < 1 || start !in 0 until end || end > blockCount) {
            throw ModelFormatException("invalid layer loop: $passes passes over layers $start until $end of $blockCount")
        }
    }

    /** Number of layers with a cache of their own. */
    val cacheLayers: Long = checkedAdd(blockCount, checkedMultiply(passes - 1, end - start))

    /** The layer of the file that cache layer [il] runs. */
    fun physicalLayer(il: Long): Long = if (il < blockCount) il else start + (il - blockCount) % (end - start)
}

/** The `<arch>.*` hyper-parameters of [header] that describe its layer layout and recurrent state. */
private class LayoutKeys(private val header: GgufModelHeader) {
    val architecture: String? = header.architecture

    fun key(suffix: String): String = "$architecture.$suffix"

    fun long(suffix: String): Long? = header.long(key(suffix))

    /** Elements of an array-valued key, or `null` if the key is absent, a scalar, or too long to be retained. */
    fun array(suffix: String): List<GgufValue>? = (header.metadata[key(suffix)] as? GgufValue.Array)?.values

    fun nonNegative(suffix: String): Long {
        val value = long(suffix) ?: 0L
        if (value < 0) throw ModelFormatException("negative ${key(suffix)} $value")
        return value
    }

    /** The KV head count of layer [il]: its entry of a per-layer `attention.head_count_kv` array, else the model's. */
    fun kvHeads(il: Long): Long =
        (array("attention.head_count_kv")?.getOrNull(il.toInt()) as? GgufValue.Integer)?.value ?: header.headCountKv ?: 0L

    /** How many leading layers of [layers] keep their own KV cache; the others share that of an earlier layer. */
    fun ownKvLayers(layers: Long): Long = when {
        layers <= 0 -> layers
        architecture == GEMMA3N -> minOf(layers, GEMMA3N_KV_LAYERS)
        architecture == GEMMA4 -> {
            val shared = nonNegative("attention.shared_kv_layers")
            if (shared > layers) throw ModelFormatException("$shared shared KV layers in a model of $layers layers")
            layers - shared
        }
        else -> layers
    }

    /** The layer loop of a `nanbeige` or `inkling2_loop` model of [blockCount] layers, or `null` if it has none. */
    fun layerLoop(blockCount: Long): LayerLoop? = when {
        blockCount <= 0 -> null
        architecture == NANBEIGE -> layerLoop(blockCount, start = 0, end = blockCount, passes = long("num_loops"))
        architecture == INKLING2_LOOP -> layerLoop(blockCount, long("loop.start"), long("loop.end"), long("loop.count"))
        else -> null
    }

    private fun layerLoop(blockCount: Long, start: Long?, end: Long?, passes: Long?): LayerLoop? =
        if (start == null || end == null || passes == null) null else LayerLoop(blockCount, start, end, passes)

    /**
     * `n_embd_r() + n_embd_s()` of llama.cpp for RWKV, Inkling2 and LFM2 short-convolution, ZAYA1, MiniMax-01 and
     * Mamba-style layers.
     */
    fun recurrentStateElements(): Long {
        val embd = header.embeddingLength ?: 0L
        val wkvHeadSize = nonNegative("wkv.head_size")
        val shortConvCache = nonNegative("shortconv.l_cache")
        return when {
            wkvHeadSize > 0 -> checkedAdd(checkedMultiply(nonNegative("token_shift_count"), embd), checkedMultiply(embd, wkvHeadSize))
            architecture == INKLING2 || architecture == INKLING2_LOOP ->
                if (shortConvCache > 0) checkedMultiply(inkling2Channels(embd), shortConvCache - 1) else 0L
            shortConvCache > 0 -> checkedMultiply(embd, shortConvCache - 1)
            architecture == ZAYA1 -> zaya1StateElements()
            architecture == MINIMAX_01 -> {
                val headSize = header.keyLength ?: 0L
                checkedMultiply(checkedMultiply(headSize, headSize), header.headCount ?: 0L)
            }
            else -> {
                val convKernel = nonNegative("ssm.conv_kernel")
                val inner = nonNegative("ssm.inner_size")
                val state = nonNegative("ssm.state_size")
                val convWidth = checkedAdd(inner, checkedMultiply(checkedMultiply(2, nonNegative("ssm.group_count")), state))
                val conv = checkedMultiply(if (convKernel > 0) convKernel - 1 else 0L, convWidth)
                checkedAdd(conv, checkedMultiply(state, inner))
            }
        }
    }

    /**
     * Channels of Inkling2's convolution state: keys, values (as wide as the keys), attention output and feed-forward
     * output of the widest layer. The sliding-window layers have their own head size.
     */
    private fun inkling2Channels(embd: Long): Long {
        val headSize = header.keyLength ?: 0L
        val slidingHeadSize = long("attention.key_length_swa") ?: headSize
        val sliding = array("attention.sliding_window_pattern")
        val layers = (header.blockCount ?: 0L).coerceIn(0, MAX_PER_LAYER_BLOCKS)
        val keyWidth = (0 until layers).maxOfOrNull { il ->
            checkedMultiply(kvHeads(il), if (sliding?.getOrNull(il.toInt()).isSet()) slidingHeadSize else headSize)
        } ?: 0L
        return checkedMultiply(2, checkedAdd(keyWidth, embd))
    }

    /** ZAYA1's state: the history of two convolutions over all queries and keys, and one of the two value heads. */
    private fun zaya1StateElements(): Long {
        val headsKv = header.headCountKv ?: 0L
        val queryKeyWidth = checkedMultiply(checkedAdd(header.headCount ?: 0L, headsKv), header.keyLength ?: 0L)
        val history = (nonNegative("ssm.conv_kernel") - 1).coerceAtLeast(0)
        val convolutions = checkedMultiply(checkedMultiply(2, history), queryKeyWidth)
        return checkedAdd(convolutions, checkedMultiply(headsKv, header.valueLength ?: 0L) / 2)
    }
}

/** Whether a per-layer flag of a GGUF array, stored as a bool or an integer, is set; an absent one is not. */
private fun GgufValue?.isSet(): Boolean = when (this) {
    is GgufValue.Bool -> value
    is GgufValue.Integer -> value != 0L
    else -> false
}

/**
 * Which layers are recurrent, in llama.cpp's order of precedence: an explicit `attention.recurrent_layers` array,
 * else a `full_attention_interval`, else zero entries of a per-layer `attention.head_count_kv` array, else every
 * layer of an attention-free model with a recurrent state.
 */
private class RecurrentPattern(
    private val flags: List<GgufValue>?,
    private val perLayerHeads: Boolean,
    private val interval: Long?,
    private val allRecurrent: Boolean,
) {
    fun isRecurrent(il: Long, heads: Long): Boolean = when {
        flags != null -> flags.getOrNull(il.toInt()).isSet()
        interval != null -> (il + 1) % interval != 0L
        perLayerHeads -> heads == 0L
        else -> allRecurrent
    }

    companion object {
        /** The `full_attention_interval` llama.cpp's loader assumes, per architecture, when the key is absent. */
        private val DEFAULT_FULL_ATTENTION_INTERVALS =
            mapOf("qwen3next" to 4L, "qwen35" to 4L, "qwen35moe" to 4L, "qwen4exp" to 4L, MINIMAX_01 to 8L)

        /** The pattern of the model [keys] describe, or `null` for a plain transformer (every layer attention). */
        fun of(keys: LayoutKeys, allRecurrent: Boolean): RecurrentPattern? {
            val flags = keys.array("attention.recurrent_layers")
            val perLayerHeads = keys.array("attention.head_count_kv") != null
            val interval = keys.long("full_attention_interval") ?: DEFAULT_FULL_ATTENTION_INTERVALS[keys.architecture]
            if (interval != null && interval <= 0) {
                throw ModelFormatException("${keys.key("full_attention_interval")} $interval is not positive")
            }
            val layered = flags != null || perLayerHeads || interval != null || allRecurrent
            return if (layered) RecurrentPattern(flags, perLayerHeads, interval, allRecurrent) else null
        }
    }
}

/** Largest block count laid out layer by layer; beyond it no real model exists and the closed form is used. */
private const val MAX_PER_LAYER_BLOCKS = GgufModelHeader.MAX_RETAINED_ARRAY_ELEMENTS.toLong()

/** The KV cache types llama.cpp's `KvCacheType` offers. */
private val SUPPORTED_KV_CACHE_TYPES = setOf(GgmlType.F16, GgmlType.Q8_0, GgmlType.Q4_0)

private fun requireKvCacheType(type: GgmlType, parameter: String, headSize: Long?, role: String) {
    require(type in SUPPORTED_KV_CACHE_TYPES) { "$parameter must be one of $SUPPORTED_KV_CACHE_TYPES, was $type" }
    // A negative head size is a corrupt header, reported as ModelFormatException by the size arithmetic.
    require(headSize == null || headSize < 0 || headSize % type.blockSize == 0L) {
        "$parameter $type needs a $role head size that is a multiple of ${type.blockSize}, the model's is $headSize"
    }
}

/**
 * Bytes of one cache row of [elements] elements of [type], rounded up to whole blocks. [elements] is >= 0: the caller
 * computes it with [checkedMultiply], which rejects negative factors.
 */
private fun kvRowBytes(type: GgmlType, elements: Long): Long {
    val blockSize = type.blockSize.toLong()
    return checkedMultiply(checkedAdd(elements, blockSize - 1) / blockSize, type.typeSize.toLong())
}

private fun llmContextLength(header: GgufModelHeader, options: LlmRamEstimateOptions): Long {
    val trained = header.contextLength ?: 0L
    return when (val requested = options.contextLength) {
        null -> if (trained > 0) minOf(trained, LlmRamEstimateOptions.DEFAULT_CONTEXT_CAP) else LlmRamEstimateOptions.DEFAULT_CONTEXT_CAP
        0L -> trained
        else -> requested
    }
}

private fun llmPeakRam(
    header: GgufModelHeader,
    options: LlmRamEstimateOptions,
    nCtx: Long,
    kvBytes: Long,
    attentionScores: Boolean,
): PeakRamEstimate {
    val batch = if (nCtx > 0) minOf(options.batchSize, nCtx) else options.batchSize
    val batchF32 = checkedMultiply(batch, F32_BYTES)
    // llama.cpp keeps a full batch of output rows for encoder-decoder models whatever n_outputs_max says.
    val cap = options.maxOutputs?.takeUnless { header.architecture in ENCODER_ARCHITECTURES }
    val outputs = if (cap != null) minOf(batch, cap) else batch
    val logits = checkedMultiply(header.vocabularySize ?: 0L, checkedMultiply(outputs, F32_BYTES))
    val activations = checkedMultiply(header.embeddingLength ?: 0L, checkedMultiply(batchF32, 8))
    // Checked even when the scores are not counted (flash attention, a quantized value cache): a negative head count
    // is a corrupt header either way.
    val headCount = header.headCount ?: 0L
    if (headCount < 0) throw ModelFormatException("negative attention head count $headCount")
    val scores = if (attentionScores) {
        checkedMultiply(checkedMultiply(headCount, batch), checkedMultiply(nCtx, F32_BYTES))
    } else {
        0L
    }
    return PeakRamEstimate(
        weightsBytes = header.tensorDataBytes,
        kvCacheBytes = kvBytes,
        computeBytes = checkedAdd(checkedAdd(logits, activations), scores),
        overheadBytes = 64 * MIB,
    )
}

/**
 * Estimates the peak RAM needed to run the Whisper model described by [header] with whisper.cpp (one state).
 *
 * - weights: [WhisperModelHeader.tensorDataBytes];
 * - KV cache (F16): self-attention `n_text_layer * n_text_ctx * n_text_state * 2` plus cross-attention
 *   `n_text_layer * n_audio_ctx * n_text_state * 2` elements;
 * - compute: encoder activations `n_audio_ctx * n_audio_state * 4 * 24` plus decoder logits
 *   `n_vocab * n_text_ctx * 4` (heuristic);
 * - overhead: 16 MiB.
 *
 * @throws ModelFormatException if the estimate overflows a [Long] (implausible hyper-parameters).
 */
public fun estimateWhisperPeakRam(header: WhisperModelHeader): PeakRamEstimate {
    val hp = header.hyperParameters
    fun product(vararg factors: Long): Long = factors.fold(1L) { acc, f -> checkedMultiply(acc, f) }
    val selfKv = product(hp.textLayers.toLong(), hp.textContext.toLong(), hp.textState.toLong(), 2)
    val crossKv = product(hp.textLayers.toLong(), hp.audioContext.toLong(), hp.textState.toLong(), 2)
    val encoder = product(hp.audioContext.toLong(), hp.audioState.toLong(), F32_BYTES, 24)
    val logits = product(hp.vocabularySize.toLong(), hp.textContext.toLong(), F32_BYTES)
    return PeakRamEstimate(
        weightsBytes = header.tensorDataBytes,
        kvCacheBytes = checkedMultiply(checkedAdd(selfKv, crossKv), F16_BYTES),
        computeBytes = checkedAdd(encoder, logits),
        overheadBytes = 16 * MIB,
    )
}

/**
 * Combines the estimates of several engines on one loaded model (`LlamaModel.newEngine`, #415), each made for the same
 * model with the engine's own context settings: the weights and the fixed overhead once, the KV caches and compute
 * buffers of all [engines].
 *
 * Experimental (#415): follows the experimental engine API.
 *
 * @param engines one [estimateLlmPeakRam] per engine.
 * @throws IllegalArgumentException if [engines] is empty or its estimates are for models of different sizes.
 * @throws ModelFormatException if the sum overflows a [Long].
 */
@ExperimentalKggmlApi
public fun sharedModelPeakRam(engines: List<PeakRamEstimate>): PeakRamEstimate {
    require(engines.isNotEmpty()) { "engines must not be empty" }
    val weights = engines.first().weightsBytes
    require(engines.all { it.weightsBytes == weights }) { "the estimates are for different models" }
    return PeakRamEstimate(
        weightsBytes = weights,
        kvCacheBytes = engines.fold(0L) { sum, engine -> checkedAdd(sum, engine.kvCacheBytes) },
        computeBytes = engines.fold(0L) { sum, engine -> checkedAdd(sum, engine.computeBytes) },
        overheadBytes = engines.maxOf { it.overheadBytes },
    )
}

/**
 * Estimates the memory a LoRA adapter (`general.type = "adapter"`) takes in a `LlamaEngine` (`LlamaEngineOptions.loraAdapters`,
 * #296): its tensor data ([GgufModelHeader.tensorDataBytes]) as [PeakRamEstimate.weightsBytes], every other component
 * zero. Add it to the base model's [estimateLlmPeakRam].
 *
 * llama.cpp reads the adapter's tensors into memory when the engine is created (they are not memory-mapped, unlike
 * the base model's weights with `useMmap`) and keeps them resident for the engine's lifetime; for layers offloaded to
 * a GPU they live in GPU memory instead. Changing the active adapters re-reserves the compute buffers, by a negligible
 * amount for typical ranks.
 *
 * Experimental (#296): follows the experimental engine option.
 *
 * @throws ModelFormatException if [header] is not a LoRA adapter (`general.type` is not `"adapter"`).
 */
@ExperimentalKggmlApi
public fun estimateLoraAdapterRam(header: GgufModelHeader): PeakRamEstimate {
    val type = header.string("general.type")
    if (type != "adapter") throw ModelFormatException("not a LoRA adapter (general.type = ${type?.let { "'$it'" } ?: "absent"})")
    return PeakRamEstimate(weightsBytes = header.tensorDataBytes, kvCacheBytes = 0L, computeBytes = 0L, overheadBytes = 0L)
}
