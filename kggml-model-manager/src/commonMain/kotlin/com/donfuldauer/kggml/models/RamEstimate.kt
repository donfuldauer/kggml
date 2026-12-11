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
 * @property kvCacheBytes key/value cache (self-attention, plus cross-attention for Whisper).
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
 * @property batchSize logical batch size (`n_batch`), which sizes the logits and activation buffers.
 * @property kvCacheElementBytes approximate bytes per KV cache element (2 for the default F16 cache). Quantized caches
 *   are sized per block, not per element: use the [estimateLlmPeakRam] overload taking `keyCacheType` /
 *   `valueCacheType` for them, which ignores this value.
 * @property flashAttention with flash attention the `n_head x n_batch x n_ctx` attention score matrix is not
 *   materialized.
 */
public data class LlmRamEstimateOptions(
    val contextLength: Long? = null,
    val batchSize: Long = 512,
    val kvCacheElementBytes: Double = 2.0,
    val flashAttention: Boolean = false,
) {
    init {
        require(contextLength == null || contextLength >= 0) { "contextLength must be >= 0" }
        require(batchSize > 0) { "batchSize must be > 0" }
        require(kvCacheElementBytes > 0 && kvCacheElementBytes.isFinite()) { "kvCacheElementBytes must be > 0" }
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

/**
 * Estimates the peak RAM needed to run the LLM described by [header] with llama.cpp.
 *
 * - weights: [GgufModelHeader.tensorDataBytes];
 * - KV cache: `n_layer * n_ctx * n_head_kv * (key_length + value_length) * kvCacheElementBytes`;
 * - compute: logits (`n_vocab * n_batch * 4`), activations (`n_embd * n_batch * 4 * 8`), and without flash attention
 *   the attention scores (`n_head * n_batch * n_ctx * 4`, with `n_batch` capped at `n_ctx`);
 * - overhead: 64 MiB.
 *
 * Missing hyper-parameters (non-LLM GGUF files such as CLIP projectors or diffusion models) count as zero, so the
 * estimate degrades to the weights plus overhead.
 *
 * @throws ModelFormatException if a hyper-parameter is negative or the estimate overflows a [Long] (a corrupt header).
 */
public fun estimateLlmPeakRam(header: GgufModelHeader, options: LlmRamEstimateOptions = LlmRamEstimateOptions()): PeakRamEstimate {
    val nCtx = llmContextLength(header, options)
    val kvWidth = checkedMultiply(header.headCountKv ?: 0L, checkedAdd(header.keyLength ?: 0L, header.valueLength ?: 0L))
    val kvElements = checkedMultiply(checkedMultiply(header.blockCount ?: 0L, nCtx), kvWidth)
    val kvBytesExact = kvElements * options.kvCacheElementBytes
    // Double.toLong() saturates at Long.MAX_VALUE instead of failing: a product that does not fit is a corrupt header.
    if (kvBytesExact >= Long.MAX_VALUE.toDouble()) {
        throw ModelFormatException("size overflow ($kvElements KV cache elements * ${options.kvCacheElementBytes} bytes)")
    }
    val kvBytes = kvBytesExact.toLong()
    return llmPeakRam(header, options, nCtx, kvBytes, attentionScores = !options.flashAttention)
}

/**
 * [estimateLlmPeakRam] for a KV cache of [keyCacheType] keys and [valueCacheType] values (llama.cpp `type_k` /
 * `type_v`): each cache row is sized with the type's block layout (`n_head_kv * head_size` elements, rounded up to
 * whole blocks), so the KV cache is `n_layer * n_ctx * (row_bytes(type_k, n_head_kv * key_length) +
 * row_bytes(type_v, n_head_kv * value_length))`. A quantized [valueCacheType] implies flash attention, so the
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
    val headsKv = header.headCountKv ?: 0L
    val rowBytes = checkedAdd(
        kvRowBytes(keyCacheType, checkedMultiply(headsKv, keyLength ?: 0L)),
        kvRowBytes(valueCacheType, checkedMultiply(headsKv, valueLength ?: 0L)),
    )
    val kvBytes = checkedMultiply(checkedMultiply(header.blockCount ?: 0L, nCtx), rowBytes)
    val attentionScores = !options.flashAttention && !valueCacheType.isQuantized
    return llmPeakRam(header, options, nCtx, kvBytes, attentionScores)
}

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
    val logits = checkedMultiply(header.vocabularySize ?: 0L, batchF32)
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
