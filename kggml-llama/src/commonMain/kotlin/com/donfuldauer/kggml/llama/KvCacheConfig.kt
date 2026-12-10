package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ExperimentalKggmlApi

// ggml_type values (ggml.h).
private const val GGML_TYPE_F16 = 1
private const val GGML_TYPE_Q4_0 = 2
private const val GGML_TYPE_Q8_0 = 8

/**
 * Storage type of the KV cache ([KvCacheConfig.keyType], [KvCacheConfig.valueType]).
 * Quantized types roughly halve (Q8_0) or quarter (Q4_0) the cache memory compared with [F16] at some accuracy cost;
 * a quantized value cache requires flash attention. All three run on every backend Kggml bundles.
 *
 * Experimental (#295): llama.cpp marks `type_k` / `type_v` experimental, and more types may be added.
 *
 * @property ggmlTypeId the `ggml_type` value passed to llama.cpp (`type_k` / `type_v`); the same id as the model
 *   manager's `GgmlType.id`, for its RAM estimate.
 */
@ExperimentalKggmlApi
public enum class KvCacheType(public val ggmlTypeId: Int) {
    /** 16-bit floats, 2 bytes per element (default). */
    F16(GGML_TYPE_F16),

    /** 8-bit blocks of 32 values, 34 bytes per block (8.5 bits per element). */
    Q8_0(GGML_TYPE_Q8_0),

    /** 4-bit blocks of 32 values, 18 bytes per block (4.5 bits per element). */
    Q4_0(GGML_TYPE_Q4_0),
    ;

    /** `true` for the block-quantized types. */
    internal val isQuantized: Boolean get() = this != F16

    /** llama.cpp's name of the type (`ggml_type_name`), as in its log and in error messages. */
    internal val nativeName: String get() = name.lowercase()

    internal companion object {
        /** The type with [id], or `null` for a ggml type id [KvCacheType] does not offer. */
        fun fromGgmlTypeId(id: Int): KvCacheType? = entries.firstOrNull { it.ggmlTypeId == id }
    }
}

/**
 * KV cache storage of a [LlamaEngine] (llama.cpp `type_k` / `type_v`). Memory per token and layer is
 * `n_head_kv * (key_length * bytes(keyType) + value_length * bytes(valueType))`; quantized types need head sizes that
 * are a multiple of 32, a quantized [valueType] needs flash attention, and Metal runs flash attention on the GPU only
 * with equal types (mixed types run attention on the CPU there, so prefer equal types on Apple). Keys are the more
 * sensitive of the two: `KvCacheConfig(KvCacheType.Q8_0, KvCacheType.Q4_0)` is a common trade-off elsewhere. Models
 * with MLA attention (DeepSeek-V2/V3 style) need equal types. The embedding context of [LlamaEngine.embed] always uses
 * F16. Sessions ([LlamaEngine.saveSession]) are tied to these types.
 *
 * Experimental (#295): llama.cpp marks `type_k` / `type_v` experimental.
 *
 * @property keyType storage type of the keys.
 * @property valueType storage type of the values (defaults to [keyType]).
 */
@ExperimentalKggmlApi
public data class KvCacheConfig(
    val keyType: KvCacheType = KvCacheType.F16,
    val valueType: KvCacheType = keyType,
) {
    /** Constants of [KvCacheConfig]. */
    public companion object {
        /** F16 keys and values: what the factory without `kvCache` uses. */
        public val DEFAULT: KvCacheConfig = KvCacheConfig()
    }
}

/** Rejects a quantized value cache with flash attention explicitly off (llama.cpp needs flash attention for it). */
internal fun requireFlashAttentionFor(kvCache: KvCacheConfig, backendConfig: BackendConfig) {
    require(!kvCache.valueType.isQuantized || backendConfig.useFlashAttention != false) {
        "a quantized value cache (${kvCache.valueType}) needs flash attention; set BackendConfig.useFlashAttention to " +
            "null or true"
    }
}

/**
 * [profiled] with flash attention back on automatic when a device profile turned it off but [kvCache] has a quantized
 * value type, which needs it (an explicit `false` was already rejected by [requireFlashAttentionFor]).
 */
internal fun kvCacheProfiled(kvCache: KvCacheConfig, profiled: BackendConfig): BackendConfig =
    if (kvCache.valueType.isQuantized && profiled.useFlashAttention == false) profiled.copy(useFlashAttention = null) else profiled
