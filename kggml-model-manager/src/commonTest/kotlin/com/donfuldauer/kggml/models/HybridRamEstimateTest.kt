package com.donfuldauer.kggml.models

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

/** [estimateLlmPeakRam] on recurrent and hybrid models (#390). */
class HybridRamEstimateTest {
    private val mib = 1024L * 1024

    /** Qwen3.5-2B's hyper-parameters, as reported in #390. */
    private fun qwen35(configure: GgufBuilder.() -> Unit = { u32("qwen35.full_attention_interval", 4) }) = GgufModelHeader.parse(
        ByteArrayModelSource(
            GgufBuilder()
                .string("general.architecture", "qwen35")
                .u32("qwen35.context_length", 262_144)
                .u32("qwen35.block_count", 24)
                .u32("qwen35.embedding_length", 2048)
                .u32("qwen35.attention.head_count", 8)
                .u32("qwen35.attention.head_count_kv", 2)
                .u32("qwen35.attention.key_length", 256)
                .u32("qwen35.attention.value_length", 256)
                .u32("qwen35.ssm.conv_kernel", 4)
                .u32("qwen35.ssm.inner_size", 2048)
                .u32("qwen35.ssm.state_size", 128)
                .u32("qwen35.ssm.group_count", 16)
                .u32("qwen35.ssm.time_step_rank", 16)
                .u32("qwen35.vocab_size", 248_320)
                .apply(configure)
                .build(),
        ),
    )

    // 6 attention layers (every 4th of 24) * 6144 * 2 KV heads * (256 + 256) * 2 bytes = 72 MiB.
    private val qwen35KvBytes = 6L * 6144 * 2 * 512 * 2

    // 18 recurrent layers * (3 * (2048 + 2 * 16 * 128) conv + 128 * 2048 state) * 4 bytes (about 19.3 MiB, #390).
    private val qwen35StateBytes = 18L * (3 * (2048 + 2 * 16 * 128) + 128 * 2048) * 4

    @Test
    fun hybridCountsOnlyAttentionLayersPlusRecurrentState() {
        val options = LlmRamEstimateOptions(contextLength = 6144)
        val e = estimateLlmPeakRam(qwen35(), options)
        assertEquals(72 * mib, qwen35KvBytes)
        assertEquals(qwen35KvBytes + qwen35StateBytes, e.kvCacheBytes)
        assertEquals(19L, qwen35StateBytes / mib)
        // The compute terms do not depend on the layer layout: a full batch of logits rows, which llama.cpp reserves.
        assertEquals(248_320L * 512 * 4 + 2048L * 512 * 4 * 8 + 8L * 512 * 6144 * 4, e.computeBytes)

        val typed = estimateLlmPeakRam(qwen35(), options, keyCacheType = GgmlType.F16)
        assertEquals(e.kvCacheBytes, typed.kvCacheBytes)
        // Q8_0 rows: 2 heads * 256 = 512 elements = 16 blocks * 34 bytes; the recurrent state stays F32.
        val q8 = estimateLlmPeakRam(qwen35(), options, keyCacheType = GgmlType.Q8_0)
        assertEquals(6L * 6144 * 2 * (16 * 34) + qwen35StateBytes, q8.kvCacheBytes)
    }

    @Test
    fun qwenHybridArchitecturesDefaultToEveryFourthLayer() {
        assertEquals(
            qwen35KvBytes + qwen35StateBytes,
            estimateLlmPeakRam(
                qwen35 {
                },
                LlmRamEstimateOptions(contextLength = 6144),
            ).kvCacheBytes,
        )
    }

    @Test
    fun recurrentLayersArrayWinsOverTheInterval() {
        // Layers 0..11 recurrent, 12..23 attention.
        val h = qwen35 {
            u32("qwen35.full_attention_interval", 4)
            boolArray("qwen35.attention.recurrent_layers", List(24) { it < 12 })
        }
        val e = estimateLlmPeakRam(h, LlmRamEstimateOptions(contextLength = 6144))
        assertEquals(12L * 6144 * 2 * 512 * 2 + qwen35StateBytes / 18 * 12, e.kvCacheBytes)
    }

    @Test
    fun nextnLayersAreNeverRecurrent() {
        // Interval 4 over the 23 trunk layers: 5 attention (3, 7, 11, 15, 19), 18 recurrent; the MTP layer 23 is attention.
        val h = qwen35 {
            u32("qwen35.full_attention_interval", 4)
            u32("qwen35.nextn_predict_layers", 1)
        }
        val e = estimateLlmPeakRam(h, LlmRamEstimateOptions(contextLength = 6144))
        assertEquals(qwen35KvBytes + qwen35StateBytes, e.kvCacheBytes)
    }

    @Test
    fun perLayerKvHeadArrayMarksRecurrentLayersAndSizesTheOthers() {
        // Jamba / LFM2 style: zero KV heads marks a recurrent (here Mamba) layer.
        val heads = listOf(0, 0, 0, 8, 0, 0, 0, 4)
        val h = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", "jamba")
                    .u32("jamba.block_count", 8)
                    .u32("jamba.embedding_length", 256)
                    .u32("jamba.attention.head_count", 8)
                    .intArray("jamba.attention.head_count_kv", heads)
                    .u32("jamba.ssm.conv_kernel", 4)
                    .u32("jamba.ssm.inner_size", 512)
                    .u32("jamba.ssm.state_size", 16)
                    .u32("jamba.vocab_size", 1000)
                    .build(),
            ),
        )
        val e = estimateLlmPeakRam(h, LlmRamEstimateOptions(contextLength = 100))
        // head size 256 / 8 = 32; attention layers with 8 and 4 KV heads.
        val kv = 100L * (8 + 4) * (32 + 32) * 2
        val state = 6L * (3 * 512 + 16 * 512) * 4
        assertEquals(kv + state, e.kvCacheBytes)
    }

    @Test
    fun attentionFreeRecurrentModelsKeepOnlyState() {
        val mamba = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", "mamba")
                    .u32("mamba.block_count", 4)
                    .u32("mamba.embedding_length", 768)
                    .u32("mamba.ssm.conv_kernel", 4)
                    .u32("mamba.ssm.inner_size", 1536)
                    .u32("mamba.ssm.state_size", 16)
                    .build(),
            ),
        )
        assertEquals(4L * (3 * 1536 + 16 * 1536) * 4, estimateLlmPeakRam(mamba).kvCacheBytes)

        val rwkv = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", "rwkv6")
                    .u32("rwkv6.block_count", 2)
                    .u32("rwkv6.embedding_length", 512)
                    .u32("rwkv6.wkv.head_size", 64)
                    .u32("rwkv6.token_shift_count", 2)
                    .build(),
            ),
        )
        assertEquals(2L * (2 * 512 + 512 * 64) * 4, estimateLlmPeakRam(rwkv).kvCacheBytes)

        val lfm2 = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", "lfm2")
                    .u32("lfm2.block_count", 4)
                    .u32("lfm2.embedding_length", 1024)
                    .u32("lfm2.attention.head_count", 16)
                    .intArray("lfm2.attention.head_count_kv", listOf(0, 0, 8, 0))
                    .u32("lfm2.shortconv.l_cache", 3)
                    .build(),
            ),
        )
        assertEquals(
            1L * 100 * 8 * (64 + 64) * 2 + 3L * 1024 * 2 * 4,
            estimateLlmPeakRam(lfm2, LlmRamEstimateOptions(contextLength = 100)).kvCacheBytes,
        )
    }

    @Test
    fun corruptLayoutKeysAreModelFormatErrors() {
        assertFailsWith<ModelFormatException> { estimateLlmPeakRam(qwen35 { i32("qwen35.full_attention_interval", 0) }) }
        assertFailsWith<ModelFormatException> {
            estimateLlmPeakRam(
                qwen35 {
                    intArray("qwen35.attention.recurrent_layers", List(24) { 0 }).i32("qwen35.nextn_predict_layers", -1)
                },
            )
        }
        val negativeState = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", "mamba")
                    .u32("mamba.block_count", 4)
                    .i32("mamba.ssm.state_size", -1)
                    .build(),
            ),
        )
        assertFailsWith<ModelFormatException> { estimateLlmPeakRam(negativeState) }
        val negativeHeads = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", "jamba")
                    .u32("jamba.block_count", 2)
                    .intArray("jamba.attention.head_count_kv", listOf(-1, 4))
                    .build(),
            ),
        )
        assertFailsWith<ModelFormatException> { estimateLlmPeakRam(negativeHeads) }
    }

    private fun falconH1(configure: GgufBuilder.() -> Unit) = GgufModelHeader.parse(
        ByteArrayModelSource(
            GgufBuilder()
                .string("general.architecture", "falcon-h1")
                .u32("falcon-h1.block_count", 36)
                .u32("falcon-h1.embedding_length", 1024)
                .u32("falcon-h1.attention.head_count", 8)
                .u32("falcon-h1.attention.key_length", 64)
                .u32("falcon-h1.attention.value_length", 64)
                .u32("falcon-h1.ssm.conv_kernel", 4)
                .u32("falcon-h1.ssm.inner_size", 1536)
                .u32("falcon-h1.ssm.state_size", 256)
                .u32("falcon-h1.ssm.group_count", 1)
                .apply(configure)
                .build(),
        ),
    )

    @Test
    fun falconH1KeepsAKvCacheAndAMambaStateInEveryLayer() {
        val options = LlmRamEstimateOptions(contextLength = 100)
        val expected = 36L * 100 * 2 * 128 * 2 + 36L * (3 * (1536 + 2 * 256) + 256 * 1536) * 4
        val scalar = falconH1 { u32("falcon-h1.attention.head_count_kv", 2) }
        assertEquals(expected, estimateLlmPeakRam(scalar, options).kvCacheBytes)
        assertEquals(expected, estimateLlmPeakRam(scalar, options, keyCacheType = GgmlType.F16).kvCacheBytes)
        val perLayer = falconH1 { intArray("falcon-h1.attention.head_count_kv", List(36) { 2 }) }
        assertEquals(expected, estimateLlmPeakRam(perLayer, options).kvCacheBytes)
    }

    @Test
    fun minimax01DefaultsToEveryEighthLayerAndCountsTheLinearAttentionState() {
        fun kvCacheBytes(interval: Int?) = estimateLlmPeakRam(
            GgufModelHeader.parse(
                ByteArrayModelSource(
                    GgufBuilder()
                        .string("general.architecture", "minimax-01")
                        .u32("minimax-01.block_count", 80)
                        .u32("minimax-01.embedding_length", 6144)
                        .u32("minimax-01.attention.head_count", 64)
                        .u32("minimax-01.attention.head_count_kv", 8)
                        .u32("minimax-01.attention.key_length", 128)
                        .u32("minimax-01.attention.value_length", 128)
                        .apply { if (interval != null) u32("minimax-01.full_attention_interval", interval) }
                        .build(),
                ),
            ),
            LlmRamEstimateOptions(contextLength = 4096),
        ).kvCacheBytes
        // 10 attention layers with a KV cache, 70 linear-attention layers with 128 * 128 * 64 F32 values (4 MiB) each.
        assertEquals(10L * 4096 * 8 * 256 * 2 + 70 * 4 * mib, kvCacheBytes(null))
        assertEquals(kvCacheBytes(8), kvCacheBytes(null))
        assertEquals(20L * 4096 * 8 * 256 * 2 + 60 * 4 * mib, kvCacheBytes(4))
    }
}
