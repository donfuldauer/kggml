package com.donfuldauer.kggml.models

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

/**
 * [estimateLlmPeakRam] on models whose cache layers are not simply the file's layers. The expected values follow the
 * pinned llama.cpp source (`kggml-llama/native/third_party/llama.cpp/src`), cited per test.
 */
class LayerLayoutRamEstimateTest {
    private fun kvCacheBytes(architecture: String, layers: Int, configure: GgufBuilder.() -> Unit = {}): Long {
        val header = GgufModelHeader.parse(
            ByteArrayModelSource(
                GgufBuilder()
                    .string("general.architecture", architecture)
                    .u32("$architecture.block_count", layers)
                    .u32("$architecture.embedding_length", 512)
                    .u32("$architecture.attention.head_count", 8)
                    .apply(configure)
                    .build(),
            ),
        )
        val options = LlmRamEstimateOptions(contextLength = CONTEXT.toLong())
        val bytes = estimateLlmPeakRam(header, options).kvCacheBytes
        assertEquals(bytes, estimateLlmPeakRam(header, options, keyCacheType = GgmlType.F16).kvCacheBytes)
        return bytes
    }

    /** F16 keys and values of one layer with [heads] KV heads of [headSize] elements (default 512 / 8). */
    private fun layerBytes(heads: Int, headSize: Int = 64): Long = CONTEXT * heads * (headSize + headSize) * 2L

    @Test
    fun nanbeigeKeepsACacheForEveryLoopOverItsLayers() {
        // models/nanbeige.cpp, load_arch_hparams: n_layer_all = n_layer_phys * num_loops, and pass j of layer i has the
        // KV heads of layer i; llama_kv_cache allocates n_layer_all layers. num_loops defaults to 1.
        assertEquals(44 * layerBytes(8), kvCacheBytes("nanbeige", 22) { u32("nanbeige.num_loops", 2) })
        assertEquals(22 * layerBytes(8), kvCacheBytes("nanbeige", 22) { u32("nanbeige.num_loops", 1) })
        assertEquals(22 * layerBytes(8), kvCacheBytes("nanbeige", 22))
        val perLayer = kvCacheBytes("nanbeige", 3) {
            u32("nanbeige.num_loops", 3).intArray("nanbeige.attention.head_count_kv", listOf(1, 2, 4))
        }
        assertEquals(3 * layerBytes(1 + 2 + 4), perLayer)
    }

    @Test
    fun inkling2KeepsAKvCacheAndAConvolutionStateInEveryLayer() {
        // llama-model.cpp, create_memory: filter_attn and filter_recr are true for every layer. models/inkling2.cpp:
        // n_sconv_channels = max over the layers of 2 * n_embd_k_gqa(il) + 2 * n_embd; llama-hparams.cpp, n_embd_r:
        // n_sconv_channels * (n_shortconv_l_cache - 1), F32. n_embd_s is 0 (no ssm keys).
        val state = (2 * 8 * 64 + 2 * 512) * (4 - 1) * 4L
        assertEquals(12 * (layerBytes(8) + state), kvCacheBytes("inkling2", 12) { u32("inkling2.shortconv.l_cache", 4) })

        // n_embd_k_gqa(il) uses key_length_swa in sliding-window layers (llama-hparams.cpp, n_embd_head_k): the widest
        // layer here is a full-attention one, 8 heads of 64 against 2 of 128.
        val widest = kvCacheBytes("inkling2", 4) {
            u32("inkling2.shortconv.l_cache", 4)
            intArray("inkling2.attention.head_count_kv", listOf(8, 2, 8, 2))
            u32("inkling2.attention.key_length_swa", 128)
            boolArray("inkling2.attention.sliding_window_pattern", listOf(false, true, false, true))
        }
        assertEquals(layerBytes(8 + 2 + 8 + 2) + 4 * state, widest)
        val wideSliding = kvCacheBytes("inkling2", 2) {
            u32("inkling2.shortconv.l_cache", 4)
            u32("inkling2.attention.key_length_swa", 128)
            boolArray("inkling2.attention.sliding_window_pattern", listOf(false, true))
        }
        assertEquals(2 * layerBytes(8) + 2 * (2 * 8 * 128 + 2 * 512) * 3 * 4L, wideSliding)
    }

    @Test
    fun inkling2LoopKeepsBothForEveryPassOverTheLoopCore() {
        // models/inkling2-loop.cpp: n_slot = n_phys + (loop.count - 1) * (loop.end - loop.start), and slot il >= n_phys
        // is layer loop.start + (il - n_phys) % (loop.end - loop.start); the slots' KV and convolution state are
        // allocated like inkling2's.
        fun GgufBuilder.loop() = u32("inkling2_loop.loop.start", 4).u32("inkling2_loop.loop.end", 8)
            .u32("inkling2_loop.loop.count", 3).u32("inkling2_loop.shortconv.l_cache", 4)
        val state = (2 * 8 * 64 + 2 * 512) * 3 * 4L
        val slots = 12 + 2 * 4
        assertEquals(slots * (layerBytes(8) + state), kvCacheBytes("inkling2_loop", 12) { loop() })

        val heads = List(12) { if (it in 4 until 8) 4 else 8 }
        val perLayer = kvCacheBytes("inkling2_loop", 12) { loop().intArray("inkling2_loop.attention.head_count_kv", heads) }
        assertEquals(layerBytes(8 * 8 + 3 * 4 * 4) + slots * state, perLayer)
    }

    @Test
    fun zaya1KeepsAKvCacheAndTheCcaStateInEveryLayer() {
        // llama-model.cpp, create_memory: both filters are true for every layer. models/zaya1.cpp: n_cca_qk = (n_head +
        // n_head_kv) * n_embd_head_k, conv_kernel is 2 and n_head_kv 2; llama-hparams.cpp: n_embd_r = 2 * (d_conv - 1) *
        // n_cca_qk and n_embd_s = n_embd_v_gqa / 2, F32.
        val state = (2 * 1 * (8 + 2) * 64 + 2 * 64 / 2) * 4L
        val bytes = kvCacheBytes("zaya1", 40) { u32("zaya1.attention.head_count_kv", 2).u32("zaya1.ssm.conv_kernel", 2) }
        assertEquals(40 * (layerBytes(2) + state), bytes)
    }

    @Test
    fun invalidLoopsAreModelFormatErrors() {
        assertFailsWith<ModelFormatException> { kvCacheBytes("nanbeige", 22) { u32("nanbeige.num_loops", 0) } }
        for ((start, end, count) in listOf(Triple(8, 4, 2), Triple(4, 13, 2), Triple(-1, 4, 2), Triple(4, 8, 0))) {
            assertFailsWith<ModelFormatException>("$start until $end, $count passes") {
                kvCacheBytes("inkling2_loop", 12) {
                    i32("inkling2_loop.loop.start", start).i32("inkling2_loop.loop.end", end).i32("inkling2_loop.loop.count", count)
                }
            }
        }
    }

    @Test
    fun gemma4LayersSharingAnEarlierCacheHaveNone() {
        // models/gemma4.cpp, load_arch_hparams: layers from n_layer_kv_from_start = n_layer_all - shared_kv_layers on have
        // another layer as kv_source, and llama_kv_cache skips every layer without has_kv(il).
        assertEquals(15 * layerBytes(8), kvCacheBytes("gemma4", 35) { u32("gemma4.attention.shared_kv_layers", 20) })
        assertEquals(35 * layerBytes(8), kvCacheBytes("gemma4", 35))
        val perLayer = kvCacheBytes("gemma4", 4) {
            u32("gemma4.attention.shared_kv_layers", 2).intArray("gemma4.attention.head_count_kv", listOf(1, 2, 4, 8))
        }
        assertEquals(layerBytes(1 + 2), perLayer)
        assertFailsWith<ModelFormatException> {
            kvCacheBytes("gemma4", 4) { u32("gemma4.attention.shared_kv_layers", 5) }
        }
    }

    @Test
    fun gemma3nKeepsACacheForItsFirst20Layers() {
        // models/gemma3n.cpp, load_arch_hparams: n_layer_kv_from_start = 20, whatever the file says.
        assertEquals(20 * layerBytes(8), kvCacheBytes("gemma3n", 30))
        assertEquals(20 * layerBytes(8), kvCacheBytes("gemma3n", 35))
        assertEquals(8 * layerBytes(8), kvCacheBytes("gemma3n", 8))
    }

    private companion object {
        const val CONTEXT = 100
    }
}
