package com.donfuldauer.kggml.llama

/**
 * Synthetic GPT-2 GGUF for the tests of models with absolute position embeddings (#559), the Kotlin port of
 * `tiny_gpt2_model_path()` in `kggml-llama/native/tests/tiny_model.cpp` (MIT, Kggml; documented in `NOTICE`).
 *
 * One block with a 32-wide state, learned embeddings for [CTX_TRAIN] positions, deterministic pseudo-random F32 weights
 * and the vocabulary of [TinyLlamaModel]; about 120 KB, generated at test time, never committed (SHA-256 asserted in
 * `jvmTest`). Its output is meaningless.
 */
internal object TinyGpt2Model {
    const val CTX_TRAIN = 64
    private const val EMBD = TinyLlamaModel.EMBD
    private const val FF = 64

    /** The model file contents. */
    fun bytes(): ByteArray {
        val kv = GgufKv()
        kv.str("general.architecture", "gpt2")
        kv.str("general.name", "kggml-tiny-gpt2")
        kv.u32("general.file_type", 0)
        kv.u32("gpt2.context_length", CTX_TRAIN)
        kv.u32("gpt2.embedding_length", EMBD)
        kv.u32("gpt2.block_count", 1)
        kv.u32("gpt2.feed_forward_length", FF)
        kv.u32("gpt2.attention.head_count", TinyLlamaModel.HEADS)
        kv.f32("gpt2.attention.layer_norm_epsilon", 1e-5f)
        TinyLlamaModel.spmVocab(kv)

        // Same order and xorshift stream as write_tiny_gpt2_model(): uniform [-scale, scale], or 1 for a norm weight.
        val rng = XorShiftRng(0xA54FF53A.toInt())
        val tensors = ArrayList<GgufTensor>()
        fun tensor(name: String, ne0: Int, ne1: Int, scale: Float) {
            tensors += GgufTensor.of(name, ne0, ne1) { rng.next(scale) }
        }
        fun norm(name: String) {
            tensors += GgufTensor.of("$name.weight", EMBD, 0) { 1f }
            tensor("$name.bias", EMBD, 0, 0.1f)
        }
        tensor("token_embd.weight", EMBD, TinyLlamaModel.VOCAB, 0.5f)
        tensor("position_embd.weight", EMBD, CTX_TRAIN, 0.25f)
        norm("output_norm")
        tensor("output.weight", EMBD, TinyLlamaModel.VOCAB, 0.5f)
        norm("blk.0.attn_norm")
        tensor("blk.0.attn_qkv.weight", EMBD, 3 * EMBD, 0.5f)
        tensor("blk.0.attn_qkv.bias", 3 * EMBD, 0, 0.1f)
        tensor("blk.0.attn_output.weight", EMBD, EMBD, 0.5f)
        tensor("blk.0.attn_output.bias", EMBD, 0, 0.1f)
        norm("blk.0.ffn_norm")
        tensor("blk.0.ffn_down.weight", FF, EMBD, 0.5f)
        tensor("blk.0.ffn_down.bias", EMBD, 0, 0.1f)
        tensor("blk.0.ffn_up.weight", EMBD, FF, 0.5f)
        tensor("blk.0.ffn_up.bias", FF, 0, 0.1f)
        return TinyLlamaModel.assembleGguf(kv, tensors)
    }
}
