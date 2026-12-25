package com.donfuldauer.kggml.llama

/**
 * Synthetic cross-encoder rerankers (#416), the Kotlin port of `write_tiny_reranker_model()` in
 * `kggml-llama/native/tests/tiny_model.cpp` (MIT, Kggml; documented in `NOTICE`).
 *
 * One block with a 32-wide state, a training context of [CTX_TRAIN] tokens, deterministic pseudo-random F32 weights, the
 * vocabulary of [TinyLlamaModel] and a classification head. About 90 KB each, generated at test time, never committed
 * (SHA-256 asserted in `jvmTest`). Their scores are meaningless but reproducible.
 */
internal object TinyRerankerModel {
    const val CTX_TRAIN = 64
    val QWEN3_LABELS = listOf("yes", "no")
    private const val EMBD = TinyLlamaModel.EMBD
    private const val HEADS = 2
    private const val FF = 64
    private const val POOLING_RANK = 4

    /**
     * A BERT cross-encoder as converted from bge-reranker and the like: non-causal, absolute positions, one score,
     * neither a pooling type nor labels in the file, pairs as `<s> query </s> </s> document </s>`.
     */
    fun bert(): ByteArray = bytes(qwen3 = false)

    /** A causal Qwen3 reranker: [QWEN3_LABELS], scored with a softmax, and a rerank template. */
    fun qwen3(): ByteArray = bytes(qwen3 = true)

    private fun bytes(qwen3: Boolean): ByteArray {
        val kv = GgufKv()
        val arch = if (qwen3) "qwen3" else "bert"
        kv.str("general.architecture", arch)
        kv.str("general.name", "kggml-tiny-$arch-reranker")
        kv.u32("general.file_type", 0)
        kv.u32("$arch.context_length", CTX_TRAIN)
        kv.u32("$arch.embedding_length", EMBD)
        kv.u32("$arch.block_count", 1)
        kv.u32("$arch.feed_forward_length", FF)
        kv.u32("$arch.attention.head_count", HEADS)
        kv.u32("$arch.attention.head_count_kv", HEADS)
        if (qwen3) qwen3Kvs(kv) else bertKvs(kv)

        // Same order and xorshift stream as write_tiny_reranker_model(): offset + uniform [-scale, scale].
        val rng = XorShiftRng(0x3C6EF372)
        val tensors = ArrayList<GgufTensor>()
        fun tensor(name: String, ne0: Int, ne1: Int, scale: Float) {
            tensors += GgufTensor.of(name, ne0, ne1) { rng.next(scale) }
        }
        fun norm(name: String, size: Int = EMBD) {
            tensors += GgufTensor.of(name, size, 0) { 1f }
        }
        tensor("token_embd.weight", EMBD, TinyLlamaModel.VOCAB, 0.5f)
        if (qwen3) {
            norm("output_norm.weight")
            tensor("cls.output.weight", EMBD, QWEN3_LABELS.size, 0.5f)
            norm("blk.0.attn_norm.weight")
            norm("blk.0.attn_q_norm.weight", EMBD / HEADS)
            norm("blk.0.attn_k_norm.weight", EMBD / HEADS)
            norm("blk.0.ffn_norm.weight")
            tensor("blk.0.ffn_gate.weight", EMBD, FF, 0.5f)
        } else {
            tensor("position_embd.weight", EMBD, CTX_TRAIN, 0.25f)
            norm("token_embd_norm.weight")
            tensor("token_embd_norm.bias", EMBD, 0, 0.1f)
            tensor("cls.weight", EMBD, EMBD, 0.5f)
            tensor("cls.bias", EMBD, 0, 0.1f)
            tensor("cls.output.weight", EMBD, 0, 0.5f) // ggml drops the trailing dimension of 1
            tensor("cls.output.bias", 1, 0, 0.1f)
            norm("blk.0.attn_output_norm.weight")
            tensor("blk.0.attn_output_norm.bias", EMBD, 0, 0.1f)
            norm("blk.0.layer_output_norm.weight")
            tensor("blk.0.layer_output_norm.bias", EMBD, 0, 0.1f)
        }
        for (name in listOf("attn_q", "attn_k", "attn_v", "attn_output")) tensor("blk.0.$name.weight", EMBD, EMBD, 0.5f)
        tensor("blk.0.ffn_down.weight", FF, EMBD, 0.5f)
        tensor("blk.0.ffn_up.weight", EMBD, FF, 0.5f)
        return TinyLlamaModel.assembleGguf(kv, tensors)
    }

    private fun qwen3Kvs(kv: GgufKv) {
        kv.f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f)
        kv.u32("qwen3.rope.dimension_count", EMBD / HEADS)
        kv.f32("qwen3.rope.freq_base", 10000.0f)
        kv.u32("qwen3.vocab_size", TinyLlamaModel.VOCAB)
        kv.u32("qwen3.pooling_type", POOLING_RANK)
        kv.strings("qwen3.classifier.output_labels", QWEN3_LABELS)
        TinyLlamaModel.spmVocab(kv)
        kv.str("tokenizer.chat_template.rerank", "<s>q {query} d {document}</s>")
    }

    private fun bertKvs(kv: GgufKv) {
        kv.f32("bert.attention.layer_norm_epsilon", 1e-5f)
        kv.bool("bert.attention.causal", false)
        kv.u32("bert.vocab_size", TinyLlamaModel.VOCAB)
        kv.u32("tokenizer.ggml.token_type_count", 1)
        TinyLlamaModel.spmVocab(kv, pairSpecials = true)
    }
}
