package com.donfuldauer.kggml.llama

/**
 * Synthetic recurrent GGUF (llama.cpp's "mamba" architecture) for the tests of recurrent memories (#388), the Kotlin
 * port of `tiny_mamba_model_path()` in `kggml-llama/native/tests/tiny_model.cpp` (MIT, Kggml; documented in `NOTICE`).
 *
 * One Mamba block with a 32-wide state (inner size 64, conv kernel 4, SSM state 8, time-step rank 4), deterministic
 * pseudo-random F32 weights and the vocabulary of [TinyLlamaModel]; 116352 bytes, generated at test time, never
 * committed (SHA-256 asserted in `jvmTest`). Its memory is llama.cpp's `llama_memory_recurrent`, which keeps one state
 * per sequence rather than one per position, so it cannot remove the end of a sequence or shift. Its output is
 * meaningless.
 */
internal object TinyMambaModel {
    const val EMBD = 32
    private const val INNER = 2 * EMBD // llama.cpp supports only an expansion factor of 2
    private const val CONV = 4
    private const val STATE = 8
    private const val DT_RANK = 4

    /** The model file contents. */
    fun bytes(): ByteArray {
        val kv = GgufKv()
        kv.str("general.architecture", "mamba")
        kv.str("general.name", "kggml-tiny-mamba")
        kv.u32("general.file_type", 0)
        kv.u32("mamba.context_length", TinyLlamaModel.CTX_TRAIN)
        kv.u32("mamba.embedding_length", EMBD)
        kv.u32("mamba.block_count", 1)
        kv.u32("mamba.ssm.conv_kernel", CONV)
        kv.u32("mamba.ssm.inner_size", INNER)
        kv.u32("mamba.ssm.state_size", STATE)
        kv.u32("mamba.ssm.time_step_rank", DT_RANK)
        kv.f32("mamba.attention.layer_norm_rms_epsilon", 1e-5f)
        kv.u32("mamba.vocab_size", TinyLlamaModel.VOCAB)
        TinyLlamaModel.spmVocab(kv)

        // Same order and xorshift stream as write_tiny_mamba_model() in tiny_model.cpp: offset + uniform [-scale, scale].
        val rng = XorShiftRng(0x6A09E667)
        val tensors = ArrayList<GgufTensor>()
        fun tensor(name: String, ne0: Int, ne1: Int, scale: Float, offset: Float) {
            tensors += GgufTensor.of(name, ne0, ne1) { offset + if (scale != 0f) rng.next(scale) else 0f }
        }
        tensor("token_embd.weight", EMBD, TinyLlamaModel.VOCAB, 0.5f, 0f)
        tensor("output_norm.weight", EMBD, 0, 0f, 1f)
        tensor("output.weight", EMBD, TinyLlamaModel.VOCAB, 0.5f, 0f)
        tensor("blk.0.attn_norm.weight", EMBD, 0, 0f, 1f)
        tensor("blk.0.ssm_in.weight", EMBD, 2 * INNER, 0.25f, 0f)
        tensor("blk.0.ssm_conv1d.weight", CONV, INNER, 0.25f, 0f)
        tensor("blk.0.ssm_conv1d.bias", INNER, 0, 0.1f, 0f)
        tensor("blk.0.ssm_x.weight", INNER, DT_RANK + 2 * STATE, 0.25f, 0f)
        tensor("blk.0.ssm_dt.weight", DT_RANK, INNER, 0.25f, 0f)
        tensor("blk.0.ssm_dt.bias", INNER, 0, 0.1f, 0f)
        tensor("blk.0.ssm_a", STATE, INNER, 0.5f, -1f) // A = -exp(A_log): negative, as converted models store it
        tensor("blk.0.ssm_d", INNER, 0, 0f, 1f)
        tensor("blk.0.ssm_out.weight", INNER, EMBD, 0.25f, 0f)
        return TinyLlamaModel.assembleGguf(kv, tensors)
    }
}
