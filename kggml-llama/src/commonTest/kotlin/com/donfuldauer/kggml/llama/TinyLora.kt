package com.donfuldauer.kggml.llama

/**
 * Synthetic LoRA adapter GGUFs for [TinyLlamaModel] (#296) — a byte-for-byte Kotlin port of `write_tiny_lora()` in
 * `kggml-llama/native/tests/tiny_model.cpp` (MIT, Kggml; documented in `NOTICE`; [VALID] SHA-256 asserted in `jvmTest`).
 *
 * A rank-4 "lora" adapter on `blk.0.attn_q` and `blk.0.attn_v` of the tiny model with `adapter.lora.alpha = 8` and
 * deterministic xorshift weights large enough to change its logits, ~2.5 KB. Generated at test time, never committed.
 */
internal object TinyLora {
    /** Which adapter [bytes] writes (the `TinyLora` variants of `tiny_model.hpp`). */
    enum class Variant {
        /** A valid adapter for the tiny model. */
        VALID,

        /** attn_q's A matrix is 16 wide instead of 32: llama.cpp's shape check rejects it. */
        WRONG_SHAPE,

        /** `general.architecture = "gpt2"`. */
        WRONG_ARCH,

        /** `general.type = "model"`. */
        NOT_ADAPTER,

        /** [VALID] plus `adapter.alora.invocation_tokens` (an activated LoRA). */
        ALORA,

        /** The first half of [VALID]'s bytes. */
        TRUNCATED,
    }

    const val ALPHA = 8f
    private const val RANK = 4
    private const val ALIGNMENT = 32

    // gguf_type
    private const val GGUF_UINT32 = 4
    private const val GGUF_FLOAT32 = 6
    private const val GGUF_STRING = 8
    private const val GGUF_ARRAY = 9

    /** The adapter file of [variant]. */
    fun bytes(variant: Variant = Variant.VALID): ByteArray {
        if (variant == Variant.TRUNCATED) return bytes(Variant.VALID).let { it.copyOf(it.size / 2) }
        val kv = GgufWriter()
        var kvCount = 0
        fun key(name: String, type: Int) {
            kv.str(name)
            kv.u32(type)
            kvCount++
        }
        fun str(name: String, value: String) {
            key(name, GGUF_STRING)
            kv.str(value)
        }
        str("general.architecture", if (variant == Variant.WRONG_ARCH) "gpt2" else "llama")
        str("general.type", if (variant == Variant.NOT_ADAPTER) "model" else "adapter")
        str("adapter.type", "lora")
        key("adapter.lora.alpha", GGUF_FLOAT32)
        kv.f32(ALPHA)
        if (variant == Variant.ALORA) {
            key("adapter.alora.invocation_tokens", GGUF_ARRAY)
            kv.u32(GGUF_UINT32)
            kv.u64(2)
            kv.u32(TinyLlamaModel.LETTER_BASE)
            kv.u32(TinyLlamaModel.LETTER_BASE + 1)
        }

        val rng = XorShiftRng(0x1F83D9AB)
        class Tensor(val name: String, val ne0: Int, val ne1: Int) {
            val data = FloatArray(ne0 * ne1) { rng.next(0.5f) }
        }
        val embd = TinyLlamaModel.EMBD
        val tensors = listOf(
            Tensor("blk.0.attn_q.weight.lora_a", if (variant == Variant.WRONG_SHAPE) embd / 2 else embd, RANK),
            Tensor("blk.0.attn_q.weight.lora_b", RANK, embd),
            Tensor("blk.0.attn_v.weight.lora_a", embd, RANK),
            Tensor("blk.0.attn_v.weight.lora_b", RANK, embd),
        )

        val out = GgufWriter()
        out.raw(byteArrayOf('G'.code.toByte(), 'G'.code.toByte(), 'U'.code.toByte(), 'F'.code.toByte()))
        out.u32(3)
        out.u64(tensors.size.toLong())
        out.u64(kvCount.toLong())
        out.raw(kv.toByteArray())
        var offset = 0L
        for (t in tensors) {
            out.str(t.name)
            out.u32(2)
            out.u64(t.ne0.toLong())
            out.u64(t.ne1.toLong())
            out.u32(0) // GGML_TYPE_F32
            out.u64(offset)
            offset += pad(t.data.size * 4L)
        }
        out.padTo(ALIGNMENT)
        for (t in tensors) {
            t.data.forEach(out::f32)
            out.padTo(ALIGNMENT)
        }
        return out.toByteArray()
    }

    private fun pad(n: Long): Long = (n + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT
}
