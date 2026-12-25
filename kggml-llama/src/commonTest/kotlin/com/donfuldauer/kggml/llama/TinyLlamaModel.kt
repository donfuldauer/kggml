package com.donfuldauer.kggml.llama

/**
 * Synthetic llama-architecture GGUF for integration tests — a byte-for-byte Kotlin port of
 * `kggml-llama/native/tests/tiny_model.cpp` (MIT, Kggml; documented in `NOTICE`).
 *
 * A real llama.cpp "llama" model (RMSNorm, RoPE, SwiGLU) with a 32-wide state, one block, deterministic
 * pseudo-random F32 weights and a 288-token SentencePiece vocabulary: `<unk>`, `<s>`, `</s>`, the 256 byte-fallback
 * tokens, `▁`, `a`..`z`, `▁ab` and `▁z`. ~100 KB, generated at test time, never committed. Its output is
 * meaningless; tests use it to drive the real llama.cpp load / decode / sampling / state paths.
 *
 * `bytes(CHAT_TEMPLATE)` is the tiny chat model of `tiny_chat_model_path()`: the same file plus a
 * `tokenizer.chat_template` KV appended last. `bytes(heads = 1)` is the head-32 variant of `tiny_head32_model_path()`
 * (one 32-wide attention head, for quantized KV caches, #295): the same tensors with other head counts.
 * `bytes(variant = ...)` are the draft-model variants of `tiny_variant_model_path()` (speculative decoding, #299).
 */
internal object TinyLlamaModel {
    const val VOCAB = 288
    const val EMBD = 32
    const val CTX_TRAIN = 512
    const val BOS = 1
    const val EOS = 2
    const val BYTE_BASE = 3
    const val SPACE = 259
    const val LETTER_BASE = 260
    const val SPACE_AB = 286
    const val SPACE_Z = 287

    /**
     * The tiny chat model's `tokenizer.chat_template` (`kTinyChatTemplate` in `tiny_model.hpp`): the BOS text,
     * `"<role> <content></s>"` per message and `"assistant "` as the generation prompt.
     */
    const val CHAT_TEMPLATE: String =
        "{{ bos_token }}{% for m in messages %}{{ m['role'] }} {{ m['content'] }}</s>{% endfor %}" +
            "{% if add_generation_prompt %}assistant {% endif %}"

    /** Draft-model variants of the tiny model (`TinyVariant` in `tiny_model.hpp`, #299). */
    enum class Variant {
        /** The plain model. */
        BASE,

        /** The plain model with noise added to its feed-forward weights: a related draft, partly accepted. */
        ALT_WEIGHTS,

        /** Token 260 spelled `"A"` instead of `"a"`: the vocabulary check rejects it as a draft. */
        INCOMPATIBLE_VOCAB,
    }

    /** The xorshift seed and scale of [Variant.ALT_WEIGHTS]'s feed-forward noise (`kTinyAltSeed`, `kTinyAltScale`). */
    private const val ALT_SEED = 0x85EBCA6B.toInt()
    private const val ALT_SCALE = 0.25f

    /** Attention heads of the plain model (16 wide); `bytes(heads = 1)` is the head-32 variant. */
    const val HEADS = 2
    private const val FF = 64
    private const val ALIGNMENT = 32

    // gguf_type
    const val GGUF_UINT32 = 4
    const val GGUF_INT32 = 5
    const val GGUF_FLOAT32 = 6
    const val GGUF_BOOL = 7
    const val GGUF_STRING = 8
    const val GGUF_ARRAY = 9

    // llama_token_type
    private const val TYPE_NORMAL = 1
    private const val TYPE_UNKNOWN = 2
    private const val TYPE_CONTROL = 3
    private const val TYPE_BYTE = 6

    /**
     * The model file contents; with [chatTemplate] plus a `tokenizer.chat_template` KV appended after every other KV,
     * with [heads] attention heads (and as many KV heads) of `EMBD / heads` values each.
     */
    fun bytes(chatTemplate: String? = null, heads: Int = HEADS, variant: Variant = Variant.BASE): ByteArray {
        val headsKv = heads
        val kv = GgufKv()
        kv.str("general.architecture", "llama")
        kv.str("general.name", "kggml-tiny-llama")
        kv.u32("general.file_type", 0)
        kv.u32("llama.context_length", CTX_TRAIN)
        kv.u32("llama.embedding_length", EMBD)
        kv.u32("llama.block_count", 1)
        kv.u32("llama.feed_forward_length", FF)
        kv.u32("llama.attention.head_count", heads)
        kv.u32("llama.attention.head_count_kv", headsKv)
        kv.f32("llama.attention.layer_norm_rms_epsilon", 1e-5f)
        kv.u32("llama.rope.dimension_count", EMBD / heads)
        kv.f32("llama.rope.freq_base", 10000.0f)
        kv.u32("llama.vocab_size", VOCAB)
        spmVocab(kv, incompatible = variant == Variant.INCOMPATIBLE_VOCAB)
        if (chatTemplate != null) kv.str("tokenizer.chat_template", chatTemplate)

        // Tensors (F32), created in the same order (and drawing from the same xorshift stream) as tiny_model.cpp.
        val nEmbdKv = EMBD / heads * headsKv
        val rng = XorShiftRng(0x9E3779B9.toInt())
        val alt = XorShiftRng(ALT_SEED)
        val tensors = ArrayList<GgufTensor>()
        fun tensor(name: String, ne0: Int, ne1: Int, norm: Boolean) {
            val perturbed = variant == Variant.ALT_WEIGHTS && name.startsWith("blk.0.ffn_")
            tensors += GgufTensor.of(name, ne0, ne1) {
                val value = if (norm) 1f else rng.next(0.5f)
                if (perturbed) value + alt.next(ALT_SCALE) else value
            }
        }
        tensor("token_embd.weight", EMBD, VOCAB, false)
        tensor("output_norm.weight", EMBD, 0, true)
        tensor("output.weight", EMBD, VOCAB, false)
        tensor("blk.0.attn_norm.weight", EMBD, 0, true)
        tensor("blk.0.attn_q.weight", EMBD, EMBD, false)
        tensor("blk.0.attn_k.weight", EMBD, nEmbdKv, false)
        tensor("blk.0.attn_v.weight", EMBD, nEmbdKv, false)
        tensor("blk.0.attn_output.weight", EMBD, EMBD, false)
        tensor("blk.0.ffn_norm.weight", EMBD, 0, true)
        tensor("blk.0.ffn_gate.weight", EMBD, FF, false)
        tensor("blk.0.ffn_down.weight", FF, EMBD, false)
        tensor("blk.0.ffn_up.weight", EMBD, FF, false)
        return assembleGguf(kv, tensors)
    }

    /**
     * The tiny SentencePiece vocabulary with byte fallback ([VOCAB] tokens) and its special token KVs, in this order.
     * With [pairSpecials] it separates sentence pairs the way BERT-style vocabularies do (EOS and SEP added).
     */
    fun spmVocab(kv: GgufKv, incompatible: Boolean = false, pairSpecials: Boolean = false) {
        val tokens = ArrayList<String>()
        val scores = ArrayList<Float>()
        val types = ArrayList<Int>()
        fun add(piece: String, score: Float, type: Int) {
            tokens += piece
            scores += score
            types += type
        }
        add("<unk>", 0f, TYPE_UNKNOWN)
        add("<s>", 0f, TYPE_CONTROL)
        add("</s>", 0f, TYPE_CONTROL)
        for (b in 0 until 256) add("<0x" + b.toString(16).uppercase().padStart(2, '0') + ">", 0f, TYPE_BYTE)
        add("▁", -1f, TYPE_NORMAL)
        for (c in 'a'..'z') add(if (incompatible && c == 'a') "A" else c.toString(), -2f, TYPE_NORMAL)
        add("▁ab", -0.5f, TYPE_NORMAL)
        add("▁z", -0.5f, TYPE_NORMAL)
        check(tokens.size == VOCAB)

        kv.str("tokenizer.ggml.model", "llama")
        kv.key("tokenizer.ggml.tokens", GGUF_ARRAY)
        kv.out.u32(GGUF_STRING)
        kv.out.u64(tokens.size.toLong())
        tokens.forEach(kv.out::str)
        kv.key("tokenizer.ggml.scores", GGUF_ARRAY)
        kv.out.u32(GGUF_FLOAT32)
        kv.out.u64(scores.size.toLong())
        scores.forEach(kv.out::f32)
        kv.key("tokenizer.ggml.token_type", GGUF_ARRAY)
        kv.out.u32(GGUF_INT32)
        kv.out.u64(types.size.toLong())
        types.forEach(kv.out::u32)
        kv.u32("tokenizer.ggml.unknown_token_id", 0)
        kv.u32("tokenizer.ggml.bos_token_id", BOS)
        kv.u32("tokenizer.ggml.eos_token_id", EOS)
        kv.bool("tokenizer.ggml.add_bos_token", true)
        kv.bool("tokenizer.ggml.add_eos_token", pairSpecials)
        if (pairSpecials) {
            kv.u32("tokenizer.ggml.seperator_token_id", EOS) // sic, the key's spelling
            kv.bool("tokenizer.ggml.add_sep_token", true)
        }
    }

    /** A GGUF v3 file of [kv] and the [tensors], each tensor's data padded to the 32-byte alignment. */
    fun assembleGguf(kv: GgufKv, tensors: List<GgufTensor>): ByteArray {
        val out = GgufWriter()
        out.raw(byteArrayOf('G'.code.toByte(), 'G'.code.toByte(), 'U'.code.toByte(), 'F'.code.toByte()))
        out.u32(3)
        out.u64(tensors.size.toLong())
        out.u64(kv.count.toLong())
        out.raw(kv.out.toByteArray())
        var offset = 0L
        for (t in tensors) {
            out.str(t.name)
            out.u32(t.ne.size)
            t.ne.forEach(out::u64)
            out.u32(if (t.half == null) 0 else 1) // GGML_TYPE_F32, GGML_TYPE_F16
            out.u64(offset)
            offset += pad(t.half?.size?.toLong() ?: (t.data.size * 4L))
        }
        out.padTo(ALIGNMENT)
        for (t in tensors) {
            t.half?.let(out::raw) ?: t.data.forEach(out::f32)
            out.padTo(ALIGNMENT)
        }
        return out.toByteArray()
    }

    private fun pad(n: Long): Long = (n + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT
}

/** One tensor of a synthetic GGUF: [ne] in ggml order (`ne0` is the input dimension), F32 [data] or the F16 bytes [half]. */
internal class GgufTensor(val name: String, val ne: LongArray, val data: FloatArray, val half: ByteArray? = null) {
    companion object {
        /** A 1-D tensor of [ne0] values if [ne1] is `0`, else `ne0 x ne1`, filled by [value] in order. */
        fun of(name: String, ne0: Int, ne1: Int, value: () -> Float): GgufTensor {
            val ne = if (ne1 > 0) longArrayOf(ne0.toLong(), ne1.toLong()) else longArrayOf(ne0.toLong())
            return GgufTensor(name, ne, FloatArray(if (ne1 > 0) ne0 * ne1 else ne0) { value() })
        }
    }
}

/** The KV section of a synthetic GGUF, counting its entries. */
internal class GgufKv {
    val out = GgufWriter()
    var count = 0
        private set

    fun key(name: String, type: Int) {
        out.str(name)
        out.u32(type)
        count++
    }

    fun str(name: String, value: String) {
        key(name, TinyLlamaModel.GGUF_STRING)
        out.str(value)
    }

    fun u32(name: String, value: Int) {
        key(name, TinyLlamaModel.GGUF_UINT32)
        out.u32(value)
    }

    fun strings(name: String, values: List<String>) {
        key(name, TinyLlamaModel.GGUF_ARRAY)
        out.u32(TinyLlamaModel.GGUF_STRING)
        out.u64(values.size.toLong())
        values.forEach(out::str)
    }

    fun f32(name: String, value: Float) {
        key(name, TinyLlamaModel.GGUF_FLOAT32)
        out.f32(value)
    }

    fun bool(name: String, value: Boolean) {
        key(name, TinyLlamaModel.GGUF_BOOL)
        out.u8(if (value) 1 else 0)
    }
}

/** Deterministic xorshift32 weights in [-scale, scale] (same stream as tiny_model.cpp). */
internal class XorShiftRng(private var s: Int) {
    fun next(scale: Float): Float {
        s = s xor (s shl 13)
        s = s xor (s ushr 17)
        s = s xor (s shl 5)
        return ((s and 0xFFFFFF).toFloat() / 0xFFFFFF.toFloat() * 2.0f - 1.0f) * scale
    }
}

/** Little-endian GGUF byte writer shared by the synthetic fixtures. */
internal class GgufWriter {
    private var buf = ByteArray(1 shl 16)
    var size = 0
        private set

    private fun ensure(n: Int) {
        if (size + n > buf.size) buf = buf.copyOf(maxOf(buf.size * 2, size + n))
    }

    fun u8(v: Int) {
        ensure(1)
        buf[size++] = v.toByte()
    }

    fun u32(v: Int) {
        ensure(4)
        for (i in 0 until 4) buf[size++] = (v ushr (8 * i)).toByte()
    }

    fun u64(v: Long) {
        ensure(8)
        for (i in 0 until 8) buf[size++] = (v ushr (8 * i)).toByte()
    }

    fun f32(v: Float) = u32(v.toRawBits())

    fun raw(bytes: ByteArray) {
        ensure(bytes.size)
        bytes.copyInto(buf, size)
        size += bytes.size
    }

    fun str(s: String) {
        val bytes = s.encodeToByteArray()
        u64(bytes.size.toLong())
        raw(bytes)
    }

    fun padTo(alignment: Int) {
        while (size % alignment != 0) u8(0)
    }

    fun toByteArray(): ByteArray = buf.copyOf(size)
}
