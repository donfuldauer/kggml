package com.donfuldauer.kggml.transcribe

/**
 * Synthetic Moonshine streaming model for integration tests — a byte-for-byte Kotlin port of `write_tiny_moonshine()`
 * in `kggml-transcribe/native/tests/fixtures.cpp` (MIT, Kggml; documented in `NOTICE`).
 *
 * One 8-wide encoder and decoder layer with deterministic xorshift32 weights, a byte-level BPE vocabulary of 264
 * tokens, stored as an F32 GGUF of about 50 KB, generated at test time and never committed. Its transcripts are
 * meaningless; tests use it to drive the real transcribe.cpp load, run and streaming paths.
 */
internal object TinyMoonshineModel {
    private const val ENC_WIDTH = 8L
    private const val ENC_HEADS = 2L
    private const val ENC_FFN = 16L
    private const val DEC_WIDTH = 8L
    private const val DEC_HEADS = 2L
    private const val DEC_FFN = 16L
    private const val FRAME_LEN = 80L
    private const val MAX_POSITIONS = 256L
    private const val ALIGNMENT = 32

    private const val UINT32 = 4
    private const val INT32 = 5
    private const val FLOAT32 = 6
    private const val BOOL = 7
    private const val STRING = 8
    private const val ARRAY = 9

    private const val CONTROL_TOKENS = 3
    private const val BYTE_TOKENS = 256
    private const val TOKEN_NORMAL = 1
    private const val TOKEN_CONTROL = 3
    private const val TOKEN_BYTE = 6

    /** The model file contents; [architecture] other than `moonshine_streaming` names a family this build lacks. */
    fun bytes(architecture: String = "moonshine_streaming"): ByteArray {
        val tokens = vocabulary()
        val kv = Kv()
        general(kv, architecture)
        tokenizer(kv, tokens)
        hparams(kv, tokens.size)
        val tensors = tensors(tokens.size.toLong())

        val out = Writer()
        out.raw("GGUF".encodeToByteArray())
        out.u32(3)
        out.u64(tensors.size.toLong())
        out.u64(kv.count.toLong())
        out.raw(kv.bytes())
        var offset = 0L
        for (t in tensors) {
            out.str(t.name)
            out.u32(t.ne.size)
            t.ne.forEach(out::u64)
            out.u32(0) // GGML_TYPE_F32
            out.u64(offset)
            offset += (t.data.size * 4L + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT
        }
        out.padTo(ALIGNMENT)
        for (t in tensors) {
            t.data.forEach { out.u32(it.toRawBits()) }
            out.padTo(ALIGNMENT)
        }
        return out.toByteArray()
    }

    private fun vocabulary(): List<String> = buildList {
        add("<unk>")
        add("<s>")
        add("</s>")
        for (b in 0 until 256) add("<0x${b.toString(16).uppercase().padStart(2, '0')}>")
        for (word in listOf("hello", "world", "kggml", "a")) add("\u2581$word")
        add("s")
    }

    private fun general(kv: Kv, architecture: String) {
        kv.str("general.architecture", architecture)
        kv.str("general.name", "kggml-transcribe-test-model")
        kv.str("stt.variant", "kggml-test-tiny")
        kv.strings("general.languages", listOf("en"))
        kv.bool("stt.capability.lang_detect", false)
        kv.bool("stt.capability.translate", false)
        kv.bool("stt.capability.timestamps", false)
        kv.bool("stt.capability.streaming", true)
        kv.str("stt.frontend.type", "raw")
        kv.u32("stt.frontend.sample_rate", 16_000)
    }

    private fun tokenizer(kv: Kv, tokens: List<String>) {
        kv.str("tokenizer.ggml.model", "bpe")
        kv.str("tokenizer.ggml.pre", "default")
        kv.strings("tokenizer.ggml.tokens", tokens)
        kv.ints("tokenizer.ggml.token_type", IntArray(tokens.size, ::tokenType))
        kv.strings("tokenizer.ggml.merges", listOf("\u2581 a"))
        kv.u32("tokenizer.ggml.unknown_token_id", 0)
        kv.u32("tokenizer.ggml.bos_token_id", 1)
        kv.u32("tokenizer.ggml.eos_token_id", 2)
        kv.u32("tokenizer.ggml.padding_token_id", 0)
    }

    /** Control, byte and normal tokens of [vocabulary]. */
    private fun tokenType(index: Int): Int = when {
        index < CONTROL_TOKENS -> TOKEN_CONTROL
        index < CONTROL_TOKENS + BYTE_TOKENS -> TOKEN_BYTE
        else -> TOKEN_NORMAL
    }

    private fun hparams(kv: Kv, vocabSize: Int) {
        val p = "stt.moonshine_streaming."
        kv.u32(p + "encoder.n_layers", 1)
        kv.u32(p + "encoder.d_model", ENC_WIDTH.toInt())
        kv.u32(p + "encoder.n_heads", ENC_HEADS.toInt())
        kv.u32(p + "encoder.n_kv_heads", ENC_HEADS.toInt())
        kv.u32(p + "encoder.head_dim", (ENC_WIDTH / ENC_HEADS).toInt())
        kv.u32(p + "encoder.ffn_dim", ENC_FFN.toInt())
        kv.str(p + "encoder.activation", "gelu")
        kv.f32(p + "encoder.frame_ms", 5.0f)
        kv.u32(p + "encoder.frame_len", FRAME_LEN.toInt())
        kv.ints(p + "encoder.sliding_windows", intArrayOf(16, 4))
        kv.u32(p + "decoder.n_layers", 1)
        kv.u32(p + "decoder.d_model", DEC_WIDTH.toInt())
        kv.u32(p + "decoder.n_heads", DEC_HEADS.toInt())
        kv.u32(p + "decoder.n_kv_heads", DEC_HEADS.toInt())
        kv.u32(p + "decoder.head_dim", (DEC_WIDTH / DEC_HEADS).toInt())
        kv.u32(p + "decoder.ffn_dim", DEC_FFN.toInt())
        kv.str(p + "decoder.activation", "silu")
        kv.u32(p + "decoder.vocab_size", vocabSize)
        kv.u32(p + "decoder.max_position_embeddings", MAX_POSITIONS.toInt())
        kv.bool(p + "decoder.tie_word_embeddings", false)
        kv.f32(p + "partial_rotary_factor", 0.8f)
        kv.f32(p + "rope_theta", 10_000.0f)
        kv.bool(p + "attention_bias", false)
        kv.u32(p + "encoder_hidden_size", ENC_WIDTH.toInt())
        kv.bool(p + "adapter_has_proj", false)
        kv.u32(p + "decoder_start_token_id", 1)
        kv.u32(p + "bos_token_id", 1)
        kv.u32(p + "eos_token_id", 2)
        kv.u32(p + "pad_token_id", 0)
    }

    private class Tensor(val name: String, val ne: LongArray, val data: FloatArray)

    @Suppress("LongMethod") // One line per tensor, in the order of the C++ writer.
    private fun tensors(vocab: Long): List<Tensor> {
        val random = Random(0x2545F491)
        val out = ArrayList<Tensor>()
        fun tensor(name: String, vararg ne: Long, scale: Float, fill: Float = 1.0f) {
            val count = ne.fold(1L) { a, b -> a * b }.toInt()
            out += Tensor(name, ne, FloatArray(count) { if (scale == 0.0f) fill else random.next(scale) })
        }
        tensor("enc.embedder.comp.log_k", 1, scale = 0.0f, fill = 0.0f)
        tensor("enc.embedder.linear.weight", FRAME_LEN, ENC_WIDTH, scale = 0.2f)
        tensor("enc.embedder.conv1.weight", 5, ENC_WIDTH, 2 * ENC_WIDTH, scale = 0.2f)
        tensor("enc.embedder.conv1.bias", 2 * ENC_WIDTH, scale = 0.05f)
        tensor("enc.embedder.conv2.weight", 5, 2 * ENC_WIDTH, ENC_WIDTH, scale = 0.2f)
        tensor("enc.embedder.conv2.bias", ENC_WIDTH, scale = 0.05f)
        tensor("enc.final_norm.weight", ENC_WIDTH, scale = 0.0f)
        tensor("enc.blocks.0.norm_attn.weight", ENC_WIDTH, scale = 0.0f)
        for (proj in listOf("q", "k", "v")) tensor("enc.blocks.0.attn.$proj.weight", ENC_WIDTH, ENC_WIDTH, scale = 0.3f)
        tensor("enc.blocks.0.attn.out.weight", ENC_WIDTH, ENC_WIDTH, scale = 0.3f)
        tensor("enc.blocks.0.norm_ffn.weight", ENC_WIDTH, scale = 0.0f)
        tensor("enc.blocks.0.ffn.fc1.weight", ENC_WIDTH, ENC_FFN, scale = 0.3f)
        tensor("enc.blocks.0.ffn.fc1.bias", ENC_FFN, scale = 0.05f)
        tensor("enc.blocks.0.ffn.fc2.weight", ENC_FFN, ENC_WIDTH, scale = 0.3f)
        tensor("enc.blocks.0.ffn.fc2.bias", ENC_WIDTH, scale = 0.05f)
        tensor("adapter.pos_emb.weight", ENC_WIDTH, MAX_POSITIONS, scale = 0.1f)
        tensor("dec.token_embd.weight", DEC_WIDTH, vocab, scale = 0.5f)
        tensor("dec.final_norm.weight", DEC_WIDTH, scale = 0.0f)
        tensor("dec.lm_head.weight", DEC_WIDTH, vocab, scale = 0.5f)
        tensor("dec.blocks.0.norm_self.weight", DEC_WIDTH, scale = 0.0f)
        tensor("dec.blocks.0.norm_cross.weight", DEC_WIDTH, scale = 0.0f)
        tensor("dec.blocks.0.norm_ffn.weight", DEC_WIDTH, scale = 0.0f)
        for (attn in listOf("self_attn", "cross_attn")) {
            for (proj in listOf("q", "k", "v", "out")) {
                tensor("dec.blocks.0.$attn.$proj.weight", DEC_WIDTH, DEC_WIDTH, scale = 0.3f)
            }
        }
        tensor("dec.blocks.0.ffn.fc1.weight", DEC_WIDTH, 2 * DEC_FFN, scale = 0.3f)
        tensor("dec.blocks.0.ffn.fc1.bias", 2 * DEC_FFN, scale = 0.05f)
        tensor("dec.blocks.0.ffn.fc2.weight", DEC_FFN, DEC_WIDTH, scale = 0.3f)
        tensor("dec.blocks.0.ffn.fc2.bias", DEC_WIDTH, scale = 0.05f)
        return out
    }

    /** xorshift32 in [-scale, scale], as `Random` in fixtures.cpp. */
    private class Random(private var state: Int) {
        fun next(scale: Float): Float {
            state = state xor (state shl 13)
            state = state xor (state ushr 17)
            state = state xor (state shl 5)
            return ((state and 0xFFFF).toFloat() / 65_535.0f * 2.0f - 1.0f) * scale
        }
    }

    /** The key-value section, in insertion order (as `gguf_set_*` appends new keys). */
    private class Kv {
        private val out = Writer()
        var count = 0
            private set

        private fun key(key: String, type: Int) {
            out.str(key)
            out.u32(type)
            count++
        }

        fun u32(key: String, value: Int) {
            key(key, UINT32)
            out.u32(value)
        }

        fun f32(key: String, value: Float) {
            key(key, FLOAT32)
            out.u32(value.toRawBits())
        }

        fun bool(key: String, value: Boolean) {
            key(key, BOOL)
            out.u8(if (value) 1 else 0)
        }

        fun str(key: String, value: String) {
            key(key, STRING)
            out.str(value)
        }

        fun strings(key: String, values: List<String>) {
            key(key, ARRAY)
            out.u32(STRING)
            out.u64(values.size.toLong())
            values.forEach(out::str)
        }

        fun ints(key: String, values: IntArray) {
            key(key, ARRAY)
            out.u32(INT32)
            out.u64(values.size.toLong())
            values.forEach(out::u32)
        }

        fun bytes(): ByteArray = out.toByteArray()
    }

    /** Little-endian GGUF byte writer. */
    private class Writer {
        private var buf = ByteArray(1 shl 16)
        private var size = 0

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
}
