package com.donfuldauer.kggml.transcribe.fastconformer

import java.io.ByteArrayOutputStream

/**
 * Synthetic FastConformer (transcribe.cpp `parakeet` family) model for the add-on's tests: a Kotlin port of
 * `write_tiny_parakeet()` in `kggml-transcribe/native/tests/fixtures.cpp` (MIT, Kggml; documented in `NOTICE`), with
 * the same metadata, tensor names and shapes (keys, tensors and their xorshift32 weights in the same order).
 *
 * One 8-wide encoder layer, 8 mel bins, the real models' 80 ms encoder frame, an F32 GGUF of a few KB generated at test
 * time and never committed. [streaming] `false` is shaped like Parakeet TDT 0.6B v3 (offline TDT), `true` like
 * Nemotron 3.5 ASR streaming (cache-aware RNN-T with the chunk menu 1120 / 560 / 320 / 80 ms and a language prompt).
 * Its transcripts are meaningless.
 */
internal object TinyParakeetModel {
    private const val WIDTH = 8L
    private const val HEADS = 2L
    private const val FFN = 16L
    private const val CONV_KERNEL = 3L
    private const val CHANNELS = 4L
    private const val MELS = 8L
    private const val PRED_HIDDEN = 4L
    private const val JOINT_HIDDEN = 4L
    private const val PROMPTS = 3L
    private const val ALIGNMENT = 32

    private const val UINT32 = 4
    private const val INT32 = 5
    private const val FLOAT32 = 6
    private const val BOOL = 7
    private const val STRING = 8
    private const val ARRAY = 9

    private const val SPACE = "\u2581"

    /** The model file contents. */
    fun bytes(streaming: Boolean, variant: String = "kggml-test-fastconformer"): ByteArray {
        val tokens = listOf(
            "<unk>", "${SPACE}hello", "${SPACE}world", "${SPACE}kggml", "${SPACE}the", "${SPACE}a", "s", "ed", "ing", ".",
            "${SPACE}of", "${SPACE}to", "er", "ly", ",", "<blank>",
        )
        val kv = Kv()
        metadata(kv, streaming, variant, tokens)
        val tensors = tensors(streaming, tokens.size.toLong())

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

    @Suppress("LongMethod") // The keys in the order of the C++ writer.
    private fun metadata(kv: Kv, streaming: Boolean, variant: String, tokens: List<String>) {
        kv.str("general.architecture", "parakeet")
        kv.str("general.name", "kggml-transcribe-test-fastconformer")
        kv.str("stt.variant", variant)
        kv.bool("stt.capability.lang_detect", true)
        kv.bool("stt.capability.streaming", streaming)
        kv.strings("general.languages", if (streaming) listOf("en-US", "es-ES") else listOf("en", "de", "fr"))

        // Tokenizer: the token types mark <unk> unknown and <blank> control.
        kv.str("tokenizer.ggml.model", "bpe")
        kv.strings("tokenizer.ggml.tokens", tokens)
        kv.floats("tokenizer.ggml.scores", FloatArray(tokens.size) { -it.toFloat() })
        kv.ints(
            "tokenizer.ggml.token_type",
            IntArray(tokens.size) {
                if (it == 0) {
                    2
                } else if (it + 1 == tokens.size) {
                    3
                } else {
                    1
                }
            },
        )
        kv.u32("tokenizer.ggml.unknown_token_id", 0)
        kv.u32("tokenizer.ggml.blank_token_id", tokens.size - 1)

        val e = "stt.parakeet.encoder."
        kv.u32(e + "n_layers", 1)
        kv.u32(e + "d_model", WIDTH.toInt())
        kv.u32(e + "n_heads", HEADS.toInt())
        kv.u32(e + "d_ff", FFN.toInt())
        kv.u32(e + "conv_kernel", CONV_KERNEL.toInt())
        kv.u32(e + "subsampling_factor", 8)
        kv.u32(e + "subsampling_channels", CHANNELS.toInt())
        kv.u32(e + "pos_emb_max_len", 512)
        kv.bool(e + "use_bias", false)
        kv.bool(e + "xscaling", false)
        if (streaming) {
            kv.i32(e + "att_context_left", 56)
            kv.i32(e + "att_context_right", 13)
            kv.str(e + "att_context_style", "chunked_limited")
            kv.ints(e + "att_context_size_choices", intArrayOf(56, 13, 56, 6, 56, 3, 56, 0))
            kv.i32(e + "conv_context_left", (CONV_KERNEL - 1).toInt())
            kv.i32(e + "conv_context_right", 0)
            kv.str(e + "conv_norm_type", "layer_norm")
            kv.i32(e + "streaming.pre_encode_cache_size", 9)
            kv.i32(e + "streaming.drop_extra_pre_encoded", 2)
            kv.i32(e + "streaming.sampling_frames_first", 1)
        } else {
            kv.i32(e + "att_context_left", -1)
            kv.i32(e + "att_context_right", -1)
            kv.str(e + "att_context_style", "regular")
            kv.i32(e + "conv_context_left", ((CONV_KERNEL - 1) / 2).toInt())
            kv.i32(e + "conv_context_right", ((CONV_KERNEL - 1) / 2).toInt())
            kv.str(e + "conv_norm_type", "batch_norm")
        }

        // Decoder: RNN-T (streaming) or TDT with durations (offline).
        kv.str("stt.parakeet.head_kind", if (streaming) "rnnt" else "tdt")
        kv.u32("stt.parakeet.predictor.hidden", PRED_HIDDEN.toInt())
        kv.u32("stt.parakeet.predictor.n_layers", 1)
        kv.u32("stt.parakeet.predictor.vocab", tokens.size)
        kv.u32("stt.parakeet.joint.hidden", JOINT_HIDDEN.toInt())
        kv.u32("stt.parakeet.joint.num_extra_outputs", extraOutputs(streaming).toInt())
        kv.str("stt.parakeet.joint.activation", "relu")
        if (!streaming) {
            kv.ints("stt.parakeet.tdt.durations", intArrayOf(0, 1, 2))
            kv.u32("stt.parakeet.tdt.max_symbols", 4)
        }

        // Language prompt (Nemotron 3.5): a one-hot slot per locale, "auto" last.
        if (streaming) {
            kv.u32("stt.parakeet.prompt.num_prompts", PROMPTS.toInt())
            kv.u32("stt.parakeet.prompt.hidden", 4)
            kv.str("stt.parakeet.prompt.field", "target_lang")
            kv.str("stt.parakeet.prompt.activation", "relu")
            kv.strings("stt.parakeet.prompt.dictionary.locales", listOf("en-US", "en", "es-ES", "es", "auto"))
            kv.ints("stt.parakeet.prompt.dictionary.indices", intArrayOf(0, 0, 1, 1, 2))
            kv.u32("stt.parakeet.prompt.auto_id", 2)
        }

        // Log-mel front end with the real models' 10 ms hop (80 ms encoder frames); no dither, so runs are repeatable.
        kv.str("stt.frontend.type", "mel")
        kv.u32("stt.frontend.num_mels", MELS.toInt())
        kv.u32("stt.frontend.sample_rate", 16_000)
        kv.u32("stt.frontend.n_fft", 512)
        kv.u32("stt.frontend.win_length", 400)
        kv.u32("stt.frontend.hop_length", 160)
        kv.str("stt.frontend.window", "hann")
        kv.str("stt.frontend.normalize", if (streaming) "none" else "per_feature")
        kv.f32("stt.frontend.dither", 0.0f)
        kv.f32("stt.frontend.pre_emphasis", 0.97f)
        kv.f32("stt.frontend.f_min", 0.0f)
        kv.f32("stt.frontend.f_max", 8_000.0f)
    }

    private fun extraOutputs(streaming: Boolean): Long = if (streaming) 0L else 3L

    /** Mel bins left per channel by the three stride-2 pre-encode convolutions (causal padding when streaming). */
    private fun preEncodeBins(causal: Boolean): Long {
        val pad = if (causal) 3L else 2L
        var dim = MELS
        repeat(3) { dim = (dim + pad - 3) / 2 + 1 }
        return dim
    }

    private class Tensor(val name: String, val ne: LongArray, val data: FloatArray)

    @Suppress("LongMethod") // One line per tensor, in the order of the C++ writer.
    private fun tensors(streaming: Boolean, vocab: Long): List<Tensor> {
        val random = Random(0x2545F491)
        val out = ArrayList<Tensor>()
        fun tensor(name: String, vararg ne: Long, scale: Float, fill: Float = 1.0f) {
            val count = ne.fold(1L) { a, b -> a * b }.toInt()
            out += Tensor(name, ne, FloatArray(count) { if (scale == 0.0f) fill else random.next(scale) })
        }
        for (conv in listOf("0", "2", "5")) {
            tensor("enc.pre_encode.conv.$conv.weight", 3, 3, 1, CHANNELS, scale = 0.3f)
            tensor("enc.pre_encode.conv.$conv.bias", CHANNELS, scale = 0.05f)
        }
        for (conv in listOf("3", "6")) {
            tensor("enc.pre_encode.conv.$conv.weight", 1, 1, CHANNELS, CHANNELS, scale = 0.3f)
            tensor("enc.pre_encode.conv.$conv.bias", CHANNELS, scale = 0.05f)
        }
        tensor("enc.pre_encode.out.weight", CHANNELS * preEncodeBins(streaming), WIDTH, scale = 0.3f)
        tensor("enc.pre_encode.out.bias", WIDTH, scale = 0.05f)
        val b = "enc.blocks.0."
        for (norm in listOf("norm_ff1", "norm_attn", "norm_conv", "norm_ff2", "norm_out")) {
            tensor("$b$norm.weight", WIDTH, scale = 0.0f)
            tensor("$b$norm.bias", WIDTH, scale = 0.0f, fill = 0.0f)
        }
        for (ff in listOf("ff1", "ff2")) {
            tensor("$b$ff.linear1.weight", WIDTH, FFN, scale = 0.3f)
            tensor("$b$ff.linear2.weight", FFN, WIDTH, scale = 0.3f)
        }
        for (proj in listOf("linear_q", "linear_k", "linear_v", "linear_out", "linear_pos")) {
            tensor("${b}attn.$proj.weight", WIDTH, WIDTH, scale = 0.3f)
        }
        tensor("${b}attn.pos_bias_u", WIDTH / HEADS, HEADS, scale = 0.1f)
        tensor("${b}attn.pos_bias_v", WIDTH / HEADS, HEADS, scale = 0.1f)
        tensor("${b}conv.pointwise1.weight", 1, WIDTH, 2 * WIDTH, scale = 0.3f)
        tensor("${b}conv.depthwise.weight", CONV_KERNEL, 1, WIDTH, scale = 0.3f)
        tensor("${b}conv.pointwise2.weight", 1, WIDTH, WIDTH, scale = 0.3f)
        tensor("${b}conv.bn.weight", WIDTH, scale = 0.0f)
        tensor("${b}conv.bn.bias", WIDTH, scale = 0.0f, fill = 0.0f)
        if (!streaming) {
            tensor("${b}conv.bn.running_mean", WIDTH, scale = 0.0f, fill = 0.0f)
            tensor("${b}conv.bn.running_var", WIDTH, scale = 0.0f)
        }
        tensor("pred.embed.weight", PRED_HIDDEN, vocab, scale = 0.5f)
        tensor("pred.lstm.0.Wx", PRED_HIDDEN, 4 * PRED_HIDDEN, scale = 0.3f)
        tensor("pred.lstm.0.Wh", PRED_HIDDEN, 4 * PRED_HIDDEN, scale = 0.3f)
        tensor("pred.lstm.0.bias", 4 * PRED_HIDDEN, scale = 0.05f)
        tensor("joint.enc.weight", WIDTH, JOINT_HIDDEN, scale = 0.5f)
        tensor("joint.enc.bias", JOINT_HIDDEN, scale = 0.1f)
        tensor("joint.pred.weight", PRED_HIDDEN, JOINT_HIDDEN, scale = 0.5f)
        tensor("joint.pred.bias", JOINT_HIDDEN, scale = 0.1f)
        tensor("joint.out.weight", JOINT_HIDDEN, vocab + extraOutputs(streaming), scale = 0.8f)
        tensor("joint.out.bias", vocab + extraOutputs(streaming), scale = 0.2f)
        if (streaming) {
            tensor("prompt.mlp.0.weight", WIDTH + PROMPTS, 4, scale = 0.3f)
            tensor("prompt.mlp.0.bias", 4, scale = 0.05f)
            tensor("prompt.mlp.2.weight", 4, WIDTH, scale = 0.3f)
            tensor("prompt.mlp.2.bias", WIDTH, scale = 0.05f)
        }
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

        fun i32(key: String, value: Int) {
            key(key, INT32)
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

        fun floats(key: String, values: FloatArray) {
            key(key, ARRAY)
            out.u32(FLOAT32)
            out.u64(values.size.toLong())
            values.forEach { out.u32(it.toRawBits()) }
        }

        fun bytes(): ByteArray = out.toByteArray()
    }

    /** Little-endian GGUF byte writer. */
    private class Writer {
        private val buf = ByteArrayOutputStream()

        fun u8(v: Int) = buf.write(v)

        fun u32(v: Int) {
            for (i in 0 until 4) buf.write(v ushr (8 * i))
        }

        fun u64(v: Long) {
            for (i in 0 until 8) buf.write((v ushr (8 * i)).toInt())
        }

        fun raw(bytes: ByteArray) = buf.write(bytes, 0, bytes.size)

        fun str(s: String) {
            val bytes = s.encodeToByteArray()
            u64(bytes.size.toLong())
            raw(bytes)
        }

        fun padTo(alignment: Int) {
            while (buf.size() % alignment != 0) u8(0)
        }

        fun toByteArray(): ByteArray = buf.toByteArray()
    }
}
