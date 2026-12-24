package com.donfuldauer.kggml.llama

/**
 * The tiny Kokoro and Pocket TTS models of the speech tests (#414): a byte-for-byte Kotlin port of
 * `kggml-llama/native/tests/tiny_tts_model.cpp` (MIT, Kggml; documented in `NOTICE`), which explains the shapes.
 * Generated at test time, never committed. Their audio is noise of an exact length.
 */
internal object TinySpeechModels {
    const val SAMPLE_RATE = 24_000
    val KOKORO_VOICES = listOf("af_tiny", "am_tiny")
    val POCKET_VOICES = listOf("alba", "bob")

    /** Samples per frame, and frames per chunk, of the tiny Pocket TTS model. */
    const val POCKET_FRAME = 1920
    const val POCKET_CHUNK_FRAMES = 8

    private const val KOKORO_FRAMES_PER_TOKEN = 2
    private const val KOKORO_CONTEXT = 64
    private const val EMBD = 16
    private const val FF = 32
    private const val HEADS = 2
    private const val STYLE = 128
    private const val HIDDEN = 512
    private const val LATENT = 32
    private const val CH = 4
    private const val FLOW = 8

    // llama_token_type
    private const val NORMAL = 1
    private const val UNKNOWN = 2
    private const val CONTROL = 3

    /** Samples the tiny Kokoro model makes of [known] characters (`a`..`z`, space, `.`, `,`) in one segment. */
    fun kokoroSamples(known: Int): Int = (known + 2) * KOKORO_FRAMES_PER_TOKEN * 600

    /** Tensors in file order, drawing from one xorshift stream per file. */
    private class Tensors(seed: Int) {
        private val rng = XorShiftRng(seed)
        val items = ArrayList<GgufTensor>()

        private fun shape(ne: IntArray): LongArray {
            // As ggml_n_dims(): trailing dimensions of 1 are not stored.
            val dims = (ne.indices.lastOrNull { ne[it] > 1 } ?: 0) + 1
            return LongArray(dims) { ne[it].toLong() }
        }

        private fun size(ne: IntArray) = ne.fold(1) { a, b -> a * b }

        fun constant(name: String, vararg ne: Int, value: Float) {
            items += GgufTensor(name, shape(ne), FloatArray(size(ne)) { value })
        }

        fun random(name: String, vararg ne: Int, scale: Float = 0.25f) {
            items += GgufTensor(name, shape(ne), FloatArray(size(ne)) { rng.next(scale) })
        }

        fun random16(name: String, vararg ne: Int, scale: Float = 0.25f) {
            val bytes = ByteArray(size(ne) * 2)
            for (i in 0 until size(ne)) {
                val half = halfBits(rng.next(scale))
                bytes[2 * i] = half.toByte()
                bytes[2 * i + 1] = (half ushr 8).toByte()
            }
            items += GgufTensor(name, shape(ne), FloatArray(0), bytes)
        }

        fun zero16(name: String, vararg ne: Int) {
            items += GgufTensor(name, shape(ne), FloatArray(0), ByteArray(size(ne) * 2))
        }

        fun conv(name: String, vararg ne: Int, bias: Int) {
            random16("$name.weight", *ne)
            random("$name.bias", bias)
        }

        /** The IEEE half of [value] (|value| < 65504), rounded to nearest even as `ggml_fp32_to_fp16()` does. */
        private fun halfBits(value: Float): Int {
            val bits = value.toRawBits()
            val sign = (bits ushr 16) and 0x8000
            val exponent = ((bits ushr 23) and 0xFF) - 127
            val mantissa = (bits and 0x7FFFFF) or 0x800000
            if (exponent < -25) return sign
            // A normal half keeps 10 mantissa bits; a subnormal one loses a bit for each exponent below -14.
            val shift = if (exponent >= -14) 13 else -exponent - 1
            val kept = mantissa ushr shift
            val rest = mantissa and ((1 shl shift) - 1)
            val middle = 1 shl (shift - 1)
            val rounded = if (rest > middle || (rest == middle && kept and 1 == 1)) kept + 1 else kept
            return sign or if (exponent >= -14) ((exponent + 14) shl 10) + rounded else rounded
        }
    }

    private class Vocab {
        val tokens = ArrayList<String>()
        val scores = ArrayList<Float>()
        val types = ArrayList<Int>()

        fun add(token: String, score: Float, type: Int) {
            tokens += token
            scores += score
            types += type
        }
    }

    private fun GgufKv.strings(name: String, values: List<String>) {
        key(name, TinyLlamaModel.GGUF_ARRAY)
        out.u32(TinyLlamaModel.GGUF_STRING)
        out.u64(values.size.toLong())
        values.forEach(out::str)
    }

    private fun GgufKv.vocab(model: String, v: Vocab) {
        str("tokenizer.ggml.model", model)
        str("tokenizer.ggml.pre", "default")
        strings("tokenizer.ggml.tokens", v.tokens)
        key("tokenizer.ggml.scores", TinyLlamaModel.GGUF_ARRAY)
        out.u32(TinyLlamaModel.GGUF_FLOAT32)
        out.u64(v.scores.size.toLong())
        v.scores.forEach(out::f32)
        key("tokenizer.ggml.token_type", TinyLlamaModel.GGUF_ARRAY)
        out.u32(TinyLlamaModel.GGUF_INT32)
        out.u64(v.types.size.toLong())
        v.types.forEach(out::u32)
    }

    private fun GgufKv.backbone(arch: String, context: Int) {
        str("general.architecture", arch)
        str("general.name", "kggml-tiny-$arch")
        u32("general.file_type", 0)
        u32("$arch.block_count", 1)
        u32("$arch.context_length", context)
        u32("$arch.embedding_length", EMBD)
        u32("$arch.feed_forward_length", FF)
        u32("$arch.attention.head_count", HEADS)
        f32("$arch.attention.layer_norm_epsilon", 1e-5f)
    }

    private fun GgufKv.audio(prefix: String, type: String, embd: Int, ff: Int, heads: Int) {
        str("$prefix.projector_type", type)
        u32("$prefix.projection_dim", EMBD)
        u32("$prefix.embedding_length", embd)
        u32("$prefix.feed_forward_length", ff)
        u32("$prefix.block_count", 1)
        u32("$prefix.attention.head_count", heads)
        f32("$prefix.attention.layer_norm_epsilon", 1e-5f)
    }

    /** `tiny_kokoro().model`. */
    fun kokoro(): ByteArray {
        val kv = GgufKv()
        kv.backbone("kokoro", KOKORO_CONTEXT)
        kv.bool("kokoro.attention.causal", false)
        kv.u32("kokoro.pooling_type", 0)
        val v = Vocab()
        v.add("<pad>", 0f, CONTROL)
        v.add(" ", 0f, NORMAL)
        for (c in 'a'..'z') v.add(c.toString(), 0f, NORMAL)
        v.add(".", 0f, NORMAL)
        v.add(",", 0f, NORMAL)
        kv.vocab("llama", v)
        for (key in listOf("bos", "eos", "padding")) kv.u32("tokenizer.ggml.${key}_token_id", 0)
        kv.bool("tokenizer.ggml.add_bos_token", false)
        kv.bool("tokenizer.ggml.add_eos_token", false)

        val token = 8
        val t = Tensors(0x4B6F6B6F)
        t.random("token_embd.weight", EMBD, v.tokens.size)
        t.random("position_embd.weight", token, KOKORO_CONTEXT)
        t.constant("token_embd_norm.weight", token, value = 1f)
        t.constant("token_embd_norm.bias", token, value = 0f)
        t.random("token_embd_proj.weight", token, EMBD)
        t.random("token_embd_proj.bias", EMBD)
        for (part in listOf("attn_q", "attn_k", "attn_v", "attn_output")) {
            t.random("blk.0.$part.weight", EMBD, EMBD)
            t.random("blk.0.$part.bias", EMBD)
        }
        for (norm in listOf("attn_output_norm", "layer_output_norm")) {
            t.constant("blk.0.$norm.weight", EMBD, value = 1f)
            t.constant("blk.0.$norm.bias", EMBD, value = 0f)
        }
        t.random("blk.0.ffn_up.weight", EMBD, FF)
        t.random("blk.0.ffn_up.bias", FF)
        t.random("blk.0.ffn_down.weight", FF, EMBD)
        t.random("blk.0.ffn_down.bias", EMBD)
        return TinyLlamaModel.assembleGguf(kv, t.items)
    }

    private fun Tensors.adainResblk(name: String, input: Int, output: Int, pool: Boolean) {
        conv("$name.norm1.fc", STYLE, 2 * input, bias = 2 * input)
        if (pool) {
            random("$name.pool.weight", input, 3)
            random("$name.pool.bias", input)
        }
        conv("$name.conv1", 3, input, output, bias = output)
        conv("$name.norm2.fc", STYLE, 2 * output, bias = 2 * output)
        conv("$name.conv2", 3, output, output, bias = output)
        if (input != output) random16("$name.conv1x1.weight", 1, input, output)
    }

    private fun Tensors.genResblock(name: String) {
        for (half in listOf("1", "2")) {
            for (unit in 0..2) {
                conv("$name.adain$half.$unit.fc", STYLE, 2 * CH, bias = 2 * CH)
                constant("$name.alpha$half.$unit", CH, value = 1f)
                conv("$name.convs$half.$unit", 3, CH, CH, bias = CH)
            }
        }
    }

    private fun Tensors.lstm(name: String, input: Int) {
        for (dir in listOf("", "_reverse")) {
            zero16("$name.weight_ih_l0$dir", input, 2 * HIDDEN)
            zero16("$name.weight_hh_l0$dir", HIDDEN / 2, 2 * HIDDEN)
            random("$name.bias_l0$dir", 2 * HIDDEN)
        }
    }

    /** `tiny_kokoro().mmproj`. */
    fun kokoroMmproj(): ByteArray {
        val kv = GgufKv()
        kv.str("general.architecture", "clip")
        kv.str("general.name", "kggml-tiny-kokoro-mmproj")
        kv.u32("general.file_type", 1)
        kv.bool("clip.has_gen_audio_encoder", true)
        kv.audio("clip.gen.audio", "kokoro", HIDDEN, HIDDEN, 1)
        kv.str("clip.gen.audio.default_voice", "af_tiny")

        val t = Tensors(0x6D6D7072)
        for (voice in KOKORO_VOICES) t.random("voice.$voice", 2 * STYLE, 2)
        t.random("a.gen.bert_enc.weight", EMBD, HIDDEN)
        t.random("a.gen.bert_enc.bias", HIDDEN)
        t.lstm("a.gen.pred.lstm", HIDDEN + STYLE)
        t.constant("a.gen.pred.duration_proj.linear_layer.weight", HIDDEN, KOKORO_FRAMES_PER_TOKEN, value = 0f)
        t.constant("a.gen.pred.duration_proj.linear_layer.bias", KOKORO_FRAMES_PER_TOKEN, value = 20f)
        t.lstm("a.gen.pred.shared", HIDDEN + STYLE)
        for (curve in listOf("F0", "N")) {
            val p = "a.gen.pred.$curve"
            t.adainResblk("$p.0", HIDDEN, CH, pool = false)
            t.adainResblk("$p.1", CH, CH, pool = true)
            t.adainResblk("$p.2", CH, CH, pool = false)
            t.random16("${p}_proj.weight", 1, CH, 1)
            t.constant("${p}_proj.bias", 1, value = if (curve == "F0") 200f else 1f)
        }
        t.random16("a.gen.text.embedding.weight", HIDDEN, 30)
        t.lstm("a.gen.text.lstm", HIDDEN)
        val d = "a.gen.dec"
        t.conv("$d.F0_conv", 3, 1, 1, bias = 1)
        t.conv("$d.N_conv", 3, 1, 1, bias = 1)
        t.adainResblk("$d.encode", HIDDEN + 2, CH, pool = false)
        t.conv("$d.asr_res.0", 1, HIDDEN, 2, bias = 2)
        t.adainResblk("$d.decode.0", CH + 2 + 2, CH, pool = true)
        t.random("$d.generator.m_source.l_linear.weight", 9, 1)
        t.random("$d.generator.m_source.l_linear.bias", 1)
        t.conv("$d.generator.noise_convs.0", 1, 22, CH, bias = CH)
        t.genResblock("$d.generator.noise_res.0")
        t.random("$d.generator.ups.0.weight", 120, CH, CH)
        t.random("$d.generator.ups.0.bias", CH)
        for (block in 0..2) t.genResblock("$d.generator.resblocks.$block")
        t.random16("$d.generator.conv_post.weight", 7, CH, 22, scale = 0.05f)
        t.constant("$d.generator.conv_post.bias", 22, value = -2f)
        return TinyLlamaModel.assembleGguf(kv, t.items)
    }

    /** `tiny_pocket().model`. */
    fun pocket(): ByteArray {
        val kv = GgufKv()
        kv.backbone("pockettts", 4096)
        kv.f32("pockettts.rope.freq_base", 10000f)
        val v = Vocab()
        v.add("<unk>", 0f, UNKNOWN)
        v.add("<s>", 0f, CONTROL)
        v.add("</s>", 0f, CONTROL)
        v.add("\u2581", -1f, NORMAL)
        for (c in '!'..'~') v.add(c.toString(), -2f, NORMAL)
        v.add("<|bos_before_voice|>", -1000f, CONTROL)
        v.add("<|audio_bos|>", -1000f, CONTROL)
        kv.vocab("t5", v)
        kv.bool("tokenizer.ggml.add_space_prefix", true)
        kv.bool("tokenizer.ggml.remove_extra_whitespaces", false)
        kv.bool("tokenizer.ggml.add_bos_token", false)
        kv.bool("tokenizer.ggml.add_eos_token", false)

        val t = Tensors(0x506F636B)
        t.random("token_embd.weight", EMBD, v.tokens.size)
        t.constant("output_norm.weight", EMBD, value = 1f)
        t.constant("output_norm.bias", EMBD, value = 0f)
        for (part in listOf("attn_q", "attn_k", "attn_v", "attn_output")) t.random("blk.0.$part.weight", EMBD, EMBD)
        for (norm in listOf("attn_norm", "ffn_norm")) {
            t.constant("blk.0.$norm.weight", EMBD, value = 1f)
            t.constant("blk.0.$norm.bias", EMBD, value = 0f)
        }
        t.random("blk.0.ffn_up.weight", EMBD, FF)
        t.random("blk.0.ffn_down.weight", FF, EMBD)
        return TinyLlamaModel.assembleGguf(kv, t.items)
    }

    private fun Tensors.mimiBlock(prefix: String) {
        for (part in listOf("attn_q", "attn_k", "attn_v", "attn_out")) random("$prefix$part.weight", EMBD, EMBD)
        for (n in 1..2) {
            constant("${prefix}ln$n.weight", EMBD, value = 1f)
            constant("${prefix}ln$n.bias", EMBD, value = 0f)
            constant("${prefix}ls$n.weight", EMBD, value = 0.1f)
        }
        random("${prefix}ffn_up.weight", EMBD, FF)
        random("${prefix}ffn_down.weight", FF, EMBD)
    }

    private fun Tensors.linear(name: String, input: Int, output: Int) {
        random("$name.weight", input, output)
        random("$name.bias", output)
    }

    private fun Tensors.pocketFlow() {
        val f = "a.gen.flow"
        linear("$f.cond_embd", EMBD, FLOW)
        linear("$f.input_proj", LATENT, FLOW)
        linear("$f.final.ada", FLOW, 2 * FLOW)
        linear("$f.final.proj", FLOW, LATENT)
        linear("$f.blk.0.ada", FLOW, 3 * FLOW)
        constant("$f.blk.0.norm.weight", FLOW, value = 1f)
        constant("$f.blk.0.norm.bias", FLOW, value = 0f)
        linear("$f.blk.0.up", FLOW, FLOW)
        linear("$f.blk.0.down", FLOW, FLOW)
        for (i in 0..1) {
            random("$f.time.$i.freqs", FLOW / 2, scale = 1f)
            linear("$f.time.$i.up", FLOW, FLOW)
            linear("$f.time.$i.down", FLOW, FLOW)
            constant("$f.time.$i.norm", FLOW, value = 1f)
        }
    }

    /** `tiny_pocket().mmproj`, or `tiny_pocket_voices_only_mmproj()` without the [speakerEncoder]. */
    fun pocketMmproj(speakerEncoder: Boolean = true): ByteArray {
        val kv = GgufKv()
        kv.str("general.architecture", "clip")
        kv.str("general.name", "kggml-tiny-pocket-mmproj")
        kv.u32("general.file_type", 1)
        if (speakerEncoder) {
            kv.bool("clip.has_audio_encoder", true)
            kv.audio("clip.audio", "pockettts_spkenc", EMBD, FF, HEADS)
            kv.u32("clip.audio.num_mel_bins", 1)
        }
        kv.bool("clip.has_gen_audio_encoder", true)
        kv.audio("clip.gen.audio", "pockettts_gen", EMBD, FF, HEADS)
        kv.str("clip.gen.audio.model_variant", "english")

        val t = Tensors(0x54545321)
        t.random("voice.alba", EMBD, 5)
        t.random("voice.bob", EMBD, 3)
        t.constant("a.gen.emb_mean", LATENT, value = 0f)
        t.constant("a.gen.emb_std", LATENT, value = 1f)
        t.pocketFlow()
        t.random("a.gen.input_linear.weight", LATENT, EMBD)
        t.constant("a.gen.out_eos.weight", EMBD, 1, value = 0f)
        t.constant("a.gen.out_eos.bias", 1, value = -100f)
        t.random("a.gen.wav.quant_out.weight", LATENT, EMBD)
        t.random16("a.gen.wav.upsample.weight", 32, 1, EMBD)
        t.mimiBlock("a.gen.wav.tfm.blk.0.")
        val s = "a.gen.wav.seanet"
        t.conv("$s.conv_in", 7, EMBD, CH, bias = CH)
        for (i in 0..2) {
            t.conv("$s.blk.$i.scale_conv", 2 * (6 - i), CH, CH, bias = CH)
            t.conv("$s.blk.$i.res_conv1", 3, CH, 2, bias = 2)
            t.conv("$s.blk.$i.res_conv2", 1, 2, CH, bias = CH)
        }
        t.conv("$s.conv_out", 3, CH, 1, bias = 1)
        if (speakerEncoder) t.pocketSpeakerEncoder()
        return TinyLlamaModel.assembleGguf(kv, t.items)
    }

    private fun Tensors.pocketSpeakerEncoder() {
        mimiBlock("a.blk.0.")
        conv("a.seanet.conv_in", 7, 1, CH, bias = CH)
        for (i in 0..2) {
            conv("a.seanet.blk.$i.res_conv1", 3, CH, 2, bias = 2)
            conv("a.seanet.blk.$i.res_conv2", 1, 2, CH, bias = CH)
            conv("a.seanet.blk.$i.scale_conv", 2 * (4 + i), CH, CH, bias = CH)
        }
        conv("a.seanet.conv_out", 3, CH, EMBD, bias = EMBD)
        random16("a.downsample.conv.weight", 32, EMBD, LATENT)
        random("a.speaker_proj.weight", LATENT, EMBD)
    }
}
