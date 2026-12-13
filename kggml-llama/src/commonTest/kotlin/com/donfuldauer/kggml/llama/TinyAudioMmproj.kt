package com.donfuldauer.kggml.llama

import kotlin.math.PI
import kotlin.math.sin

/**
 * Synthetic Qwen2-Audio ("qwen2a") projector GGUF for [TinyLlamaModel] — a byte-for-byte Kotlin port of
 * `write_tiny_audio_mmproj()` in `kggml-llama/native/tests/tiny_model.cpp` (MIT, Kggml; documented in `NOTICE`).
 *
 * A real libmtmd Whisper-style audio encoder: two 1-D convolutions over 8 mel bins, learned position embeddings, one
 * pre-norm block with an 8-wide state and a linear projector into the text model's 32-wide embedding space,
 * deterministic pseudo-random F32 weights, 54 912 bytes. Every started 30 s of audio becomes [TOKENS_PER_WINDOW]
 * embeddings. Its output is meaningless; tests use it to drive the real libmtmd audio conversion / preprocess / encode
 * / eval paths without shipping projector weights.
 */
internal object TinyAudioMmproj {
    const val SAMPLE_RATE = 16_000
    const val TOKENS_PER_WINDOW = 750

    private const val A_EMBD = 8
    private const val A_FF = 16
    private const val A_HEADS = 2
    private const val MEL_BINS = 8
    private const val POSITIONS = 1500
    private const val ALIGNMENT = 32

    // gguf_type
    private const val GGUF_UINT32 = 4
    private const val GGUF_FLOAT32 = 6
    private const val GGUF_BOOL = 7
    private const val GGUF_STRING = 8

    /** The projector file contents. */
    fun bytes(): ByteArray {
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
        fun u32(name: String, value: Int) {
            key(name, GGUF_UINT32)
            kv.u32(value)
        }
        fun f32(name: String, value: Float) {
            key(name, GGUF_FLOAT32)
            kv.f32(value)
        }
        fun bool(name: String, value: Boolean) {
            key(name, GGUF_BOOL)
            kv.u8(if (value) 1 else 0)
        }

        str("general.architecture", "clip")
        str("general.name", "kggml-tiny-audio-mmproj")
        u32("general.file_type", 0)
        bool("clip.has_audio_encoder", true)
        str("clip.projector_type", "qwen2a")
        u32("clip.audio.embedding_length", A_EMBD)
        u32("clip.audio.feed_forward_length", A_FF)
        u32("clip.audio.block_count", 1)
        u32("clip.audio.projection_dim", TinyLlamaModel.EMBD)
        u32("clip.audio.attention.head_count", A_HEADS)
        f32("clip.audio.attention.layer_norm_epsilon", 1e-5f)
        u32("clip.audio.num_mel_bins", MEL_BINS)

        // Tensors (F32) in the same order, and drawing from the same xorshift stream, as tiny_model.cpp. A fill of 0
        // means "random"; ggml stores n_dims without trailing 1s.
        val rng = XorShiftRng(0x7F4A7C15)
        class Tensor(val name: String, val ne: IntArray, val data: FloatArray)
        val tensors = ArrayList<Tensor>()
        fun tensor(name: String, vararg ne: Int, fill: Float = 0f) {
            val n = ne.fold(1) { a, b -> a * b }
            tensors += Tensor(name, ne, FloatArray(n) { if (fill != 0f) fill else rng.next(0.25f) })
        }
        tensor("a.conv1d.1.weight", 3, MEL_BINS, A_EMBD)
        tensor("a.conv1d.1.bias", 1, A_EMBD)
        tensor("a.conv1d.2.weight", 3, A_EMBD, A_EMBD)
        tensor("a.conv1d.2.bias", 1, A_EMBD)
        tensor("a.position_embd.weight", A_EMBD, POSITIONS)
        val b = "a.blk.0."
        tensor(b + "ln1.weight", A_EMBD, fill = 1f)
        tensor(b + "ln1.bias", A_EMBD)
        tensor(b + "attn_q.weight", A_EMBD, A_EMBD)
        tensor(b + "attn_q.bias", A_EMBD)
        tensor(b + "attn_k.weight", A_EMBD, A_EMBD)
        tensor(b + "attn_v.weight", A_EMBD, A_EMBD)
        tensor(b + "attn_v.bias", A_EMBD)
        tensor(b + "attn_out.weight", A_EMBD, A_EMBD)
        tensor(b + "attn_out.bias", A_EMBD)
        tensor(b + "ln2.weight", A_EMBD, fill = 1f)
        tensor(b + "ln2.bias", A_EMBD)
        tensor(b + "ffn_up.weight", A_EMBD, A_FF)
        tensor(b + "ffn_up.bias", A_FF)
        tensor(b + "ffn_down.weight", A_FF, A_EMBD)
        tensor(b + "ffn_down.bias", A_EMBD)
        tensor("mm.a.fc.weight", A_EMBD, TinyLlamaModel.EMBD)
        tensor("mm.a.fc.bias", TinyLlamaModel.EMBD)

        val out = GgufWriter()
        out.raw(byteArrayOf('G'.code.toByte(), 'G'.code.toByte(), 'U'.code.toByte(), 'F'.code.toByte()))
        out.u32(3)
        out.u64(tensors.size.toLong())
        out.u64(kvCount.toLong())
        out.raw(kv.toByteArray())
        var offset = 0L
        for (t in tensors) {
            out.str(t.name)
            out.u32(t.ne.size)
            t.ne.forEach { out.u64(it.toLong()) }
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

    /** A deterministic mono sine sweep of [seconds] at [rate] Hz in [-0.5, 0.5]. */
    fun sweep(seconds: Double, rate: Int = SAMPLE_RATE): FloatArray {
        val n = (seconds * rate).toInt()
        return FloatArray(n) { i ->
            val t = i.toDouble() / rate
            (0.5 * sin(2 * PI * (220.0 + 440.0 * t / seconds) * t)).toFloat()
        }
    }

    /** [mono] as interleaved 16-bit PCM with [channels] identical channels. */
    fun pcm16(mono: FloatArray, channels: Int = 1): ShortArray =
        ShortArray(mono.size * channels) { (mono[it / channels] * 32767f).toInt().toShort() }

    /** [mono] as a complete 16-bit PCM WAV file at [rate] Hz, in memory. */
    fun wav(mono: FloatArray, rate: Int = SAMPLE_RATE): ByteArray {
        val samples = pcm16(mono)
        val data = samples.size * 2
        val out = ByteArray(44 + data)
        fun put32(at: Int, v: Int) {
            for (i in 0 until 4) out[at + i] = (v ushr (8 * i)).toByte()
        }
        fun put16(at: Int, v: Int) {
            out[at] = v.toByte()
            out[at + 1] = (v ushr 8).toByte()
        }
        "RIFF".encodeToByteArray().copyInto(out, 0)
        put32(4, 36 + data)
        "WAVEfmt ".encodeToByteArray().copyInto(out, 8)
        put32(16, 16)
        put16(20, 1) // PCM
        put16(22, 1) // mono
        put32(24, rate)
        put32(28, rate * 2)
        put16(32, 2)
        put16(34, 16)
        "data".encodeToByteArray().copyInto(out, 36)
        put32(40, data)
        samples.forEachIndexed { i, s -> put16(44 + i * 2, s.toInt()) }
        return out
    }

    private fun pad(n: Long): Long = (n + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT
}
