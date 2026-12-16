package com.donfuldauer.kggml.whisper

/**
 * Synthetic Silero VAD models for integration tests (#302) — a byte-for-byte Kotlin port of
 * `kggml-whisper/native/tests/tiny_silero_model.cpp` (MIT, Kggml; documented in `NOTICE`).
 *
 * whisper.cpp's `silero-16k` ggml format with the real architecture and shapes (512-sample windows, a 258 x 256 STFT
 * basis, four 1-D convolutions 129 -> 128 -> 64 -> 64 -> 128, a 128-wide LSTM, a final 1x1 convolution) and seeded
 * pseudo-random weights: ~880 KB, generated at test time, never committed. No Silero weights are used.
 */
internal object TinySileroModel {
    /** Which final bias the model gets, and so which speech probabilities it produces. */
    enum class Variant {
        /** Final bias 0: probabilities vary with the input. */
        RANDOM,

        /** Final bias +100: every probability is ~1 (speech everywhere). */
        ALWAYS,

        /** Final bias -100: every probability is ~0 (no speech). */
        NEVER,
    }

    /** SHA-256 of [bytes] per [Variant] (also asserted by the native suite, `tiny_silero_model.hpp`). */
    val SHA256: Map<Variant, String> = mapOf(
        Variant.RANDOM to "ca4232b57ba9a0d2c8844478e77b9313a2a3dd3bc762d6e73a70cfd2dd948ab8",
        Variant.ALWAYS to "aaa7ce4632dc40f5d80a848a1e093620fba81b29b860b2dd81ecb87e844da33c",
        Variant.NEVER to "b1a30bef9b2a562d4553655e2ad533eebd529e339cb8bf8d73d4498003848258",
    )

    private const val GGML_MAGIC = 0x67676d6c
    private const val WINDOW = 512
    private const val CONTEXT = 64
    private const val HIDDEN = 128
    private const val KERNEL = 3
    private val ENCODER = arrayOf(intArrayOf(129, 128), intArrayOf(128, 64), intArrayOf(64, 64), intArrayOf(64, 128))

    /** The model file contents of [variant]. */
    fun bytes(variant: Variant): ByteArray {
        val w = Writer()
        w.i32(GGML_MAGIC)
        val type = "silero-16k".encodeToByteArray()
        w.i32(type.size)
        w.bytes(type)
        for (v in intArrayOf(6, 2, 0, WINDOW, CONTEXT, ENCODER.size)) w.i32(v)
        for (layer in ENCODER) {
            w.i32(layer[0])
            w.i32(layer[1])
            w.i32(KERNEL)
        }
        for (v in intArrayOf(HIDDEN, HIDDEN, HIDDEN, 1)) w.i32(v)
        for ((i, layer) in ENCODER.withIndex()) {
            val p = "_model.encoder.$i.reparam_conv."
            w.tensor("${p}weight", intArrayOf(KERNEL, layer[0], layer[1]), f16 = true, scale = 0.15f)
            w.tensor("${p}bias", intArrayOf(layer[1]), f16 = false, scale = 0.05f)
        }
        w.tensor("_model.decoder.rnn.weight_ih", intArrayOf(HIDDEN, 4 * HIDDEN), f16 = false, scale = 0.2f)
        w.tensor("_model.decoder.rnn.weight_hh", intArrayOf(HIDDEN, 4 * HIDDEN), f16 = false, scale = 0.2f)
        w.tensor("_model.decoder.rnn.bias_ih", intArrayOf(4 * HIDDEN), f16 = false, scale = 0.1f)
        w.tensor("_model.decoder.rnn.bias_hh", intArrayOf(4 * HIDDEN), f16 = false, scale = 0.1f)
        w.tensor("_model.decoder.decoder.2.weight", intArrayOf(HIDDEN), f16 = true, scale = 4f)
        val bias = when (variant) {
            Variant.ALWAYS -> 100f
            Variant.NEVER -> -100f
            Variant.RANDOM -> 0f
        }
        w.tensor("_model.decoder.decoder.2.bias", intArrayOf(1), f16 = false, scale = 0f, offset = bias)
        w.tensor("_model.stft.forward_basis_buffer", intArrayOf(256, 1, 258), f16 = true, scale = 0.2f)
        return w.toByteArray()
    }

    private class Writer {
        private var buf = ByteArray(1 shl 20)
        private var size = 0
        private var state: UInt = 20250302u

        private fun ensure(n: Int) {
            if (size + n > buf.size) buf = buf.copyOf(maxOf(buf.size * 2, size + n))
        }

        fun i32(v: Int) {
            ensure(4)
            buf[size++] = v.toByte()
            buf[size++] = (v ushr 8).toByte()
            buf[size++] = (v ushr 16).toByte()
            buf[size++] = (v ushr 24).toByte()
        }

        fun bytes(b: ByteArray) {
            ensure(b.size)
            b.copyInto(buf, size)
            size += b.size
        }

        /** Next value in [-scale, scale] (the LCG of tiny_silero_model.cpp). */
        private fun next(scale: Float): Float {
            state = state * 1664525u + 1013904223u
            return scale * ((state shr 8).toFloat() / 8388608f - 1f)
        }

        fun tensor(name: String, ne: IntArray, f16: Boolean, scale: Float, offset: Float = 0f) {
            val nameBytes = name.encodeToByteArray()
            i32(ne.size)
            i32(nameBytes.size)
            i32(if (f16) 1 else 0)
            var n = 1
            for (d in ne) {
                i32(d)
                n *= d
            }
            bytes(nameBytes)
            ensure(n * 4)
            repeat(n) {
                val v = next(scale) + offset
                if (f16) {
                    val h = TinyWhisperModel.toF16(v)
                    buf[size++] = h.toByte()
                    buf[size++] = (h ushr 8).toByte()
                } else {
                    i32(v.toRawBits())
                }
            }
        }

        fun toByteArray(): ByteArray = buf.copyOf(size)
    }
}
