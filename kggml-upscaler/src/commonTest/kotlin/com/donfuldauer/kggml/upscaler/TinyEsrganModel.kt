package com.donfuldauer.kggml.upscaler

/**
 * Synthetic ESRGAN model for integration tests — a byte-for-byte Kotlin port of `tiny_esrgan_bytes()` in
 * `kggml-upscaler/native/tests/fixtures.cpp` (MIT, Kggml; documented in `NOTICE`).
 *
 * An original-layout RRDBNet (Real-ESRGAN tensor names) with no RRDB block, 64 features and 3 -> 64 -> ... -> 3
 * channels: `conv_first`, `conv_body`, `conv_up1` (scale >= 2), `conv_up2` (scale 4), `conv_hr`, `conv_last`, each a
 * 3x3 convolution of deterministic xorshift32 values in [-0.05, 0.05], stored as an F32 GGUF. 300 to 600 KB, generated
 * at test time, never committed. Its output is meaningless; tests use it to drive the real stable-diffusion.cpp load and
 * upscale paths (the scale is detected from the tensor names, as for a real model).
 */
internal object TinyEsrganModel {
    private const val FEAT = 64
    private const val ALIGNMENT = 32
    private const val GGUF_STRING = 8

    /** The model file contents of the given [scale] (1, 2 or 4). */
    fun bytes(scale: Int): ByteArray {
        require(scale == 1 || scale == 2 || scale == 4) { "scale must be 1, 2 or 4, was $scale" }
        val convs = buildList {
            add(Triple("conv_first", 3, FEAT))
            add(Triple("conv_body", FEAT, FEAT))
            if (scale >= 2) add(Triple("conv_up1", FEAT, FEAT))
            if (scale == 4) add(Triple("conv_up2", FEAT, FEAT))
            add(Triple("conv_hr", FEAT, FEAT))
            add(Triple("conv_last", FEAT, 3))
        }
        var s = 0x9E3779B9.toInt()
        fun next(): Float {
            s = s xor (s shl 13)
            s = s xor (s ushr 17)
            s = s xor (s shl 5)
            return ((s and 0xFFFFFF).toFloat() / 0xFFFFFF.toFloat() * 2.0f - 1.0f) * 0.05f
        }
        class Tensor(val name: String, val ne: LongArray, val data: FloatArray)
        val tensors = ArrayList<Tensor>()
        for ((name, inCh, outCh) in convs) {
            tensors += Tensor("$name.weight", longArrayOf(3, 3, inCh.toLong(), outCh.toLong()), FloatArray(9 * inCh * outCh) { next() })
            tensors += Tensor("$name.bias", longArrayOf(outCh.toLong()), FloatArray(outCh) { next() })
        }

        val out = Writer()
        out.raw(byteArrayOf('G'.code.toByte(), 'G'.code.toByte(), 'U'.code.toByte(), 'F'.code.toByte()))
        out.u32(3)
        out.u64(tensors.size.toLong())
        out.u64(1) // one KV
        out.str("general.name")
        out.u32(GGUF_STRING)
        out.str("kggml-tiny-esrgan")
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
