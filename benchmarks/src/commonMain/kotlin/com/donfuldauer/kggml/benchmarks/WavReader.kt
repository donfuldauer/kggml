package com.donfuldauer.kggml.benchmarks

/**
 * Decoded benchmark audio: mono float PCM in `[-1, 1)`.
 *
 * @property samples one float per frame.
 * @property sampleRate frames per second (always [WavReader.SAMPLE_RATE]).
 */
internal class WavAudio(val samples: FloatArray, val sampleRate: Int) {
    /** Duration in milliseconds. */
    val durationMs: Double get() = samples.size * MILLIS_PER_SECOND / sampleRate

    private companion object {
        const val MILLIS_PER_SECOND = 1000.0
    }
}

/**
 * Reads a 16-bit PCM RIFF/WAVE file as recorded for Whisper: mono, 16 kHz (e.g. whisper.cpp's `samples/jfk.wav`).
 * Anything else is rejected, so the benchmark never measures a resampling or downmixing step by accident.
 */
internal object WavReader {
    /** The only accepted sample rate (Whisper's). */
    const val SAMPLE_RATE: Int = 16_000

    // RIFF/WAVE layout (little endian): "RIFF" size "WAVE", then chunks of id (4 bytes) + size (4 bytes) + body.
    private const val TAG_SIZE = 4
    private const val RIFF_HEADER_SIZE = 12
    private const val WAVE_TAG_OFFSET = 8
    private const val CHUNK_HEADER_SIZE = 8
    private const val FMT_MIN_SIZE = 16
    private const val FMT_CHANNELS = 2
    private const val FMT_SAMPLE_RATE = 4
    private const val FMT_BITS_PER_SAMPLE = 14
    private const val FORMAT_PCM = 1
    private const val BITS_16 = 16
    private const val BYTES_PER_SAMPLE = 2
    private const val BYTE_MASK = 0xFF
    private const val BITS_PER_BYTE = 8
    private const val FULL_SCALE = 32_768f

    /** The format of a `fmt ` chunk. */
    private class Format(val encoding: Int, val channels: Int, val sampleRate: Int, val bitsPerSample: Int)

    /**
     * Decodes [bytes].
     *
     * @throws IllegalArgumentException if it is not a RIFF/WAVE file, not 16-bit PCM, not mono, not 16 kHz or has no
     *   samples.
     */
    fun read(bytes: ByteArray): WavAudio {
        require(bytes.size >= RIFF_HEADER_SIZE && bytes.tag(0) == "RIFF" && bytes.tag(WAVE_TAG_OFFSET) == "WAVE") {
            "not a RIFF/WAVE file"
        }
        var offset = RIFF_HEADER_SIZE
        var format: Format? = null
        var audio: WavAudio? = null
        while (audio == null && offset + CHUNK_HEADER_SIZE <= bytes.size) {
            val id = bytes.tag(offset)
            val size = bytes.u32(offset + TAG_SIZE)
            val body = offset + CHUNK_HEADER_SIZE
            val remaining = (bytes.size - body).toLong()
            if (id == "data") {
                // Streaming writers may leave a too large (or 0xFFFFFFFF) data size: read what the file holds.
                audio = decode(bytes, body, minOf(size, remaining).toInt(), format)
            } else {
                require(size <= remaining) { "truncated WAV chunk '$id' at byte $offset" }
                if (id == "fmt ") format = readFormat(bytes, body, size.toInt())
            }
            offset = body + size.toInt() + (size.toInt() and 1)
        }
        return requireNotNull(audio) { "WAV file has no data chunk" }
    }

    private fun readFormat(bytes: ByteArray, body: Int, size: Int): Format {
        require(size >= FMT_MIN_SIZE) { "WAV fmt chunk too short ($size bytes)" }
        val format = Format(
            encoding = bytes.u16(body),
            channels = bytes.u16(body + FMT_CHANNELS),
            sampleRate = bytes.u32(body + FMT_SAMPLE_RATE).toInt(),
            bitsPerSample = bytes.u16(body + FMT_BITS_PER_SAMPLE),
        )
        require(format.encoding == FORMAT_PCM && format.bitsPerSample == BITS_16) {
            "only 16-bit PCM WAV is supported (format ${format.encoding}, ${format.bitsPerSample} bits)"
        }
        require(format.channels == 1) { "only mono WAV is supported (${format.channels} channels)" }
        require(format.sampleRate == SAMPLE_RATE) { "only $SAMPLE_RATE Hz WAV is supported (${format.sampleRate} Hz)" }
        return format
    }

    private fun decode(bytes: ByteArray, body: Int, length: Int, format: Format?): WavAudio {
        requireNotNull(format) { "WAV data chunk before the fmt chunk" }
        val frames = length / BYTES_PER_SAMPLE
        // No audio would make every per-audio-second metric NaN or Infinity, which the JSON report cannot hold.
        require(frames > 0) { "WAV data chunk has no samples" }
        val samples = FloatArray(frames) { i -> bytes.u16(body + BYTES_PER_SAMPLE * i).toShort() / FULL_SCALE }
        return WavAudio(samples, format.sampleRate)
    }

    private fun ByteArray.u16(at: Int): Int = (this[at].toInt() and BYTE_MASK) or ((this[at + 1].toInt() and BYTE_MASK) shl BITS_PER_BYTE)

    private fun ByteArray.u32(at: Int): Long = u16(at).toLong() or (u16(at + 2).toLong() shl (2 * BITS_PER_BYTE))

    private fun ByteArray.tag(at: Int): String = decodeToString(at, at + TAG_SIZE)
}
