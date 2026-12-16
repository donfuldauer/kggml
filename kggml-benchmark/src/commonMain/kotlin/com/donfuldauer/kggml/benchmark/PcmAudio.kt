package com.donfuldauer.kggml.benchmark

/**
 * A 16-bit PCM WAV file's samples.
 *
 * @property samples interleaved signed 16-bit samples.
 * @property sampleRate frames per second.
 * @property channels interleaved channel count.
 */
class PcmAudio(val samples: ShortArray, val sampleRate: Int, val channels: Int) {
    /** Duration in milliseconds. */
    val durationMs: Long get() = samples.size.toLong() / channels * MILLIS_PER_SECOND / sampleRate

    private companion object {
        const val MILLIS_PER_SECOND = 1000L
    }
}

// RIFF/WAVE layout (little endian): "RIFF" size "WAVE", then chunks of id (4 bytes) + size (4 bytes) + body.
private const val TAG_SIZE = 4
private const val RIFF_HEADER_SIZE = 12
private const val WAVE_TAG_OFFSET = 8
private const val CHUNK_HEADER_SIZE = 8
private const val FMT_CHANNELS = 2
private const val FMT_SAMPLE_RATE = 4
private const val FMT_BITS_PER_SAMPLE = 14
private const val FORMAT_PCM = 1
private const val BITS_16 = 16
private const val BYTES_PER_SAMPLE = 2
private const val BYTE_MASK = 0xFF
private const val BITS_PER_BYTE = 8
private const val FMT_PCM_SIZE = 16
private const val U32_MASK = 0xFFFF_FFFFL

/**
 * Parses a RIFF/WAVE file with a 16-bit PCM `fmt ` chunk. Chunk sizes are unsigned; a `data` chunk is clamped to the
 * bytes present (a streamed file's `0xFFFFFFFF` size reads to the end).
 *
 * @throws IllegalArgumentException when the bytes are not such a file or a chunk is malformed.
 */
fun parseWav(bytes: ByteArray): PcmAudio {
    fun u16(at: Int) = (bytes[at].toInt() and BYTE_MASK) or ((bytes[at + 1].toInt() and BYTE_MASK) shl BITS_PER_BYTE)
    fun u32(at: Int) = u16(at) or (u16(at + 2) shl (2 * BITS_PER_BYTE))
    fun tag(at: Int) = bytes.decodeToString(at, at + TAG_SIZE)

    require(bytes.size >= RIFF_HEADER_SIZE && tag(0) == "RIFF" && tag(WAVE_TAG_OFFSET) == "WAVE") { "not a RIFF/WAVE file" }
    var offset = RIFF_HEADER_SIZE
    var sampleRate = 0
    var channels = 0
    var audio: PcmAudio? = null
    while (audio == null && offset + CHUNK_HEADER_SIZE <= bytes.size) {
        val size = u32(offset + TAG_SIZE).toLong() and U32_MASK
        val body = offset + CHUNK_HEADER_SIZE
        when (tag(offset)) {
            "fmt " -> {
                require(size >= FMT_PCM_SIZE && body + FMT_PCM_SIZE <= bytes.size) { "truncated fmt chunk" }
                require(u16(body) == FORMAT_PCM && u16(body + FMT_BITS_PER_SAMPLE) == BITS_16) { "only 16-bit PCM WAV is supported" }
                channels = u16(body + FMT_CHANNELS)
                sampleRate = u32(body + FMT_SAMPLE_RATE)
            }
            "data" -> {
                require(channels > 0) { "data chunk before fmt chunk" }
                val length = (minOf(size, (bytes.size - body).toLong()) / BYTES_PER_SAMPLE).toInt()
                audio = PcmAudio(ShortArray(length) { i -> u16(body + BYTES_PER_SAMPLE * i).toShort() }, sampleRate, channels)
            }
        }
        val next = body + size + (size and 1)
        require(audio != null || next <= bytes.size) { "WAV chunk ${tag(offset)} runs past the end of the file" }
        offset = next.toInt()
    }
    return requireNotNull(audio) { "WAV file has no data chunk" }
}
