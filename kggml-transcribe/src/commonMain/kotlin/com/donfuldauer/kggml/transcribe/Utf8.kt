package com.donfuldauer.kggml.transcribe

/**
 * Length of the longest prefix of `bytes[0 until end]` that does not end inside a UTF-8 sequence: a trailing lead byte
 * whose continuation bytes have not arrived yet (transcribe.cpp commits byte-fallback tokens one byte at a time) is
 * left out. Malformed bytes are not held back; [decodeUtf8] turns them into U+FFFD.
 */
internal fun completeUtf8Prefix(bytes: ByteArray, end: Int = bytes.size): Int {
    // A sequence is at most 4 bytes: look back at most 3 bytes for its lead byte.
    var i = end - 1
    val stop = maxOf(0, end - MAX_SEQUENCE_BYTES)
    while (i >= stop) {
        val b = bytes[i].toInt() and BYTE_MASK
        if (b and CONTINUATION_MASK != CONTINUATION_BITS) {
            val needed = when {
                b and 0x80 == 0 -> 1
                b and 0xE0 == 0xC0 -> 2
                b and 0xF0 == 0xE0 -> 3
                b and 0xF8 == 0xF0 -> MAX_SEQUENCE_BYTES
                else -> 1 // not a lead byte: malformed, decoded as U+FFFD
            }
            return if (end - i < needed) i else end
        }
        i--
    }
    return end
}

/** Decodes `bytes[start until end]` as UTF-8, replacing malformed sequences with U+FFFD. */
internal fun decodeUtf8(bytes: ByteArray, start: Int = 0, end: Int = bytes.size): String =
    bytes.decodeToString(start, end, throwOnInvalidSequence = false)

private const val MAX_SEQUENCE_BYTES = 4
private const val BYTE_MASK = 0xFF
private const val CONTINUATION_MASK = 0xC0
private const val CONTINUATION_BITS = 0x80
