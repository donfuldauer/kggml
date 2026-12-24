package com.donfuldauer.kggml.whisper

private const val BYTE_MASK = 0xFF
private const val CONTINUATION_MASK = 0xC0
private const val CONTINUATION_BITS = 0x80
private const val TWO_BYTE_MASK = 0xE0
private const val TWO_BYTE_LEAD = 0xC0
private const val THREE_BYTE_MASK = 0xF0
private const val THREE_BYTE_LEAD = 0xE0
private const val FOUR_BYTE_MASK = 0xF8
private const val FOUR_BYTE_LEAD = 0xF0
private const val MAX_SEQUENCE_LENGTH = 4
private const val HIGH_SURROGATE_BASE = 0xD800
private const val LOW_SURROGATE_BASE = 0xDC00
private const val SURROGATE_BITS = 10
private const val SUPPLEMENTARY_BASE = 0x10000

// Han ideographs outside the Basic Multilingual Plane (CJK extensions B-F and the compatibility supplement).
private const val HAN_SUPPLEMENTARY_FIRST = 0x20000
private const val HAN_SUPPLEMENTARY_LAST = 0x2FA1F

/** UTF-8 and script helpers of [WordAssembler] (#303). */
internal object Utf8 {
    /** `true` if [bytes] end inside a multi-byte UTF-8 sequence that more bytes could complete. */
    fun endsIncomplete(bytes: ByteArray): Boolean = missingBytes(bytes) > 0

    /**
     * How many bytes at the end of [bytes] start a multi-byte UTF-8 character that the first bytes of [next] complete;
     * `0` if [bytes] end with a complete character or [next] does not continue it.
     */
    fun splitCharacterBytes(bytes: ByteArray, next: ByteArray): Int {
        val missing = missingBytes(bytes)
        if (missing == 0 || next.size < missing || (0 until missing).any { !isContinuation(next[it]) }) return 0
        return bytes.size - bytes.indexOfLast { !isContinuation(it) }
    }

    /** `true` for a byte `10xxxxxx`, which never starts a character. */
    fun isContinuation(byte: Byte): Boolean = byte.toInt() and CONTINUATION_MASK == CONTINUATION_BITS

    /** The bytes missing from the multi-byte UTF-8 sequence [bytes] end inside of, or `0`. */
    private fun missingBytes(bytes: ByteArray): Int {
        // Walk back over the continuation bytes to the lead byte of the last sequence.
        var i = bytes.size - 1
        var continuation = 0
        while (i >= 0 && continuation < MAX_SEQUENCE_LENGTH && isContinuation(bytes[i])) {
            continuation++
            i--
        }
        if (i < 0) return 0
        val lead = bytes[i].toInt() and BYTE_MASK
        val length = when {
            lead and TWO_BYTE_MASK == TWO_BYTE_LEAD -> 2
            lead and THREE_BYTE_MASK == THREE_BYTE_LEAD -> MAX_SEQUENCE_LENGTH - 1
            lead and FOUR_BYTE_MASK == FOUR_BYTE_LEAD -> MAX_SEQUENCE_LENGTH
            else -> 1
        }
        return (length - 1 - continuation).coerceAtLeast(0)
    }

    /** The first code point of [text], or `-1` for an empty text. */
    fun firstCodePoint(text: String): Int {
        if (text.isEmpty()) return -1
        val high = text[0]
        return if (high.isHighSurrogate() && text.length > 1 && text[1].isLowSurrogate()) codePoint(high, text[1]) else high.code
    }

    /** The last code point of [text], or `-1` for an empty text. */
    fun lastCodePoint(text: String): Int {
        if (text.isEmpty()) return -1
        val low = text[text.length - 1]
        return if (low.isLowSurrogate() && text.length > 1 && text[text.length - 2].isHighSurrogate()) {
            codePoint(text[text.length - 2], low)
        } else {
            low.code
        }
    }

    /** A character of a script written without spaces between words (Han, kana, Thai, Lao, Tibetan, Myanmar, Khmer). */
    fun isUnspaced(cp: Int): Boolean = when (cp) {
        in HAN_SUPPLEMENTARY_FIRST..HAN_SUPPLEMENTARY_LAST -> true
        in 0..Char.MAX_VALUE.code -> cp.toChar().let { c ->
            c in '\u3400'..'\u4DBF' || c in '\u4E00'..'\u9FFF' || c in '\uF900'..'\uFAFF' || // Han
                c in '\u3040'..'\u30FF' || c in '\u31F0'..'\u31FF' || c in '\uFF66'..'\uFF9F' || // Hiragana, Katakana
                c in '\u0E00'..'\u0EFF' || c in '\u0F00'..'\u0FFF' || // Thai, Lao, Tibetan
                c in '\u1000'..'\u109F' || c in '\u1780'..'\u17FF' // Myanmar, Khmer
        }
        else -> false
    }

    private fun codePoint(high: Char, low: Char): Int =
        ((high.code - HIGH_SURROGATE_BASE) shl SURROGATE_BITS) + (low.code - LOW_SURROGATE_BASE) + SUPPLEMENTARY_BASE
}
