package com.donfuldauer.kggml.transcribe

import kotlin.test.Test
import kotlin.test.assertEquals

/** [completeUtf8Prefix] and [decodeUtf8]: committed text can end inside a multi-byte character. */
class Utf8Test {
    private val text = "a\u00e9\u20ac\ud83d\ude00".encodeToByteArray() // 1 + 2 + 3 + 4 bytes

    @Test
    fun completeTextIsKept() {
        assertEquals(text.size, completeUtf8Prefix(text))
        assertEquals(0, completeUtf8Prefix(ByteArray(0)))
    }

    @Test
    fun anIncompleteTrailingSequenceIsHeldBack() {
        // Ends after 1 of 2, 1..2 of 3 and 1..3 of 4 bytes.
        assertEquals(1, completeUtf8Prefix(text, 2))
        assertEquals(3, completeUtf8Prefix(text, 4))
        assertEquals(3, completeUtf8Prefix(text, 5))
        assertEquals(6, completeUtf8Prefix(text, 7))
        assertEquals(6, completeUtf8Prefix(text, 9))
        assertEquals(3, completeUtf8Prefix(text, 3))
        assertEquals(6, completeUtf8Prefix(text, 6))
    }

    @Test
    fun malformedBytesAreNotHeldBack() {
        val stray = byteArrayOf('a'.code.toByte(), 0x80.toByte())
        assertEquals(2, completeUtf8Prefix(stray))
        assertEquals("a\ufffd", decodeUtf8(stray))
        val invalidLead = byteArrayOf(0xFF.toByte())
        assertEquals(1, completeUtf8Prefix(invalidLead))
    }

    @Test
    fun decodesASlice() {
        assertEquals("\u00e9\u20ac", decodeUtf8(text, 1, 6))
    }
}
