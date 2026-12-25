package com.donfuldauer.kggml.llama.multimodal

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class SpeechTextTest {
    private fun split(text: String, maxBytes: Int = 300) = SpeechText(maxBytes).segments(text)

    @Test
    fun splitsAtSentenceEnds() {
        assertEquals(listOf("One.", "Two!", "Three?!", "Four\u2026", "five"), split("One. Two!  Three?! Four\u2026 five"))
        assertEquals(listOf("He said \"go.\"", "Then (now.)", "**Bold.**", "End"), split("He said \"go.\" Then (now.) **Bold.** End"))
        assertEquals(listOf("Title", "- item one", "- item two"), split("Title\n\n- item one\r\n- item two\n"))
        assertEquals(listOf("\u4F60\u597D\u3002", "\u518D\u89C1\uFF01"), split("\u4F60\u597D\u3002\u518D\u89C1\uFF01"))
    }

    @Test
    fun keepsWhatIsNotASentenceEnd() {
        for (text in listOf(
            "Pi is 3.14 or so.",
            "See example.com today.",
            "Dr. Smith met J. R. Jones.",
            "Use tools, e.g. a hammer.",
            "Wait... what?",
        )) {
            assertEquals(listOf(text), split(text))
        }
        assertEquals(listOf("So do I.", "Fine."), split("So do I. Fine."))
    }

    @Test
    fun dropsSegmentsWithoutSound() {
        assertEquals(listOf("Hi.", "Bye."), split("Hi. \uD83D\uDE00! --- \n***\n Bye."))
        assertEquals(emptyList(), split(" \u0000 ?!"))
    }

    @Test
    fun cutsLongSentencesAtClausesThenWordsThenCharacters() {
        assertEquals(listOf("one two three,", "four five six"), split("one two three, four five six", 20))
        assertEquals(listOf("one two three four", "five six seven"), split("one two three four five six seven", 20))
        assertEquals(listOf("a, bcdefgh ijklmn", "opqrst"), split("a, bcdefgh ijklmn opqrst", 20)) // no tiny first part
        assertEquals(listOf("aaaaa", "aaaaa", "aa"), split("a".repeat(12), 5))
        assertEquals(listOf("abcde", "fg"), split("abcde fg", 5)) // the space right after the limit
    }

    @Test
    fun splitsAVeryLongSentenceInLinearTime() {
        val parts = split("word ".repeat(400_000))
        assertTrue(parts.all { it.length <= 300 && !it.first().isWhitespace() && !it.last().isWhitespace() })
        assertEquals(400_000, parts.sumOf { part -> part.count { it == 'w' } })
    }

    @Test
    fun countsUtf8BytesAndKeepsSurrogatePairs() {
        // U+1D41A (a mathematical letter) is a surrogate pair of 4 UTF-8 bytes; "\u00E9" is 2 and "\u4F60" 3.
        val letter = "\uD835\uDC1A"
        assertEquals(listOf("x$letter", "x$letter"), split("x$letter" + "x$letter", 5))
        val mixed = "\u00E9\u4F60 word, ".repeat(100)
        val parts = split(mixed)
        assertTrue(parts.size > 1 && parts.all { it.encodeToByteArray().size <= 300 })
        assertEquals(mixed.filterNot { it.isWhitespace() }, parts.joinToString("").filterNot { it.isWhitespace() })
    }
}
