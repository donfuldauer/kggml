package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.TranscriptionWord
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class WordAssemblerTest {
    private fun tok(text: String, startMs: Long = -1, endMs: Long = -1, p: Float = 1f) =
        TimedToken(100, text.encodeToByteArray(), startMs, endMs, p, 0f)

    private fun bytes(vararg values: Int, startMs: Long = -1, endMs: Long = -1, p: Float = 1f) =
        TimedToken(100, ByteArray(values.size) { values[it].toByte() }, startMs, endMs, p, 0f)

    private fun texts(tokens: List<TimedToken>, start: Long = 0, end: Long = 10_000) =
        WordAssembler.assemble(tokens, start, end).map { it.text }

    @Test
    fun englishWordsStartAtLeadingSpacesWhichAreDropped() {
        val words = WordAssembler.assemble(
            listOf(tok(" Hel", 0, 200, 0.5f), tok("lo", 200, 400, 1f), tok(" world", 500, 900, 0.8f)),
            0,
            1_000,
        )
        assertEquals(
            listOf(TranscriptionWord("Hello", 0, 400, 0.75f), TranscriptionWord("world", 500, 900, 0.8f)),
            words,
        )
    }

    @Test
    fun closingPunctuationJoinsThePreviousWordAndOpeningPunctuationTheNext() {
        assertEquals(listOf("Hello,", "world!"), texts(listOf(tok(" Hello"), tok(","), tok(" world"), tok("!"))))
        // Space-separated punctuation tokens become words of their own first, then merge.
        assertEquals(
            listOf("(\"Hello", "world).", "¿Qué?"),
            texts(listOf(tok(" ("), tok(" \""), tok(" Hello"), tok(" world"), tok(" )"), tok(" ."), tok(" ¿"), tok(" Qué"), tok(" ?"))),
        )
        // Nothing to merge with: a lone punctuation word stays.
        assertEquals(listOf("("), texts(listOf(tok(" ("))))
        assertEquals(listOf("."), texts(listOf(tok(" ."))))
        // Mixed punctuation and letters is a word, not punctuation.
        assertEquals(listOf("a", "-b"), texts(listOf(tok(" a"), tok(" -b"))))
    }

    @Test
    fun aWordAfterFullWidthPunctuationIsAWordOfItsOwn() {
        assertEquals(listOf("好，", "GPU"), texts(listOf(tok("好"), tok("，"), tok("GPU"))))
        assertEquals(listOf("た。", "OK"), texts(listOf(tok("た"), tok("。"), tok("OK"))))
        assertEquals(listOf("GPU、", "CPU"), texts(listOf(tok("GPU"), tok("、"), tok("C"), tok("PU"))))
        assertEquals(listOf("た！？", "OK"), texts(listOf(tok("た"), tok("！"), tok("？"), tok("OK"))))
        assertEquals(listOf("好，", "3"), texts(listOf(tok("好"), tok("，"), tok("3"))))
        // Not inside a number.
        assertEquals(listOf("10：30"), texts(listOf(tok("10"), tok("："), tok("30"))))
        assertEquals(listOf("１，０００"), texts(listOf(tok("１"), tok("，"), tok("０００"))))
    }

    @Test
    fun aNumberEndsAtAFullStopOrAnEnumerationComma() {
        assertEquals(listOf("100。", "2024", "年"), texts(listOf(tok("100"), tok("。"), tok("2024"), tok("年"))))
        assertEquals(listOf("3、", "4"), texts(listOf(tok("3"), tok("、"), tok("4"))))
        assertEquals(listOf("3！", "4？", "5"), texts(listOf(tok("3"), tok("！"), tok("4"), tok("？"), tok("5"))))
    }

    @Test
    fun asciiQuotesOpenAndCloseByOccurrence() {
        // Unspaced script: every quote is a word of its own; the 1st opens, the 2nd closes.
        assertEquals(listOf("你", "\"好\"", "呀"), texts(listOf(tok("你"), tok("\""), tok("好"), tok("\""), tok("呀"))))
        assertEquals(listOf("'a'", "\"b\""), texts(listOf(tok(" '"), tok(" a"), tok(" '"), tok(" \""), tok(" b"), tok(" \""))))
        // A lone opening quote at the end stays (nothing follows it), and does not join the previous word.
        assertEquals(listOf("a", "\""), texts(listOf(tok(" a"), tok(" \""))))
        // Apostrophes inside words are not lone quote words.
        assertEquals(listOf("don't", "go"), texts(listOf(tok(" don"), tok("'t"), tok(" go"))))
    }

    @Test
    fun aTwoByteCharacterSplitAcrossTokensIsJoinedBeforeDecoding() {
        // "é" = C3 A9
        val words = WordAssembler.assemble(
            listOf(tok(" caf", 0, 100), bytes(0xC3, startMs = 100, endMs = 150), bytes(0xA9, startMs = 150, endMs = 200)),
            0,
            1_000,
        )
        assertEquals(listOf(TranscriptionWord("café", 0, 200, 1f)), words)
    }

    @Test
    fun aFourByteCharacterSplitAcrossThreeTokensIsJoined() {
        // U+1F600 = F0 9F 98 80
        assertEquals(listOf("a😀"), texts(listOf(tok(" a"), bytes(0xF0), bytes(0x9F, 0x98), bytes(0x80))))
        // A Han character from a supplementary plane, split across tokens, is one unit of its own.
        // U+20BB7 = F0 A0 AE B7
        assertEquals(listOf("𠮷", "野"), texts(listOf(bytes(0xF0, 0xA0), bytes(0xAE, 0xB7), tok("野"))))
    }

    @Test
    fun chineseTokensAreWordsOfTheirOwn() {
        assertEquals(listOf("你好", "世界。"), texts(listOf(tok("你好"), tok("世界"), tok("。"))))
        // "你" = E4 BD A0 split across two tokens stays one character.
        assertEquals(listOf("你", "好，", "世界"), texts(listOf(bytes(0xE4, 0xBD), bytes(0xA0), tok("好"), tok("，"), tok("世界"))))
    }

    @Test
    fun japaneseKanaAndKanjiAreSplitPerToken() {
        assertEquals(
            listOf("こんにちは、", "世界", "です。"),
            texts(listOf(tok("こんにちは"), tok("、"), tok("世界"), tok("です"), tok("。"))),
        )
        assertEquals(listOf("カタ", "カナ"), texts(listOf(tok("カタ"), tok("カナ"))))
    }

    @Test
    fun thaiTokensAreWordsOfTheirOwn() {
        assertEquals(listOf("สวัสดี", "ครับ"), texts(listOf(tok("สวัสดี"), tok("ครับ"))))
    }

    @Test
    fun latinWordsInsideJapaneseStayWords() {
        assertEquals(
            listOf("日本", "語", "で", "Kotlin", "を", "使う"),
            texts(listOf(tok("日本"), tok("語"), tok("で"), tok(" Kotlin"), tok("を"), tok("使う"))),
        )
        // No space at all between Han and Latin: the script change is the boundary.
        assertEquals(listOf("東京", "Tower"), texts(listOf(tok("東京"), tok("Tower"))))
        // Korean uses spaces.
        assertEquals(listOf("안녕하세요", "세계"), texts(listOf(tok(" 안녕"), tok("하세요"), tok(" 세계"))))
    }

    @Test
    fun emptyAndBlankSegmentsHaveNoWords() {
        assertEquals(emptyList(), WordAssembler.assemble(emptyList(), 0, 1_000))
        assertEquals(emptyList(), texts(listOf(tok(" "), tok("  "))))
        assertEquals(listOf("a"), texts(listOf(tok(" a"), tok(" "))))
    }

    @Test
    fun timesAreClampedToTheSegmentAndMadeMonotonic() {
        val words = WordAssembler.assemble(
            listOf(tok(" a", 500, 1_200), tok(" b", 1_800, 2_500), tok(" c", 1_100, 1_150)),
            1_000,
            2_000,
        )
        assertEquals(
            listOf(
                TranscriptionWord("a", 1_000, 1_200, 1f),
                TranscriptionWord("b", 1_800, 2_000, 1f),
                TranscriptionWord("c", 1_800, 1_800, 1f),
            ),
            words,
        )
    }

    @Test
    fun tokensWithoutTimesFollowThePreviousWord() {
        val words = WordAssembler.assemble(
            listOf(tok(" a"), tok(" b", 1_200, 1_300), tok(" c")),
            1_000,
            2_000,
        )
        assertEquals(listOf(1_000L to 1_000L, 1_200L to 1_300L, 1_300L to 1_300L), words.map { it.startMs to it.endMs })
        // A segment whose end is before its start is treated as empty in time.
        val inverted = WordAssembler.assemble(listOf(tok(" a", 10, 20)), 500, 100)
        assertEquals(listOf(500L to 500L), inverted.map { it.startMs to it.endMs })
    }

    @Test
    fun probabilityIsTheMeanOfTheTokensAndAlwaysInTheUnitInterval() {
        val words = WordAssembler.assemble(
            listOf(tok(" wo", p = 0.5f), tok("rld", p = 1f), tok(" x", p = Float.NaN), tok(" y", p = 1.5f)),
            0,
            1_000,
        )
        assertEquals(listOf(0.75f, 0f, 1f), words.map { it.probability })
    }

    @Test
    fun tokenSpanUsesTheFallbackForMissingTimes() {
        assertEquals(300L to 300L, WordAssembler.tokenSpan(tok("a"), 0, 1_000, fallbackMs = 300))
        assertEquals(100L to 1_000L, WordAssembler.tokenSpan(tok("a", 100, 5_000), 0, 1_000, fallbackMs = 0))
        assertEquals(500L to 500L, WordAssembler.tokenSpan(tok("a", 100, 200), 500, 900, fallbackMs = 0))
    }

    @Test
    fun incompleteUtf8IsDetectedOnlyForCompletableSequences() {
        fun incomplete(vararg b: Int) = Utf8.endsIncomplete(ByteArray(b.size) { b[it].toByte() })
        assertFalse(incomplete())
        assertFalse(incomplete(0x61))
        assertTrue(incomplete(0xC3))
        assertFalse(incomplete(0xC3, 0xA9))
        assertTrue(incomplete(0xE4, 0xBD))
        assertTrue(incomplete(0xF0, 0x9F, 0x98))
        assertFalse(incomplete(0xF0, 0x9F, 0x98, 0x80))
        assertFalse(incomplete(0x80), "a stray continuation byte can never be completed")
        assertFalse(incomplete(0xFF))
        assertFalse(incomplete(0x61, 0x80, 0x80, 0x80, 0x80))
    }

    @Test
    fun splitCharacterBytesCountsOnlyTailsTheNextBytesComplete() {
        fun split(bytes: List<Int>, next: List<Int>) = Utf8.splitCharacterBytes(
            ByteArray(bytes.size) { bytes[it].toByte() },
            ByteArray(next.size) { next[it].toByte() },
        )
        assertEquals(2, split(listOf(0x20, 0xF0, 0x9F), listOf(0x98, 0x80, 0x61)))
        assertEquals(1, split(listOf(0xC3), listOf(0xA9)))
        assertEquals(0, split(listOf(0x20, 0xF0, 0x9F), listOf(0x98)), "still incomplete")
        assertEquals(0, split(listOf(0xE5, 0xA5), listOf(0x61)), "not continued")
        assertEquals(0, split(listOf(0x61), listOf(0xA9)), "nothing to complete")
        assertEquals(0, split(emptyList(), listOf(0xA9)))
        assertEquals(0, split(listOf(0xC3), emptyList()))
    }

    @Test
    fun unspacedScriptsAreRecognized() {
        listOf(0x4E00, 0x3400, 0x20000, 0x3042, 0x30A2, 0x0E01, 0x0E81, 0x0F40, 0x1000, 0x1780, 0xFF66).forEach {
            assertTrue(Utf8.isUnspaced(it), "U+${it.toString(16)}")
        }
        // Latin, Hangul, Cyrillic, no character.
        listOf('a'.code, 'é'.code, 0xAC00, 0x0410, -1).forEach {
            assertFalse(Utf8.isUnspaced(it), "U+${it.toString(16)}")
        }
    }

    @Test
    fun randomTokensAlwaysYieldValidOrderedWords() {
        val random = Random(303)
        val alphabet = listOf(" ", "a", "Z", ",", ".", "(", "\"", "你", "日", "ก", "é", "😀", "-", "?")
        repeat(2_000) {
            val segmentStart = random.nextLong(0, 5_000)
            val segmentEnd = segmentStart + random.nextLong(-100, 5_000)
            val tokens = List(random.nextInt(0, 12)) {
                val start = if (random.nextInt(5) == 0) -1 else random.nextLong(-100, 12_000)
                val end = if (random.nextInt(5) == 0) -1 else random.nextLong(-100, 12_000)
                val p = when (random.nextInt(10)) {
                    0 -> Float.NaN
                    1 -> random.nextFloat() * 3 - 1
                    else -> random.nextFloat()
                }
                val raw = if (random.nextBoolean()) {
                    ByteArray(random.nextInt(0, 5)) { random.nextInt(256).toByte() }
                } else {
                    (0 until random.nextInt(1, 4)).joinToString("") { alphabet.random(random) }.encodeToByteArray()
                }
                TimedToken(random.nextInt(0, 50_000), raw, start, end, p, 0f)
            }
            val words = WordAssembler.assemble(tokens, segmentStart, segmentEnd)
            val end = maxOf(segmentStart, segmentEnd)
            var previousStart = segmentStart
            for (word in words) {
                assertTrue(word.text.isNotEmpty() && word.text == word.text.trim(), "word '${word.text}'")
                assertTrue(word.startMs in segmentStart..end && word.endMs in word.startMs..end, "$word in $segmentStart..$end")
                assertTrue(word.startMs >= previousStart, "$word starts before $previousStart")
                assertTrue(word.probability in 0f..1f, "$word")
                previousStart = word.startMs
            }
        }
    }
}
