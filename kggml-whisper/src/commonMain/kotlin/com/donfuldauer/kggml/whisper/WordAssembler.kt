package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.TranscriptionWord

/**
 * One decoded text token of a segment as the native layer reports it (#303): raw bytes (possibly part of a multi-byte
 * UTF-8 character) and its times in milliseconds from the start of the decoded buffer (`-1` when not computed).
 * Special tokens (`id >= whisper_token_eot`) never become a [TimedToken] ([RawTokenDataResult.textTokens]).
 */
internal class TimedToken(
    val id: Int,
    val bytes: ByteArray,
    val startMs: Long,
    val endMs: Long,
    val probability: Float,
    val logProbability: Float,
)

/**
 * Builds the words of a segment from its tokens (#303), after OpenAI's `whisper/timing.py`. Pure and deterministic.
 *
 * - Its input is the text tokens of a segment (special tokens are dropped before, [RawTokenDataResult.textTokens]).
 * - Tokens are first joined into units whose bytes form complete UTF-8, so a character split across tokens is never
 *   split again.
 * - A unit whose bytes start with a space starts a new word (the space is not part of the word).
 * - In scripts written without spaces (Han, Hiragana / Katakana, Thai, Lao, Tibetan, Myanmar, Khmer) every unit
 *   boundary next to such a character starts a new word (OpenAI's "split on Unicode"), whatever the language, so
 *   Latin words inside Japanese text stay words of their own. So does the boundary after full-width closing punctuation
 *   (`。，！？：、`), except at a `：` or `，` inside a number (`１０：３０`).
 * - A word made only of opening punctuation (`"'“¿([{-`) joins the next word, one made only of closing punctuation
 *   (`"'.。,，!！?？:：”)]}、`) the previous word. The ASCII quotes `"` and `'` can be either: in a segment, their 1st,
 *   3rd, ... lone occurrence opens and their 2nd, 4th, ... closes.
 * - Times: first token's start to last token's end, clamped to the segment and made monotonic (a start is never
 *   before the previous word's start, an end never before its start). A token without times takes the previous
 *   word's end. Probability: the mean of the tokens' probabilities.
 */
internal object WordAssembler {
    private const val SPACE: Byte = 0x20
    private const val PREPEND = "\"'“¿([{-"
    private const val APPEND = "\"'.。,，!！?？:：”)]}、"
    private const val FULL_WIDTH_APPEND = "。，！？：、"
    private const val NUMBER_SEPARATORS = "：，"
    private const val AMBIGUOUS_QUOTES = "\"'"

    /** The words of a segment spanning [segmentStartMs]..[segmentEndMs] (ms, same origin as the token times). */
    fun assemble(tokens: List<TimedToken>, segmentStartMs: Long, segmentEndMs: Long): List<TranscriptionWord> {
        val units = units(tokens)
        val words = mergePunctuation(split(units))
        return timed(words, segmentStartMs, maxOf(segmentStartMs, segmentEndMs))
    }

    /** A token's (start, end) clamped to the segment; a token without times takes [fallbackMs]. */
    fun tokenSpan(token: TimedToken, segmentStartMs: Long, segmentEndMs: Long, fallbackMs: Long): Pair<Long, Long> {
        val end = maxOf(segmentStartMs, segmentEndMs)
        val start = (if (token.startMs >= 0) token.startMs else fallbackMs).coerceIn(segmentStartMs, end)
        val stop = (if (token.endMs >= 0) token.endMs else start).coerceIn(start, end)
        return start to stop
    }

    /** Tokens joined until their bytes form complete UTF-8. */
    private class Unit(val tokens: List<TimedToken>, val bytes: ByteArray) {
        val text: String = bytes.decodeToString()
        val startsWithSpace: Boolean get() = bytes.isNotEmpty() && bytes[0] == SPACE
    }

    /**
     * A word as [pieces] of units: one piece per space-separated word, more once punctuation words are merged in
     * (each piece's own leading space is dropped, so `" ("` + `" Hello"` reads `"(Hello"`).
     */
    private class Word(first: Unit) {
        val pieces: MutableList<MutableList<Unit>> = mutableListOf(mutableListOf(first))
        val tokens: List<TimedToken> get() = pieces.flatten().flatMap { it.tokens }

        /** A lone ASCII quote that closes a quote (see [markClosingQuotes]). */
        var closingQuote: Boolean = false
        val text: String
            get() = pieces.joinToString("") { piece ->
                piece.fold(ByteArray(0)) { acc, u -> acc + u.bytes }.decodeToString().trim()
            }
    }

    private fun units(tokens: List<TimedToken>): List<Unit> {
        val result = ArrayList<Unit>()
        val pending = ArrayList<TimedToken>()
        var bytes = ByteArray(0)
        for (token in tokens) {
            pending += token
            bytes += token.bytes
            if (!Utf8.endsIncomplete(bytes)) {
                result += Unit(pending.toList(), bytes)
                pending.clear()
                bytes = ByteArray(0)
            }
        }
        if (pending.isNotEmpty()) result += Unit(pending.toList(), bytes) // still incomplete: decoded leniently (U+FFFD)
        return result
    }

    private fun split(units: List<Unit>): List<Word> {
        val words = ArrayList<Word>()
        var previous: Unit? = null
        for (unit in units) {
            val boundary = previous == null || unit.startsWithSpace ||
                Utf8.isUnspaced(Utf8.firstCodePoint(unit.text)) || Utf8.isUnspaced(Utf8.lastCodePoint(previous.text)) ||
                endsAtPunctuation(words.last(), previous, unit)
            if (boundary) words += Word(unit) else words.last().pieces.last() += unit
            previous = unit
        }
        return words
    }

    /** `true` if [word] ends (in its unit [last]) with full-width punctuation that is not inside a number [next] continues. */
    private fun endsAtPunctuation(word: Word, last: Unit, next: Unit): Boolean {
        val punctuation = last.text.lastOrNull()
        if (punctuation == null || punctuation !in FULL_WIDTH_APPEND) return false
        val beforePunctuation = word.text.dropLast(1).lastOrNull()
        return punctuation !in NUMBER_SEPARATORS || beforePunctuation?.isDigit() != true || next.text.firstOrNull()?.isDigit() != true
    }

    private fun mergePunctuation(input: List<Word>): List<Word> {
        val words = input.toMutableList()
        markClosingQuotes(words)
        var i = words.size - 2
        while (i >= 0) {
            if (only(words[i].text, PREPEND) && !words[i].closingQuote) {
                words[i + 1].pieces.addAll(0, words[i].pieces)
                words.removeAt(i)
            }
            i--
        }
        i = 1
        while (i < words.size) {
            val word = words[i]
            if (only(word.text, APPEND) && (word.closingQuote || !only(word.text, AMBIGUOUS_QUOTES))) {
                words[i - 1].pieces.addAll(word.pieces)
                words.removeAt(i)
            } else {
                i++
            }
        }
        return words
    }

    /** Flags the lone `"` / `'` words that close a quote: every 2nd occurrence of the same quote character. */
    private fun markClosingQuotes(words: List<Word>) {
        val open = mutableSetOf<String>()
        for (word in words) {
            val text = word.text
            if (text.length != 1 || text[0] !in AMBIGUOUS_QUOTES) continue
            word.closingQuote = !open.add(text)
            if (word.closingQuote) open.remove(text)
        }
    }

    private fun timed(words: List<Word>, segmentStartMs: Long, segmentEndMs: Long): List<TranscriptionWord> {
        val result = ArrayList<TranscriptionWord>(words.size)
        var previousStart = segmentStartMs
        var previousEnd = segmentStartMs
        for (word in words) {
            val text = word.text
            if (text.isEmpty()) continue
            val tokens = word.tokens
            val (first, _) = tokenSpan(tokens.first(), segmentStartMs, segmentEndMs, previousEnd)
            val start = maxOf(first, previousStart)
            val lastEnd = tokens.last().endMs
            val end = (if (lastEnd >= 0) lastEnd else start).coerceIn(start, segmentEndMs)
            val mean = tokens.map { it.probability.toDouble() }.average().toFloat()
            val probability = if (mean.isNaN()) 0f else mean.coerceIn(0f, 1f)
            result += TranscriptionWord(text = text, startMs = start, endMs = end, probability = probability)
            previousStart = start
            previousEnd = end
        }
        return result
    }

    private fun only(text: String, set: String): Boolean = text.isNotEmpty() && text.all { it in set }
}
