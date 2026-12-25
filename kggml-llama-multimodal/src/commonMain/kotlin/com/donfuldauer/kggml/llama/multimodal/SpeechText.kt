package com.donfuldauer.kggml.llama.multimodal

/**
 * Splits text into the segments [SpeechSynthesizer] speaks one after another: sentences, so that the first audio is
 * ready after the first sentence, and parts of a sentence (at clauses, else between words, else between characters)
 * when it is longer than [maxBytes] of UTF-8. Segments without a letter or digit have nothing to say and are dropped.
 */
internal class SpeechText(private val maxBytes: Int) {
    init {
        require(maxBytes >= MAX_UTF8_BYTES) { "maxBytes must hold one character" }
    }

    fun segments(text: String): List<String> = sentences(text).flatMap(::fit).filter { part -> part.any(Char::isLetterOrDigit) }

    private fun sentences(text: String): List<String> {
        val out = mutableListOf<String>()
        var start = 0
        var i = 0
        while (i < text.length) {
            val end = sentenceEnd(text, start, i)
            if (end > 0) {
                out += text.substring(start, end).trim()
                start = end
                i = end
            } else {
                i++
            }
        }
        out += text.substring(start).trim()
        return out.filter { it.isNotEmpty() }
    }

    /** The end of the sentence [start] begins, when the character at [at] ends it (closing quotes included), else 0. */
    private fun sentenceEnd(text: String, start: Int, at: Int): Int {
        return when (text[at]) {
            '\n', '\r', '\u0000' -> at + 1
            in FULL_WIDTH_ENDS -> skipClosing(text, at + 1)
            in ENDS -> endBeforeSpace(text, start, at)
            else -> 0
        }
    }

    /** [sentenceEnd] for a mark that also occurs inside sentences: it ends one only before a space or the text's end. */
    private fun endBeforeSpace(text: String, start: Int, at: Int): Int {
        val end = skipClosing(text, at + 1)
        val next = (end until text.length).firstOrNull { !text[it].isWhitespace() }
        return when {
            next == null -> text.length
            next == end -> 0 // "3.5", "example.com", "?!" (its last character ends the sentence)
            text[at] == '.' && (text[next].isLowerCase() || isAbbreviation(text, start, at)) -> 0
            else -> end
        }
    }

    private fun skipClosing(text: String, from: Int): Int {
        var end = from
        while (end < text.length && text[end] in CLOSING) end++
        return end
    }

    /** Whether the word before the full stop at [dot] is an initial ("J.") or a title ("Dr."). */
    private fun isAbbreviation(text: String, start: Int, dot: Int): Boolean {
        var from = dot
        while (from > start && text[from - 1].isLetter()) from--
        val word = text.substring(from, dot)
        return (word.length == 1 && word != "I" && word[0].isUpperCase()) || word.lowercase() in ABBREVIATIONS
    }

    private fun fit(sentence: String): List<String> {
        val out = mutableListOf<String>()
        var start = 0
        while (true) {
            val limit = prefixWithin(sentence, start)
            if (limit == sentence.length) break
            val cut = cutAt(sentence, start, limit)
            out += sentence.substring(start, cut).trim()
            start = cut
            while (start < sentence.length && sentence[start].isWhitespace()) start++
        }
        out += sentence.substring(start)
        return out
    }

    /** End of the longest part of [text] from [start] with at most [maxBytes] UTF-8 bytes, never inside a surrogate pair. */
    private fun prefixWithin(text: String, start: Int): Int {
        var bytes = 0
        var i = start
        while (i < text.length) {
            val pair = text[i].isHighSurrogate() && i + 1 < text.length && text[i + 1].isLowSurrogate()
            bytes += when {
                pair -> MAX_UTF8_BYTES
                text[i].code < TWO_BYTES_FROM -> 1
                text[i].code < THREE_BYTES_FROM -> 2
                else -> MAX_UTF8_BYTES - 1
            }
            if (bytes > maxBytes) return i
            i += if (pair) 2 else 1
        }
        return i
    }

    /** Where to cut [text], which fits from [start] to [limit]: after the last clause, else word, else at [limit]. */
    private fun cutAt(text: String, start: Int, limit: Int): Int {
        // Not in the first third: a tiny first part sounds worse than a cut between words.
        val clause = (limit - 1 downTo start + (limit - start) / SHORTEST_PART).firstOrNull {
            text[it] in FULL_WIDTH_CLAUSES || (text[it] in CLAUSES && text[it + 1].isWhitespace())
        }
        if (clause != null) return clause + 1
        val space = (limit downTo start + 1).firstOrNull { text[it].isWhitespace() }
        return space ?: limit
    }

    private companion object {
        const val MAX_UTF8_BYTES = 4
        const val TWO_BYTES_FROM = 0x80
        const val THREE_BYTES_FROM = 0x800
        const val SHORTEST_PART = 3
        const val ENDS = ".!?\u2026"
        const val FULL_WIDTH_ENDS = "\u3002\uFF01\uFF1F"
        const val CLAUSES = ",;:\u2013\u2014"
        const val FULL_WIDTH_CLAUSES = "\uFF0C\u3001\uFF1B\uFF1A"
        const val CLOSING = "\"')]\u201D\u2019\u00BB\u300D\u300F*_"
        val ABBREVIATIONS = setOf("mr", "mrs", "ms", "dr", "prof", "st", "vs", "jr", "sr", "fig")
    }
}
