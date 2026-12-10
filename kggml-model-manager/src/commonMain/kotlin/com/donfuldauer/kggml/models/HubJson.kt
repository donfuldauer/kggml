package com.donfuldauer.kggml.models

/**
 * The small JSON reader and writer of the Hugging Face resolver (#294), so the module needs no serialization library
 * for the few fields it reads from the Hub API and its cache sidecars.
 *
 * [parse] is a strict RFC 8259 recursive-descent parser over UTF-8 into `Map<String, Any?>` (insertion ordered;
 * duplicate keys: the last wins), `List<Any?>`, `String`, `Long` (integers that fit), `Double` (other numbers),
 * `Boolean` and `null`. Nesting is limited to [MAX_DEPTH]. Every failure, including invalid UTF-8 and trailing
 * garbage, is a [HuggingFaceResponseException]: the input is untrusted.
 */
internal object HubJson {
    /** Deepest nesting of arrays and objects [parse] accepts. */
    const val MAX_DEPTH: Int = 32

    /** Parses one JSON document from UTF-8 [bytes]. */
    fun parse(bytes: ByteArray): Any? {
        val text = try {
            bytes.decodeToString(throwOnInvalidSequence = true)
        } catch (e: CharacterCodingException) {
            throw HuggingFaceResponseException("invalid JSON: not UTF-8", e)
        }
        return parse(text)
    }

    /** Parses one JSON document from [text]. */
    fun parse(text: String): Any? {
        val cursor = JsonCursor(text)
        cursor.skipWhitespace()
        val value = cursor.value(0)
        cursor.skipWhitespace()
        if (!cursor.atEnd()) cursor.fail("trailing characters")
        return value
    }

    /**
     * Writes a flat JSON object of [fields] (values: `String`, `Long`, `Int`, `Boolean` or `null`), in order.
     *
     * @throws IllegalArgumentException for another value type.
     */
    fun writeObject(fields: List<Pair<String, Any?>>): String = buildString {
        append('{')
        fields.forEachIndexed { i, (key, value) ->
            if (i > 0) append(',')
            appendString(key)
            append(':')
            when (value) {
                null -> append("null")
                is String -> appendString(value)
                is Long, is Int, is Boolean -> append(value.toString())
                else -> throw IllegalArgumentException("unsupported JSON value type for '$key'")
            }
        }
        append('}')
    }

    private fun StringBuilder.appendString(value: String) {
        append('"')
        for (c in value) {
            when {
                c == '"' -> append("\\\"")
                c == '\\' -> append("\\\\")
                c == '\n' -> append("\\n")
                c == '\r' -> append("\\r")
                c == '\t' -> append("\\t")
                c < ' ' || c == '\u007f' -> append("\\u").append(c.code.toString(HEX_RADIX).padStart(UNICODE_ESCAPE_DIGITS, '0'))
                else -> append(c)
            }
        }
        append('"')
    }
}

private const val HEX_RADIX = 16
private const val UNICODE_ESCAPE_DIGITS = 4
private const val WHITESPACE = " \t\n\r"
private val SIMPLE_ESCAPES = mapOf(
    '"' to '"',
    '\\' to '\\',
    '/' to '/',
    'b' to '\b',
    'f' to '\u000c',
    'n' to '\n',
    'r' to '\r',
    't' to '\t',
)

/** Position in the JSON text being parsed. */
private class JsonCursor(val s: String) {
    var i = 0

    fun atEnd(): Boolean = i >= s.length

    fun peek(): Char? = if (i < s.length) s[i] else null

    fun fail(what: String): Nothing = throw HuggingFaceResponseException("invalid JSON at offset $i: $what")

    fun skipWhitespace() {
        while (i < s.length && s[i] in WHITESPACE) i++
    }

    fun skipDigits() {
        while (i < s.length && s[i] in '0'..'9') i++
    }

    fun expect(c: Char) {
        if (peek() != c) fail("expected '$c'")
        i++
    }
}

private fun JsonCursor.value(depth: Int): Any? = when (val c = peek()) {
    null -> fail("unexpected end")
    '{' -> obj(depth + 1)
    '[' -> array(depth + 1)
    '"' -> string()
    't' -> literal("true", true)
    'f' -> literal("false", false)
    'n' -> literal("null", null)
    else -> if (c == '-' || c in '0'..'9') number() else fail("unexpected '$c'")
}

private fun JsonCursor.literal(word: String, result: Any?): Any? {
    if (!s.startsWith(word, i)) fail("expected $word")
    i += word.length
    return result
}

private fun JsonCursor.obj(depth: Int): Map<String, Any?> {
    if (depth > HubJson.MAX_DEPTH) fail("nested deeper than ${HubJson.MAX_DEPTH}")
    i++ // {
    val result = LinkedHashMap<String, Any?>()
    skipWhitespace()
    if (peek() == '}') {
        i++
    } else {
        do {
            skipWhitespace()
            if (peek() != '"') fail("expected an object key")
            val key = string()
            skipWhitespace()
            expect(':')
            skipWhitespace()
            result.remove(key) // duplicate keys: the last one wins, in its own position
            result[key] = value(depth)
            skipWhitespace()
            val separator = peek() ?: fail("unterminated object")
            i++
            if (separator != ',' && separator != '}') fail("expected ',' or '}'")
        } while (separator == ',')
    }
    return result
}

private fun JsonCursor.array(depth: Int): List<Any?> {
    if (depth > HubJson.MAX_DEPTH) fail("nested deeper than ${HubJson.MAX_DEPTH}")
    i++ // [
    val result = ArrayList<Any?>()
    skipWhitespace()
    if (peek() == ']') {
        i++
    } else {
        do {
            skipWhitespace()
            result += value(depth)
            skipWhitespace()
            val separator = peek() ?: fail("unterminated array")
            i++
            if (separator != ',' && separator != ']') fail("expected ',' or ']'")
        } while (separator == ',')
    }
    return result
}

private fun JsonCursor.string(): String {
    i++ // opening quote
    val out = StringBuilder()
    while (true) {
        val c = peek() ?: fail("unterminated string")
        i++
        when {
            c == '"' -> return out.toString()
            c == '\\' -> escape(out)
            c < ' ' -> fail("control character in string")
            else -> out.append(c)
        }
    }
}

private fun JsonCursor.escape(out: StringBuilder) {
    val e = peek() ?: fail("unterminated escape")
    i++
    val simple = SIMPLE_ESCAPES[e]
    when {
        simple != null -> out.append(simple)
        e == 'u' -> unicodeEscape(out)
        else -> fail("invalid escape '\\$e'")
    }
}

/** The code unit(s) of a `\uXXXX` escape (after the `u`); a surrogate must be a complete pair. */
private fun JsonCursor.unicodeEscape(out: StringBuilder) {
    val unit = hex4()
    if (unit.isLowSurrogate()) fail("unpaired surrogate")
    out.append(unit)
    if (unit.isHighSurrogate()) {
        if (!s.startsWith("\\u", i)) fail("unpaired surrogate")
        i += 2
        val low = hex4()
        if (!low.isLowSurrogate()) fail("unpaired surrogate")
        out.append(low)
    }
}

private fun JsonCursor.hex4(): Char {
    if (i + UNICODE_ESCAPE_DIGITS > s.length) fail("truncated \\u escape")
    var code = 0
    repeat(UNICODE_ESCAPE_DIGITS) {
        val digit = s[i++].digitToIntOrNull(HEX_RADIX) ?: fail("invalid \\u escape")
        code = code * HEX_RADIX + digit
    }
    return code.toChar()
}

private fun JsonCursor.number(): Any {
    val start = i
    if (peek() == '-') i++
    when (peek()) {
        '0' -> i++
        in '1'..'9' -> skipDigits()
        else -> fail("invalid number")
    }
    val fraction = fractionPart()
    val exponent = exponentPart()
    val token = s.substring(start, i)
    val integral = if (fraction || exponent) null else token.toLongOrNull()
    return integral ?: token.toDoubleOrNull()?.takeIf { it.isFinite() } ?: fail("number out of range")
}

/** Skips a `.digits` fraction; returns whether there was one. */
private fun JsonCursor.fractionPart(): Boolean {
    if (peek() != '.') return false
    i++
    if (peek() !in '0'..'9') fail("invalid fraction")
    skipDigits()
    return true
}

/** Skips an `e[+-]digits` exponent; returns whether there was one. */
private fun JsonCursor.exponentPart(): Boolean {
    if (peek() != 'e' && peek() != 'E') return false
    i++
    if (peek() == '+' || peek() == '-') i++
    if (peek() !in '0'..'9') fail("invalid exponent")
    skipDigits()
    return true
}
