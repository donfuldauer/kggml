package com.donfuldauer.kggml.benchmark

/**
 * A minimal JSON value model and writer for benchmark reports (no serialization plugin or library: the harness must
 * build on every target with the SDK's own dependencies only).
 */
sealed interface Json {
    /** A JSON string. */
    data class Str(val value: String) : Json

    /** A JSON number; non-finite values are written as `null`. */
    data class Num(val value: Double) : Json

    /**
     * A JSON number written at full precision (no 4-decimal rounding), for values a verdict is recomputed from
     * (#347: KL divergences of 0.001, thresholds of 0.02); non-finite values are written as `null`.
     */
    data class Exact(val value: Double) : Json

    /** A JSON integer. */
    data class Int64(val value: Long) : Json

    /** A JSON boolean. */
    data class Bool(val value: Boolean) : Json

    /** JSON `null`. */
    data object Null : Json

    /** A JSON array. */
    data class Arr(val items: List<Json>) : Json

    /** A JSON object, written in insertion order. */
    data class Obj(val fields: List<Pair<String, Json>>) : Json

    companion object {
        /** An object from [fields]; `null` values are written as JSON `null`. */
        fun obj(vararg fields: Pair<String, Any?>): Obj = Obj(fields.map { (k, v) -> k to of(v) })

        /** Converts a Kotlin value (string, number, boolean, null, list, map, [Json]) to [Json]. */
        fun of(value: Any?): Json = when (value) {
            null -> Null
            is Json -> value
            is String -> Str(value)
            is Boolean -> Bool(value)
            is Int -> Int64(value.toLong())
            is Long -> Int64(value)
            is Float -> Num(value.toDouble())
            is Double -> Num(value)
            is Enum<*> -> Str(value.name)
            is Map<*, *> -> Obj(value.entries.map { (k, v) -> k.toString() to of(v) })
            is Iterable<*> -> Arr(value.map(::of))
            else -> Str(value.toString())
        }
    }
}

/** Compact JSON text of this value. */
fun Json.encode(): String = StringBuilder().also { appendTo(it) }.toString()

private fun Json.appendTo(out: StringBuilder) {
    when (this) {
        is Json.Str -> appendString(out, value)
        is Json.Num -> out.append(if (value.isFinite()) formatNumber(value) else "null")
        is Json.Exact -> out.append(if (value.isFinite()) value.toString() else "null")
        is Json.Int64 -> out.append(value)
        is Json.Bool -> out.append(value)
        Json.Null -> out.append("null")
        is Json.Arr -> {
            out.append('[')
            items.forEachIndexed { i, item ->
                if (i > 0) out.append(',')
                item.appendTo(out)
            }
            out.append(']')
        }
        is Json.Obj -> {
            out.append('{')
            fields.forEachIndexed { i, (key, value) ->
                if (i > 0) out.append(',')
                appendString(out, key)
                out.append(':')
                value.appendTo(out)
            }
            out.append('}')
        }
    }
}

/** Numbers with at most 4 decimals (milliseconds and rates do not need more), no exponent for normal magnitudes. */
private fun formatNumber(value: Double): String {
    val rounded = kotlin.math.round(value * 10_000) / 10_000
    val text = rounded.toString()
    return if (text.endsWith(".0")) text.dropLast(2) else text
}

private const val HEX_RADIX = 16
private const val UNICODE_ESCAPE_DIGITS = 4

private fun appendString(out: StringBuilder, value: String) {
    out.append('"')
    for (c in value) {
        when (c) {
            '"' -> out.append("\\\"")
            '\\' -> out.append("\\\\")
            '\n' -> out.append("\\n")
            '\r' -> out.append("\\r")
            '\t' -> out.append("\\t")
            else ->
                if (c <
                    ' '
                ) {
                    out.append("\\u").append(c.code.toString(HEX_RADIX).padStart(UNICODE_ESCAPE_DIGITS, '0'))
                } else {
                    out.append(c)
                }
        }
    }
    out.append('"')
}
