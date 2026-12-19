package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.ChatTool
import com.donfuldauer.kggml.llama.ToolCall
import com.donfuldauer.kggml.samples.showcase.formatDecimal

/**
 * The chat's tool-calling demo (#408): a calculator and a clock the model may call (`ChatOptions.tools`). The SDK only
 * parses the calls; the app runs them ([run]) and passes the results back as `ChatMessage.tool` messages.
 *
 * @property now the current date and time, as text, for [CURRENT_TIME].
 */
@OptIn(ExperimentalKggmlApi::class)
class ShowcaseTools(private val now: () -> String) {
    /** The tools offered to the model. */
    val tools: List<ChatTool> = listOf(
        ChatTool(
            name = CALCULATOR,
            description = "Evaluates an arithmetic expression with + - * / and parentheses, e.g. (12.5 + 3) * 4",
            parametersJsonSchema = """{"type": "object", "properties": {"expression": {"type": "string",""" +
                """ "description": "the expression"}}, "required": ["expression"]}""",
        ),
        ChatTool(name = CURRENT_TIME, description = "Returns the current date and time (UTC, ISO 8601)"),
    )

    /** Runs [call] and returns its result for the model: a value, or an error it can read. */
    fun run(call: ToolCall): String = when (call.name) {
        CALCULATOR -> stringArgument(call.argumentsJson, "expression")
            ?.let { expression -> runCatching { formatNumber(Calculator(expression).evaluate()) }.getOrElse { "error: ${it.message}" } }
            ?: "error: missing \"expression\""
        CURRENT_TIME -> now()
        else -> "error: unknown tool ${call.name}"
    }

    companion object {
        /** The calculator's tool name. */
        const val CALCULATOR: String = "calculator"

        /** The clock's tool name. */
        const val CURRENT_TIME: String = "current_time"

        /** Most rounds of tool calls in one turn before the chat stops calling them. */
        const val MAX_ROUNDS: Int = 4

        private const val DECIMALS = 6

        /** The string member [name] of the JSON object [json], or `null` (a tiny reader: the showcase has no JSON library). */
        internal fun stringArgument(json: String, name: String): String? {
            val key = Regex("\"" + Regex.escape(name) + "\"\\s*:\\s*\"((?:[^\"\\\\]|\\\\.)*)\"").find(json) ?: return null
            return key.groupValues[1].replace(Regex("\\\\(.)")) { it.groupValues[1] }
        }

        /** [value] without a trailing `.0` and with at most six decimals. */
        internal fun formatNumber(value: Double): String {
            require(value.isFinite()) { "the result is not a finite number" }
            val whole = value.toLong()
            return if (whole.toDouble() == value) whole.toString() else formatDecimal(value, DECIMALS).trimEnd('0').trimEnd('.')
        }
    }
}

/** A recursive-descent evaluator of `+ - * /`, unary minus, parentheses and decimal numbers. */
internal class Calculator(private val text: String) {
    private var at = 0

    /** The value of the whole expression; throws [IllegalArgumentException] when it is not one. */
    fun evaluate(): Double {
        require(text.length <= MAX_LENGTH) { "the expression is too long" }
        val value = sum()
        skipSpaces()
        require(at == text.length) { "unexpected '${text[at]}' at ${at + 1}" }
        return value
    }

    private fun sum(): Double {
        var value = product()
        while (true) {
            value = when (next()) {
                '+' -> value + product()
                '-' -> value - product()
                else -> return value.also { at-- }
            }
        }
    }

    private fun product(): Double {
        var value = factor()
        while (true) {
            value = when (next()) {
                '*' -> value * factor()
                '/' -> factor().let { divisor ->
                    require(divisor != 0.0) { "division by zero" }
                    value / divisor
                }
                else -> return value.also { at-- }
            }
        }
    }

    private fun factor(): Double {
        skipSpaces()
        require(at < text.length) { "the expression ends too early" }
        return when (text[at]) {
            '-' -> {
                at++
                -factor()
            }
            '(' -> {
                at++
                val value = sum()
                require(next() == ')') { "missing ')'" }
                value
            }
            else -> number()
        }
    }

    private fun number(): Double {
        val start = at
        while (at < text.length && (text[at].isDigit() || text[at] == '.')) at++
        require(at > start) { "expected a number at ${start + 1}" }
        return requireNotNull(text.substring(start, at).toDoubleOrNull()) { "invalid number at ${start + 1}" }
    }

    /** The next non-space character (advancing past it), or NUL at the end (still advancing, so `at--` undoes it). */
    private fun next(): Char {
        skipSpaces()
        return text.getOrElse(at++) { END }
    }

    private fun skipSpaces() {
        while (at < text.length && text[at].isWhitespace()) at++
    }

    private companion object {
        const val MAX_LENGTH = 1000
        const val END = '\u0000'
    }
}
