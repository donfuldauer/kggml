package com.donfuldauer.kggml.benchmark

import kotlin.io.encoding.Base64

/**
 * Encodes a report as `KGGML_BENCH|<runId>|<index>|<count>|<base64 chunk>` lines.
 *
 * Every place a benchmark runs has a text log but not every one has a way to pull files: Gradle test output (JVM, iOS
 * simulator), logcat (emulators, Sauce Labs Espresso device logs), the iOS syslog (Sauce Labs XCUITest device logs).
 * Chunks stay below the iOS syslog (~1 KB) and logcat (~4 KB) line limits, base64 survives any log prefix or line wrapping of the line's
 * other parts, and `scripts/bench/collect_results.py` reassembles them from any log or JUnit XML.
 */
object ResultEmitter {
    /** Prefix of report lines. */
    const val PREFIX: String = "KGGML_BENCH"

    /** Prefix of human-readable progress lines (ignored by the collector). */
    const val PROGRESS_PREFIX: String = "KGGML_BENCH_PROGRESS"

    /** Base64 characters per line. */
    const val CHUNK_SIZE: Int = 800

    /** The report lines for [json]. */
    fun lines(runId: String, json: String): List<String> {
        require(runId.isNotEmpty() && runId.none { it == '|' || it.isWhitespace() }) { "invalid runId '$runId'" }
        val encoded = Base64.Default.encode(json.encodeToByteArray())
        val chunks = encoded.chunked(CHUNK_SIZE).ifEmpty { listOf("") }
        return chunks.mapIndexed { i, chunk -> "$PREFIX|$runId|${i + 1}|${chunks.size}|$chunk" }
    }

    /** Reassembles the report of [runId] from log [lines] (any prefix before [PREFIX] is ignored); `null` if incomplete. */
    fun decode(runId: String, lines: List<String>): String? {
        val pattern = Regex("""$PREFIX\|${Regex.escape(runId)}\|(\d+)\|(\d+)\|([A-Za-z0-9+/=]*)""")
        val parts = lines.mapNotNull { pattern.find(it) }.associate { m ->
            m.groupValues[1].toInt() to (m.groupValues[2].toInt() to m.groupValues[3])
        }
        val count = parts.values.firstOrNull()?.first ?: 0
        val complete = count > 0 && (1..count).all { it in parts }
        return if (complete) {
            Base64.Default.decode((1..count).joinToString("") { parts.getValue(it).second }).decodeToString()
        } else {
            null
        }
    }
}
