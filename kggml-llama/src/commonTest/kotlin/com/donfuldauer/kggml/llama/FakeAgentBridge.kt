package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.testing.ConcurrentLog

/** One `sessionInit` of [FakeAgentBridge]: the templates and the conversation. */
internal data class AgentSessionCall(
    val templates: Long,
    val roles: List<Int>,
    val contents: List<String>,
    val reasonings: List<String?>,
    val generation: Int,
    val enableThinking: Int,
    val variablesJson: String?,
    val toolsJson: String? = null,
)

/**
 * In-memory stand-in for the agent add-on's C ABI (#407), sharing [host]'s handle tracking ("agent-templates",
 * "agent-session") and token vocabulary.
 *
 * - Templates: [templatesInit] fails with INVALID_ARGUMENT for a source containing `{% bad`.
 * - Rendering: as [FakeLlamaBridge]'s templates, but prefixed with `agent:` (so tests see which renderer ran).
 * - Parsing: the reply's bytes (token `b + BYTE_BASE` is byte `b`) are reasoning when they start with `<think>`, up to
 *   `</think>`, and content after it; text that may still become a marker is held back until it cannot. A continued
 *   message (generation CONTINUE) starts the content. [feedStatus] injects feed failures; [promptMissing],
 *   [messageMissing] and [contentMissing] (content part only) make [sessionPrompt] / [sessionMessage] fail (null).
 * - Tool calls (#408): `[[name|arguments]]` in the content is a call (not content); an unclosed `[[` is held back. Every
 *   closed call is complete. [constraintsJson] is every session's constraints document; [countFails] / [callsMissing] /
 *   [constraintsMissing] make [sessionToolCallCount] / [sessionJson] fail; [callIds] gives the calls ids.
 */
internal class FakeAgentBridge(private val host: FakeLlamaBridge) : LlamaAgentBridge {
    val sessions = ConcurrentLog<AgentSessionCall>()
    var feedStatus: Int = LlamaStatus.OK
    var promptMissing: Boolean = false
    var messageMissing: Boolean = false
    var contentMissing: Boolean = false
    var constraintsJson: String = DEFAULT_CONSTRAINTS
    var countFails: Boolean = false
    var callsMissing: Boolean = false
    var constraintsMissing: Boolean = false
    var callIds: Boolean = false
    private var lastErrorText = ""
    private val state = HashMap<Long, Session>()

    private class Session(val prompt: String, val prefill: String) {
        val bytes = mutableListOf<Byte>()
        val emitted = arrayOf("", "")
        var final = false
    }

    override fun version(): String = host.moduleVersion()

    override fun lastError(): String = lastErrorText

    override fun templatesInit(model: Long, source: ByteArray?): LlamaAgentHandle {
        host.checkLive(model, "model")
        if (source?.decodeToString()?.contains("{% bad") == true) {
            lastErrorText = "agent: unexpected end of template"
            return LlamaAgentHandle(LlamaStatus.INVALID_ARGUMENT)
        }
        return LlamaAgentHandle(LlamaStatus.OK, host.alloc("agent-templates"))
    }

    override fun templatesFree(templates: Long) = host.release(templates, "agent-templates")

    override fun sessionInit(templates: Long, request: LlamaAgentRequest): LlamaAgentHandle {
        host.checkLive(templates, "agent-templates")
        val contents = request.contents.map { it.decodeToString() }
        val reasonings = request.reasonings.map { it?.decodeToString() }
        sessions.add(
            AgentSessionCall(
                templates,
                request.roles.toList(),
                contents,
                reasonings,
                request.generation,
                request.enableThinking,
                request.variablesJson?.decodeToString(),
                request.toolsJson?.decodeToString(),
            ),
        )
        val continues = request.generation == LlamaChatAbi.GENERATION_CONTINUE
        val prompt = buildString {
            append("agent:")
            val head = if (continues) contents.size - 1 else contents.size
            for (i in 0 until head) {
                val name = ROLE_NAMES.getValue(request.roles[i])
                append("<$name>").append(reasonings[i]?.let { "<think>$it</think>" }.orEmpty()).append(contents[i]).append("</$name>")
            }
            if (request.generation != LlamaChatAbi.GENERATION_NONE) append("<assistant>")
            if (continues) append(contents.last())
        }
        val handle = host.alloc("agent-session")
        state[handle] = Session(prompt, if (continues) contents.last() else "")
        return LlamaAgentHandle(LlamaStatus.OK, handle)
    }

    override fun sessionFree(session: Long) {
        host.release(session, "agent-session")
        state.remove(session)
    }

    override fun sessionPrompt(session: Long): ByteArray? {
        host.checkLive(session, "agent-session")
        if (promptMissing) return null
        return state.getValue(session).prompt.encodeToByteArray()
    }

    override fun sessionFeed(session: Long, tokens: IntArray, count: Int, final: Boolean): LlamaAgentFeed {
        host.checkLive(session, "agent-session")
        if (feedStatus != LlamaStatus.OK) {
            lastErrorText = "agent: parser failure"
            return LlamaAgentFeed(feedStatus)
        }
        val s = state.getValue(session)
        check(!s.final) { "feed after the final feed" }
        s.final = final
        for (i in 0 until count) s.bytes += (tokens[i] - FakeLlamaBridge.BYTE_BASE).toByte()
        val (reasoning, content) = parse(s)
        val deltas = arrayOf(reasoning, content).mapIndexed { part, text ->
            val before = s.emitted[part]
            if (text.length > before.length &&
                text.startsWith(before)
            ) {
                text.substring(before.length).also { s.emitted[part] = text }
            } else {
                null
            }
        }
        return LlamaAgentFeed(LlamaStatus.OK, deltas[0]?.encodeToByteArray(), deltas[1]?.encodeToByteArray())
    }

    override fun sessionMessage(session: Long, part: Int): ByteArray? {
        host.checkLive(session, "agent-session")
        if (messageMissing || (contentMissing && part == LlamaAgentBridge.PART_CONTENT)) return null
        val (reasoning, content) = parse(state.getValue(session))
        val prefill = state.getValue(session).prefill
        return (if (part == LlamaAgentBridge.PART_REASONING) reasoning else prefill + content).encodeToByteArray()
    }

    override fun sessionToolCallCount(session: Long): Int {
        host.checkLive(session, "agent-session")
        if (countFails) return -1
        return calls(state.getValue(session)).size
    }

    override fun sessionJson(session: Long, what: Int): ByteArray? {
        host.checkLive(session, "agent-session")
        return when (what) {
            LlamaAgentBridge.JSON_CONSTRAINTS -> constraintsJson.takeUnless { constraintsMissing }
            LlamaAgentBridge.JSON_TOOL_CALLS -> if (callsMissing) {
                null
            } else {
                calls(state.getValue(session)).mapIndexed { i, (name, arguments) ->
                    val id = if (callIds) "id$i" else ""
                    "{\"id\":\"$id\",\"name\":\"$name\",\"arguments\":${quote(arguments)}}"
                }.joinToString(",", "[", "]")
            }
            else -> null
        }?.encodeToByteArray()
    }

    /** The closed `[[name|arguments]]` calls of the content so far. */
    private fun calls(s: Session): List<Pair<String, String>> =
        CALL.findAll(parse(s, keepCalls = true).second).map { it.groupValues[1] to it.groupValues[2] }.toList()

    /**
     * (reasoning, content) of what [s] received so far, holding back a possible marker start unless final; the content
     * without its tool calls (and an unclosed one) unless [keepCalls].
     */
    private fun parse(s: Session, keepCalls: Boolean = false): Pair<String, String> {
        val (reasoning, content) = parseThinking(s)
        if (keepCalls) return reasoning to content
        val open = if (s.final) -1 else content.indexOf("[[", startIndex = CALL.findAll(content).lastOrNull()?.range?.last?.plus(1) ?: 0)
        val closed = if (open >= 0) content.substring(0, open) else content
        val held = if (open < 0 && !s.final && closed.endsWith("[")) closed.dropLast(1) else closed
        return reasoning to CALL.replace(held, "")
    }

    private fun parseThinking(s: Session): Pair<String, String> {
        val text = s.bytes.toByteArray().decodeToString()
        val open = "<think>"
        val close = "</think>"
        if (!text.startsWith(open)) {
            if (!s.final && open.startsWith(text)) return "" to ""
            return "" to text
        }
        val end = text.indexOf(close, open.length)
        if (end < 0) {
            val body = text.substring(open.length)
            val hold = if (s.final) 0 else (close.length - 1 downTo 1).firstOrNull { body.endsWith(close.substring(0, it)) } ?: 0
            return body.substring(0, body.length - hold) to ""
        }
        return text.substring(open.length, end) to text.substring(end + close.length)
    }

    companion object {
        private val ROLE_NAMES = mapOf(
            LlamaChatAbi.ROLE_SYSTEM to "system",
            LlamaChatAbi.ROLE_USER to "user",
            LlamaChatAbi.ROLE_ASSISTANT to "assistant",
            LlamaAgentBridge.ROLE_TOOL to "tool",
        )

        private val CALL = Regex("\\[\\[([^|\\]]*)\\|(.*?)\\]\\]")

        /** A lazy grammar triggered by `[[`, and the stop string `<stop>`. */
        const val DEFAULT_CONSTRAINTS: String = "{\"grammar\":\"root ::= [a-z]+\",\"lazy\":true,\"trigger_patterns\":[\"\\\\[\\\\[\"]," +
            "\"trigger_tokens\":[7],\"prefill\":[1,2],\"stops\":[\"<stop>\",\"\"]}"

        private fun quote(text: String): String = "\"" + text.replace("\\", "\\\\").replace("\"", "\\\"") + "\""
    }
}
