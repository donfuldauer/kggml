package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.TokenEvent
import kotlinx.coroutines.channels.SendChannel
import kotlinx.coroutines.flow.Flow

/**
 * Turns the [TokenEvent]s of one [LlamaEngine.chatEvents] generation into [ChatEvent]s (#407), on the engine thread.
 *
 * With a parser session (the agent add-on rendered the prompt, [ChatTemplateCache.takeSession]) every token id is fed to
 * llama.cpp's chat parser, which detokenizes it itself (the template's preserved tokens as their text, as llama-server
 * does) and returns the new reasoning and content bytes; without one ([ChatReasoning.RAW], or a builtin format) the
 * token texts are the content. Every native call of an event happens before its first suspension: while [out] is
 * suspended the engine may be closed (the token loop checks that after each event).
 *
 * @param takeSession the session of the rendered prompt; called once, at the first event.
 * @param prefill the content of the continued ASSISTANT message, `""` when the reply starts a new turn: the start of the
 *   raw reply's content (a parsed message includes it already).
 */
internal class ChatEventSink(
    private val bridge: NativeLlamaBridge,
    private val mode: ChatReasoning,
    private val prefill: String,
    private val takeSession: () -> Long,
    /** Whether the reply may hold tool calls (#408: [ChatOptions.tools]), which are then read after every feed. */
    private val tools: Boolean = false,
    private val out: suspend (ChatEvent) -> Unit,
) : TokenSink {
    private var session = 0L
    private var started = false

    /** The clock of the generation (#413), from [send]. */
    private lateinit var clock: GenerationClock
    private val raw = StringBuilder()
    private val one = IntArray(1)
    private val callIds = ToolCallIds()
    private var callsEmitted = 0

    /** Factory of [ChatEventSink]. */
    companion object {
        /**
         * The sink of one [LlamaEngine.chatEvents] generation of [conversation] into [out], parsing as [chatOptions]
         * asks with the parser session [templates] left from rendering it; a final ASSISTANT message is the prefill.
         */
        fun of(
            bridge: NativeLlamaBridge,
            chatOptions: ChatOptions,
            conversation: List<ChatMessage>,
            templates: ChatTemplateCache,
            out: SendChannel<ChatEvent>,
        ): ChatEventSink {
            val prefill = conversation.lastOrNull()?.takeIf { it.role == ChatRole.ASSISTANT }?.content.orEmpty()
            val tools = chatOptions.tools.isNotEmpty()
            return ChatEventSink(bridge, chatOptions.reasoning, prefill, templates::takeSession, tools) { out.send(it) }
        }
    }

    override suspend fun send(event: TokenEvent, clock: GenerationClock) {
        this.clock = clock
        when (event) {
            is TokenEvent.Token -> token(event)
            is TokenEvent.Completed -> completed(event)
            is TokenEvent.Error -> deliver(ChatEvent.Error(event.exception))
        }
    }

    /** Sends [event] to the collector; the time it waits there is not the generation's (#413). */
    private suspend fun deliver(event: ChatEvent) = clock.waiting { out(event) }

    /** Frees the parser session (engine thread, once the generation ended). */
    override fun release() {
        if (session != 0L) bridge.agent()?.sessionFree(session)
        session = 0L
    }

    private fun start() {
        if (started) return
        started = true
        if (mode != ChatReasoning.RAW) session = takeSession()
    }

    private suspend fun token(event: TokenEvent.Token) {
        start()
        if (session == 0L) {
            raw.append(event.text)
            if (event.text.isNotEmpty()) deliver(ChatEvent.ContentDelta(event.text))
            return
        }
        one[0] = event.tokenId
        val fed = bridge.requireAgent().sessionFeed(session, one, 1, final = false)
        bridge.check(fed.status, "kggml_llama_agent_session_feed")
        val calls = newToolCalls()
        // Every native call is done: only now may the events suspend.
        emit(fed)
        emitCalls(calls)
    }

    private suspend fun completed(event: TokenEvent.Completed) {
        start()
        val message = if (session == 0L) {
            ChatMessage.assistant(prefill + raw.toString())
        } else {
            val agent = bridge.requireAgent()
            val fed = agent.sessionFeed(session, one, 0, final = true)
            bridge.check(fed.status, "kggml_llama_agent_session_feed")
            val reasoning = agent.sessionMessage(session, LlamaAgentBridge.PART_REASONING)
                ?: throw bridge.nativeError(LlamaStatus.NATIVE_FAILURE, "kggml_llama_agent_session_message")
            val content = agent.sessionMessage(session, LlamaAgentBridge.PART_CONTENT)
                ?: throw bridge.nativeError(LlamaStatus.NATIVE_FAILURE, "kggml_llama_agent_session_message")
            val calls = newToolCalls()
            val allCalls = if (tools) readToolCalls() else emptyList()
            // Every native call is done: only now may the deltas suspend.
            emit(fed)
            emitCalls(calls)
            val thoughts = reasoning.decodeToString().takeIf { it.isNotEmpty() && mode == ChatReasoning.PARSE }
            ChatMessage.assistant(content.decodeToString(), thoughts, allCalls)
        }
        // Timed after the parser's final feed and the reply's decoding, which are part of the generation (#413).
        val timings = clock.timings(event.tokenCount)
        deliver(ChatEvent.Completed(ChatReply(message, event.stopReason, event.tokenCount, timings)))
    }

    /**
     * The tool calls completed since the last check, with their indices (#408; none without [tools]). Native calls only:
     * the caller emits them with [emitCalls] once every native call of the event is done.
     */
    private fun newToolCalls(): List<IndexedValue<ToolCall>> {
        val calls = if (tools) readToolCalls() else emptyList()
        val fresh = calls.withIndex().drop(callsEmitted)
        callsEmitted = maxOf(callsEmitted, calls.size)
        return fresh
    }

    /** The complete tool calls of the reply so far, a call without an id with its made-up one. */
    private fun readToolCalls(): List<ToolCall> {
        val json = bridge.requireAgent().sessionJson(session, LlamaAgentBridge.JSON_TOOL_CALLS)
            ?: throw bridge.nativeError(LlamaStatus.NATIVE_FAILURE, "kggml_llama_agent_session_json")
        return ChatTools.parseCalls(json.decodeToString(), callIds)
    }

    private suspend fun emitCalls(calls: List<IndexedValue<ToolCall>>) {
        for ((index, call) in calls) deliver(ChatEvent.ToolCallParsed(index, call))
    }

    /** Sends the deltas of [fed]: reasoning first (dropped by [ChatReasoning.HIDE]), then content. */
    private suspend fun emit(fed: LlamaAgentFeed) {
        val reasoning = fed.reasoning?.decodeToString().orEmpty()
        val content = fed.content?.decodeToString().orEmpty()
        if (reasoning.isNotEmpty() && mode == ChatReasoning.PARSE) deliver(ChatEvent.ReasoningDelta(reasoning))
        if (content.isNotEmpty()) deliver(ChatEvent.ContentDelta(content))
    }
}

/** The [ChatReply] of a [LlamaEngine.chatEvents] flow ([LlamaEngine.chatReply]); its [ChatEvent.Error] is thrown. */
internal suspend fun Flow<ChatEvent>.awaitReply(): ChatReply {
    var reply: ChatReply? = null
    collect { event ->
        when (event) {
            is ChatEvent.Completed -> reply = event.reply
            is ChatEvent.Error -> throw event.exception
            is ChatEvent.ReasoningDelta, is ChatEvent.ContentDelta, is ChatEvent.ToolCallParsed -> Unit
        }
    }
    return checkNotNull(reply) { "chatEvents ended without ChatEvent.Completed" }
}
