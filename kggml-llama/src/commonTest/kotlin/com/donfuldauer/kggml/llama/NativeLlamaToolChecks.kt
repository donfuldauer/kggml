package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.toList

// The tool-calling checks of NativeLlamaEngineContract (the kggml-llama-agent add-on, #408) on its tiny chat model,
// apart so the contract stays readable.

/**
 * The tiny chat model's format with tools: their names in a `tools` turn, and each call of an assistant message as
 * `<tool_call>{"name": ..., "arguments": ...}</tool_call>` (the Hermes / Qwen format llama.cpp's chat layer knows).
 */
internal val TOOLS_TEMPLATE: ChatTemplate = ChatTemplate.Jinja(
    "{{ bos_token }}{% if tools %}tools{% for t in tools %} {{ t['function']['name'] }}{% endfor %}</s>{% endif %}" +
        "{% for m in messages %}{{ m['role'] }} {% if m['tool_calls'] %}{% for c in m['tool_calls'] %}<tool_call>" +
        "{{ {'name': c['function']['name'], 'arguments': c['function']['arguments']} | tojson }}</tool_call>" +
        "{% endfor %}{% else %}{{ m['content'] }}{% endif %}</s>{% endfor %}" +
        "{% if add_generation_prompt %}assistant {% endif %}",
)

/** A tool without parameters, so the forced call is short in the tiny model's letters-and-bytes vocabulary. */
private val PING = ChatTool("ping", "Answers pong")

/** [checkReasoning] with [twoLetters], then [checkToolCalls], each on a fresh tiny chat model from [newEngine]. */
internal suspend fun checkReasoningAndToolCalls(twoLetters: GenerationOptions, newEngine: suspend () -> LlamaEngine) {
    newEngine().use { it.checkReasoning(twoLetters) }
    newEngine().use { it.checkToolCalls() }
}

/**
 * A real-engine round trip on the tiny chat model [this]. Its random weights never start a call by themselves, so the
 * call parsing on its vocabulary is checked by CTest (`LlamaAgentModel`); here the engine applies the call grammar to
 * the real sampler (lazy for [ToolChoice.Auto]; for [ToolChoice.Required] past the generation prompt, the prefill),
 * sends an earlier call and its result back through the template, and keeps tools and a user grammar exclusive.
 */
internal suspend fun LlamaEngine.checkToolCalls() {
    val engine = this
    val messages = listOf(ChatMessage.user("ab"))
    val short = GenerationOptions.GREEDY.copy(maxTokens = 24)
    for (choice in listOf(ToolChoice.Auto, ToolChoice.Required, ToolChoice.Named("ping"))) {
        val options = ChatOptions(TOOLS_TEMPLATE, tools = listOf(PING), toolChoice = choice)
        val events = engine.chatEvents(messages, short, options).toList()
        val reply = assertIs<ChatEvent.Completed>(events.last(), "$choice: $events").reply
        assertTrue(reply.tokenCount in 1..24, "$choice: $reply")
        // Whatever the model wrote, a call would have been parsed out of the content.
        assertTrue("<tool_call>" !in reply.message.content, "$choice: $reply")
        assertEquals(reply.message.toolCalls.size, events.count { it is ChatEvent.ToolCallParsed })
    }

    // An earlier call and its result go back to the template (as tool_calls and a tool turn), and the model answers.
    val call = ToolCall("call_1", "ping", "{}")
    val history = messages + ChatMessage.assistant("", toolCalls = listOf(call)) + ChatMessage.tool(call.id, "pong")
    val none = ChatOptions(TOOLS_TEMPLATE, tools = listOf(PING), toolChoice = ToolChoice.None)
    val next = engine.chatReply(history, short.copy(maxTokens = 2), none)
    assertTrue(next.message.toolCalls.isEmpty(), next.toString())
    assertEquals(2, next.tokenCount)

    val both = short.copy(grammar = LlamaGrammar.gbnf("root ::= [a-z]"))
    val exclusive = assertFailsWith<InvalidInputException> {
        engine.chatReply(messages, both, none.copy(toolChoice = ToolChoice.Required))
    }
    assertTrue("grammar" in exclusive.message.orEmpty(), exclusive.message)
}
