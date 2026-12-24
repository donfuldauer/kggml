package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.StopReason
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.toList

// The reasoning checks of NativeLlamaEngineContract (the kggml-llama-agent add-on, #407), on its tiny chat model with
// a grammar of two letters ([twoLetters]), apart so the contract stays readable.

/**
 * The tiny chat model's format with a reasoning block (`<think>...</think>` before an assistant message's content, from
 * its `reasoning_content`) that the generation prompt opens (a "forced-open" thinking template, as DeepSeek-R1's).
 */
internal val THINKING: ChatTemplate = ChatTemplate.Jinja(
    "{{ bos_token }}{% for m in messages %}{{ m['role'] }} " +
        "{% if m['role'] == 'assistant' and m['reasoning_content'] %}<think>{{ m['reasoning_content'] }}</think>{% endif %}" +
        "{{ m['content'] }}</s>{% endfor %}{% if add_generation_prompt %}assistant <think>{% endif %}",
)

/** Every reasoning check of this file on the tiny chat model [this] with the two-letter grammar [twoLetters]. */
internal suspend fun LlamaEngine.checkReasoning(twoLetters: GenerationOptions) {
    checkForcedOpenThinkingIsReasoning(twoLetters)
    checkReasoningHistoryAndPrefill(twoLetters)
    checkBuiltinNameAsJinjaText(twoLetters)
}

/** With the generation prompt opening the thinking block, every generated letter is reasoning; HIDE drops it, RAW keeps it unparsed. */
internal suspend fun LlamaEngine.checkForcedOpenThinkingIsReasoning(twoLetters: GenerationOptions) {
    val engine = this
    val messages = listOf(ChatMessage.user("ab"))
    // The generation prompt opens the thinking block, so every generated letter is reasoning.
    val parse = ChatOptions(THINKING)
    val events = engine.chatEvents(messages, twoLetters, parse).toList()
    val reply = assertIs<ChatEvent.Completed>(events.last()).reply
    assertEquals(reply.tokenCount, assertNotNull(reply.timings).generatedTokens) // #413
    assertEquals(StopReason.END_OF_GENERATION, reply.stopReason)
    assertEquals(2, reply.tokenCount)
    val reasoning = assertNotNull(reply.message.reasoning)
    assertEquals(2, reasoning.length, reasoning)
    assertTrue(reasoning.all { it in 'a'..'z' }, reasoning)
    assertEquals("", reply.message.content)
    assertEquals(reasoning, events.filterIsInstance<ChatEvent.ReasoningDelta>().joinToString("") { it.text })
    assertTrue(events.none { it is ChatEvent.ContentDelta })

    // HIDE drops the reasoning; RAW keeps the reply text as it was generated, unparsed.
    val hidden = engine.chatEvents(messages, twoLetters, parse.copy(reasoning = ChatReasoning.HIDE)).toList()
    assertTrue(hidden.none { it is ChatEvent.ReasoningDelta })
    assertNull(assertIs<ChatEvent.Completed>(hidden.last()).reply.message.reasoning)
    val raw = engine.chatReply(messages, twoLetters, parse.copy(reasoning = ChatReasoning.RAW))
    assertEquals(reasoning, raw.message.content, "greedy: the same letters, unparsed")
    assertNull(raw.message.reasoning)
}

/** Earlier reasoning reaches the template as `reasoning_content`, and a final assistant message is continued. */
internal suspend fun LlamaEngine.checkReasoningHistoryAndPrefill(twoLetters: GenerationOptions) {
    val engine = this
    val history = listOf(ChatMessage.user("ab"), ChatMessage.assistant("z", reasoning = "ab"), ChatMessage.user("ba"))
    assertEquals(
        "user ab</s>assistant <think>ab</think>z</s>user ba</s>assistant <think>",
        engine.formatChat(history, ChatOptions(THINKING)),
    )
    // Prefill: the reply continues "<think>a" inside the thinking block, and no new turn is opened.
    val prefill = listOf(ChatMessage.user("ab"), ChatMessage.assistant("", reasoning = "a"))
    // formatChat's renderer (the engine's) does not know the template's reasoning markers: only the add-on continues reasoning.
    val unparsed = assertFailsWith<InvalidInputException> { engine.formatChat(prefill, ChatOptions(THINKING)) }
    assertTrue("kggml-llama-agent" in unparsed.message.orEmpty(), unparsed.message)
    val reply = engine.chatReply(prefill, twoLetters, ChatOptions(THINKING))
    val reasoning = assertNotNull(reply.message.reasoning)
    assertTrue(reasoning.startsWith("a") && reasoning.length == 3, reasoning)
    // The model's own template continues a final assistant message too.
    val plain = listOf(ChatMessage.user("ab"), ChatMessage.assistant("a"))
    assertEquals("user ab</s>assistant a", engine.formatChat(plain))
}

/** A Jinja text that is a builtin format's name gives [chatReply] the conversation in that format, as it gives [chatText]. */
internal suspend fun LlamaEngine.checkBuiltinNameAsJinjaText(twoLetters: GenerationOptions) {
    val engine = this
    val messages = listOf(ChatMessage.user("ab"))
    val builtin = ChatOptions(ChatTemplate.Builtin("llama3"))
    val named = ChatOptions(ChatTemplate.Jinja("llama3"))
    val prompt = engine.formatChat(messages, builtin)
    assertTrue("ab" in prompt, prompt)
    assertEquals(prompt, engine.formatChat(messages, named))
    engine.clearSession()
    val text = engine.chatText(messages, twoLetters, builtin).text
    val tokens = engine.sessionTokenCount
    engine.clearSession()
    assertEquals(text, engine.chatReply(messages, twoLetters, named).message.content)
    assertEquals(tokens, engine.sessionTokenCount, "the parsed chat evaluates the same prompt")
}
