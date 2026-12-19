package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InferenceTimings
import com.donfuldauer.kggml.core.StopReason

/**
 * Author of a [ChatMessage].
 *
 * Experimental: the chat API (#289) is new and may still change.
 */
@ExperimentalKggmlApi
public enum class ChatRole {
    /** Instructions for the model; only allowed at the start of a conversation. */
    SYSTEM,

    /** A turn of the person talking to the model; the only role that can carry media (images, audio). */
    USER,

    /**
     * A reply of the model, e.g. an earlier [LlamaEngine.chat] result. As the last message of a chat it is continued
     * (prefill, #407): the model goes on with its text instead of answering it.
     */
    ASSISTANT,
}

/**
 * One message of a conversation for [LlamaEngine.chat].
 *
 * [content] is passed to the chat template as is. Control-token text in it (e.g. `<|im_end|>`) is parsed as a control
 * token, so do not pass untrusted text that could contain such markers (see [LlamaEngine.chat]).
 *
 * Experimental: the chat API (#289) is new and may still change.
 *
 * @property role who wrote the message.
 * @property content the message text.
 * @property media in-memory images ([LlamaImage], for a vision model) and audio clips ([LlamaAudio], for an
 *   audio-language model), USER messages only; see [LlamaEngine.MEDIA_MARKER] for placing them inside [content].
 *   Without a marker in [content], one marker per item is prepended, in this order.
 * @property reasoning the reasoning (chain of thought) of an ASSISTANT message, apart from its answer in [content], as
 *   [LlamaEngine.chatEvents] returns it (#407); `null` for none. Passed back in the history, it reaches the chat
 *   template as the message's `reasoning_content`, which reasoning models' templates render or drop as they were
 *   trained to (many keep only the reasoning of turns after the last user message).
 * @throws IllegalArgumentException if a non-USER message carries media, or a non-ASSISTANT message has [reasoning].
 */
@ExperimentalKggmlApi
public data class ChatMessage(
    val role: ChatRole,
    val content: String,
    val media: List<LlamaMedia> = emptyList(),
    @IntroducedAt("0.6.0") val reasoning: String? = null,
) {
    init {
        require(media.isEmpty() || role == ChatRole.USER) { "only USER messages can carry media, was $role" }
        require(reasoning == null || role == ChatRole.ASSISTANT) { "only ASSISTANT messages can have reasoning, was $role" }
    }

    /** Factory functions of [ChatMessage]. */
    public companion object {
        /** A [ChatRole.SYSTEM] message. */
        public fun system(content: String): ChatMessage = ChatMessage(ChatRole.SYSTEM, content)

        /** A [ChatRole.USER] message, optionally with [media] (images, audio; the list is copied into the message). */
        public fun user(content: String, media: List<LlamaMedia> = emptyList()): ChatMessage =
            ChatMessage(ChatRole.USER, content, media.toList())

        /** A [ChatRole.ASSISTANT] message, optionally with its [reasoning] ([ChatMessage.reasoning]). */
        public fun assistant(content: String, @IntroducedAt("0.6.0") reasoning: String? = null): ChatMessage =
            ChatMessage(ChatRole.ASSISTANT, content, reasoning = reasoning)
    }
}

/**
 * Which chat template renders a conversation for [LlamaEngine.chat].
 *
 * Experimental: the chat API (#289) is new and may still change.
 */
@ExperimentalKggmlApi
public sealed interface ChatTemplate {
    /** The model's own `tokenizer.chat_template` ([LlamaEngine.chatTemplate], the default). Fails if the GGUF has none. */
    public data object Model : ChatTemplate

    /**
     * A Jinja template, as stored in a GGUF or in a Hugging Face `tokenizer_config.json`. A source that is exactly one
     * of [LlamaEngine.builtinChatTemplates] is rendered by that builtin format instead.
     *
     * @property source the template text.
     * @throws IllegalArgumentException if [source] is blank.
     */
    public class Jinja(public val source: String) : ChatTemplate {
        init {
            require(source.isNotBlank()) { "Jinja template source must not be blank" }
        }

        /** Equal to another [Jinja] with the same [source]. */
        override fun equals(other: Any?): Boolean = other is Jinja && other.source == source

        /** The hash of [source]. */
        override fun hashCode(): Int = source.hashCode()

        /** The source length, without the source. */
        override fun toString(): String = "ChatTemplate.Jinja(${source.length} chars)"
    }

    /**
     * One of llama.cpp's built-in formats by name, e.g. `"chatml"` ([LlamaEngine.builtinChatTemplates]). Builtin
     * formats ignore [ChatOptions.enableThinking] and [ChatOptions.templateVariablesJson].
     *
     * @property name the builtin format's name.
     * @throws IllegalArgumentException if [name] is blank.
     */
    public data class Builtin(val name: String) : ChatTemplate {
        init {
            require(name.isNotBlank()) { "builtin template name must not be blank" }
        }
    }
}

/**
 * Options of [LlamaEngine.chat] that concern the chat template.
 *
 * Experimental: the chat API (#289) is new and may still change.
 *
 * @property template which template renders the conversation.
 * @property enableThinking sets the template variable `enable_thinking` (reasoning models such as Qwen3 or SmolLM3);
 *   `null` leaves it undefined, so the template's default applies.
 * @property templateVariablesJson a JSON object whose keys become extra template variables (llama-server's
 *   `chat_template_kwargs`), e.g. `{"date_string":"26 Jul 2024"}`; `null` for none. Invalid JSON or a non-object is
 *   reported by [LlamaEngine.chat] as [com.donfuldauer.kggml.core.InvalidInputException].
 * @property contextShift continue when the context fills (#290): the oldest whole exchanges (a USER message and the
 *   replies after it) are discarded from the KV cache when the shortened conversation's rendering matches it, never
 *   the leading SYSTEM messages or the current request, and a conversation longer than the context is trimmed by whole
 *   exchanges before generating (if the system messages and the last user message alone do not fit, that is an
 *   [com.donfuldauer.kggml.core.InvalidInputException]). [ContextShift.keepTokens] is ignored;
 *   [ContextShift.discardFraction] is the minimum share discarded per shift. When no older exchange can go (a single
 *   turn, or a template that merges the system prompt into the first user turn), the start of the reply being
 *   generated is discarded instead, and the next call re-evaluates from that cut. A conversation with media is
 *   trimmed but not shifted while generating.
 *   [LlamaEngine.chatDroppedMessages] counts the discarded messages: keep passing the full history, and when it starts
 *   with them the engine skips them, so only the new turn is evaluated. That count is reset by
 *   [LlamaEngine.clearSession], [LlamaEngine.restoreSession], [LlamaEngine.score], any [LlamaEngine.generate], and a
 *   chat without `contextShift`, with [GenerationOptions.reusePromptCache] `false` or whose messages do not start with
 *   the discarded ones. It is not part of [LlamaEngine.saveSession]: store it next to a saved session and pass the
 *   shortened history after restoring. `null` (the default) stops with
 *   [com.donfuldauer.kggml.core.StopReason.CONTEXT_FULL] and rejects a conversation that does not fit.
 * @property reasoning how [LlamaEngine.chatEvents] and [LlamaEngine.chatReply] treat a reasoning model's chain of
 *   thought (#407; [ChatReasoning]). [LlamaEngine.chat], [LlamaEngine.chatText] and [LlamaEngine.formatChat] ignore it
 *   and always work as [ChatReasoning.RAW].
 * @throws IllegalArgumentException if [templateVariablesJson] is blank.
 */
@ExperimentalKggmlApi
public data class ChatOptions(
    val template: ChatTemplate = ChatTemplate.Model,
    val enableThinking: Boolean? = null,
    val templateVariablesJson: String? = null,
    val contextShift: ContextShift? = null,
    @IntroducedAt("0.6.0") val reasoning: ChatReasoning = ChatReasoning.PARSE,
) {
    init {
        require(templateVariablesJson == null || templateVariablesJson.isNotBlank()) {
            "templateVariablesJson must not be blank (use null)"
        }
    }

    /** Constants of [ChatOptions]. */
    public companion object {
        /** The model's template, no extra variables. */
        public val DEFAULT: ChatOptions = ChatOptions()
    }
}

/**
 * How [LlamaEngine.chatEvents] treats the reasoning (chain of thought) that reasoning models such as Qwen3, the
 * DeepSeek-R1 distills, SmolLM3, gpt-oss or GLM write before their answer (#407).
 *
 * [PARSE] and [HIDE] parse the reply with llama.cpp's chat parser for the model's own format (its `<think>` tags,
 * gpt-oss channels, ...), found from the chat template. That parser is the add-on `com.donfuldauer:kggml-llama-agent`
 * (`LlamaAgent.install()`); without it they fail with [com.donfuldauer.kggml.core.InvalidInputException] naming it.
 * With the add-on the prompt is rendered by llama.cpp's chat layer too, as llama-server renders it.
 *
 * Experimental: the chat API (#289) is new and may still change.
 */
@ExperimentalKggmlApi
public enum class ChatReasoning {
    /**
     * Reasoning and answer are separated: [ChatEvent.ReasoningDelta] and [ChatEvent.ContentDelta], and
     * [ChatMessage.reasoning] / [ChatMessage.content] of the reply. A template without reasoning markers gives only
     * content. Needs the agent add-on.
     */
    PARSE,

    /**
     * No parsing (the behaviour of [LlamaEngine.chat]): everything the model writes, reasoning markers included, is
     * content, rendered by Kggml's own template renderer. Needs no add-on.
     */
    RAW,

    /** As [PARSE], but the reasoning is dropped: no [ChatEvent.ReasoningDelta], and [ChatMessage.reasoning] is `null`. */
    HIDE,
}

/**
 * The finished reply of [LlamaEngine.chatEvents] / [LlamaEngine.chatReply] (#407).
 *
 * Experimental: the chat API (#289) is new and may still change.
 *
 * @property message the reply as an ASSISTANT message: [ChatMessage.content] the answer, [ChatMessage.reasoning] the
 *   reasoning ([ChatReasoning.PARSE] only; `null` when there was none). A continued message (prefill) is included:
 *   its text starts the content. Append it to the history as it is.
 * @property stopReason why generation stopped.
 * @property tokenCount the number of tokens generated.
 * @property timings where the generation spent its time (#413): the generation's
 *   [com.donfuldauer.kggml.core.TokenEvent.Completed.timings], `null` when it reported none.
 */
@ExperimentalKggmlApi
public data class ChatReply(
    val message: ChatMessage,
    val stopReason: StopReason,
    val tokenCount: Int,
    val timings: InferenceTimings? = null,
)

/**
 * An event of [LlamaEngine.chatEvents] (#407): the reply streamed as reasoning and answer, then [Completed] or [Error].
 * Deltas are never retracted: the reasoning and content deltas concatenate to the text the parser has committed so far,
 * and [Completed] carries the authoritative reply.
 *
 * Experimental: the chat API (#289) is new and may still change.
 */
@ExperimentalKggmlApi
public sealed interface ChatEvent {
    /**
     * More reasoning text ([ChatReasoning.PARSE] only).
     *
     * @property text the new text, never empty.
     */
    public data class ReasoningDelta(val text: String) : ChatEvent

    /**
     * More answer text.
     *
     * @property text the new text, never empty.
     */
    public data class ContentDelta(val text: String) : ChatEvent

    /**
     * The reply finished. This is the last event.
     *
     * @property reply the parsed reply.
     */
    public data class Completed(val reply: ChatReply) : ChatEvent

    /**
     * The chat failed. This is the last event.
     *
     * @property exception what went wrong.
     */
    public data class Error(val exception: InferenceException) : ChatEvent
}
