package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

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

    /** A reply of the model, e.g. an earlier [LlamaEngine.chat] result. */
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
 * @throws IllegalArgumentException if a non-USER message carries media.
 */
@ExperimentalKggmlApi
public data class ChatMessage(
    val role: ChatRole,
    val content: String,
    val media: List<LlamaMedia> = emptyList(),
) {
    init {
        require(media.isEmpty() || role == ChatRole.USER) { "only USER messages can carry media, was $role" }
    }

    /** Factory functions of [ChatMessage]. */
    public companion object {
        /** A [ChatRole.SYSTEM] message. */
        public fun system(content: String): ChatMessage = ChatMessage(ChatRole.SYSTEM, content)

        /** A [ChatRole.USER] message, optionally with [media] (images, audio; the list is copied into the message). */
        public fun user(content: String, media: List<LlamaMedia> = emptyList()): ChatMessage =
            ChatMessage(ChatRole.USER, content, media.toList())

        /** A [ChatRole.ASSISTANT] message. */
        public fun assistant(content: String): ChatMessage = ChatMessage(ChatRole.ASSISTANT, content)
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
 * @throws IllegalArgumentException if [templateVariablesJson] is blank.
 */
@ExperimentalKggmlApi
public data class ChatOptions(
    val template: ChatTemplate = ChatTemplate.Model,
    val enableThinking: Boolean? = null,
    val templateVariablesJson: String? = null,
    val contextShift: ContextShift? = null,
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
