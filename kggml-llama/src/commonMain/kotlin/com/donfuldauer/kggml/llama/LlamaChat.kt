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

    /** A turn of the person talking to the model; the only role that can carry media (images, audio, video). */
    USER,

    /**
     * A reply of the model, e.g. an earlier [LlamaEngine.chat] result. As the last message of a chat it is continued
     * (prefill, #407): the model goes on with its text instead of answering it.
     */
    ASSISTANT,

    /**
     * The result of a tool call (#408, [ChatMessage.tool]): what the app's tool returned for the
     * [ChatMessage.toolCallId] of an earlier ASSISTANT message's [ChatMessage.toolCalls]. Rendered by the agent add-on
     * only ([LlamaEngine.chatEvents] with [ChatReasoning.PARSE] / [ChatReasoning.HIDE]).
     */
    TOOL,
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
 * @property media in-memory images ([LlamaImage]) and videos ([LlamaVideo]) for a vision model, and audio clips
 *   ([LlamaAudio]) for an audio-language model, USER messages only; see [LlamaEngine.MEDIA_MARKER] for placing them
 *   inside [content]. Without a marker in [content], one marker per item is prepended, in this order.
 * @property reasoning the reasoning (chain of thought) of an ASSISTANT message, apart from its answer in [content], as
 *   [LlamaEngine.chatEvents] returns it (#407); `null` for none. Passed back in the history, it reaches the chat
 *   template as the message's `reasoning_content`, which reasoning models' templates render or drop as they were
 *   trained to (many keep only the reasoning of turns after the last user message).
 * @property toolCalls the tool calls of an ASSISTANT message (#408), as [LlamaEngine.chatEvents] returns them with
 *   [ChatOptions.tools]; passed back in the history so the template renders them in the model's format before the
 *   [ChatRole.TOOL] results that answer them.
 * @property toolCallId the [ToolCall.id] a [ChatRole.TOOL] message answers (#408, [ChatMessage.tool]); required on
 *   TOOL messages and `null` on every other.
 * @throws IllegalArgumentException if a non-USER message carries media, a non-ASSISTANT message has [reasoning] or
 *   [toolCalls], or [toolCallId] is missing (or blank) on a TOOL message or set on another.
 */
@ExperimentalKggmlApi
public data class ChatMessage(
    val role: ChatRole,
    val content: String,
    val media: List<LlamaMedia> = emptyList(),
    @IntroducedAt("0.6.0") val reasoning: String? = null,
    @IntroducedAt("0.6.0") val toolCalls: List<ToolCall> = emptyList(),
    @IntroducedAt("0.6.0") val toolCallId: String? = null,
) {
    init {
        require(media.isEmpty() || role == ChatRole.USER) { "only USER messages can carry media, was $role" }
        require(reasoning == null || role == ChatRole.ASSISTANT) { "only ASSISTANT messages can have reasoning, was $role" }
        require(toolCalls.isEmpty() || role == ChatRole.ASSISTANT) { "only ASSISTANT messages can have tool calls, was $role" }
        require((toolCallId != null) == (role == ChatRole.TOOL)) { "TOOL messages, and only they, need a toolCallId, was $role" }
        require(toolCallId == null || toolCallId.isNotBlank()) { "toolCallId must not be blank" }
    }

    /** Factory functions of [ChatMessage]. */
    public companion object {
        /** A [ChatRole.SYSTEM] message. */
        public fun system(content: String): ChatMessage = ChatMessage(ChatRole.SYSTEM, content)

        /** A [ChatRole.USER] message, optionally with [media] (images, audio; the list is copied into the message). */
        public fun user(content: String, media: List<LlamaMedia> = emptyList()): ChatMessage =
            ChatMessage(ChatRole.USER, content, media.toList())

        /**
         * A [ChatRole.ASSISTANT] message, optionally with its [reasoning] ([ChatMessage.reasoning]) and the
         * [toolCalls] it made ([ChatMessage.toolCalls], #408; the list is copied into the message).
         */
        public fun assistant(
            content: String,
            @IntroducedAt("0.6.0") reasoning: String? = null,
            @IntroducedAt("0.6.0") toolCalls: List<ToolCall> = emptyList(),
        ): ChatMessage = ChatMessage(ChatRole.ASSISTANT, content, reasoning = reasoning, toolCalls = toolCalls.toList())

        /**
         * A [ChatRole.TOOL] message (#408): [content], the result of the tool call with id [callId] ([ToolCall.id] of
         * the preceding ASSISTANT message's [ChatMessage.toolCalls]).
         */
        public fun tool(callId: String, content: String): ChatMessage = ChatMessage(ChatRole.TOOL, content, toolCallId = callId)
    }
}

/**
 * A tool call the model made (#408): the [name] of one of [ChatOptions.tools] and its arguments, as parsed from the
 * reply by llama.cpp's chat parser for the model's format. Returned in [ChatMessage.toolCalls] of a [ChatReply] (and
 * streamed as [ChatEvent.ToolCallParsed]); the app runs the tool and sends the result back as [ChatMessage.tool] with
 * this [id], after the ASSISTANT message carrying the call.
 *
 * Experimental: tool calling (#408) is new and may still change.
 *
 * @property id the call's id: the model's own when its format has ids (Mistral), otherwise one the engine made up
 *   (`call_` and random letters), unique within the reply.
 * @property name the tool's name.
 * @property argumentsJson the arguments as JSON text, normally an object matching the tool's
 *   [ChatTool.parametersJsonSchema] (generation is constrained to it once the model starts the call).
 * @throws IllegalArgumentException if [name] is blank.
 */
@ExperimentalKggmlApi
public data class ToolCall(val id: String, val name: String, val argumentsJson: String) {
    init {
        require(name.isNotBlank()) { "a tool call needs a name" }
    }
}

/**
 * A tool the model may call (#408), described to it by the chat template: its [name], what it does ([description]) and
 * the JSON Schema of its arguments ([parametersJsonSchema]). Passed in [ChatOptions.tools].
 *
 * Experimental: tool calling (#408) is new and may still change.
 *
 * @property name the name the model calls it by: 1 to 64 letters, digits, `_` or `-`.
 * @property description what the tool does and when to use it, for the model.
 * @property parametersJsonSchema a JSON Schema object for the arguments, e.g.
 *   `{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`; the default takes no arguments.
 *   Checked when a chat uses it: one that is not a JSON object, is longer than [MAX_SCHEMA_LENGTH] characters, or
 *   cannot be turned into a grammar is reported as [com.donfuldauer.kggml.core.InvalidInputException].
 * @throws IllegalArgumentException if [name] is not 1 to 64 ASCII letters, digits, `_` or `-`.
 */
@ExperimentalKggmlApi
public data class ChatTool(
    val name: String,
    val description: String,
    val parametersJsonSchema: String = NO_PARAMETERS,
) {
    init {
        require(
            name.length in 1..MAX_NAME_LENGTH && name.all {
                it in 'a'..'z' || it in 'A'..'Z' || it in '0'..'9' || it == '_' || it == '-'
            },
        ) {
            "a tool name must be 1 to $MAX_NAME_LENGTH ASCII letters, digits, '_' or '-', was \"$name\""
        }
    }

    /** Constants of [ChatTool]. */
    public companion object {
        /** The schema of a tool without arguments: `{"type":"object","properties":{}}`. */
        public const val NO_PARAMETERS: String = """{"type":"object","properties":{}}"""

        /** Longest [parametersJsonSchema], in characters: schemas are compiled into a grammar, so they are bounded. */
        public const val MAX_SCHEMA_LENGTH: Int = 32 * 1024

        /** Most tools per chat ([ChatOptions.tools]). */
        public const val MAX_TOOLS: Int = 128

        private const val MAX_NAME_LENGTH = 64
    }
}

/**
 * Whether and which tool the model must call (#408, [ChatOptions.toolChoice]), as OpenAI's `tool_choice`.
 *
 * Experimental: tool calling (#408) is new and may still change.
 */
@ExperimentalKggmlApi
public sealed interface ToolChoice {
    /** The model answers in prose or calls tools, as it decides (the default). */
    public data object Auto : ToolChoice

    /** The tools are described to the model, but it must not call any. */
    public data object None : ToolChoice

    /** The model must call at least one tool: generation is constrained to tool calls from the first token on. */
    public data object Required : ToolChoice

    /**
     * The model must call the tool [name] (one of [ChatOptions.tools]).
     *
     * @property name the tool's name.
     */
    public data class Named(val name: String) : ToolChoice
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
     * of [LlamaEngine.builtinChatTemplates] is that builtin format instead, exactly as [Builtin] with that name, except that
     * replies to `"chatml"` can still be parsed and use tools ([LlamaEngine.chatEvents]).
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
 *   the leading SYSTEM messages or the current request (the last USER message and everything after it, such as tool
 *   calls and their results), and a conversation longer than the context is trimmed by whole exchanges before
 *   generating (if the system messages and the current request alone do not fit, that is an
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
 * @property tools the tools the model may call (#408; at most [ChatTool.MAX_TOOLS], unique names). Tool calling needs
 *   [LlamaEngine.chatEvents] / [LlamaEngine.chatReply] with [ChatReasoning.PARSE] or [ChatReasoning.HIDE] and the agent
 *   add-on; see [LlamaEngine.chatEvents].
 * @property toolChoice whether and which tool the model must call ([ToolChoice]); ignored without [tools].
 * @property parallelToolCalls whether one reply may hold several tool calls (when the model's format allows it).
 * @throws IllegalArgumentException if [templateVariablesJson] is blank.
 */
@ExperimentalKggmlApi
public data class ChatOptions(
    val template: ChatTemplate = ChatTemplate.Model,
    val enableThinking: Boolean? = null,
    val templateVariablesJson: String? = null,
    val contextShift: ContextShift? = null,
    @IntroducedAt("0.6.0") val reasoning: ChatReasoning = ChatReasoning.PARSE,
    @IntroducedAt("0.6.0") val tools: List<ChatTool> = emptyList(),
    @IntroducedAt("0.6.0") val toolChoice: ToolChoice = ToolChoice.Auto,
    @IntroducedAt("0.6.0") val parallelToolCalls: Boolean = false,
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
 *   reasoning ([ChatReasoning.PARSE] only; `null` when there was none), [ChatMessage.toolCalls] the tool calls (#408).
 *   A continued message (prefill) is included: its text starts the content. Append it to the history as it is.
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
     * A tool call of the reply was parsed completely (#408): emitted once the model has finished it (when the next call
     * starts, or the reply ends), in order. [ChatReply]'s [ChatMessage.toolCalls] holds the same calls.
     *
     * @property index the call's position in the reply, from 0.
     * @property call the call, with its final arguments.
     */
    public data class ToolCallParsed(val index: Int, val call: ToolCall) : ChatEvent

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
