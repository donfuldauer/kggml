package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InternalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException

/**
 * The native interface of the agent add-on `kggml-llama-agent` (#407): a 1:1 view of its C ABI (`kggml_llama_agent.h`,
 * llama.cpp's chat layer), implemented by the add-on's JNI and cinterop bridges and registered with
 * [LlamaAddons.registerAgent] by `LlamaAgent.install()`. [LlamaEngine.chatEvents] calls it to render a conversation the
 * way llama-server renders it and to parse the reply into reasoning and content; without it
 * [ChatReasoning.PARSE] / [ChatReasoning.HIDE] fail with an [InvalidInputException] that names the add-on.
 *
 * Handles are the engine's `kggml_llama_model` pointer and the add-on's templates / session pointers, as `Long`. Every
 * call happens on the owning engine's serial dispatcher; [lastError] must be read on the same thread right after the
 * failing call. Not public API: it changes with the add-on, which is always the same Kggml version as the engine (the
 * bridges check it when the add-on is installed).
 */
@InternalKggmlApi
public interface LlamaAgentBridge {
    /** `kggml_llama_agent_version()`: the add-on's Kggml version. */
    public fun version(): String

    /** `kggml_llama_agent_last_error()`: the calling thread's last add-on error. */
    public fun lastError(): String

    /** `kggml_llama_agent_templates_init()`: [source] (UTF-8 Jinja), or the model's own template when `null`. */
    public fun templatesInit(model: Long, source: ByteArray?): LlamaAgentHandle

    /** `kggml_llama_agent_templates_free()`. */
    public fun templatesFree(templates: Long)

    /** `kggml_llama_agent_session_init()`: renders [request] and prepares the parser of its reply. */
    public fun sessionInit(templates: Long, request: LlamaAgentRequest): LlamaAgentHandle

    /** `kggml_llama_agent_session_free()`. */
    public fun sessionFree(session: Long)

    /** `kggml_llama_agent_session_prompt()`: the rendered prompt (UTF-8), or `null` on failure. */
    public fun sessionPrompt(session: Long): ByteArray?

    /**
     * `kggml_llama_agent_session_feed()` with the first [count] of [tokens] (the last feed [final]), then
     * `kggml_llama_agent_session_delta()` of both parts.
     */
    public fun sessionFeed(session: Long, tokens: IntArray, count: Int, final: Boolean): LlamaAgentFeed

    /** `kggml_llama_agent_session_message()`: [part] ([PART_REASONING] / [PART_CONTENT]) of the parsed message, or `null` on failure. */
    public fun sessionMessage(session: Long, part: Int): ByteArray?

    /** `kggml_llama_agent_session_tool_call_count()` (#408): the complete tool calls so far, or -1 on failure. */
    public fun sessionToolCallCount(session: Long): Int

    /** `kggml_llama_agent_session_json()` (#408): the document [what] ([JSON_TOOL_CALLS] / [JSON_CONSTRAINTS]), or `null` on failure. */
    public fun sessionJson(session: Long, what: Int): ByteArray?

    /** Test hook: the add-on's live templates and sessions, or -1 when its library has no test hooks (release builds). */
    public fun testLiveObjects(): Long = -1L

    /** `KGGML_LLAMA_AGENT_*` parts. Annotated on its own: the JVM ABI dump lists the companion as a separate class. */
    @InternalKggmlApi
    public companion object {
        /** `KGGML_LLAMA_AGENT_REASONING`. */
        public const val PART_REASONING: Int = 0

        /** `KGGML_LLAMA_AGENT_CONTENT`. */
        public const val PART_CONTENT: Int = 1

        /** `KGGML_LLAMA_AGENT_ROLE_TOOL` (#408): the role of a tool result. */
        public const val ROLE_TOOL: Int = 3

        /** `KGGML_LLAMA_AGENT_JSON_TOOL_CALLS` (#408). */
        public const val JSON_TOOL_CALLS: Int = 0

        /** `KGGML_LLAMA_AGENT_JSON_CONSTRAINTS` (#408). */
        public const val JSON_CONSTRAINTS: Int = 1
    }
}

/**
 * The conversation of `kggml_llama_agent_session_init()`, one entry per message.
 *
 * @property roles `KGGML_LLAMA_CHAT_ROLE_*` values.
 * @property contents UTF-8 contents.
 * @property reasonings UTF-8 reasoning of an assistant message, `null` for none.
 * @property generation `KGGML_LLAMA_CHAT_GENERATION_*`.
 * @property enableThinking -1 (undefined), 0 or 1.
 * @property variablesJson a UTF-8 JSON object of extra template variables, or `null`.
 * @property toolsJson the UTF-8 tools object of `kggml_llama_agent_session_init()` (#408: tools, tool choice and each
 *   message's tool data), or `null` for none.
 */
@InternalKggmlApi
public class LlamaAgentRequest(
    public val roles: IntArray,
    public val contents: Array<ByteArray>,
    public val reasonings: Array<ByteArray?>,
    public val generation: Int,
    public val enableThinking: Int,
    public val variablesJson: ByteArray?,
    public val toolsJson: ByteArray? = null,
)

/**
 * A status and, when it is OK, a native handle (templates or a session).
 *
 * @property status the `kggml_status`.
 * @property handle the handle, 0 on failure.
 */
@InternalKggmlApi
public class LlamaAgentHandle(public val status: Int, public val handle: Long = 0L)

/**
 * The result of one feed: the new bytes of each part, never retracted, cut at UTF-8 character boundaries.
 *
 * @property status the `kggml_status`.
 * @property reasoning the new reasoning bytes, `null` when there are none.
 * @property content the new content bytes, `null` when there are none.
 */
@InternalKggmlApi
public class LlamaAgentFeed(public val status: Int, public val reasoning: ByteArray? = null, public val content: ByteArray? = null)

/** The installed agent add-on, or [LlamaAddons.agentMissing]. */
internal fun NativeLlamaBridge.requireAgent(): LlamaAgentBridge = agent() ?: throw LlamaAddons.agentMissing()
