package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.llama.grammar.Json
import com.donfuldauer.kggml.llama.grammar.JsonException
import kotlin.random.Random

/**
 * Tool calling (#408): the tools object the agent add-on renders a conversation with (`kggml_llama_agent_session_init`'s
 * `tools_json`), the checks done before it is sent, and the reading of the add-on's tool calls and sampler constraints.
 */
internal object ChatTools {
    /** What a chat without [LlamaEngine.chatEvents] and a parsing [ChatReasoning] reports when it uses tools. */
    const val NEEDS_PARSING: String = "tool calling (ChatOptions.tools, TOOL messages, ChatMessage.toolCalls) needs " +
        "LlamaEngine.chatEvents / chatReply with ChatReasoning.PARSE or HIDE, and the agent add-on " +
        "${LlamaAddons.AGENT_COORDINATE} (LlamaAgent.install())"

    /** Largest tools object sent to the add-on, in characters (the add-on accepts 1 MiB of UTF-8). */
    private const val MAX_TOOLS_JSON = 512 * 1024

    /** Whether [messages] or [options] use tool calling: tools, TOOL messages or earlier tool calls. */
    fun used(messages: List<ChatMessage>, options: ChatOptions): Boolean =
        options.tools.isNotEmpty() || messages.any { it.role == ChatRole.TOOL || it.toolCalls.isNotEmpty() }

    /**
     * The tools object for [messages] and [options], or `null` when they use no tool calling.
     *
     * @throws InvalidInputException for duplicate tool names, too many tools, a schema that is not a JSON object or is
     *   too long, a [ToolChoice] naming no tool of [ChatOptions.tools] (or requiring one without tools), arguments of a
     *   [ToolCall] that are not JSON, or a final ASSISTANT message (to continue) with tool calls or with a required call.
     */
    fun json(messages: List<ChatMessage>, options: ChatOptions): String? {
        if (!used(messages, options)) return null
        validate(messages, options)
        val doc = LinkedHashMap<String, Json>()
        if (options.tools.isNotEmpty()) {
            doc["tools"] = Json.Arr(options.tools.map(::toolJson))
            doc["tool_choice"] = when (val choice = options.toolChoice) {
                ToolChoice.Auto -> Json.Str("auto")
                ToolChoice.None -> Json.Str("none")
                ToolChoice.Required -> Json.Str("required")
                is ToolChoice.Named -> obj("type" to Json.Str("function"), "function" to obj("name" to Json.Str(choice.name)))
            }
            doc["parallel_tool_calls"] = Json.Bool(options.parallelToolCalls)
        }
        if (messages.any { it.role == ChatRole.TOOL || it.toolCalls.isNotEmpty() }) {
            doc["messages"] = Json.Arr(messages.mapIndexed { index, message -> messageJson(messages, index, message) })
        }
        val text = Json.encode(Json.Obj(doc))
        if (text.length > MAX_TOOLS_JSON) {
            throw InvalidInputException("the tools and tool calls of the chat are larger than ${MAX_TOOLS_JSON / 1024} KiB")
        }
        return text
    }

    private fun validate(messages: List<ChatMessage>, options: ChatOptions) {
        val tools = options.tools
        if (tools.size > ChatTool.MAX_TOOLS) throw InvalidInputException("at most ${ChatTool.MAX_TOOLS} tools, was ${tools.size}")
        tools.groupBy { it.name }.entries.firstOrNull { it.value.size > 1 }?.let {
            throw InvalidInputException("tool \"${it.key}\" is defined more than once")
        }
        val choice = options.toolChoice
        if (choice is ToolChoice.Named && tools.none { it.name == choice.name }) {
            throw InvalidInputException("ToolChoice.Named(\"${choice.name}\") names no tool of ChatOptions.tools")
        }
        val required = choice == ToolChoice.Required || choice is ToolChoice.Named
        if (choice == ToolChoice.Required && tools.isEmpty()) throw InvalidInputException("ToolChoice.Required needs ChatOptions.tools")
        val last = messages.lastOrNull()
        if (last?.role == ChatRole.ASSISTANT && (last.toolCalls.isNotEmpty() || (required && tools.isNotEmpty()))) {
            throw InvalidInputException(
                "a final ASSISTANT message cannot be continued with tool calls or a required tool call; " +
                    "end the conversation with the USER or TOOL message to answer",
            )
        }
        messages.forEachIndexed { index, message ->
            message.toolCalls.forEach { call ->
                if (parseOrNull(call.argumentsJson) == null) {
                    throw InvalidInputException("message $index: the arguments of tool call \"${call.name}\" are not JSON")
                }
            }
        }
    }

    private fun toolJson(tool: ChatTool): Json {
        if (tool.parametersJsonSchema.length > ChatTool.MAX_SCHEMA_LENGTH) {
            throw InvalidInputException(
                "the parameters schema of tool \"${tool.name}\" is longer than ${ChatTool.MAX_SCHEMA_LENGTH} characters",
            )
        }
        val schema = parseOrNull(tool.parametersJsonSchema) as? Json.Obj
            ?: throw InvalidInputException("the parameters schema of tool \"${tool.name}\" is not a JSON object")
        val function = obj("name" to Json.Str(tool.name), "description" to Json.Str(tool.description), "parameters" to schema)
        return obj("type" to Json.Str("function"), "function" to function)
    }

    /** Message [index]'s tool data: its calls, or the call a TOOL message answers and that call's tool name. */
    private fun messageJson(messages: List<ChatMessage>, index: Int, message: ChatMessage): Json {
        val fields = LinkedHashMap<String, Json>()
        if (message.toolCalls.isNotEmpty()) {
            fields["tool_calls"] = Json.Arr(
                message.toolCalls.map {
                    obj("id" to Json.Str(it.id), "name" to Json.Str(it.name), "arguments" to Json.Str(it.argumentsJson))
                },
            )
        }
        message.toolCallId?.let { id ->
            fields["tool_call_id"] = Json.Str(id)
            val name = messages.subList(0, index).asReversed().firstNotNullOfOrNull { earlier ->
                earlier.toolCalls.firstOrNull { it.id == id }?.name
            }
            if (name != null) fields["name"] = Json.Str(name)
        }
        return Json.Obj(fields)
    }

    /**
     * The tool calls of the add-on's `KGGML_LLAMA_AGENT_JSON_TOOL_CALLS` document [json]; a call without an id gets one
     * from [ids] (by its index, so the same call keeps the same made-up id).
     */
    fun parseCalls(json: String, ids: ToolCallIds): List<ToolCall> {
        val calls = parseOrNull(json) as? Json.Arr ?: throw InvalidInputException("the agent add-on returned invalid tool calls")
        return calls.items.mapIndexed { index, item ->
            val call = item as? Json.Obj ?: throw InvalidInputException("the agent add-on returned an invalid tool call")
            val id = (call["id"] as? Json.Str)?.value.orEmpty()
            val name = (call["name"] as? Json.Str)?.value.orEmpty().ifEmpty { "unknown" }
            val arguments = (call["arguments"] as? Json.Str)?.value.orEmpty()
            ToolCall(id.ifEmpty { ids.of(index) }, name, arguments)
        }
    }

    /**
     * The add-on's `KGGML_LLAMA_AGENT_JSON_CONSTRAINTS` document [json], or `null` when it constrains nothing (no grammar
     * and no stop strings).
     */
    fun parseConstraints(json: String): ToolConstraints? {
        val doc = parseOrNull(json) as? Json.Obj ?: throw InvalidInputException("the agent add-on returned invalid constraints")
        fun strings(key: String) = (doc[key] as? Json.Arr)?.items?.mapNotNull { (it as? Json.Str)?.value }.orEmpty()
        fun ints(key: String) = (doc[key] as? Json.Arr)?.items?.mapNotNull { (it as? Json.Num)?.asLong?.toInt() }.orEmpty()
        val grammar = (doc["grammar"] as? Json.Str)?.value.orEmpty()
        val constraints = ToolConstraints(
            grammar = grammar,
            lazy = (doc["lazy"] as? Json.Bool)?.value == true,
            triggerPatterns = strings("trigger_patterns"),
            triggerTokens = ints("trigger_tokens"),
            prefill = ints("prefill"),
            stops = strings("stops").filter { it.isNotEmpty() },
        )
        return constraints.takeIf { grammar.isNotEmpty() || constraints.stops.isNotEmpty() }
    }

    private fun parseOrNull(text: String): Json? = try {
        Json.parse(text)
    } catch (_: JsonException) {
        null
    }

    private fun obj(vararg members: Pair<String, Json>): Json.Obj = Json.Obj(linkedMapOf(*members))
}

/**
 * The sampler settings of a reply with tools (#408), from the agent add-on: the tool-call grammar ([lazy]: applied from
 * a trigger on), its triggers, the generation prompt's tokens a non-lazy grammar starts with, and extra stop strings.
 */
internal data class ToolConstraints(
    val grammar: String,
    val lazy: Boolean,
    val triggerPatterns: List<String>,
    val triggerTokens: List<Int>,
    val prefill: List<Int>,
    val stops: List<String>,
) {
    /** [raw] with this grammar (a user grammar is excluded before: [LlamaEngine.chatEvents]). */
    fun applyTo(raw: RawSamplerParams): RawSamplerParams = if (grammar.isEmpty()) {
        raw
    } else {
        raw.copy(
            grammar = grammar,
            grammarRoot = "root",
            grammarLazy = lazy,
            grammarTriggerPatterns = triggerPatterns,
            grammarTriggerTokens = triggerTokens,
            grammarPrefill = if (lazy) emptyList() else prefill,
        )
    }

    /** [options] with the extra stop strings. */
    fun applyTo(options: GenerationOptions): GenerationOptions =
        if (stops.isEmpty()) options else options.copy(stopSequences = (options.stopSequences + stops).distinct())
}

/** Made-up ids of the tool calls of one reply whose format has none: `call_` and random letters, one per index. */
internal class ToolCallIds(private val random: Random = Random.Default) {
    private val ids = ArrayList<String>()

    /** The id of call [index]. */
    fun of(index: Int): String {
        while (ids.size <= index) ids += "call_" + (1..ID_LENGTH).map { ALPHABET[random.nextInt(ALPHABET.length)] }.joinToString("")
        return ids[index]
    }

    private companion object {
        const val ID_LENGTH = 24
        const val ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    }
}
