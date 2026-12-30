package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import kotlin.random.Random

/**
 * What [ChatTemplateCache.render] renders: the conversation, its template options and the message-list rules. With
 * [addGenerationPrompt] a final ASSISTANT message is continued (#407) instead of followed by a new assistant turn.
 */
internal class ChatRenderRequest(
    val messages: List<ChatMessage>,
    val chatOptions: ChatOptions,
    val addGenerationPrompt: Boolean,
    /** [LlamaEngine.chat] requires a final USER message or an ASSISTANT message to continue; [LlamaEngine.formatChat] does not. */
    val requireUserLast: Boolean,
    /**
     * Whether the reply will be parsed ([LlamaEngine.chatEvents] with [ChatReasoning.PARSE] / [ChatReasoning.HIDE]): a
     * Jinja template (the model's or [ChatTemplate.Jinja]) is then rendered by the agent add-on, which also prepares the
     * parser of the reply ([ChatTemplateCache.takeSession]). Every rendering of one chat uses the same renderer, so the
     * prompt cache and the context shift's turn alignment compare like with like.
     */
    val parse: Boolean = false,
) {
    /** Whether the rendering continues the final ASSISTANT message. */
    val continues: Boolean get() = addGenerationPrompt && messages.lastOrNull()?.role == ChatRole.ASSISTANT

    /** The `KGGML_LLAMA_CHAT_GENERATION_*` value of this request. */
    val generation: Int
        get() = when {
            continues -> LlamaChatAbi.GENERATION_CONTINUE
            addGenerationPrompt -> LlamaChatAbi.GENERATION_PROMPT
            else -> LlamaChatAbi.GENERATION_NONE
        }
}

/** A conversation rendered by its chat template, with every media item of the conversation in order. */
internal class RenderedChat(
    val text: String,
    val media: List<LlamaMedia>,
    /** The sampler constraints of a rendering with tools (#408: the add-on's tool-call grammar and stop strings). */
    val constraints: ToolConstraints? = null,
) {
    /** This rendering with [constraints] (unchanged when `null`). */
    fun withConstraints(constraints: ToolConstraints?): RenderedChat =
        if (constraints == null) this else RenderedChat(text, media, constraints)
}

/** The agent add-on's parsed templates of one [ChatTemplate] ([ChatTemplateCache]'s second set of slots). */
private class AgentTemplates(val key: ChatTemplate, val handle: Long)

/**
 * The parsed chat templates of one [LlamaEngine]'s model: the model's own ([ChatTemplate.Model]) and the most recently
 * used override ([ChatTemplate.Jinja] / [ChatTemplate.Builtin], one slot). Each is parsed once
 * (`kggml_llama_chat_template_init`: lexer, parser, capability probe) on first use. Only touched on the engine thread;
 * [free] must run before the model is freed.
 */
internal class ChatTemplateCache {
    private var modelHandle: Long = 0L
    private var overrideHandle: Long = 0L
    private var overrideKey: ChatTemplate? = null

    /** The agent add-on's templates: the model's own and the last override, as for the engine's own above. */
    private var agentModel: AgentTemplates? = null
    private var agentOverride: AgentTemplates? = null

    /** The parser session of the last rendering with [ChatRenderRequest.parse], until [takeSession] takes it. */
    private var pendingSession: Long = 0L

    /** llama.cpp's builtin format names, read once: the list `kggml_llama_chat_template_init` compares a source with. */
    private var builtinNames: Set<String>? = null

    /**
     * Validates the messages of [request] and renders them for [model] ([modelTemplate]: its GGUF's
     * `tokenizer.chat_template`, `null` if it has none). Media markers are counted (or prepended) per message.
     *
     * libmtmd gives the media to the markers of the rendered text in order, but a template may render messages in
     * another order than they were given. So each item's marker is rendered as a unique placeholder ([MediaPlaceholders])
     * and the media are listed in the order their placeholders appear in the rendered text, which then carries the
     * media marker again.
     *
     * @throws InvalidInputException for invalid messages, template failures, a template that drops or repeats an
     *   media item's marker, and tool calling (#408) without a parsed rendering or with invalid tools.
     */
    fun render(bridge: NativeLlamaBridge, model: Long, modelTemplate: String?, request: ChatRenderRequest): RenderedChat {
        val messages = request.messages
        chatRuleViolation(messages, request.requireUserLast)?.let { throw InvalidInputException(it) }
        val builtin = isBuiltin(bridge, request.chatOptions.template, modelTemplate)
        val toolsJson = ChatTools.json(messages, request.chatOptions, request.parse, builtin)
        val marker = bridge.mtmdDefaultMarker()
        val options = request.chatOptions
        val contents = messages.mapIndexed { index, message -> contentWithMarkers(message, index, marker) }
        val media = messages.flatMap { it.media }
        val placeholders = if (media.isEmpty()) null else MediaPlaceholders.unusedIn(contents)
        var mediaIndex = 0
        val rendered = placeholders?.let { p -> contents.map { content -> content.replaceMarkers(marker) { p.of(mediaIndex++) } } }
        val raw = RawChatRequest(
            roles = IntArray(messages.size) { messages[it].role.abiValue() },
            contents = Array(messages.size) { (rendered ?: contents)[it].encodeToByteArray() },
            reasonings = Array(messages.size) { messages[it].reasoning?.encodeToByteArray() },
            generation = request.generation,
            enableThinking = when (options.enableThinking) {
                null -> -1
                false -> 0
                true -> 1
            },
            variablesJson = options.templateVariablesJson?.encodeToByteArray(),
        )
        val parsed = if (request.parse && !builtin) {
            renderWithAgent(bridge, model, modelTemplate != null, options.template, raw.toAgentRequest(toolsJson))
        } else {
            null
        }
        val text = parsed?.text ?: run {
            discardSession(bridge) // a builtin format is not parsed: no session
            val template = handle(bridge, model, modelTemplate != null, options.template)
            val result = bridge.chatTemplateApply(template, raw)
            bridge.check(result.status, "kggml_llama_chat_template_apply")
            result.bytes.decodeToString()
        }
        return (placeholders?.restore(text, media, marker) ?: RenderedChat(text, media)).withConstraints(parsed?.constraints)
    }

    /**
     * Whether [template] is one of llama.cpp's builtin formats, which are rendered by the engine and never parsed: a
     * [ChatTemplate.Builtin], or a template text ([ChatTemplate.Jinja], or [modelTemplate] for [ChatTemplate.Model])
     * that is exactly a builtin name, which the agent add-on would take for a Jinja source. The text [CHATML] is not:
     * llama.cpp's chat layer knows that one name and has a Jinja template for it, so the add-on renders and parses it.
     */
    private fun isBuiltin(bridge: NativeLlamaBridge, template: ChatTemplate, modelTemplate: String?): Boolean {
        val source = when (template) {
            is ChatTemplate.Builtin -> return true // an unknown name is rejected by the engine's renderer
            is ChatTemplate.Jinja -> template.source
            ChatTemplate.Model -> modelTemplate
        }
        return source != null && source != CHATML &&
            source in (builtinNames ?: bridge.chatBuiltinTemplates().toSet().also { builtinNames = it })
    }

    /**
     * Takes the parser session of the last rendering with [ChatRenderRequest.parse] (the prompt about to be generated
     * from): the caller frees it with [LlamaAgentBridge.sessionFree]. 0 when that rendering used a builtin format.
     */
    fun takeSession(): Long = pendingSession.also { pendingSession = 0L }

    /** Frees the session of the last rendering, if [takeSession] did not take it. */
    fun discardSession(bridge: NativeLlamaBridge) {
        if (pendingSession != 0L) bridge.agent()?.sessionFree(pendingSession)
        pendingSession = 0L
    }

    /** Frees every parsed template and the pending session. Idempotent. */
    fun free(bridge: NativeLlamaBridge) {
        discardSession(bridge)
        val agent = bridge.agent()
        agentOverride?.let { agent?.templatesFree(it.handle) }
        agentModel?.let { agent?.templatesFree(it.handle) }
        agentOverride = null
        agentModel = null
        if (overrideHandle != 0L) bridge.chatTemplateFree(overrideHandle)
        if (modelHandle != 0L) bridge.chatTemplateFree(modelHandle)
        overrideHandle = 0L
        overrideKey = null
        modelHandle = 0L
    }

    /**
     * Renders [request] with the agent add-on's templates for [template]; the session becomes the pending one. With
     * [LlamaAgentRequest.toolsJson] (#408) the rendering carries the session's sampler constraints. Its media are not set.
     */
    private fun renderWithAgent(
        bridge: NativeLlamaBridge,
        model: Long,
        modelHasTemplate: Boolean,
        template: ChatTemplate,
        request: LlamaAgentRequest,
    ): RenderedChat {
        val agent = bridge.requireAgent()
        val templates = agentHandle(bridge, agent, model, modelHasTemplate, template)
        val created = agent.sessionInit(templates, request)
        bridge.check(created.status, "kggml_llama_agent_session_init")
        discardSession(bridge)
        pendingSession = created.handle
        val prompt = agent.sessionPrompt(created.handle)
            ?: throw bridge.nativeError(LlamaStatus.NATIVE_FAILURE, "kggml_llama_agent_session_prompt")
        val constraints = request.toolsJson?.let {
            val json = agent.sessionJson(created.handle, LlamaAgentBridge.JSON_CONSTRAINTS)
                ?: throw bridge.nativeError(LlamaStatus.NATIVE_FAILURE, "kggml_llama_agent_session_json")
            ChatTools.parseConstraints(json.decodeToString())
        }
        return RenderedChat(prompt.decodeToString(), emptyList(), constraints)
    }

    /** The agent add-on's templates for [template], created on first use. */
    private fun agentHandle(
        bridge: NativeLlamaBridge,
        agent: LlamaAgentBridge,
        model: Long,
        modelHasTemplate: Boolean,
        template: ChatTemplate,
    ): Long {
        val isModel = template == ChatTemplate.Model
        (if (isModel) agentModel else agentOverride)?.takeIf { it.key == template }?.let { return it.handle }
        if (isModel && !modelHasTemplate) throw InvalidInputException(NO_TEMPLATE)
        val source = (template as? ChatTemplate.Jinja)?.source?.encodeToByteArray()
        val created = agent.templatesInit(model, source)
        bridge.check(created.status, "kggml_llama_agent_templates_init")
        val entry = AgentTemplates(template, created.handle)
        if (isModel) {
            agentModel = entry
        } else {
            // Parsed before the slot changes: a template that fails to parse leaves the previous override in place.
            agentOverride?.let { agent.templatesFree(it.handle) }
            agentOverride = entry
        }
        return entry.handle
    }

    /** The parsed template for [template], created on first use. */
    private fun handle(bridge: NativeLlamaBridge, model: Long, modelHasTemplate: Boolean, template: ChatTemplate): Long {
        if (template == ChatTemplate.Model) {
            if (modelHandle == 0L) {
                if (!modelHasTemplate) throw InvalidInputException(NO_TEMPLATE)
                modelHandle = init(bridge, model, template)
            }
            return modelHandle
        }
        if (overrideHandle == 0L || overrideKey != template) {
            // Parsed before the slot changes: a template that fails to parse leaves the previous override in place.
            val created = init(bridge, model, template)
            val previous = overrideHandle
            overrideHandle = created
            overrideKey = template
            if (previous != 0L) bridge.chatTemplateFree(previous)
        }
        return overrideHandle
    }

    private fun init(bridge: NativeLlamaBridge, model: Long, template: ChatTemplate): Long {
        val result = when (template) {
            ChatTemplate.Model -> bridge.chatTemplateInit(model, null, LlamaChatAbi.KIND_AUTO)
            is ChatTemplate.Jinja -> bridge.chatTemplateInit(model, template.source.encodeToByteArray(), LlamaChatAbi.KIND_AUTO)
            is ChatTemplate.Builtin -> bridge.chatTemplateInit(model, template.name.encodeToByteArray(), LlamaChatAbi.KIND_BUILTIN)
        }
        // INVALID_ARGUMENT carries the parser's message (with the position) or, for an unknown builtin name, the names.
        bridge.check(result.status, "kggml_llama_chat_template_init")
        return result.handle
    }

    private companion object {
        /** The only builtin name that `common_chat_templates_init` (common/chat.cpp) accepts as a template text. */
        const val CHATML = "chatml"

        const val NO_TEMPLATE = "the model has no chat template (tokenizer.chat_template); pass " +
            "ChatOptions(template = ChatTemplate.Builtin(\"chatml\")) or ChatTemplate.Jinja(...) with the model's format"
    }
}

/**
 * The first message-list rule [messages] break, or `null`: not empty, a final USER message or an ASSISTANT message to
 * continue ([requireUserLast]), SYSTEM messages only before the first other message, and with media no NUL character:
 * libmtmd and the builtin formats read C strings, so the text after it would be dropped (#535).
 */
internal fun chatRuleViolation(messages: List<ChatMessage>, requireUserLast: Boolean): String? {
    val firstOther = messages.indexOfFirst { it.role != ChatRole.SYSTEM }
    val late = if (firstOther < 0) null else (firstOther until messages.size).firstOrNull { messages[it].role == ChatRole.SYSTEM }
    return when {
        messages.isEmpty() -> "messages must not be empty"
        requireUserLast && messages.last().role == ChatRole.SYSTEM ->
            "the last message must be a USER message, or an ASSISTANT message to continue, was ${messages.last().role}"
        late != null -> "SYSTEM message $late follows a non-system message; system messages must come first"
        messages.any { it.media.isNotEmpty() } && messages.any { '\u0000' in it.content } -> NUL_WITH_MEDIA
        else -> null
    }
}

/**
 * The content of [message] (at [index]) with one [marker] per media item: as written when its markers match its media,
 * prefixed with one marker per item (no separator, as llama-server concatenates them) when it has none.
 */
private fun contentWithMarkers(message: ChatMessage, index: Int, marker: String): String {
    val items = message.media.size
    var markers = 0
    var at = message.content.indexOf(marker)
    while (at >= 0) {
        markers++
        at = message.content.indexOf(marker, at + marker.length)
    }
    return when {
        markers == items -> message.content
        markers == 0 -> marker.repeat(items) + message.content
        else -> throw InvalidInputException("message $index has $markers media marker(s) for $items media item(s)")
    }
}

/** This text with every occurrence of [marker] replaced by [replacement]'s value for it, in order. */
private fun String.replaceMarkers(marker: String, replacement: () -> String): String {
    val source = this
    return buildString {
        var from = 0
        var at = source.indexOf(marker)
        while (at >= 0) {
            append(source, from, at).append(replacement())
            from = at + marker.length
            at = source.indexOf(marker, from)
        }
        append(source, from, source.length)
    }
}

/**
 * Placeholders `<__kggml_media_<nonce>_<index>__>` that stand for media item `index`'s marker while a template renders
 * the conversation. The random [nonce] is chosen so that no message contains the placeholder prefix: user text cannot
 * forge one.
 */
internal class MediaPlaceholders private constructor(private val nonce: String) {
    private val prefix get() = "$PREFIX${nonce}_"

    /** The placeholder of media item [index]. */
    fun of(index: Int): String = "$prefix$index$SUFFIX"

    /**
     * [text] (rendered with these placeholders for [media]) with every placeholder replaced by [marker], and the media
     * in the order their placeholders appear in it.
     *
     * @throws InvalidInputException when the template dropped a media item's placeholder or rendered it more than once.
     */
    fun restore(text: String, media: List<LlamaMedia>, marker: String): RenderedChat {
        val order = mutableListOf<Int>()
        val out = StringBuilder(text.length)
        var from = 0
        var at = text.indexOf(prefix)
        while (at >= 0) {
            val start = at + prefix.length
            var end = start
            while (end < text.length && text[end] in '0'..'9') end++
            val index = text.substring(start, end).toIntOrNull()?.takeIf { it in media.indices && text.startsWith(SUFFIX, end) }
            if (index == null || index in order) {
                val problem = if (index == null) "altered a media item's marker" else "rendered media item $index more than once"
                throw InvalidInputException("the chat template $problem")
            }
            order += index
            out.append(text, from, at).append(marker)
            from = end + SUFFIX.length
            at = text.indexOf(prefix, from)
        }
        out.append(text, from, text.length)
        media.indices.firstOrNull { it !in order }?.let {
            throw InvalidInputException("the chat template dropped media item $it (its media marker is not in the rendered prompt)")
        }
        return RenderedChat(out.toString(), order.map { media[it] })
    }

    companion object {
        private const val PREFIX = "<__kggml_media_"
        private const val SUFFIX = "__>"

        /** Placeholders whose prefix occurs in none of [contents]. */
        fun unusedIn(contents: List<String>, random: Random = Random.Default): MediaPlaceholders {
            while (true) {
                val candidate = MediaPlaceholders(random.nextLong().toULong().toString(NONCE_RADIX))
                if (contents.none { candidate.prefix in it }) return candidate
            }
        }

        private const val NONCE_RADIX = 36
    }
}

/** The `KGGML_LLAMA_CHAT_ROLE_*` value of this role. */
private fun ChatRole.abiValue(): Int = when (this) {
    ChatRole.SYSTEM -> LlamaChatAbi.ROLE_SYSTEM
    ChatRole.USER -> LlamaChatAbi.ROLE_USER
    ChatRole.ASSISTANT -> LlamaChatAbi.ROLE_ASSISTANT
    ChatRole.TOOL -> LlamaAgentBridge.ROLE_TOOL // only rendered by the agent add-on (ChatTools.NEEDS_PARSING)
}

/** The model's `tokenizer.chat_template`, or `null` if its GGUF has none. */
internal fun NativeLlamaBridge.modelChatTemplateOrNull(model: Long, backend: ComputeBackend): String? {
    val result = modelChatTemplate(model)
    check(result.status, "kggml_llama_model_chat_template", backend)
    return result.value.takeIf { result.present }
}

/** This conversation for the agent add-on, with the tools object [toolsJson] (#408) or none. */
private fun RawChatRequest.toAgentRequest(toolsJson: String?): LlamaAgentRequest =
    LlamaAgentRequest(roles, contents, reasonings, generation, enableThinking, variablesJson).apply {
        this.toolsJson = toolsJson?.encodeToByteArray()
    }
