package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException

/** What [ChatTemplateCache.render] renders: the conversation, its template options and the message-list rules. */
internal class ChatRenderRequest(
    val messages: List<ChatMessage>,
    val chatOptions: ChatOptions,
    val addGenerationPrompt: Boolean,
    /** [LlamaEngine.chat] requires a final USER message; [LlamaEngine.formatChat] does not. */
    val requireUserLast: Boolean,
)

/** A conversation rendered by its chat template, with every image of the conversation in order. */
internal class RenderedChat(val text: String, val images: List<LlamaImage>)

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

    /**
     * Validates the messages of [request] and renders them for [model] ([modelHasTemplate]: whether its GGUF has a
     * `tokenizer.chat_template`). Media markers are counted (or prepended) per message.
     *
     * @throws InvalidInputException for invalid messages and template failures.
     */
    fun render(bridge: NativeLlamaBridge, model: Long, modelHasTemplate: Boolean, request: ChatRenderRequest): RenderedChat {
        val messages = request.messages
        chatRuleViolation(messages, request.requireUserLast)?.let { throw InvalidInputException(it) }
        val marker = bridge.mtmdDefaultMarker()
        val options = request.chatOptions
        val raw = RawChatRequest(
            roles = IntArray(messages.size) { messages[it].role.abiValue() },
            contents = Array(messages.size) { contentWithMarkers(messages[it], it, marker).encodeToByteArray() },
            addGenerationPrompt = request.addGenerationPrompt,
            enableThinking = when (options.enableThinking) {
                null -> -1
                false -> 0
                true -> 1
            },
            variablesJson = options.templateVariablesJson?.encodeToByteArray(),
        )
        val template = handle(bridge, model, modelHasTemplate, options.template)
        val result = bridge.chatTemplateApply(template, raw)
        bridge.check(result.status, "kggml_llama_chat_template_apply")
        return RenderedChat(result.bytes.decodeToString(), messages.flatMap { it.images })
    }

    /** Frees every parsed template. Idempotent. */
    fun free(bridge: NativeLlamaBridge) {
        if (overrideHandle != 0L) bridge.chatTemplateFree(overrideHandle)
        if (modelHandle != 0L) bridge.chatTemplateFree(modelHandle)
        overrideHandle = 0L
        overrideKey = null
        modelHandle = 0L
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
        const val NO_TEMPLATE = "the model has no chat template (tokenizer.chat_template); pass " +
            "ChatOptions(template = ChatTemplate.Builtin(\"chatml\")) or ChatTemplate.Jinja(...) with the model's format"
    }
}

/**
 * The first message-list rule [messages] break, or `null`: not empty, a final USER message ([requireUserLast]), and
 * SYSTEM messages only before the first other message.
 */
private fun chatRuleViolation(messages: List<ChatMessage>, requireUserLast: Boolean): String? {
    val firstOther = messages.indexOfFirst { it.role != ChatRole.SYSTEM }
    val late = if (firstOther < 0) null else (firstOther until messages.size).firstOrNull { messages[it].role == ChatRole.SYSTEM }
    return when {
        messages.isEmpty() -> "messages must not be empty"
        requireUserLast && messages.last().role != ChatRole.USER ->
            "the last message must be a USER message, was ${messages.last().role}"
        late != null -> "SYSTEM message $late follows a non-system message; system messages must come first"
        else -> null
    }
}

/**
 * The content of [message] (at [index]) with one [marker] per image: as written when its markers match its images,
 * prefixed with one marker per image (no separator, as llama-server concatenates them) when it has none.
 */
private fun contentWithMarkers(message: ChatMessage, index: Int, marker: String): String {
    val images = message.images.size
    var markers = 0
    var at = message.content.indexOf(marker)
    while (at >= 0) {
        markers++
        at = message.content.indexOf(marker, at + marker.length)
    }
    return when {
        markers == images -> message.content
        markers == 0 -> marker.repeat(images) + message.content
        else -> throw InvalidInputException("message $index has $markers media marker(s) for $images image(s)")
    }
}

/** The `KGGML_LLAMA_CHAT_ROLE_*` value of this role. */
private fun ChatRole.abiValue(): Int = when (this) {
    ChatRole.SYSTEM -> LlamaChatAbi.ROLE_SYSTEM
    ChatRole.USER -> LlamaChatAbi.ROLE_USER
    ChatRole.ASSISTANT -> LlamaChatAbi.ROLE_ASSISTANT
}

/** The model's `tokenizer.chat_template`, or `null` if its GGUF has none. */
internal fun NativeLlamaBridge.modelChatTemplateOrNull(model: Long, backend: ComputeBackend): String? {
    val result = modelChatTemplate(model)
    check(result.status, "kggml_llama_model_chat_template", backend)
    return result.value.takeIf { result.present }
}
