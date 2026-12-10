package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.ChatOptions
import com.donfuldauer.kggml.llama.ChatTemplate

/** Which chat template renders the conversation (`ChatOptions.template`). */
enum class TemplateChoice(val label: String) {
    /** The GGUF's own `tokenizer.chat_template` (`ChatTemplate.Model`); ChatML when the model has none. */
    MODEL("From the model"),

    /** One of llama.cpp's builtin formats (`ChatTemplate.Builtin`, names from `LlamaEngine.builtinChatTemplates()`). */
    BUILTIN("Builtin format"),

    /** A Jinja template typed or pasted by the user (`ChatTemplate.Jinja`). */
    JINJA("Custom Jinja"),
}

/** The template variable `enable_thinking` (`ChatOptions.enableThinking`) of reasoning models (Qwen3, SmolLM3, …). */
enum class ThinkingMode(val label: String, val enableThinking: Boolean?) {
    /** Leaves the variable undefined, so the template's own default applies. */
    TEMPLATE_DEFAULT("Template default", null),
    ON("On", true),
    OFF("Off", false),
}

/**
 * The chat-template settings of the LLM screen, turned into [ChatOptions] for every `chat` / `formatChat` call.
 *
 * @property choice which template renders the conversation.
 * @property builtinName the builtin format of [TemplateChoice.BUILTIN].
 * @property jinjaSource the template of [TemplateChoice.JINJA].
 * @property thinking the `enable_thinking` variable.
 * @property variablesJson extra template variables as a JSON object (`ChatOptions.templateVariablesJson`), blank for
 *   none.
 */
data class ChatTemplateSettings(
    val choice: TemplateChoice = TemplateChoice.MODEL,
    val builtinName: String = ChatTemplateSettings.FALLBACK_BUILTIN_TEMPLATE,
    val jinjaSource: String = "",
    val thinking: ThinkingMode = ThinkingMode.TEMPLATE_DEFAULT,
    val variablesJson: String = "",
) {
    /** Why the template variables cannot be used (not a JSON object), or `null`. */
    val variablesProblem: String?
        get() {
            if (variablesJson.isBlank()) return null
            return try {
                if (MiniJson.parse(variablesJson) is Map<*, *>) null else "Template variables must be a JSON object"
            } catch (e: MiniJson.ParseException) {
                "Template variables are not valid JSON: ${e.message}"
            }
        }

    /** Why these settings cannot render a prompt, or `null` when they can. */
    val problem: String?
        get() = when {
            choice == TemplateChoice.JINJA && jinjaSource.isBlank() -> "Enter a Jinja chat template, or pick another template"
            choice == TemplateChoice.BUILTIN && builtinName.isBlank() -> "Pick a builtin chat format"
            else -> variablesProblem
        }

    /**
     * The [ChatOptions] of every chat with a model whose GGUF template is [modelTemplate]: [TemplateChoice.MODEL] falls
     * back to llama.cpp's builtin ChatML when the GGUF has none (the engine would otherwise report the missing
     * template as an error).
     *
     * @throws IllegalStateException with [problem] when the settings cannot render a prompt.
     */
    @OptIn(ExperimentalKggmlApi::class)
    fun chatOptions(modelTemplate: String?): ChatOptions {
        problem?.let { throw IllegalStateException(it) }
        val template = when (choice) {
            TemplateChoice.MODEL -> if (modelTemplate !=
                null
            ) {
                ChatTemplate.Model
            } else {
                ChatTemplate.Builtin(ChatTemplateSettings.FALLBACK_BUILTIN_TEMPLATE)
            }
            TemplateChoice.BUILTIN -> ChatTemplate.Builtin(builtinName.trim())
            TemplateChoice.JINJA -> ChatTemplate.Jinja(jinjaSource)
        }
        return ChatOptions(
            template = template,
            enableThinking = thinking.enableThinking,
            templateVariablesJson = variablesJson.trim().ifEmpty { null },
        )
    }

    /** What the screen says about the template in use with a model that [hasModelTemplate] (or not). */
    fun describe(hasModelTemplate: Boolean): String = when (choice) {
        TemplateChoice.MODEL -> if (hasModelTemplate) "Chat template: from the model" else "Model has no chat template: using ChatML"
        TemplateChoice.BUILTIN -> "Chat template: builtin ${builtinName.trim()}"
        TemplateChoice.JINJA -> "Chat template: custom Jinja (${jinjaSource.length} chars)"
    }

    companion object {
        /** The builtin format used when nothing else is known: ChatML, which every llama.cpp build has. */
        const val FALLBACK_BUILTIN_TEMPLATE: String = "chatml"
    }
}
