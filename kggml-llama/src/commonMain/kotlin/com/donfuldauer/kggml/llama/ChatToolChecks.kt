package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InvalidInputException

/** The checks of a tool-calling chat (#408) done before anything is sent to the agent add-on. */
internal object ChatToolChecks {
    /**
     * Checks [options] against [chatOptions]: a user grammar cannot be combined with tools (#408), whose calls the
     * engine constrains with the add-on's grammar.
     *
     * @throws InvalidInputException when both are set.
     */
    fun checkGrammar(options: GenerationOptions, chatOptions: ChatOptions) {
        if (options.grammar != null && chatOptions.tools.isNotEmpty()) {
            throw InvalidInputException("GenerationOptions.grammar and ChatOptions.tools cannot be used together")
        }
    }

    /**
     * Checks the tools, the tool choice, a continued final ASSISTANT message and the tool call arguments of [messages]
     * and [options].
     *
     * @throws InvalidInputException for the first problem found.
     */
    fun validate(messages: List<ChatMessage>, options: ChatOptions) {
        val problem = toolsProblem(options) ?: continuationProblem(messages, options) ?: argumentsProblem(messages)
        if (problem != null) throw InvalidInputException(problem)
    }

    /** What is wrong with the tools and the tool choice of [options], or `null`. */
    private fun toolsProblem(options: ChatOptions): String? {
        val tools = options.tools
        val duplicate = tools.groupBy { it.name }.entries.firstOrNull { it.value.size > 1 }?.key
        val choice = options.toolChoice
        return when {
            tools.size > ChatTool.MAX_TOOLS -> "at most ${ChatTool.MAX_TOOLS} tools, was ${tools.size}"
            duplicate != null -> "tool \"$duplicate\" is defined more than once"
            choice is ToolChoice.Named && tools.none { it.name == choice.name } ->
                "ToolChoice.Named(\"${choice.name}\") names no tool of ChatOptions.tools"
            choice == ToolChoice.Required && tools.isEmpty() -> "ToolChoice.Required needs ChatOptions.tools"
            else -> null
        }
    }

    /** Why a final ASSISTANT message of [messages] cannot be continued with [options]' tools, or `null`. */
    private fun continuationProblem(messages: List<ChatMessage>, options: ChatOptions): String? {
        val last = messages.lastOrNull()?.takeIf { it.role == ChatRole.ASSISTANT } ?: return null
        val required = options.toolChoice != ToolChoice.Auto && options.toolChoice != ToolChoice.None
        val calls = last.toolCalls.isNotEmpty() || (required && options.tools.isNotEmpty())
        return if (calls) {
            "a final ASSISTANT message cannot be continued with tool calls or a required tool call; " +
                "end the conversation with the USER or TOOL message to answer"
        } else {
            null
        }
    }

    /** The first tool call of [messages] whose arguments are not JSON, as a problem, or `null`. */
    private fun argumentsProblem(messages: List<ChatMessage>): String? = messages.withIndex().firstNotNullOfOrNull { (index, message) ->
        message.toolCalls.firstOrNull { ChatTools.parseOrNull(it.argumentsJson) == null }
            ?.let { "message $index: the arguments of tool call \"${it.name}\" are not JSON" }
    }
}
