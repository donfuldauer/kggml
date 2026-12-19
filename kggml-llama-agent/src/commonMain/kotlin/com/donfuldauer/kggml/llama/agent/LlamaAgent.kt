package com.donfuldauer.kggml.llama.agent

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.llama.LlamaAddons
import com.donfuldauer.kggml.llama.LlamaAgentBridge

/**
 * The agent add-on of `kggml-llama` (#407): llama.cpp's chat layer, the renderer and reply parser llama-server uses, in
 * its own native library (`libkggml_llama_agent`), so apps that do not parse reasoning do not ship it.
 *
 * Call [install] once, before chatting with [com.donfuldauer.kggml.llama.ChatReasoning.PARSE] (the default of
 * `ChatOptions.reasoning`) or [com.donfuldauer.kggml.llama.ChatReasoning.HIDE]: `LlamaEngine.chatEvents` then renders
 * the conversation as llama-server does and splits the reply into reasoning and content, for the model's own format
 * (`<think>` tags, gpt-oss channels, ...), found from its chat template. Without it those modes fail with
 * [InvalidInputException] naming this module. Installing is explicit (no reflection or service loading) and the same on
 * every platform.
 *
 * Experimental: reasoning formats follow llama.cpp's chat parser, which changes with new model families upstream.
 */
@ExperimentalKggmlApi
public object LlamaAgent {
    /**
     * Loads the add-on's native library and registers it with `kggml-llama`. Idempotent and thread-safe: later calls
     * return at once.
     *
     * @throws NativeFailureException if the native library cannot be loaded.
     * @throws InvalidInputException if the add-on and `kggml-llama` are different Kggml versions (align them with
     *   the `kggml-bom`).
     */
    public fun install() {
        if (LlamaAddons.agent != null) return
        val bridge = runCatching(::createPlatformAgentBridge).getOrElse { throw agentLoadFailure(it) }
        val _ = LlamaAddons.registerAgent(bridge) // false: another thread installed it first, which is fine
    }

    /** Whether [install] has registered the add-on with `kggml-llama` in this process. */
    public val isInstalled: Boolean get() = LlamaAddons.agent != null
}

/**
 * Creates the platform bridge: loads the native libraries (after `kggml-llama`'s) and checks that they match the loaded
 * engine (`kggml_llama_agent_check_engine`), throwing [InvalidInputException] when they do not.
 */
internal expect fun createPlatformAgentBridge(): LlamaAgentBridge

/**
 * The exception [LlamaAgent.install] throws for [failure]: typed failures (a version mismatch, the engine's own load
 * failure) pass through; anything else, typically an `UnsatisfiedLinkError`, becomes a [NativeFailureException].
 */
internal fun agentLoadFailure(failure: Throwable): InferenceException = failure as? InferenceException ?: NativeFailureException(
    message = "Failed to load the Kggml agent native library: ${failure.message ?: failure::class.simpleName}",
    cause = failure,
)

/** `kggml_status` OK. */
internal const val AGENT_STATUS_OK: Int = 0

/** Throws [InvalidInputException] with the add-on's message unless the engine check returned OK. */
internal fun requireEngineMatch(status: Int, lastError: () -> String) {
    if (status != AGENT_STATUS_OK) {
        throw InvalidInputException(lastError().ifEmpty { "kggml-llama-agent does not match the loaded kggml-llama" })
    }
}
