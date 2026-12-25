package com.donfuldauer.kggml.llama.multimodal

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.llama.LlamaAddons
import com.donfuldauer.kggml.llama.LlamaMultimodalBridge

/**
 * The multimodal add-on of `kggml-llama` (#450): libmtmd, llama.cpp's projector runtime, in its own native library
 * (`libkggml_llama_mtmd`), so text-only apps do not ship it.
 *
 * Call [install] once, before creating a [com.donfuldauer.kggml.llama.LlamaEngine] with a projector
 * ([com.donfuldauer.kggml.llama.LlamaEngineOptions.projectorPath]); image prompts then work as documented on
 * `LlamaEngine.generate`. Without it, an engine with a projector fails with [InvalidInputException] that names this
 * module. Installing is explicit (no reflection or service loading) and the same on every platform. Text-to-speech
 * ([SpeechSynthesizer]) installs the add-on itself.
 *
 * Experimental: vision input follows libmtmd, whose API and marker conventions are still changing upstream.
 */
@ExperimentalKggmlApi
public object LlamaMultimodal {
    /**
     * Loads the add-on's native library and registers it with `kggml-llama`. Idempotent and thread-safe: later calls
     * return at once.
     *
     * @throws NativeFailureException if the native library cannot be loaded.
     * @throws InvalidInputException if the add-on and `kggml-llama` are different Kggml versions (align them with
     *   the `kggml-bom`).
     */
    public fun install() {
        if (LlamaAddons.multimodal != null) return
        // Typed failures (a version mismatch, the engine's own load failure) pass through; anything else, typically an
        // UnsatisfiedLinkError, becomes a NativeFailureException.
        val bridge = runCatching(::createPlatformMultimodalBridge).getOrElse { failure ->
            throw failure as? InferenceException ?: NativeFailureException(
                message = "Failed to load the Kggml multimodal native library: ${failure.message ?: failure::class.simpleName}",
                cause = failure,
            )
        }
        val _ = LlamaAddons.registerMultimodal(bridge) // false: another thread installed it first, which is fine
    }

    /** Whether [install] has registered the add-on with `kggml-llama` in this process. */
    public val isInstalled: Boolean get() = LlamaAddons.multimodal != null
}

/**
 * Creates the platform bridge: loads the native libraries (after `kggml-llama`'s) and checks that they match the loaded
 * engine (`kggml_llama_mtmd_check_engine`), throwing [InvalidInputException] when they do not.
 */
internal expect fun createPlatformMultimodalBridge(): LlamaMultimodalBridge

/** `kggml_status` OK. */
internal const val MTMD_STATUS_OK: Int = 0

/** Throws [InvalidInputException] with the add-on's message unless the engine check returned OK. */
internal fun requireEngineMatch(status: Int, lastError: () -> String) {
    if (status != MTMD_STATUS_OK) {
        throw InvalidInputException(lastError().ifEmpty { "kggml-llama-multimodal does not match the loaded kggml-llama" })
    }
}
