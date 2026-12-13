package com.donfuldauer.kggml.diffusion.tokenizer.mistral

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.diffusion.DiffusionAddons
import kotlin.concurrent.atomics.AtomicBoolean

/**
 * The Mistral tokenizer add-on of `kggml-diffusion` (#450): the Mistral vocabulary (BPE merges and vocab.json) that
 * FLUX.2 and ERNIE-Image need, in its own native data library (`libkggml_diffusion_vocab_mistral`), so apps for other
 * model families do not ship it.
 *
 * Call [install] once, before creating a [com.donfuldauer.kggml.diffusion.DiffusionEngine] for such a model. Without it,
 * loading the model fails with an [com.donfuldauer.kggml.core.InvalidInputException] that names this module.
 * Installing is explicit (no reflection or service loading) and the same on every platform; SD 1.x / 2.x / XL models
 * (CLIP, built into `kggml-diffusion`) need no tokenizer add-on.
 */
@ExperimentalKggmlApi
public object MistralTokenizer {
    private val installed = AtomicBoolean(false)

    /**
     * Loads the add-on's native library and registers its vocabulary with `kggml-diffusion` (loading the engine's
     * libraries too when needed). Idempotent and thread-safe.
     *
     * @throws NativeFailureException if a native library cannot be loaded.
     * @throws com.donfuldauer.kggml.core.InvalidInputException if the add-on and `kggml-diffusion` are different Kggml
     *   versions (align them with the `kggml-bom`).
     */
    public fun install() {
        if (installed.load()) return
        // A typed failure (the engine's own load failure) passes through; anything else, typically an
        // UnsatisfiedLinkError, becomes a NativeFailureException.
        val address = runCatching(::platformVocabularyAddress).getOrElse { failure ->
            throw failure as? InferenceException ?: NativeFailureException(
                message = "Failed to load the Kggml Mistral tokenizer native library: " +
                    (failure.message ?: failure::class.simpleName),
                cause = failure,
            )
        }
        DiffusionAddons.registerVocabulary(address)
        installed.store(true)
    }

    /** Whether [install] has registered the Mistral vocabulary with `kggml-diffusion` in this process. */
    public val isInstalled: Boolean get() = installed.load()
}

/** Loads the add-on's native library and returns its `const kggml_diffusion_vocab_data *` (static data). */
internal expect fun platformVocabularyAddress(): Long
