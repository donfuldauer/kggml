package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.InternalKggmlApi

/**
 * The tokenizer add-ons installed into `kggml-diffusion` (#450). `libkggml_diffusion` embeds only the CLIP vocabulary
 * (every SD 1.x / 2.x / XL model); the T5, UMT5, Qwen2 and Mistral vocabularies are the
 * `com.donfuldauer:kggml-diffusion-tokenizer-<name>` add-ons, whose `install()` registers their native data here. A
 * model whose text encoder needs a vocabulary that is not installed fails to load with an
 * [com.donfuldauer.kggml.core.InvalidInputException] that names the add-on.
 *
 * Registration is process-wide, idempotent and thread-safe, with no reflection or `ServiceLoader`, so it works the same
 * on every platform. Not public API: apps call the add-on's `install()`.
 */
@InternalKggmlApi
public object DiffusionAddons {
    /** `KGGML_DIFFUSION_VOCAB_T5`: SD3 / 3.5, FLUX.1, Chroma, Anima. */
    public const val VOCAB_T5: Int = 0

    /** `KGGML_DIFFUSION_VOCAB_UMT5`: Wan 2.1 / 2.2. */
    public const val VOCAB_UMT5: Int = 1

    /** `KGGML_DIFFUSION_VOCAB_QWEN2`: Qwen-Image, Z-Image, Ovis-Image, FLUX.2 klein, HiDream-O1, Anima. */
    public const val VOCAB_QWEN2: Int = 2

    /** `KGGML_DIFFUSION_VOCAB_MISTRAL`: FLUX.2, ERNIE-Image. */
    public const val VOCAB_MISTRAL: Int = 3

    /**
     * Registers a tokenizer add-on's vocabulary with the engine, loading `kggml-diffusion`'s native libraries (and the
     * shared runtime) first when needed. [dataAddress] is the `const kggml_diffusion_vocab_data *` the add-on's native
     * library returned: static data that stays valid for the rest of the process. Registering again is harmless.
     *
     * @throws com.donfuldauer.kggml.core.NativeFailureException if the engine's native library cannot be loaded.
     * @throws com.donfuldauer.kggml.core.InvalidInputException if the engine refuses the data (e.g. an add-on of
     *   another Kggml version: align them with `kggml-bom`).
     */
    public fun registerVocabulary(dataAddress: Long): Unit =
        registerVocabulary(DiffusionBridgeHolder.platform.get(), dataAddress)

    /**
     * Whether a vocabulary of [kind] ([VOCAB_T5], [VOCAB_UMT5], [VOCAB_QWEN2], [VOCAB_MISTRAL]) is registered. Loads
     * the engine's native libraries when needed.
     *
     * @throws com.donfuldauer.kggml.core.NativeFailureException if the engine's native library cannot be loaded.
     */
    public fun isVocabularyRegistered(kind: Int): Boolean = DiffusionBridgeHolder.platform.get().vocabRegistered(kind)

    /** [registerVocabulary] on [bridge] (tests use a fake). */
    internal fun registerVocabulary(bridge: NativeDiffusionBridge, dataAddress: Long) {
        bridge.check(bridge.registerVocab(dataAddress), "kggml_diffusion_register_vocab")
    }
}
