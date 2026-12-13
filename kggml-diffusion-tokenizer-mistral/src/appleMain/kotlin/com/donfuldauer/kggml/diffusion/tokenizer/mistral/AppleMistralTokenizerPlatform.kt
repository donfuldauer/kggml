package com.donfuldauer.kggml.diffusion.tokenizer.mistral

import com.donfuldauer.kggml.diffusion.tokenizer.mistral.cinterop.kggml_diffusion_vocab_mistral
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.rawValue

/** The add-on's archive (`libkggml_diffusion_vocab_mistral.a`) is linked into the app; its accessor returns the static data. */
@OptIn(ExperimentalForeignApi::class)
internal actual fun platformVocabularyAddress(): Long =
    checkNotNull(kggml_diffusion_vocab_mistral()) { "kggml_diffusion_vocab_mistral() returned NULL" }.rawValue.toLong()
