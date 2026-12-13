package com.donfuldauer.kggml.diffusion.tokenizer.qwen

import com.donfuldauer.kggml.diffusion.tokenizer.qwen.cinterop.kggml_diffusion_vocab_qwen
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.rawValue

/** The add-on's archive (`libkggml_diffusion_vocab_qwen.a`) is linked into the app; its accessor returns the static data. */
@OptIn(ExperimentalForeignApi::class)
internal actual fun platformVocabularyAddress(): Long =
    checkNotNull(kggml_diffusion_vocab_qwen()) { "kggml_diffusion_vocab_qwen() returned NULL" }.rawValue.toLong()
