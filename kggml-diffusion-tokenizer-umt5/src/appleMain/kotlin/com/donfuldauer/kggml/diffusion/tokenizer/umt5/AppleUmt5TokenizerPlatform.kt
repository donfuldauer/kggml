package com.donfuldauer.kggml.diffusion.tokenizer.umt5

import com.donfuldauer.kggml.diffusion.tokenizer.umt5.cinterop.kggml_diffusion_vocab_umt5
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.rawValue

/** The add-on's archive (`libkggml_diffusion_vocab_umt5.a`) is linked into the app; its accessor returns the static data. */
@OptIn(ExperimentalForeignApi::class)
internal actual fun platformVocabularyAddress(): Long =
    checkNotNull(kggml_diffusion_vocab_umt5()) { "kggml_diffusion_vocab_umt5() returned NULL" }.rawValue.toLong()
