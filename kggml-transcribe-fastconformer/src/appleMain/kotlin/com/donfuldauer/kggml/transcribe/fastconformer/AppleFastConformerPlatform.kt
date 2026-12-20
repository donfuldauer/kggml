package com.donfuldauer.kggml.transcribe.fastconformer

import com.donfuldauer.kggml.transcribe.fastconformer.cinterop.kggml_transcribe_fastconformer_install
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.convert

/** The add-on's archive (`libkggml_transcribe_fastconformer.a`) is linked into the app: nothing to load. */
@OptIn(ExperimentalForeignApi::class)
internal actual fun platformInstall(): Int = kggml_transcribe_fastconformer_install().convert()
