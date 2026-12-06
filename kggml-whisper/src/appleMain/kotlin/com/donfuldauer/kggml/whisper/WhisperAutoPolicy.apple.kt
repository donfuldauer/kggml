package com.donfuldauer.kggml.whisper

/** iOS and macOS (Kotlin/Native): `AUTO` keeps the Core ML → Metal → CPU order. */
internal actual fun platformWhisperAutoPolicy(): WhisperAutoPolicy = WhisperAutoPolicy.BEST_AVAILABLE
