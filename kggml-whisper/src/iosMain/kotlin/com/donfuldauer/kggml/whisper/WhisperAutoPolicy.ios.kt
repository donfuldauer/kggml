package com.donfuldauer.kggml.whisper

/** iOS: `AUTO` keeps the Core ML → Metal → CPU order. */
internal actual fun platformWhisperAutoPolicy(): WhisperAutoPolicy = WhisperAutoPolicy.BEST_AVAILABLE
