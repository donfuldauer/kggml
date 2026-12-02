package com.donfuldauer.kggml.whisper

/** JVM desktop: `AUTO` picks Metal (macOS) or Vulkan (Linux add-on) when available. */
internal actual fun platformWhisperAutoPolicy(): WhisperAutoPolicy = WhisperAutoPolicy.BEST_AVAILABLE
