package com.donfuldauer.kggml.whisper

/** JVM desktop: `AUTO` picks Metal (macOS) or Vulkan (the Linux / Windows x86_64 add-on) when available. */
internal actual fun platformWhisperAutoPolicy(): WhisperAutoPolicy = WhisperAutoPolicy.BEST_AVAILABLE
