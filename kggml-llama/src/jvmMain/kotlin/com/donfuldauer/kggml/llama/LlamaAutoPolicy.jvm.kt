package com.donfuldauer.kggml.llama

/** JVM desktop: `AUTO` picks Metal (macOS) or Vulkan (the Linux / Windows x86_64 add-on) when available. */
internal actual fun platformLlamaAutoPolicy(): LlamaAutoPolicy = LlamaAutoPolicy.BEST_AVAILABLE
