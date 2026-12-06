package com.donfuldauer.kggml.llama

/**
 * iOS and macOS (Kotlin/Native): `AUTO` keeps the Metal → CPU order (the CPU on the simulator, where Metal is
 * unavailable).
 */
internal actual fun platformLlamaAutoPolicy(): LlamaAutoPolicy = LlamaAutoPolicy.BEST_AVAILABLE
