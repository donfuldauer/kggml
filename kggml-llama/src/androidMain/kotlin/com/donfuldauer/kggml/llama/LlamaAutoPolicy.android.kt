package com.donfuldauer.kggml.llama

/**
 * Android: llama.cpp ran slower on ggml's OpenCL backend than on the CPU of an Adreno 730 phone (issue #245), and
 * generated wrong tokens for Qwen2.5-0.5B there (issue #312).
 */
internal actual fun platformLlamaAutoPolicy(): LlamaAutoPolicy = LlamaAutoPolicy.CPU
