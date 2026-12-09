package com.donfuldauer.kggml.llama

/**
 * Android: llama.cpp ran slower on ggml's OpenCL backend than on the CPU of an Adreno 730 phone (issue #245), and
 * two of ggml's Adreno OpenCL kernels gave wrong results there (issue #343, fix not yet verified on a device).
 */
internal actual fun platformLlamaAutoPolicy(): LlamaAutoPolicy = LlamaAutoPolicy.CPU
