package com.donfuldauer.kggml.llama

/** Android: llama.cpp ran slower on ggml's OpenCL backend than on the CPU of an Adreno 730 phone (issue #245). */
internal actual fun platformLlamaAutoPolicy(): LlamaAutoPolicy = LlamaAutoPolicy.CPU
