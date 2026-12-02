package com.donfuldauer.kggml.whisper

/** Android: whisper runs several times faster on the CPU than on ggml's OpenCL or Vulkan backend (issue #160). */
internal actual fun platformWhisperAutoPolicy(): WhisperAutoPolicy = WhisperAutoPolicy.CPU
