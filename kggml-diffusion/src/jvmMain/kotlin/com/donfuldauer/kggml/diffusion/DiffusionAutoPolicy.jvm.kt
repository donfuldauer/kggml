package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.ComputeBackend

/** JVM desktop: `AUTO` picks Metal (macOS) or Vulkan (the Linux / Windows x86_64 add-on) when available. */
internal actual fun platformDiffusionAutoExcludedBackends(): Set<ComputeBackend> = emptySet()
