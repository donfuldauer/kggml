package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.ComputeBackend

/** iOS: `AUTO` keeps the Metal → CPU order. */
internal actual fun platformDiffusionAutoExcludedBackends(): Set<ComputeBackend> = emptySet()
