package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.ComputeBackend

/** iOS and macOS (Kotlin/Native): `AUTO` keeps the Metal → CPU order. */
internal actual fun platformDiffusionAutoExcludedBackends(): Set<ComputeBackend> = emptySet()
