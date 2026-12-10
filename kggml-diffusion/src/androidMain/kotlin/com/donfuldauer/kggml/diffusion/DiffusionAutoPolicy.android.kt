package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.ComputeBackend

/**
 * Android: `AUTO` never picks OpenCL for diffusion. ggml's OpenCL backend has no kernel for some ops of the
 * stable-diffusion.cpp graphs (SD-Turbo's Q8_0 `GET_ROWS` aborted a Galaxy S22+, issue #238).
 */
internal actual fun platformDiffusionAutoExcludedBackends(): Set<ComputeBackend> = setOf(ComputeBackend.GPU_OPENCL)
