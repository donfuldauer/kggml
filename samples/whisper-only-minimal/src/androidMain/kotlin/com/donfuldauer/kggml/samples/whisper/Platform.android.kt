package com.donfuldauer.kggml.samples.whisper

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi

@OptIn(ExperimentalKggmlApi::class) // GPU_VULKAN, the Android GPU
actual val platformGpuBackend: ComputeBackend = ComputeBackend.GPU_VULKAN
