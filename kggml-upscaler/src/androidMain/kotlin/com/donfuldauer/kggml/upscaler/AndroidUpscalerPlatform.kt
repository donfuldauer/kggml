package com.donfuldauer.kggml.upscaler

import com.donfuldauer.kggml.core.ComputeBackend

/**
 * Loads `libkggml_upscaler_jni.so` from the APK's native library directory. Its `DT_NEEDED` dependencies
 * (`libkggml_upscaler.so`, `libkggml_runtime.so`, `libggml*.so`, `libc++_shared.so`) are packaged alongside it as
 * jniLibs and resolved by the Android linker from the same directory.
 */
internal object AndroidUpscalerLibraryLoader {
    const val JNI_LIBRARY: String = "kggml_upscaler_jni"

    @Volatile
    private var loaded = false

    fun load() {
        if (loaded) return
        synchronized(this) {
            if (loaded) return
            System.loadLibrary(JNI_LIBRARY)
            loaded = true
        }
    }
}

internal actual fun createPlatformUpscalerBridge(): NativeUpscalerBridge =
    JniUpscalerBridge(AndroidUpscalerLibraryLoader::load)

/**
 * Android: `AUTO` never picks OpenCL for the upscaler. ggml's OpenCL backend has no kernel for some ops of the
 * stable-diffusion.cpp graphs (issue #238); an explicit `GPU_OPENCL` request still uses it.
 */
internal actual fun platformUpscalerAutoExcludedBackends(): Set<ComputeBackend> = setOf(ComputeBackend.GPU_OPENCL)
