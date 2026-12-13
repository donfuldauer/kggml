package com.donfuldauer.kggml.upscaler

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader

/**
 * Loads the Kggml upscaler native libraries (`kggml_upscaler`, `kggml_upscaler_jni`) on JVM Desktop, after the shared
 * ggml runtime. Lookup: `kggml.upscaler.native.path` / `KGGML_UPSCALER_NATIVE_PATH`, then `kggml.native.path`, then
 * the libraries bundled in this module's jar, then `java.library.path` (see [JvmEngineLibraryLoader]).
 */
internal val jvmUpscalerLoader: JvmEngineLibraryLoader = JvmEngineLibraryLoader("upscaler", ImageUpscaler::class.java)

internal actual fun createPlatformUpscalerBridge(): NativeUpscalerBridge = JniUpscalerBridge(jvmUpscalerLoader::load)

/** JVM desktop: `AUTO` picks Metal (macOS) or Vulkan (the Linux / Windows x86_64 add-on) when available. */
internal actual fun platformUpscalerAutoExcludedBackends(): Set<ComputeBackend> = emptySet()
