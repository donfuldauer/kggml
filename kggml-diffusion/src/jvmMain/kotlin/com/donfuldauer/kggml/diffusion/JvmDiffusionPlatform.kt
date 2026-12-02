package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader

/**
 * Loads the Kggml diffusion native libraries (`kggml_diffusion`, `kggml_diffusion_jni`) on JVM Desktop, after
 * the shared ggml runtime. Lookup: `kggml.diffusion.native.path` / `KGGML_DIFFUSION_NATIVE_PATH`, then
 * `kggml.native.path`, then `java.library.path` (see [JvmEngineLibraryLoader]).
 */
internal val jvmDiffusionLoader: JvmEngineLibraryLoader = JvmEngineLibraryLoader("diffusion")

internal actual fun createPlatformDiffusionBridge(): NativeDiffusionBridge =
    JniDiffusionBridge(jvmDiffusionLoader::load)
