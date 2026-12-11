package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader

/**
 * Loads the Kggml diffusion native libraries (`kggml_diffusion`, `kggml_diffusion_jni`) on JVM Desktop, after
 * the shared ggml runtime. Lookup: `kggml.diffusion.native.path` / `KGGML_DIFFUSION_NATIVE_PATH`, then
 * `kggml.native.path`, then the libraries bundled in this module's jar, then `java.library.path`
 * (see [JvmEngineLibraryLoader]).
 */
internal val jvmDiffusionLoader: JvmEngineLibraryLoader = JvmEngineLibraryLoader("diffusion", DiffusionEngine::class.java)

internal actual fun createPlatformDiffusionBridge(): NativeDiffusionBridge =
    JniDiffusionBridge(jvmDiffusionLoader::load)
