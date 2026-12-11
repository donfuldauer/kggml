package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader

/**
 * Loads the Kggml llama native libraries (`kggml_llama`, `kggml_llama_jni`) on JVM Desktop, after the shared ggml
 * runtime. Lookup: `kggml.llama.native.path` / `KGGML_LLAMA_NATIVE_PATH`, then `kggml.native.path`, then the
 * libraries bundled in this module's jar, then `java.library.path` (see [JvmEngineLibraryLoader]).
 */
internal val jvmLlamaLoader: JvmEngineLibraryLoader = JvmEngineLibraryLoader("llama", LlamaEngine::class.java)

internal actual fun createPlatformLlamaBridge(): NativeLlamaBridge = JniLlamaBridge(jvmLlamaLoader::load)
