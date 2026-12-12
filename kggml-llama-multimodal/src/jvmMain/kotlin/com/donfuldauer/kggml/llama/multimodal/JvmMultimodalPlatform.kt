package com.donfuldauer.kggml.llama.multimodal

import com.donfuldauer.kggml.llama.LlamaAddons
import com.donfuldauer.kggml.llama.LlamaMultimodalBridge
import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader
import java.io.File

/**
 * Loads the add-on's native libraries (`kggml_llama_mtmd`, `kggml_llama_mtmd_jni`) on JVM desktop, after
 * `kggml-llama`'s. Lookup: the `kggml.llama_mtmd.native.path` / `KGGML_LLAMA_MTMD_NATIVE_PATH` directory, then the
 * engine's `kggml.llama.native.path` directory when it holds them (a host build tree has both), then
 * `kggml.native.path`, then the libraries bundled in this module's jar, then `java.library.path`
 * ([JvmEngineLibraryLoader]).
 */
internal val jvmMultimodalLoader: JvmEngineLibraryLoader = JvmEngineLibraryLoader("llama_mtmd", LlamaMultimodal::class.java)

internal actual fun createPlatformMultimodalBridge(): LlamaMultimodalBridge {
    LlamaAddons.loadEngine()
    val explicit = System.getProperty(jvmMultimodalLoader.pathProperty)?.takeIf { it.isNotBlank() }
        ?: System.getenv(jvmMultimodalLoader.pathEnv)?.takeIf { it.isNotBlank() }
    val engineDir = System.getProperty(ENGINE_PATH_PROPERTY)?.takeIf { it.isNotBlank() }?.let(::File)
        ?.takeIf { File(it, System.mapLibraryName(jvmMultimodalLoader.jniLibrary)).isFile }
    if (explicit == null && engineDir != null) {
        jvmMultimodalLoader.loadFromDirectory(engineDir)
    } else {
        jvmMultimodalLoader.load()
    }
    return JniMultimodalBridge.checked()
}

/** `kggml-llama`'s explicit native directory, which a host build tree shares with the add-on. */
private const val ENGINE_PATH_PROPERTY = "kggml.llama.native.path"
