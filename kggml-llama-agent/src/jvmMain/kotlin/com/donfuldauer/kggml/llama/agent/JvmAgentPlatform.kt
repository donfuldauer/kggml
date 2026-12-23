package com.donfuldauer.kggml.llama.agent

import com.donfuldauer.kggml.llama.LlamaAddons
import com.donfuldauer.kggml.llama.LlamaAgentBridge
import com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader
import java.io.File

/**
 * Loads the add-on's native libraries (`kggml_llama_agent`, `kggml_llama_agent_jni`) on JVM desktop, after
 * `kggml-llama`'s. Lookup: the `kggml.llama_agent.native.path` / `KGGML_LLAMA_AGENT_NATIVE_PATH` directory, then the
 * engine's `kggml.llama.native.path` / `KGGML_LLAMA_NATIVE_PATH` directory when it holds them
 * (a host build tree has both), then `kggml.native.path`, then the libraries bundled in this module's jar, then
 * `java.library.path` ([JvmEngineLibraryLoader]).
 */
internal val jvmAgentLoader: JvmEngineLibraryLoader = JvmEngineLibraryLoader("llama_agent", LlamaAgent::class.java)

internal actual fun createPlatformAgentBridge(): LlamaAgentBridge {
    LlamaAddons.loadEngine()
    val explicit = System.getProperty(jvmAgentLoader.pathProperty)?.takeIf { it.isNotBlank() }
        ?: System.getenv(jvmAgentLoader.pathEnv)?.takeIf { it.isNotBlank() }
    val engineDir = JvmEngineLibraryLoader("llama").explicitPath()?.let(::File)
        ?.takeIf { File(it, System.mapLibraryName(jvmAgentLoader.jniLibrary)).isFile }
    if (explicit == null && engineDir != null) {
        jvmAgentLoader.loadFromDirectory(engineDir)
    } else {
        jvmAgentLoader.load()
    }
    return JniAgentBridge.checked()
}
