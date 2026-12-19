package com.donfuldauer.kggml.llama.agent

import com.donfuldauer.kggml.llama.LlamaAddons
import com.donfuldauer.kggml.llama.LlamaAgentBridge

/**
 * Loads `libkggml_llama_agent_jni.so` from the APK's native library directory, after `kggml-llama`'s libraries. Its
 * `DT_NEEDED` dependencies (`libkggml_llama_agent.so`, `libkggml_llama.so`, the runtime's) are packaged as jniLibs.
 */
internal actual fun createPlatformAgentBridge(): LlamaAgentBridge {
    LlamaAddons.loadEngine()
    System.loadLibrary(JNI_LIBRARY)
    return JniAgentBridge.checked()
}

/** The add-on's JNI bridge library. */
private const val JNI_LIBRARY = "kggml_llama_agent_jni"
