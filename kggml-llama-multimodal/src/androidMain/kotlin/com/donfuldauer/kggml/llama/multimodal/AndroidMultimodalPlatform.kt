package com.donfuldauer.kggml.llama.multimodal

import com.donfuldauer.kggml.llama.LlamaAddons
import com.donfuldauer.kggml.llama.LlamaMultimodalBridge

/**
 * Loads `libkggml_llama_mtmd_jni.so` from the APK's native library directory, after `kggml-llama`'s libraries. Its
 * `DT_NEEDED` dependencies (`libkggml_llama_mtmd.so`, `libkggml_llama.so`, the runtime's) are packaged as jniLibs.
 */
internal actual fun createPlatformMultimodalBridge(): LlamaMultimodalBridge {
    LlamaAddons.loadEngine()
    System.loadLibrary(JNI_LIBRARY)
    return JniMultimodalBridge.checked()
}

/** The add-on's JNI bridge library. */
private const val JNI_LIBRARY = "kggml_llama_mtmd_jni"
