package com.donfuldauer.kggml.diffusion.tokenizer.umt5

/**
 * Loads `libkggml_diffusion_vocab_umt5_jni.so` from the APK's native library directory; its `DT_NEEDED` data library
 * (`libkggml_diffusion_vocab_umt5.so`) is packaged next to it.
 */
internal actual fun platformVocabularyAddress(): Long {
    System.loadLibrary(JNI_LIBRARY)
    return KggmlUmt5VocabJni.nativeData()
}

/** The add-on's JNI bridge library. */
private const val JNI_LIBRARY = "kggml_diffusion_vocab_umt5_jni"
