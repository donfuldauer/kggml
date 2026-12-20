package com.donfuldauer.kggml.transcribe.fastconformer

/**
 * Loads `libkggml_transcribe_fastconformer_jni.so` from the APK's native library directory (its `DT_NEEDED` add-on
 * library `libkggml_transcribe_fastconformer.so` is packaged next to it; the engine's libraries are loaded already)
 * and registers the family.
 */
internal actual fun platformInstall(): Int {
    System.loadLibrary(JNI_LIBRARY)
    return KggmlTranscribeFastConformerJni.nativeInstall()
}

/** The add-on's JNI bridge library. */
private const val JNI_LIBRARY = "kggml_transcribe_fastconformer_jni"
