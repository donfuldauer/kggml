package com.donfuldauer.kggml.transcribe

/**
 * Loads `libkggml_transcribe_jni.so` from the APK's native library directory. Its `DT_NEEDED` dependencies
 * (`libkggml_transcribe.so`, `libkggml_runtime.so`, `libggml*.so`, `libc++_shared.so`) are packaged alongside it as
 * jniLibs and resolved by the Android linker from the same directory.
 */
internal object AndroidTranscribeLibraryLoader {
    const val JNI_LIBRARY: String = "kggml_transcribe_jni"

    @Volatile
    private var loaded = false

    fun load() {
        if (loaded) return
        synchronized(this) {
            if (loaded) return
            System.loadLibrary(JNI_LIBRARY)
            loaded = true
        }
    }
}

internal actual fun createPlatformTranscribeBridge(): NativeTranscribeBridge =
    JniTranscribeBridge(AndroidTranscribeLibraryLoader::load)
