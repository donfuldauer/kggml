package com.donfuldauer.kggml.transcribe.fastconformer

/**
 * JNI entry points of `libkggml_transcribe_fastconformer_jni` (native/jni/kggml_transcribe_fastconformer_jni.cpp in
 * `kggml-transcribe`). Members are public inside this internal object: Kotlin mangles the JVM names of `internal`
 * members, which would break the JNI symbol names.
 */
internal object KggmlTranscribeFastConformerJni {
    /** `kggml_transcribe_fastconformer_install()`: registers the family with `libkggml_transcribe`; a `kggml_status`. */
    @JvmStatic external fun nativeInstall(): Int

    /** `kggml_transcribe_fastconformer_version()`: the Kggml version the add-on was built as. */
    @JvmStatic external fun nativeVersion(): String?
}
