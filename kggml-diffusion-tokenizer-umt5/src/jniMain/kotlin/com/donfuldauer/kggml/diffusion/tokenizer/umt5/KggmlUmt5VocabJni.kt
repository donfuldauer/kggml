package com.donfuldauer.kggml.diffusion.tokenizer.umt5

/**
 * JNI entry point of `libkggml_diffusion_vocab_umt5_jni` (native/jni/kggml_diffusion_vocab_umt5_jni.cpp in
 * `kggml-diffusion`). Members are public inside this internal object: Kotlin mangles the JVM names of `internal`
 * members, which would break the JNI symbol name.
 */
internal object KggmlUmt5VocabJni {
    /** The address of the library's static `kggml_diffusion_vocab_data`. */
    @JvmStatic external fun nativeData(): Long
}
