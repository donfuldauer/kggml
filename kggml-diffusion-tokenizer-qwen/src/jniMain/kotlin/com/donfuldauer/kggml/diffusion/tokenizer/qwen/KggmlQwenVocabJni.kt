package com.donfuldauer.kggml.diffusion.tokenizer.qwen

/**
 * JNI entry point of `libkggml_diffusion_vocab_qwen_jni` (native/jni/kggml_diffusion_vocab_qwen_jni.cpp in `kggml-diffusion`). Members are
 * public inside this internal object: Kotlin mangles the JVM names of `internal` members, which would break the JNI
 * symbol name.
 */
internal object KggmlQwenVocabJni {
    /** The address of the library's static `kggml_diffusion_vocab_data`. */
    @JvmStatic external fun nativeData(): Long
}
