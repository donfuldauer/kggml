plugins {
    // Shared engine add-on build (kggml.kmp.engine-addon, build-logic/, #450): implementation(:kggml-diffusion), the
    // `jni` source set, the kggmlDiffusionVocabQwen cinterop embedding libkggml_diffusion_vocab_qwen.a, and the libraries
    // kggml-diffusion/native builds and stages for this module (-Pkggml.bundleNative=true) and its jvmTest native paths.
    alias(libs.plugins.kggml.kmp.addon)
}

description =
    "Kggml Qwen2 tokenizer add-on for kggml-diffusion: the Qwen2 vocabulary Qwen-Image (+ Edit), Z-Image, Ovis-Image, FLUX.2 klein, HiDream-O1 and Anima need."

kotlin {
    android {
        // consumer-rules.pro (published by kggml.kmp.engine-addon) keeps the JNI entry point (bound by symbol name).
        namespace = "com.donfuldauer.kggml.diffusion.tokenizer.qwen"
    }
}
