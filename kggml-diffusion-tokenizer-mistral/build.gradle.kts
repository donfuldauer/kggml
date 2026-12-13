plugins {
    // Shared engine add-on build (kggml.kmp.engine-addon, build-logic/, #450): implementation(:kggml-diffusion), the
    // `jni` source set, the kggmlDiffusionVocabMistral cinterop embedding libkggml_diffusion_vocab_mistral.a, and the libraries
    // kggml-diffusion/native builds and stages for this module (-Pkggml.bundleNative=true) and its jvmTest native paths.
    alias(libs.plugins.kggml.kmp.addon)
}

description = "Kggml Mistral tokenizer add-on for kggml-diffusion: the Mistral vocabulary FLUX.2 and ERNIE-Image need."

kotlin {
    android {
        // consumer-rules.pro (published by kggml.kmp.engine-addon) keeps the JNI entry point (bound by symbol name).
        namespace = "com.donfuldauer.kggml.diffusion.tokenizer.mistral"
    }
}
