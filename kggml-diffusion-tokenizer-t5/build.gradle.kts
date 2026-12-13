plugins {
    // Shared engine add-on build (kggml.kmp.engine-addon, build-logic/, #450): implementation(:kggml-diffusion), the
    // `jni` source set, the kggmlDiffusionVocabT5 cinterop embedding libkggml_diffusion_vocab_t5.a, and the libraries
    // kggml-diffusion/native builds and stages for this module (-Pkggml.bundleNative=true) and its jvmTest native paths.
    alias(libs.plugins.kggml.kmp.addon)
}

description = "Kggml T5 tokenizer add-on for kggml-diffusion: the T5 vocabulary SD3 / 3.5, FLUX.1, Chroma and Anima need."

kotlin {
    android {
        // consumer-rules.pro (published by kggml.kmp.engine-addon) keeps the JNI entry point (bound by symbol name).
        namespace = "com.donfuldauer.kggml.diffusion.tokenizer.t5"
    }
}
