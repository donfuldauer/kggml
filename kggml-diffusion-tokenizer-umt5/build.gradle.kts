plugins {
    // Shared engine add-on build (kggml.kmp.engine-addon, build-logic/, #450): implementation(:kggml-diffusion), the
    // `jni` source set, the kggmlDiffusionVocabUmt5 cinterop embedding libkggml_diffusion_vocab_umt5.a, and the libraries
    // kggml-diffusion/native builds and stages for this module (-Pkggml.bundleNative=true) and its jvmTest native paths.
    alias(libs.plugins.kggml.kmp.addon)
}

description = "Kggml UMT5 tokenizer add-on for kggml-diffusion: the UMT5 vocabulary Wan 2.1 / 2.2 need."

kotlin {
    android {
        // consumer-rules.pro (published by kggml.kmp.engine-addon) keeps the JNI entry point (bound by symbol name).
        namespace = "com.donfuldauer.kggml.diffusion.tokenizer.umt5"
    }
}
