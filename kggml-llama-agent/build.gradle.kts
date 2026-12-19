plugins {
    // Shared engine add-on build (kggml.kmp.engine-addon, build-logic/, #450): implementation(:kggml-llama), the `jni`
    // source set, the kggmlLlamaAgent cinterop embedding libkggml_llama_agent.a, and the libraries kggml-llama/native
    // builds and stages for this module (-Pkggml.bundleNative=true) and its jvmTest native paths.
    alias(libs.plugins.kggml.kmp.addon)
}

description = "Kggml agent add-on for kggml-llama: llama.cpp's chat parser, separating a model's reasoning from its answer."

kotlin {
    android {
        // consumer-rules.pro (published by kggml.kmp.engine-addon) keeps the JNI entry points (bound by symbol name).
        namespace = "com.donfuldauer.kggml.llama.agent"
    }
}
