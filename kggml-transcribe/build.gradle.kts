plugins {
    // Shared engine build (kggml.kmp.engine, build-logic/): targets, `jni` source set, kggml-transcribe cinterop,
    // native helper tasks (buildNativeHost, nativeCtest, buildNativeAndroid) and native-backed test wiring,
    // all derived from the project name. Opt-in switches: -Pkggml.requireNative=true, -Pkggml.bundleNative=true.
    alias(libs.plugins.kggml.kmp.engine)
}

description = "Kggml streaming speech-to-text engine (transcribe.cpp: Moonshine streaming, MIT models)."

kotlin {
    android {
        // consumer-rules.pro (published by kggml.kmp.engine) keeps the JNI entry points (bound by symbol name from C++).
        namespace = "com.donfuldauer.kggml.transcribe"
    }
}
