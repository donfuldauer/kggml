plugins {
    // Shared engine build (kggml.kmp.engine, build-logic/): targets, `jni` source set, kggml-upscaler cinterop,
    // native helper tasks (buildNativeHost, nativeCtest, buildNativeAndroid) and native-backed test wiring,
    // all derived from the project name. Opt-in switches: -Pkggml.requireNative=true, -Pkggml.bundleNative=true.
    alias(libs.plugins.kggml.kmp.engine)
}

description = "Kggml ESRGAN image upscaler (stable-diffusion.cpp's upscaler, without a diffusion model)."

kotlin {
    android {
        // consumer-rules.pro (published by kggml.kmp.engine) keeps the JNI entry points (bound by symbol name from C++).
        namespace = "com.donfuldauer.kggml.upscaler"
    }
}
