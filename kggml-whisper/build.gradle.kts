import com.donfuldauer.kggml.buildlogic.generatedDeviceTestAssets

plugins {
    // Shared engine build (kggml.kmp.engine, build-logic/): targets, `jni` source set, kggml-whisper cinterop,
    // native helper tasks (buildNativeHost, nativeCtest, buildNativeAndroid) and native-backed test wiring,
    // all derived from the project name. Opt-in switches: -Pkggml.requireNative=true, -Pkggml.bundleNative=true.
    alias(libs.plugins.kggml.kmp.engine)
}

description = "Kggml whisper.cpp speech-to-text engine."

kotlin {
    android {
        // consumer-rules.pro (published by kggml.kmp.engine) keeps the JNI entry points and the streaming segment-listener
        // callback (called by name from C++).
        namespace = "com.donfuldauer.kggml.whisper"
    }
}

// The tiny model of AndroidAssetModelTest, an uncompressed asset of the device-test APK (issue #418).
generatedDeviceTestAssets(mainClass = "com.donfuldauer.kggml.whisper.DeviceTestAssets", uncompressed = "bin")
