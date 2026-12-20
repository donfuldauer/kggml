plugins {
    // Shared engine add-on build (kggml.kmp.engine-addon, build-logic/, #450): implementation(:kggml-transcribe), the
    // `jni` source set, the kggmlTranscribeFastConformer cinterop embedding libkggml_transcribe_fastconformer.a, and the
    // libraries kggml-transcribe/native builds and stages for this module (-Pkggml.bundleNative=true) and its jvmTest
    // native paths.
    alias(libs.plugins.kggml.kmp.addon)
}

description = "Kggml FastConformer add-on for kggml-transcribe: NVIDIA's Nemotron ASR streaming and Parakeet TDT models."

kotlin {
    android {
        // consumer-rules.pro (published by kggml.kmp.engine-addon) keeps the JNI entry points (bound by symbol name).
        namespace = "com.donfuldauer.kggml.transcribe.fastconformer"
    }
    sourceSets {
        // JvmFastConformerTest runs the engine's suspend API (flows, Dispatchers).
        jvmTest.dependencies {
            implementation(libs.kotlinx.coroutines.core)
        }
    }
}
