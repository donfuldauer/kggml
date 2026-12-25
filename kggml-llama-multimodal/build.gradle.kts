plugins {
    // Shared engine add-on build (kggml.kmp.engine-addon, build-logic/, #450): api(:kggml-llama), the `jni` source set,
    // the kggmlLlamaMtmd cinterop embedding libkggml_llama_mtmd.a, and the libraries kggml-llama/native builds and stages
    // for this module (-Pkggml.bundleNative=true) and its jvmTest native paths.
    alias(libs.plugins.kggml.kmp.addon)
}

description = "Kggml multimodal add-on for kggml-llama: libmtmd image and audio input, and speech synthesis."

kotlin {
    android {
        // consumer-rules.pro (published by kggml.kmp.engine-addon) keeps the JNI entry points (bound by symbol name).
        namespace = "com.donfuldauer.kggml.llama.multimodal"
    }

    sourceSets {
        commonMain.dependencies {
            // SpeechSynthesizer is an InferenceEngine whose speak() returns a Flow (#414).
            api(project(":kggml-core-api"))
            api(libs.kotlinx.coroutines.core)
            implementation(project(":kggml-runtime"))
        }
        commonTest.dependencies {
            implementation(project(":kggml-test-support"))
        }
    }
}
