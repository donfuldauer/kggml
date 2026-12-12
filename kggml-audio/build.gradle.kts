plugins {
    alias(libs.plugins.kggml.kmp.library)
}

description = "Kggml optional microphone capture: float PCM chunks as a Flow for WhisperEngine.transcribeStream."

kotlin {
    android {
        namespace = "com.donfuldauer.kggml.audio"
    }

    // Pure Kotlin, no native code of its own: androidMain (AudioRecord), jvmMain (javax.sound.sampled), appleMain
    // (AVAudioEngine; the AVAudioSession handling in iosMain, none in macosMain). The shared buffering, overflow and
    // session logic is in commonMain and tested there with fakes of the platform seams.
    sourceSets {
        all {
            languageSettings.optIn("kotlin.concurrent.atomics.ExperimentalAtomicApi")
            if (name.endsWith("Test")) {
                languageSettings.optIn("kotlinx.coroutines.ExperimentalCoroutinesApi")
            }
        }
        commonMain.dependencies {
            // @ExperimentalKggmlApi marks the whole public API (#293).
            api(project(":kggml-core-api"))
            api(libs.kotlinx.coroutines.core)
        }
        commonTest.dependencies {
            implementation(libs.kotlinx.coroutines.test)
        }
        getByName("androidDeviceTest").dependencies {
            implementation(libs.androidx.test.rules) // GrantPermissionRule (RECORD_AUDIO)
        }
    }
}
