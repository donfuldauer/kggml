// Test code shared by the engine modules' commonTest source sets (issue #154): lock-free fake-bridge helpers and
// EngineLifecycleContract, the AGENTS.md rule 3 lifecycle suite every engine test subclasses. Unpublished
// (kggml.kmp.test-support applies no kggml.publishing): not in kggml-bom, the release staging or any sample. The
// engines get it through kggml.kmp.engine (`commonTest` → `implementation(project(":kggml-test-support"))`).
plugins {
    alias(libs.plugins.kggml.kmp.test.support)
}

description = "Kggml shared engine test support (unpublished)."

kotlin {
    android {
        namespace = "com.donfuldauer.kggml.testing"
    }

    sourceSets {
        all {
            languageSettings.optIn("kotlin.concurrent.atomics.ExperimentalAtomicApi")
            // Engine plumbing (SerialDispatcherFactory, SerialExecutor) the lifecycle contract drives.
            languageSettings.optIn("com.donfuldauer.kggml.core.InternalKggmlApi")
        }
        commonMain.dependencies {
            api(project(":kggml-core-api"))
            // BackendDiagnostics, faked by FakeBackendDiagnostics for the engines' fallback-reason tests (#244).
            api(project(":kggml-runtime"))
            api(libs.kotlinx.coroutines.core)
            api(libs.kotlinx.coroutines.test)
            api(libs.kotlin.test)
        }
        // kotlin-test's @Test is an expect annotation: main source sets need the platform's test framework explicitly
        // (Kotlin only infers it for test compilations). Same frameworks as the engines' tests: JUnit 5 on the JVM,
        // JUnit 4 on Android (host and device); Kotlin/Native has its own.
        jvmMain.dependencies {
            api(libs.kotlin.test.junit5)
        }
        androidMain.dependencies {
            api(libs.kotlin.test.junit)
        }
    }
}
