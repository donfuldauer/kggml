import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Nightly benchmark suite over the public engine APIs (issue #288). Never published and not part of kggml-bom: it is
// the harness scripts/ci/benchmark.py runs, one scenario per process, and it only uses what SDK users get (no opt-in to
// InternalKggmlApi). Distinct from :kggml-benchmark (the per-device backend-profile sweep).
//
//   JVM:      ./gradlew :benchmarks:benchmarkDist, then
//             java -Dkggml.native.path=build/native/lib [-Dkggml.<engine>.native.path=...] \
//               -cp 'benchmarks/build/benchmark-dist/lib/*' com.donfuldauer.kggml.benchmarks.BenchmarkMainKt --scenario ...
//   Android:  ./gradlew :benchmarks:assembleAndroidDeviceTest -Pkggml.bundleNative=true, then the instrumentation test
//             AndroidBenchmarkTest with -e kggml.bench.scenario <id> ... (benchmark.py android)
//
//   -Pkggml.werror=true  Kotlin warnings are errors (CI and scripts/ci-local.sh pass it).
//
// Applies the Kotlin / Android plugins itself (like :integration-tests) instead of kggml.kmp.test-support, which would
// add the Apple targets this module does not have.
plugins {
    alias(libs.plugins.kotlin.multiplatform)
    alias(libs.plugins.android.kotlin.multiplatform.library)
    alias(libs.plugins.kotlin.serialization)
    // Android Lint (issue #204): the KMP library plugin only runs lint with com.android.lint applied; AGP is on the
    // build classpath through build-logic.
    id("com.android.lint")
}

val jvmTargetVersion: String = libs.versions.jvmTarget.get()

kotlin {
    jvm {
        compilerOptions { jvmTarget.set(JvmTarget.fromTarget(jvmTargetVersion)) }
    }

    android {
        namespace = "com.donfuldauer.kggml.benchmarks"
        compileSdk = libs.versions.android.compileSdk.get().toInt()
        minSdk = libs.versions.android.minSdk.get().toInt()
        compilerOptions { jvmTarget.set(JvmTarget.fromTarget(jvmTargetVersion)) }
        lint {
            // Same options as the library modules (build-logic configureKggmlLint): every warning is an error.
            warningsAsErrors = true
            abortOnError = true
            checkDependencies = false
            disable += setOf("GradleDependency", "AndroidGradlePluginVersion", "NewerVersionAvailable", "OldTargetApi")
        }
        // The unit tests (commonTest) also run as Android host tests, like the library modules'.
        withHostTest {
            isReturnDefaultValues = true
        }
        // Only AndroidBenchmarkTest runs on the device: the unit tests stay off it, so the test APK stays small.
        withDeviceTestBuilder {}.configure {
            instrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        }
    }

    compilerOptions {
        allWarningsAsErrors.set(providers.gradleProperty("kggml.werror").map(String::toBoolean).orElse(false))
    }

    sourceSets {
        commonMain.dependencies {
            implementation(project(":kggml-core-api"))
            implementation(project(":kggml-runtime"))
            implementation(project(":kggml-whisper"))
            implementation(project(":kggml-llama"))
            implementation(project(":kggml-llama-multimodal")) // SpeechSynthesizer (text-to-speech, #414)
            implementation(project(":kggml-diffusion"))
            implementation(project(":kggml-diffusion-tokenizer-t5")) // SD 3.5 in the step-cache workload (#423)
            implementation(project(":kggml-transcribe"))
            // NVIDIA's FastConformer models (Nemotron 3.5 ASR, Parakeet TDT v3) next to Moonshine (#403).
            implementation(project(":kggml-transcribe-fastconformer"))
            implementation(libs.kotlinx.coroutines.core)
            implementation(libs.kotlinx.serialization.json)
        }
        commonTest.dependencies {
            implementation(libs.kotlin.test)
            implementation(libs.kotlinx.coroutines.test)
        }
        androidMain.dependencies {
            // The optional GPU add-ons: a GPU backend can only be measured when its module is packaged into the APK.
            implementation(project(":kggml-runtime-vulkan"))
            implementation(project(":kggml-runtime-opencl"))
        }
        getByName("androidDeviceTest").dependencies {
            implementation(libs.junit4)
            implementation(libs.androidx.test.core)
            implementation(libs.androidx.test.runner)
            implementation(libs.androidx.test.ext.junit)
        }
    }
}

tasks.withType<Test>().configureEach {
    if (name.startsWith("jvm")) useJUnitPlatform()
}

// The JVM distribution benchmark.py runs: the module's jar and its runtime classpath (engine jars, coroutines,
// serialization) in one directory, started with `java -cp '<dist>/lib/*' com.donfuldauer.kggml.benchmarks.BenchmarkMainKt`.
// A plain Sync (not KGP's binaries.executable) so the task name and layout stay ours; only task-local inputs.
val benchmarkDist = tasks.register<Sync>("benchmarkDist") {
    group = "distribution"
    description = "Copies the benchmark jar and its runtime classpath to build/benchmark-dist/lib (scripts/ci/benchmark.py)."
    from(tasks.named("jvmJar"))
    from(configurations.named("jvmRuntimeClasspath"))
    into(layout.buildDirectory.dir("benchmark-dist/lib"))
}
