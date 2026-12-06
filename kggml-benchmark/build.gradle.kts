import java.io.File

// On-device benchmark harness for per-device backend profiles (Sauce Labs real devices, emulators, simulators and the
// JVM desktop). Never published: kggml.kmp.test-support applies no kggml.publishing, so it is not in kggml-bom, the
// release staging or any sample.
//
// The benchmarks download real models (pinned by revision + SHA-256, see BenchmarkAssets.kt) and take minutes, so they
// only run when asked for:
//   JVM:      ./gradlew :kggml-benchmark:jvmTest -Pkggml.benchmark=true [-Pkggml.benchmark.suite=smoke|standard|full]
//   Android:  the host app :kggml-benchmark-app runs it as its instrumentation test (scripts/bench/run-android-apks.sh;
//             no CI job invokes it); Sauce Labs needs an application APK, which a library's test APK is not
//   iOS sim:  ./gradlew :kggml-benchmark:iosSimulatorArm64Test -Pkggml.benchmark=true (macOS, scripts/ios/build-apple-static.sh bench)
// Results are printed as KGGML_BENCH lines; scripts/bench/collect_results.py turns any log into JSON reports.
plugins {
    alias(libs.plugins.kggml.kmp.test.support)
}

description = "Kggml device benchmark harness (unpublished)."

val benchmarkEnabled: Boolean = providers.gradleProperty("kggml.benchmark").map(String::toBoolean).getOrElse(false)
val benchmarkSuite: String = providers.gradleProperty("kggml.benchmark.suite").getOrElse("smoke")
val benchmarkModels: String = providers.gradleProperty("kggml.benchmark.models").getOrElse("")
val benchmarkSkipBackends: String = providers.gradleProperty("kggml.benchmark.skipBackends").getOrElse("")

kotlin {
    android {
        namespace = "com.donfuldauer.kggml.benchmark"
    }

    sourceSets {
        commonMain.dependencies {
            implementation(project(":kggml-core-api"))
            implementation(project(":kggml-runtime"))
            implementation(project(":kggml-whisper"))
            implementation(project(":kggml-llama"))
            implementation(project(":kggml-model-manager"))
            implementation(libs.kotlinx.coroutines.core)
        }
        commonTest.dependencies {
            implementation(libs.kotlinx.coroutines.test)
        }
        androidMain.dependencies {
            // The optional GPU add-ons: AUTO and the sweep can only measure the backends packaged into the APK.
            implementation(project(":kggml-runtime-vulkan"))
            implementation(project(":kggml-runtime-opencl"))
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// JVM: the host native builds (build-host.sh) and the benchmark switches.
// ---------------------------------------------------------------------------------------------------------------------
val hostLibSubdir: String = if (System.getProperty("os.name").lowercase().startsWith("windows")) "bin" else "lib"
val rootBuild: Directory = rootProject.layout.projectDirectory.dir("build")
val hostLibDirs: Map<String, File> = mapOf(
    "kggml.native.path" to rootBuild.dir("native/$hostLibSubdir").asFile,
    "kggml.whisper.native.path" to rootBuild.dir("native-whisper/$hostLibSubdir").asFile,
    "kggml.llama.native.path" to rootBuild.dir("native-llama/$hostLibSubdir").asFile,
)
val benchmarkCacheDir: File = rootBuild.dir("benchmark-cache").asFile

tasks.named<Test>("jvmTest") {
    systemProperty("kggml.benchmark", benchmarkEnabled.toString())
    systemProperty("kggml.benchmark.suite", benchmarkSuite)
    systemProperty("kggml.benchmark.models", benchmarkModels)
    systemProperty("kggml.benchmark.skipBackends", benchmarkSkipBackends)
    systemProperty("kggml.benchmark.cacheDir", benchmarkCacheDir.absolutePath)
    hostLibDirs.forEach { (property, dir) -> systemProperty(property, dir.absolutePath) }
    // A benchmark is never up to date: every invocation measures again.
    if (benchmarkEnabled) outputs.upToDateWhen { false }
    testLogging {
        showStandardStreams = true
        events("passed", "skipped", "failed")
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// iOS: the runtime's and the engines' klibs carry their Apple static libraries (scripts/ios/build-apple-static.sh,
// issue #285), so the test executables and the host app's framework link them with nothing else to configure.
// ---------------------------------------------------------------------------------------------------------------------
val iosStaticLibraries: List<File> = listOf("kggml_runtime", "kggml_whisper", "kggml_llama")
    .map { rootBuild.dir("native-apple/ios-arm64-simulator/lib$it.a").asFile }

kotlin.targets.withType<org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget>().configureEach {
    // Static framework of the iOS host app (iosApp/, IosBenchmarkHost), with Kggml's native code linked in.
    if (konanTarget.family == org.jetbrains.kotlin.konan.target.Family.IOS) {
        binaries.framework {
            baseName = "KggmlBenchmark"
            isStatic = true
        }
    }
}

// Kotlin/Native macOS (issue #93): only the pure-logic commonTest runs there; its executable links the macos-arm64 slices.
val macosStaticLibraries: List<File> = listOf("kggml_runtime", "kggml_whisper", "kggml_llama")
    .map { rootBuild.dir("native-apple/macos-arm64/lib$it.a").asFile }
tasks.matching { it.name == "macosArm64Test" || it.name == "linkDebugTestMacosArm64" }.configureEach {
    val staticLibraries = macosStaticLibraries
    onlyIf("the Apple static libraries are built (scripts/ios/build-apple-static.sh)") {
        staticLibraries.all(File::isFile)
    }
}

tasks.withType<org.jetbrains.kotlin.gradle.targets.native.tasks.KotlinNativeSimulatorTest>().configureEach {
    // simctl passes SIMCTL_CHILD_* variables to the test process without the prefix.
    environment("SIMCTL_CHILD_KGGML_BENCHMARK", benchmarkEnabled.toString())
    environment("SIMCTL_CHILD_KGGML_BENCHMARK_SUITE", benchmarkSuite)
    environment("SIMCTL_CHILD_KGGML_BENCHMARK_MODELS", benchmarkModels)
    environment("SIMCTL_CHILD_KGGML_BENCHMARK_SKIP_BACKENDS", benchmarkSkipBackends)
    // Optional host directory with already verified models (scripts/bench/run-apple-benchmark.sh passes the JVM run's).
    environment("SIMCTL_CHILD_KGGML_BENCHMARK_CACHE_DIR", providers.gradleProperty("kggml.benchmark.iosCacheDir").getOrElse(""))
    if (benchmarkEnabled) outputs.upToDateWhen { false }
    val staticLibraries = iosStaticLibraries
    onlyIf("the Apple static libraries are built (scripts/ios/build-apple-static.sh)") {
        staticLibraries.all(File::isFile)
    }
    testLogging {
        showStandardStreams = true
        events("passed", "skipped", "failed")
    }
}
