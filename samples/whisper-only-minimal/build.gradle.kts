import java.time.Duration
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Minimal Android + iOS + JVM desktop + macOS command-line sample used for CI binary symbol leakage audits (AGENTS.md §2.1): it depends
// ONLY on the published `com.donfuldauer:kggml-bom` platform and `com.donfuldauer:kggml-whisper` (which brings
// `kggml-runtime`). It must never depend on `kggml-llama`, `kggml-diffusion` or a GPU add-on, and uses no UI toolkit
// beyond the platform's own (android.widget / UIKit / Swing; the macOS executable is a command-line tool). The Android app shell lives in `:androidApp` (AGP 9
// forbids combining `com.android.application` with KMP in one module).
//
// Binary audit (one-off script via ../../scripts/audit-binary-symbols.sh):
//   ./gradlew :androidApp:assembleRelease
//   ../../scripts/audit-binary-symbols.sh apk androidApp/build/outputs/apk/release/androidApp-release-unsigned.apk
plugins {
    alias(libs.plugins.kotlin.multiplatform)
    alias(libs.plugins.android.kotlin.multiplatform.library)
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.android.lint)
    alias(libs.plugins.spotless)
    alias(libs.plugins.detekt)
}

val jvmTargetVersion: String = libs.versions.jvmTarget.get()
val kggmlVersion: String = libs.versions.kggml.get()
val requireNative: Boolean = providers.gradleProperty("kggml.requireNative").map(String::toBoolean).getOrElse(false)
val requireRuntime: Boolean = providers.gradleProperty("kggml.requireRuntime").map(String::toBoolean).getOrElse(false)

// Where Kggml comes from (settings.gradle.kts, kggml.sdk): "checkout", the Kggml checkout that contains this sample
// (an included build; its root is kggmlCheckoutRoot), or "central", Maven Central at kggmlVersion.
val kggmlSdk: String = gradle.extra["kggml.sdk"] as String
val kggmlCheckoutRoot: File? = (gradle.extra["kggml.checkoutRoot"] as String).takeIf { it.isNotEmpty() }?.let(::File)

// The JVM native library directories: -Pkggml.native.path / -Pkggml.<engine>.native.path, else, in checkout mode, the
// checkout's host builds when they exist (kggml-runtime/native/scripts/build-host.sh and each engine's build-host.sh).
// A jar from Maven Central bundles them; the checkout's own jars do not.
val checkoutNativeBuilds = mapOf(
    "kggml.native.path" to "native",
    "kggml.whisper.native.path" to "native-whisper",
    "kggml.llama.native.path" to "native-llama",
    "kggml.diffusion.native.path" to "native-diffusion",
)
val nativeLibSubdir = if (System.getProperty("os.name").startsWith("Windows")) "bin" else "lib"
val isMacHost = System.getProperty("os.name").startsWith("Mac")
fun nativePath(prop: String): String? = providers.gradleProperty(prop).orNull
    ?: kggmlCheckoutRoot?.resolve("build/${checkoutNativeBuilds.getValue(prop)}/$nativeLibSubdir")
        ?.takeIf { it.isDirectory }?.absolutePath

// iOS: the Apple klibs of kggml-runtime and the engines carry their native code as static libraries (issue #285), so the
// framework and the test executables need nothing else. In checkout mode those klibs come from the included Kggml
// build, which embeds the checkout's build/native-apple archives (scripts/ios/build-apple-static.sh): the iOS link tasks
// fail early, naming that script, when they are missing.
fun checkoutAppleStaticLibraries(vararg slices: String): List<File> = kggmlCheckoutRoot?.let { root ->
    slices.flatMap { slice ->
        listOf("kggml_runtime", "kggml_whisper").map { root.resolve("build/native-apple/$slice/lib$it.a") }
    }
}.orEmpty()

// macOS (issue #372): the command-line executable's test reads a fixture WAV, whisper.cpp's samples/jfk.wav in this
// checkout (the whisper.cpp submodule) unless -Pkggml.sample.fixtureWav names another one.
val fixtureWav: String? = providers.gradleProperty("kggml.sample.fixtureWav").orNull
    ?: kggmlCheckoutRoot?.resolve("kggml-whisper/native/third_party/whisper.cpp/samples/jfk.wav")
        ?.takeIf { it.isFile }?.absolutePath

kotlin {
    android {
        namespace = "com.donfuldauer.kggml.samples.whisper.shared"
        compileSdk {
            version = release(libs.versions.android.compileSdk.get().toInt()) {
                minorApiLevel = libs.versions.android.compileSdkMinor.get().toInt()
            }
        }
        minSdk = libs.versions.android.minSdk.get().toInt()
        compilerOptions { jvmTarget.set(JvmTarget.fromTarget(jvmTargetVersion)) }
        withHostTest {
            isReturnDefaultValues = true
            isIncludeAndroidResources = true
        }
        // commonTest (session logic, real-engine tests) also runs on an Android device / emulator.
        withDeviceTestBuilder {
            sourceSetTreeName = "test"
        }.configure {
            instrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
            // Read by NativeTestEnvironment (InstrumentationRegistry arguments).
            instrumentationRunnerArguments["kggml.requireNative"] = requireNative.toString()
        }
    }
    // Desktop (Swing): the same session logic and model picker on macOS / Linux / Windows.
    jvm("desktop") {
        compilerOptions { jvmTarget.set(JvmTarget.fromTarget(jvmTargetVersion)) }
    }
    listOf(iosArm64(), iosSimulatorArm64()).forEach { target ->
        target.binaries.framework {
            baseName = "WhisperOnlyMinimal"
            // Static: the Xcode host app links it (with Kggml's native code inside) and the system frameworks it needs.
            isStatic = true
        }
    }
    // Kotlin/Native macOS (issue #372): a command-line executable, `whisper-only-minimal <model> <audio> [--backend X]`
    // (src/macosMain/.../Main.kt). The klibs carry Kggml's static libraries, so it links nothing else.
    macosArm64 {
        binaries.executable {
            baseName = "whisper-only-minimal"
            entryPoint = "com.donfuldauer.kggml.samples.whisper.main"
        }
    }

    compilerOptions {
        freeCompilerArgs.add("-Xexpect-actual-classes")
        // Experimental Kggml API (@ExperimentalKggmlApi, issue #293) needs an explicit opt-in at the narrowest scope,
        // as in an app: a missing one is an error here, not a warning.
        freeCompilerArgs.add("-Xwarning-level=OPT_IN_USAGE:error")
    }

    sourceSets {
        commonMain.dependencies {
            // Kggml SDK (this checkout or Maven Central, kggml.sdk): versions come from the BOM only.
            api(project.dependencies.platform(libs.kggml.bom))
            api(libs.kggml.whisper)
        }
        commonTest.dependencies {
            implementation(libs.kotlin.test)
            implementation(libs.kotlinx.coroutines.test)
        }
        getByName("desktopTest") {
            dependencies {
                implementation(libs.junit4)
            }
        }
        // Test-only dependencies: they never reach the audited app APK.
        getByName("androidHostTest") {
            kotlin.srcDir("src/androidSharedTest/kotlin")
            dependencies {
                implementation(libs.robolectric)
                implementation(libs.junit4)
                implementation(libs.androidx.test.core)
                implementation(libs.androidx.test.ext.junit)
            }
        }
        getByName("androidDeviceTest") {
            kotlin.srcDir("src/androidSharedTest/kotlin")
            dependencies {
                implementation(libs.junit4)
                implementation(libs.androidx.test.core)
                implementation(libs.androidx.test.runner)
                implementation(libs.androidx.test.rules)
                implementation(libs.androidx.test.ext.junit)
            }
        }
    }
}

// Guard: this sample must resolve `com.donfuldauer:kggml-whisper` from where kggml.sdk says (central: the external
// Maven artifact at kggmlVersion; checkout: the included Kggml checkout's project, never a project of this build) and
// never pull in llama, diffusion, or GPU add-ons.
val forbiddenKggmlModules = setOf(
    "kggml-llama",
    "kggml-llama-multimodal",
    "kggml-llama-agent",
    "kggml-diffusion",
    "kggml-diffusion-tokenizer-t5",
    "kggml-diffusion-tokenizer-umt5",
    "kggml-diffusion-tokenizer-qwen",
    "kggml-diffusion-tokenizer-mistral",
    "kggml-upscaler",
    "kggml-transcribe",
    "kggml-transcribe-fastconformer",
    "kggml-runtime-vulkan",
    "kggml-runtime-opencl",
    "kggml-audio",
)
val verifyMinimalDependencies = tasks.register("verifyMinimalDependencies") {
    group = "verification"
    description = "Fails if whisper-only-minimal resolves forbidden Kggml modules or Kggml from the wrong source."
    val roots = listOf("androidRuntimeClasspath", "desktopRuntimeClasspath")
        .map { configurations.getByName(it).incoming.resolutionResult.rootComponent }
    // Task-local copies: the doLast must not capture the script object (configuration cache).
    val expectedWhisperVersion = kggmlVersion
    val fromCheckout = kggmlSdk == "checkout"
    val forbidden = forbiddenKggmlModules
    doLast {
        roots.forEach { root ->
            val seen = mutableSetOf<String>()
            var sawWhisper = false
            fun visit(c: org.gradle.api.artifacts.result.ResolvedComponentResult) {
                val mv = c.moduleVersion ?: return
                if (!seen.add("${c.id}")) return
                val id = c.id
                if (mv.group == "com.donfuldauer") {
                    val included = id is org.gradle.api.artifacts.component.ProjectComponentIdentifier &&
                        id.build.buildPath != ":"
                    if (fromCheckout) {
                        check(included) { "kggml.sdk=checkout: expected the Kggml checkout's projects, got $id" }
                    } else {
                        check(id is org.gradle.api.artifacts.component.ModuleComponentIdentifier) {
                            "kggml.sdk=central: whisper-only-minimal must use Maven Central Kggml dependencies, not $id"
                        }
                    }
                }
                if (mv.group == "com.donfuldauer" && mv.name == "kggml-whisper") {
                    check(fromCheckout || mv.version == expectedWhisperVersion) {
                        "Expected com.donfuldauer:kggml-whisper:$expectedWhisperVersion, got ${mv.version}"
                    }
                    sawWhisper = true
                }
                c.dependencies.filterIsInstance<org.gradle.api.artifacts.result.ResolvedDependencyResult>()
                    .forEach { visit(it.selected) }
            }
            visit(root.get())
            val offenders = seen.filter { id -> forbidden.any { id.contains(it) } }
            check(offenders.isEmpty()) { "whisper-only-minimal must not depend on $forbidden: $offenders" }
            check(sawWhisper) { "whisper-only-minimal did not resolve com.donfuldauer:kggml-whisper" }
        }
        val source = if (fromCheckout) "the Kggml checkout" else "Maven Central $expectedWhisperVersion"
        logger.lifecycle(
            "whisper-only-minimal dependency audit OK ($source, no llama / diffusion / GPU add-on modules)",
        )
    }
}
tasks.named("check") { dependsOn(verifyMinimalDependencies) }

val runDesktop = tasks.register<JavaExec>("runDesktop") {
    group = "application"
    description = "Runs the Swing desktop app of the minimal sample (pass app arguments with --args=\"...\")."
    val main = kotlin.jvm("desktop").compilations.getByName("main")
    classpath(main.output.allOutputs, main.runtimeDependencyFiles)
    mainClass.set("com.donfuldauer.kggml.samples.whisper.MainKt")
    listOf("kggml.native.path", "kggml.whisper.native.path")
        .forEach { prop -> nativePath(prop)?.let { jvmArgs("-D$prop=$it") } }
    providers.gradleProperty("kggml.models.dir").orNull?.let { jvmArgs("-Dkggml.models.dir=$it") }
}

// What a desktop app of this sample ships: its jar plus the resolved runtime classpath (audited on demand by
// scripts/ci/audit-minimal-sample.sh desktop with scripts/audit-binary-symbols.sh jars).
val desktopDistribution = tasks.register<Sync>("desktopDistribution") {
    group = "distribution"
    description = "Collects the desktop app jar and its runtime classpath into build/desktop-dist/lib."
    val main = kotlin.jvm("desktop").compilations.getByName("main")
    from(tasks.named("desktopJar"))
    from(main.runtimeDependencyFiles)
    into(layout.buildDirectory.dir("desktop-dist/lib"))
}

// Pre-stage Robolectric's API 34 android-all-instrumented jar via Gradle's dependency cache so Robolectric runs offline.
val robolectricSdk = configurations.create("robolectricSdk") {
    isCanBeConsumed = false
    isCanBeResolved = true
    isTransitive = false
}
dependencies {
    robolectricSdk(libs.robolectric.android.all.instrumented)
}
val robolectricSdkDir = layout.buildDirectory.dir("robolectric-sdk")
val syncRobolectricSdk = tasks.register<Sync>("syncRobolectricSdk") {
    description = "Stages Robolectric's pre-instrumented Android SDK jar from Gradle's dependency cache."
    from(robolectricSdk)
    into(robolectricSdkDir)
}
val robolectricSdkPath = robolectricSdkDir.get().asFile.absolutePath

allprojects {
    tasks.withType<Test>().configureEach {
        if (name == "testAndroidHostTest" || (name.startsWith("test") && name.endsWith("UnitTest"))) {
            dependsOn(syncRobolectricSdk)
            inputs.dir(robolectricSdkDir).withPathSensitivity(PathSensitivity.RELATIVE)
            systemProperty("robolectric.offline", "true")
            systemProperty("robolectric.dependency.dir", robolectricSdkPath)
        }
        val javaTmpDir = temporaryDir.resolve("java-tmp")
        doFirst {
            javaTmpDir.mkdirs()
            systemProperty("java.io.tmpdir", javaTmpDir.absolutePath)
        }
    }
}

tasks.named<Test>("desktopTest") {
    systemProperty("kggml.test.requireNative", requireNative.toString())
    systemProperty("kggml.test.requireRuntime", requireRuntime.toString())
    systemProperty("java.awt.headless", "true")
    inputs.property("kggml.requireNative", requireNative)
    inputs.property("kggml.requireRuntime", requireRuntime)
    listOf("kggml.native.path", "kggml.whisper.native.path")
        .forEach { prop ->
            nativePath(prop)?.let { path ->
                systemProperty(prop, path)
                inputs.files(fileTree(path) { include("*.so*", "*.dylib", "*.dll") })
                    .withPropertyName("nativeLibs.$prop").withPathSensitivity(PathSensitivity.RELATIVE)
            }
        }
}

val iosSimulatorDevice: Provider<String> = providers.gradleProperty("kggml.iosSimulatorDevice")
val iosTestTimeoutMinutes: Provider<Long> =
    providers.gradleProperty("kggml.iosTestTimeoutMinutes").map { it.toLong() }.orElse(20L)

tasks.withType<org.jetbrains.kotlin.gradle.targets.native.tasks.KotlinNativeSimulatorTest>().configureEach {
    if (iosSimulatorDevice.isPresent) device.set(iosSimulatorDevice)
    timeout.set(iosTestTimeoutMinutes.map { Duration.ofMinutes(it) })
    testLogging {
        events("started", "passed", "skipped", "failed")
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}

tasks.withType<org.jetbrains.kotlin.gradle.targets.native.tasks.KotlinNativeHostTest>().configureEach {
    timeout.set(iosTestTimeoutMinutes.map { Duration.ofMinutes(it) })
    testLogging {
        events("started", "passed", "skipped", "failed")
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
    // Read by MacosCommandLineTest: the fixture WAV to transcribe, and whether its absence fails the test.
    fixtureWav?.let { path ->
        environment("KGGML_SAMPLE_FIXTURE_WAV", path)
        inputs.file(path).withPropertyName("fixtureWav").withPathSensitivity(PathSensitivity.NONE)
    }
    environment("KGGML_SAMPLE_REQUIRE_FIXTURE", requireNative.toString())
}

// Checkout mode on macOS: the included build's Apple klibs need the checkout's Apple static libraries (the iOS slices for
// the iOS links, the macOS slice for the macOS executable and test executable).
if (isMacHost && kggmlCheckoutRoot != null) {
    val iosLibraries = checkoutAppleStaticLibraries("ios-arm64", "ios-arm64-simulator")
    val macosLibraries = checkoutAppleStaticLibraries("macos-arm64")
    tasks.matching {
        (it.name.startsWith("link") && (it.name.contains("Ios") || it.name.contains("MacosArm64"))) ||
            it.name.startsWith("embedAndSignAppleFrameworkForXcode")
    }.configureEach {
        val requiredLibraries = if (name.contains("MacosArm64")) macosLibraries else iosLibraries
        doFirst {
            val missing = requiredLibraries.filterNot(File::isFile)
            if (missing.isNotEmpty()) {
                throw GradleException(
                    "kggml.sdk=checkout: ${missing.first()} does not exist: build the checkout's Apple static " +
                        "libraries with scripts/ios/build-apple-static.sh",
                )
            }
        }
    }
}

// Compiles every Kotlin source set of this build (main and test; desktop, Android, and on macOS iOS + macOS) without running
// anything: CI runs it in checkout mode when a library's main sources change, so an API change that breaks the
// sample or one of its test fakes fails the same pull request (#305).
val compileAllTargets = tasks.register("compileAllTargets") {
    group = "build"
    description = "Compiles every Kotlin compilation of the sample (iOS and macOS ones only on macOS)."
}
allprojects {
    val project = this
    compileAllTargets.configure {
        dependsOn(
            project.tasks.withType<org.jetbrains.kotlin.gradle.tasks.KotlinCompilationTask<*>>()
                .matching { isMacHost || !(it.name.contains("Ios") || it.name.contains("Macos")) },
        )
    }
}

// ---------------------------------------------------------------------------------------------------------
// Lint (issue #204): the SDK build's ktlint (Spotless; rules: the repository's .editorconfig) and Detekt (the
// repository's config/detekt/detekt.yml) for this standalone
// build and its :androidApp, every source set. Both run in `check`; findings that predate #204 are in each project's
// detekt-baseline.xml. `./gradlew spotlessApply` formats.
// ---------------------------------------------------------------------------------------------------------
val ktlintVersion: String = libs.versions.ktlint.get()
allprojects {
    pluginManager.apply("com.diffplug.spotless")
    extensions.configure<com.diffplug.gradle.spotless.SpotlessExtension> {
        // The repository's .editorconfig: Spotless only looks in this standalone build's root otherwise.
        val editorConfig = rootProject.file("../../.editorconfig")
        kotlin {
            target("src/**/*.kt")
            ktlint(ktlintVersion).setEditorConfigPath(editorConfig)
        }
        kotlinGradle {
            target("*.gradle.kts")
            ktlint(ktlintVersion).setEditorConfigPath(editorConfig)
        }
    }
    // Android Lint (issue #204): every warning is an error (the SDK build's options, KggmlKmpLibraryPlugin.kt); the
    // shared module runs it through com.android.lint (KMP library), :androidApp through AGP's application plugin.
    val lintOptions: com.android.build.api.dsl.Lint.() -> Unit = {
        warningsAsErrors = true
        abortOnError = true
        checkDependencies = false
        // A newer AGP / SDK / library than the pinned ones is Dependabot's job, not a lint finding.
        disable += setOf("GradleDependency", "AndroidGradlePluginVersion", "NewerVersionAvailable", "OldTargetApi")
    }
    plugins.withId("com.android.lint") { extensions.configure<com.android.build.api.dsl.Lint>("lint", lintOptions) }
    plugins.withId("com.android.application") {
        extensions.configure<com.android.build.api.dsl.ApplicationExtension> {
            lint {
                lintOptions()
                // Findings from before #204: the platform-UI-only sample sets literal strings on android.widget views.
                baseline = file("lint-baseline.xml")
            }
        }
    }
    pluginManager.apply("dev.detekt")
    extensions.configure<dev.detekt.gradle.extensions.DetektExtension> {
        buildUponDefaultConfig.set(true)
        config.setFrom(rootProject.file("../../config/detekt/detekt.yml"))
        baseline.set(file("detekt-baseline.xml"))
        source.setFrom(file("src").listFiles { dir -> dir.isDirectory }.orEmpty().map { it.resolve("kotlin") })
    }
    // Detekt's IntelliJ core needs idea.config.path set in the daemon before it starts, or ktlint (Spotless, same JVM)
    // can leave it unset (gradle.properties, issue #486): fail at once instead of crashing now and then.
    tasks.withType<dev.detekt.gradle.Detekt>().configureEach {
        doFirst {
            check(System.getProperty("idea.config.path") != null) {
                "systemProp.idea.config.path is missing from this build's gradle.properties (issue #486)"
            }
        }
    }
}

// Build-tool guava floor (issue #356, Dependabot alert 65: guava < 33.7.2 uncontrolled allocation on deserialization).
// AGP 9.5.3's Android Lint (androidLintTool) still resolves guava 33.4.0-jre; Detekt's tool classpath is covered as well
// so a Detekt update cannot bring an older guava back. These tools only read Kggml's own sources and nothing the SDK
// ships contains them, but the alert is raised on the dependency graph. Remove this block once the pinned AGP depends
// on guava >= 33.7.2 itself.
allprojects {
    configurations.matching { it.name == "androidLintTool" || it.name == "detekt" }.configureEach {
        dependencyConstraints.add(
            project.dependencies.constraints.create("com.google.guava:guava") {
                version { require("33.7.2-jre") }
                because("Dependabot alert 65 (issue #356): guava < 33.7.2 in the build tools")
            },
        )
    }

    // Detekt's Kotlin analysis API pulls in org.lz4:lz4-java:1.7.1. GHSA-mcr4-qmvw-px4g has no fix under
    // the original coordinates. Remove this substitution once Detekt stops resolving the old module.
    configurations.matching { it.name == "detekt" }.configureEach {
        val lz4 = libs.lz4.java.get()
        resolutionStrategy.dependencySubstitution {
            substitute(module("org.lz4:lz4-java"))
                .using(module("${lz4.module}:${lz4.version}"))
                .because("Use the maintained LZ4 Java implementation on the Detekt classpath")
        }
    }
}
