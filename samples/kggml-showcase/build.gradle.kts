import java.time.Duration
import org.jetbrains.compose.desktop.application.dsl.TargetFormat
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Kggml showcase shared module (KMP library for Android, iOS static framework, JVM Desktop app) consuming the
// Kggml SDK via `com.donfuldauer:kggml-bom` (this checkout or Maven Central, kggml.sdk). The Android app entry point
// lives in `:androidApp` (AGP 9 forbids combining `com.android.application` with KMP in one module).
plugins {
    alias(libs.plugins.kotlin.multiplatform)
    alias(libs.plugins.android.kotlin.multiplatform.library)
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.android.lint)
    alias(libs.plugins.spotless)
    alias(libs.plugins.detekt)
    alias(libs.plugins.compose.multiplatform)
    alias(libs.plugins.kotlin.compose)
}

val jvmTargetVersion: String = libs.versions.jvmTarget.get()
val kggmlVersion: String = libs.versions.kggml.get()
val appVersion: String = providers.gradleProperty("APP_VERSION").get()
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
    "kggml.transcribe.native.path" to "native-transcribe",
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
val checkoutAppleStaticLibraries: List<File> = kggmlCheckoutRoot?.let { root ->
    listOf("ios-arm64", "ios-arm64-simulator").flatMap { slice ->
        listOf(
            "kggml_runtime", "kggml_whisper", "kggml_llama", "kggml_llama_mtmd", "kggml_llama_agent", "kggml_diffusion",
            "kggml_diffusion_vocab_t5", "kggml_diffusion_vocab_umt5", "kggml_diffusion_vocab_qwen",
            "kggml_diffusion_vocab_mistral", "kggml_transcribe", "kggml_transcribe_fastconformer",
        )
            .map { root.resolve("build/native-apple/$slice/lib$it.a") }
    }
}.orEmpty()

kotlin {
    android {
        namespace = "com.donfuldauer.kggml.samples.showcase.shared"
        compileSdk {
            version = release(libs.versions.android.compileSdk.get().toInt()) {
                minorApiLevel = libs.versions.android.compileSdkMinor.get().toInt()
            }
        }
        minSdk = libs.versions.android.minSdk.get().toInt()
        androidResources { enable = true }
        compilerOptions { jvmTarget.set(JvmTarget.fromTarget(jvmTargetVersion)) }
        withHostTest {
            isIncludeAndroidResources = true
        }
        // commonTest (fake-driven controller + Compose UI tests, real-engine end-to-end tests) runs everywhere:
        // desktop, iOS simulator, Android host unit tests (Robolectric) AND on an Android device / emulator.
        withDeviceTestBuilder {
            sourceSetTreeName = "test"
        }.configure {
            instrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
            // Read by the instrumented tests (InstrumentationRegistry arguments).
            instrumentationRunnerArguments["kggml.requireNative"] = requireNative.toString()
        }
    }
    jvm("desktop") {
        compilerOptions { jvmTarget.set(JvmTarget.fromTarget(jvmTargetVersion)) }
    }
    listOf(iosArm64(), iosSimulatorArm64()).forEach { target ->
        target.binaries.framework {
            baseName = "KggmlShowcase"
            // Static: the Xcode host app links it (with Kggml's native code inside) and the system frameworks it needs.
            isStatic = true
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
            // Kggml SDK (this checkout or Maven Central, kggml.sdk): versions come from the BOM only. The BOM and
            // kggml-core-api are `api` because this module's public API (e.g. LlmChatEnvironment.initialBackend) uses core-api types that
            // the Android app module compiles against.
            api(project.dependencies.platform(libs.kggml.bom))
            api(libs.kggml.core.api)
            implementation(libs.kggml.runtime)
            implementation(libs.kggml.whisper)
            implementation(libs.kggml.llama)
            implementation(libs.kggml.llama.multimodal) // image prompts for vision models (projector)
            implementation(libs.kggml.llama.agent) // reasoning split from the answer (ChatReasoning.PARSE)
            implementation(libs.kggml.diffusion)
            // Tokenizer vocabularies for the DiT model families (#450); SD 1.x / 2.x / XL need none of them.
            implementation(libs.kggml.diffusion.tokenizer.t5)
            implementation(libs.kggml.diffusion.tokenizer.umt5)
            implementation(libs.kggml.diffusion.tokenizer.qwen)
            implementation(libs.kggml.diffusion.tokenizer.mistral)
            implementation(libs.kggml.model.manager)
            implementation(libs.kggml.audio) // microphone capture for live dictation
            implementation(libs.kggml.upscaler) // ESRGAN upscaling of Diffusion Studio results
            implementation(libs.kggml.transcribe) // transcribe.cpp speech-to-text (Moonshine streaming) in the Whisper Studio
            implementation(libs.kggml.transcribe.fastconformer) // its FastConformer add-on: Nemotron 3.5 ASR, Parakeet TDT v3

            implementation(libs.compose.runtime)
            implementation(libs.compose.foundation)
            implementation(libs.compose.material3)
            implementation(libs.compose.ui)
            implementation(libs.kotlinx.coroutines.core)
        }
        commonTest.dependencies {
            implementation(libs.kotlin.test)
            implementation(libs.kotlinx.coroutines.test)
            implementation(libs.compose.ui.test)
        }
        androidMain.dependencies {
            // Android GPU add-ons: ggml's Vulkan and OpenCL backends, registered by the runtime when packaged.
            implementation(libs.kggml.runtime.vulkan)
            implementation(libs.kggml.runtime.opencl)
            implementation(libs.androidx.activity.compose)
        }
        // Robolectric runs the Android variant of commonTest (and the Android-only tests) on the host JVM.
        getByName("androidHostTest") {
            kotlin.srcDir("src/androidSharedTest/kotlin")
            dependencies {
                implementation(libs.robolectric)
                implementation(libs.junit4)
                implementation(libs.androidx.test.core)
                implementation(libs.androidx.test.ext.junit)
                implementation(libs.androidx.compose.ui.test.junit4)
                implementation(libs.androidx.compose.ui.test.manifest)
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
                implementation(libs.androidx.compose.ui.test.junit4)
                implementation(libs.androidx.compose.ui.test.manifest)
            }
        }
        getByName("desktopMain") {
            dependencies {
                implementation(libs.kotlinx.coroutines.swing)
            }
        }
        getByName("desktopTest") {
            dependencies {
                implementation(libs.compose.ui.test)
            }
        }
    }
}

compose.desktop {
    application {
        mainClass = "com.donfuldauer.kggml.samples.showcase.MainKt"
        // Native library directories (-Pkggml.whisper.native.path=...; in checkout mode the checkout's host builds).
        checkoutNativeBuilds.keys
            .forEach { prop -> nativePath(prop)?.let { jvmArgs += "-D$prop=$it" } }
        // Optional default model for the Whisper Studio: ./gradlew run -Pkggml.whisper.model=...
        providers.gradleProperty("kggml.whisper.model").orNull?.let { jvmArgs += "-Dkggml.whisper.model=$it" }
        // Optional model directory of the Model Manager (default ~/.kggml/models): -Pkggml.models.dir=...
        providers.gradleProperty("kggml.models.dir").orNull?.let { jvmArgs += "-Dkggml.models.dir=$it" }
        nativeDistributions {
            targetFormats(TargetFormat.Dmg, TargetFormat.Msi, TargetFormat.Deb)
            packageName = "KggmlShowcase"
            packageVersion = appVersion
        }
    }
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
    inputs.property("kggml.requireNative", requireNative)
    inputs.property("kggml.requireRuntime", requireRuntime)
    checkoutNativeBuilds.keys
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

// Checkout mode on macOS: the included build's Apple klibs need the checkout's Apple static libraries.
if (isMacHost && checkoutAppleStaticLibraries.isNotEmpty()) {
    val requiredLibraries = checkoutAppleStaticLibraries
    tasks.matching {
        (it.name.startsWith("link") && it.name.contains("Ios")) ||
            it.name.startsWith("embedAndSignAppleFrameworkForXcode")
    }.configureEach {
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

// Compiles every Kotlin source set of this build (main and test; desktop, Android, and on macOS iOS) without running
// anything: CI runs it in checkout mode when a library's main sources change, so an API change that breaks the
// sample or one of its test fakes fails the same pull request (#305).
val compileAllTargets = tasks.register("compileAllTargets") {
    group = "build"
    description = "Compiles every Kotlin compilation of the sample (iOS ones only on macOS)."
}
allprojects {
    val project = this
    compileAllTargets.configure {
        dependsOn(
            project.tasks.withType<org.jetbrains.kotlin.gradle.tasks.KotlinCompilationTask<*>>()
                .matching { isMacHost || !it.name.contains("Ios") },
        )
    }
}

// ---------------------------------------------------------------------------------------------------------
// Lint (issue #204): the SDK build's ktlint (Spotless; rules: the repository's .editorconfig) and Detekt (the
// repository's config/detekt/detekt.yml, plus the Compose rules with config/detekt/compose.yml) for this standalone
// build and its :androidApp, every source set. Both run in `check`; findings that predate #204 are in each project's
// detekt-baseline.xml. `./gradlew spotlessApply` formats.
// ---------------------------------------------------------------------------------------------------------
val ktlintVersion: String = libs.versions.ktlint.get()
val composeRules = libs.compose.rules.detekt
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
        extensions.configure<com.android.build.api.dsl.ApplicationExtension> { lint(lintOptions) }
    }
    pluginManager.apply("dev.detekt")
    extensions.configure<dev.detekt.gradle.extensions.DetektExtension> {
        buildUponDefaultConfig.set(true)
        config.setFrom(rootProject.file("../../config/detekt/detekt.yml"), rootProject.file("../../config/detekt/compose.yml"))
        baseline.set(file("detekt-baseline.xml"))
        source.setFrom(file("src").listFiles { dir -> dir.isDirectory }.orEmpty().map { it.resolve("kotlin") })
    }
    dependencies { "detektPlugins"(composeRules) }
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
