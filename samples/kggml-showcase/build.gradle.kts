import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.security.MessageDigest
import java.time.Duration
import javax.inject.Inject
import org.jetbrains.compose.desktop.application.dsl.TargetFormat
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Kggml showcase shared module (KMP library for Android, iOS static framework, JVM Desktop app) consuming the
// published Kggml SDK from Maven Central via `com.donfuldauer:kggml-bom`. The Android app entry point lives in
// `:androidApp` (AGP 9 forbids combining `com.android.application` with KMP in one module).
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

/**
 * Downloads and SHA-256-verifies the prebuilt iOS dynamic XCFrameworks attached to the matching Kggml GitHub
 * release so iOS app links and simulator tests work standalone without a local C/C++ build of Kggml. With
 * [localDir] set it copies `<name>.xcframework` from there instead (a Kggml checkout's `build/native-ios`): the way
 * to build against a version that is not released yet, published to Maven local.
 */
abstract class FetchKggmlXcframeworksTask : DefaultTask() {
    @get:Input
    abstract val artifacts: MapProperty<String, String>

    @get:Optional
    @get:InputDirectory
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val localDir: DirectoryProperty

    @get:Input
    abstract val releasedVersion: Property<String>

    @get:Input
    abstract val version: Property<String>

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @get:Inject
    protected abstract val execOperations: ExecOperations

    @TaskAction
    fun fetch() {
        val destRoot = outputDir.get().asFile.apply { mkdirs() }
        if (localDir.isPresent) {
            val sourceRoot = localDir.get().asFile
            artifacts.get().keys.forEach { name ->
                val source = sourceRoot.resolve("$name.xcframework")
                if (!source.isDirectory) {
                    throw GradleException("$source does not exist: build it with scripts/ios/build-xcframeworks.sh")
                }
                val dest = destRoot.resolve("$name.xcframework")
                dest.deleteRecursively()
                source.copyRecursively(dest)
            }
            return
        }
        if (version.get() != releasedVersion.get()) {
            throw GradleException(
                "Kggml ${version.get()} has no pinned XCFramework checksums (they are for ${releasedVersion.get()}): " +
                    "until it is released, build them in the Kggml checkout (scripts/ios/build-xcframeworks.sh) and " +
                    "pass -Pkggml.xcframeworks.dir=<checkout>/build/native-ios (or KGGML_XCFRAMEWORKS_DIR)",
            )
        }
        val tmpDir = temporaryDir.apply { mkdirs() }
        val client = HttpClient.newBuilder()
            .followRedirects(HttpClient.Redirect.NORMAL)
            .connectTimeout(Duration.ofSeconds(30))
            .build()

        artifacts.get().forEach { (name, spec) ->
            val (url, expectedSha) = spec.split("|", limit = 2)
            val xcframeworkDir = destRoot.resolve("$name.xcframework")

            val zipFile = tmpDir.resolve("$name.xcframework.zip")
            logger.lifecycle("Downloading $url")
            val request = HttpRequest.newBuilder(URI.create(url))
                .timeout(Duration.ofMinutes(5))
                .GET()
                .build()
            val response = client.send(request, HttpResponse.BodyHandlers.ofFile(zipFile.toPath()))
            if (response.statusCode() !in 200..299) {
                throw GradleException("Failed to download $url: HTTP ${response.statusCode()}")
            }

            val digest = MessageDigest.getInstance("SHA-256")
            zipFile.inputStream().use { input ->
                val buf = ByteArray(8192)
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    digest.update(buf, 0, n)
                }
            }
            val actualSha = digest.digest().joinToString("") { "%02x".format(it) }
            if (!actualSha.equals(expectedSha, ignoreCase = true)) {
                zipFile.delete()
                throw GradleException("SHA-256 mismatch for $url: expected $expectedSha, got $actualSha")
            }

            xcframeworkDir.deleteRecursively()
            execOperations.exec {
                commandLine("unzip", "-q", "-o", zipFile.absolutePath, "-d", destRoot.absolutePath)
            }
            zipFile.delete()
            if (!xcframeworkDir.isDirectory) {
                throw GradleException("Expected ${xcframeworkDir.name} after extracting ${zipFile.name}")
            }
        }
    }
}

// The release the XCFramework checksums below belong to (post-release.yml updates both, from the release's
// Package.swift). Another kggml version, e.g. one not released yet that comes from Maven local, needs
// -Pkggml.xcframeworks.dir=<dir> (or KGGML_XCFRAMEWORKS_DIR, which reaches the Xcode build phase too): a Kggml
// checkout's build/native-ios, built by scripts/ios/build-xcframeworks.sh.
val xcframeworksVersion = "0.1.0"
val releaseBaseUrl = "https://github.com/donfuldauer/kggml/releases/download/v$xcframeworksVersion"
val localXcframeworksDir: Provider<String> = providers.gradleProperty("kggml.xcframeworks.dir")
    .orElse(providers.environmentVariable("KGGML_XCFRAMEWORKS_DIR"))
val iosXcframeworksDir = layout.buildDirectory.dir("kggml-xcframeworks")
val fetchKggmlXcframeworks = tasks.register<FetchKggmlXcframeworksTask>("fetchKggmlXcframeworks") {
    group = "kggml"
    description = "Downloads and SHA-256-verifies the published Kggml v$kggmlVersion iOS XCFrameworks " +
        "(or copies them from -Pkggml.xcframeworks.dir)."
    artifacts.set(
        mapOf(
            "GgmlRuntime" to "$releaseBaseUrl/GgmlRuntime.xcframework.zip|1dc62c32a4a082873ef24ad0d0100a9425420e7491319750db3a3b2db30f8c4f",
            "KggmlWhisper" to
                "$releaseBaseUrl/KggmlWhisper.xcframework.zip|1331728879a9a07de51df80aea63df5fac56265fa640839b5d81dd000713ace7",
            "KggmlLlama" to "$releaseBaseUrl/KggmlLlama.xcframework.zip|ce7b0ca0a768f79e30e5f95a92c0b8246df63dd414f39ac04c7ca4aff14f34e9",
            "KggmlDiffusion" to
                "$releaseBaseUrl/KggmlDiffusion.xcframework.zip|13698b1a799396f5844bd0e5db83c136eb7fbce319ba203d7c7de2d8b2bd58fb",
        ),
    )
    localDir.set(localXcframeworksDir.map { path -> layout.projectDirectory.dir(path) })
    releasedVersion.set(xcframeworksVersion)
    version.set(kggmlVersion)
    outputDir.set(iosXcframeworksDir)
}
val iosXcframeworkNames = listOf("KggmlWhisper", "KggmlLlama", "KggmlDiffusion", "GgmlRuntime")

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
            // Static: GgmlRuntime.framework and the KggmlWhisper / KggmlLlama / KggmlDiffusion frameworks are
            // embedded and linked by the Xcode host app, never duplicated here.
            isStatic = true
        }
        // Test executables are fully linked, so they need the published dynamic XCFrameworks.
        val slice = if (target.name == "iosSimulatorArm64") "ios-arm64-simulator" else "ios-arm64"
        val xcframeworksRoot = iosXcframeworksDir.get().asFile
        iosXcframeworkNames.map { xcframeworksRoot.resolve("$it.xcframework/$slice").absolutePath }.forEach { path ->
            target.binaries.getTest("DEBUG").linkerOpts("-F", path, "-rpath", path)
        }
    }

    compilerOptions { freeCompilerArgs.add("-Xexpect-actual-classes") }

    sourceSets {
        commonMain.dependencies {
            // Published Kggml SDK from Maven Central: versions come from the BOM only. The BOM and kggml-core-api are
            // `api` because this module's public API (e.g. LlmChatEnvironment.initialBackend) uses core-api types that
            // the Android app module compiles against.
            api(project.dependencies.platform(libs.kggml.bom))
            api(libs.kggml.core.api)
            implementation(libs.kggml.runtime)
            implementation(libs.kggml.whisper)
            implementation(libs.kggml.llama)
            implementation(libs.kggml.diffusion)
            implementation(libs.kggml.model.manager)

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
        // Optional user-provided native library overrides (e.g. -Pkggml.whisper.native.path=...).
        listOf("kggml.native.path", "kggml.whisper.native.path", "kggml.llama.native.path", "kggml.diffusion.native.path")
            .forEach { prop -> providers.gradleProperty(prop).orNull?.let { jvmArgs += "-D$prop=$it" } }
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
    listOf("kggml.native.path", "kggml.whisper.native.path", "kggml.llama.native.path", "kggml.diffusion.native.path")
        .forEach { prop ->
            providers.gradleProperty(prop).orNull?.let { path ->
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

// Ensure published iOS XCFrameworks are downloaded before linking any iOS test binary, framework, or Xcode embed phase.
tasks.matching {
    (it.name.startsWith("link") && it.name.contains("Ios")) ||
        it.name.startsWith("embedAndSignAppleFrameworkForXcode")
}.configureEach {
    dependsOn(fetchKggmlXcframeworks)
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
}
