import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.security.MessageDigest
import java.time.Duration
import javax.inject.Inject
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Minimal Android + iOS + JVM desktop sample used for CI binary symbol leakage audits (AGENTS.md §2.1): it depends
// ONLY on the published `com.donfuldauer:kggml-bom` platform and `com.donfuldauer:kggml-whisper` (which brings
// `kggml-runtime`). It must never depend on `kggml-llama`, `kggml-diffusion` or a GPU add-on, and uses no UI toolkit
// beyond the platform's own (android.widget / UIKit / Swing). The Android app shell lives in `:androidApp` (AGP 9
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

/**
 * Downloads and SHA-256-verifies only `GgmlRuntime` and `KggmlWhisper` iOS dynamic XCFrameworks from the matching
 * Kggml GitHub release so iOS app links and simulator tests work standalone without a local C/C++ build. With
 * [localDir] set it copies `<name>.xcframework` from there instead: -Pkggml.xcframeworks.dir, or in checkout mode the
 * checkout's `build/native-ios` (scripts/ios/build-xcframeworks.sh), which match the checkout. In checkout mode without
 * that directory ([checkoutXcframeworksDir] names it) the task fails instead of downloading a release's.
 */
abstract class FetchKggmlXcframeworksTask : DefaultTask() {
    @get:Input
    abstract val artifacts: MapProperty<String, String>

    @get:Optional
    @get:InputDirectory
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val localDir: DirectoryProperty

    @get:Input
    @get:Optional
    abstract val checkoutXcframeworksDir: Property<String>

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
        if (checkoutXcframeworksDir.isPresent) {
            throw GradleException(
                "${checkoutXcframeworksDir.get()} does not exist: build the checkout's XCFrameworks with " +
                    "scripts/ios/build-xcframeworks.sh (kggml.sdk=checkout)",
            )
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
// Package.swift). In checkout mode the XCFrameworks come from the checkout's build/native-ios instead (built by
// scripts/ios/build-xcframeworks.sh); -Pkggml.xcframeworks.dir=<dir> (or KGGML_XCFRAMEWORKS_DIR) overrides both.
val xcframeworksVersion = "0.2.0"
val releaseBaseUrl = "https://github.com/donfuldauer/kggml/releases/download/v$xcframeworksVersion"
val checkoutXcframeworks: File? = kggmlCheckoutRoot?.resolve("build/native-ios")
val localXcframeworksDir: Provider<String> = providers.gradleProperty("kggml.xcframeworks.dir")
    .orElse(providers.environmentVariable("KGGML_XCFRAMEWORKS_DIR"))
    .orElse(providers.provider { checkoutXcframeworks?.takeIf { it.isDirectory }?.absolutePath })
val iosXcframeworksDir = layout.buildDirectory.dir("kggml-xcframeworks")
val fetchKggmlXcframeworks = tasks.register<FetchKggmlXcframeworksTask>("fetchKggmlXcframeworks") {
    group = "kggml"
    description = "Downloads and SHA-256-verifies the published Kggml v$kggmlVersion runtime and whisper XCFrameworks " +
        "(or copies them from -Pkggml.xcframeworks.dir)."
    artifacts.set(
        mapOf(
            "GgmlRuntime" to "$releaseBaseUrl/GgmlRuntime.xcframework.zip|85d603562a810449f5c9688bcc044acf2173e822ec46655f84facc7fc96f7b66",
            "KggmlWhisper" to
                "$releaseBaseUrl/KggmlWhisper.xcframework.zip|713a95786497652529499278c83ccf7caaddffcc0ab5fa3805794252f747dfde",
        ),
    )
    localDir.set(layout.projectDirectory.dir(localXcframeworksDir))
    checkoutXcframeworksDir.set(checkoutXcframeworks?.absolutePath)
    releasedVersion.set(xcframeworksVersion)
    version.set(kggmlVersion)
    outputDir.set(iosXcframeworksDir)
}
val iosXcframeworkNames = listOf("KggmlWhisper", "GgmlRuntime")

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
            // Static: GgmlRuntime.framework and KggmlWhisper.framework are embedded and linked by the Xcode host
            // app, never duplicated here.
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
val forbiddenKggmlModules = setOf("kggml-llama", "kggml-diffusion", "kggml-runtime-vulkan", "kggml-runtime-opencl")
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

// Ensure the iOS XCFrameworks are in place before linking any iOS test binary, framework, or Xcode embed phase. Only
// macOS links iOS binaries (elsewhere those tasks are skipped), so only macOS fetches them.
if (isMacHost) {
    tasks.matching {
        (it.name.startsWith("link") && it.name.contains("Ios")) ||
            it.name.startsWith("embedAndSignAppleFrameworkForXcode")
    }.configureEach {
        dependsOn(fetchKggmlXcframeworks)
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
}
