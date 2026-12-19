package com.donfuldauer.kggml.buildlogic

import com.android.build.api.dsl.KotlinMultiplatformAndroidLibraryExtension
import com.android.build.api.withAndroid
import java.io.File
import org.gradle.api.GradleException
import org.gradle.api.Plugin
import org.gradle.api.Project
import org.gradle.api.plugins.ExtensionAware
import org.gradle.api.tasks.Exec
import org.gradle.api.tasks.Internal
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.testing.Test
import org.gradle.kotlin.dsl.configure
import org.gradle.kotlin.dsl.named
import org.gradle.kotlin.dsl.register
import org.gradle.kotlin.dsl.withType
import org.gradle.process.CommandLineArgumentProvider
import org.jetbrains.kotlin.gradle.ExperimentalKotlinGradlePluginApi
import org.jetbrains.kotlin.gradle.dsl.KotlinMultiplatformExtension
import org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget
import org.jetbrains.kotlin.konan.target.KonanTarget

/**
 * `kggml.kmp.engine` — everything the native engine modules (`:kggml-whisper`, `:kggml-llama`,
 * `:kggml-diffusion`) share, on top of [KggmlKmpLibraryPlugin] (which it applies).
 *
 * The engine identity is derived from the project name `kggml-<engine>` (see [KggmlEngineNames]):
 * `kggml-whisper` → native build dir `build/native-whisper`, JNI library `kggml_whisper_jni`, Apple static library
 * `libkggml_whisper.a`, cinterop `kggmlWhisper` (`src/nativeInterop/cinterop/kggmlWhisper.def`) and the
 * `kggml.whisper.native.path` test system property. An engine build file only sets its `description` and
 * `kotlin.android.namespace`, plus anything really engine-specific.
 *
 * What the plugin configures:
 * - Opt-in switches (Gradle properties, default `false`, so `./gradlew check` needs no C/C++ toolchain):
 *   `-Pkggml.requireNative=true` builds the host native runtime + engine before `jvmTest` and makes native-backed
 *   jvmTest / Apple test cases FAIL instead of skip when the libraries are missing; `-Pkggml.bundleNative=true`
 *   packages the Android ABIs (arm64-v8a, x86_64) of `libkggml_<engine>(+_jni)` into the AAR jniLibs and the release
 *   desktop libraries into the JVM jar (`/kggml/native/<platform>/`, index `index-<engine>.txt`, issue #389);
 *   `-Pkggml.nativePlatform=<os>-<arch>` builds (linux-aarch64: cross-compiles) or only stages (windows-aarch64, built
 *   beforehand by `native/scripts/build-windows-arm64.cmd`) another platform's, like `:kggml-runtime`;
 *   `-Pkggml.extraJvmEngineNativeResources=<dir>[,<dir>...]` (with `bundleNative`) also packages the desktop libraries
 *   staged on other hosts: each `<dir>` holds `<engine>/kggml/native/<platform>/` (the release workflow).
 * - Android: the published consumer keep rules from `consumer-rules.pro` (JNI entry points and callbacks that
 *   C++ binds by name).
 * - Source sets: the `jni` group shared by androidMain + jvmMain (the JNI bridge; appleMain uses cinterop),
 *   the `ExperimentalAtomicApi` and `InternalKggmlApi` (shared engine plumbing such as `AbortGate`) opt-ins
 *   everywhere and `ExperimentalCoroutinesApi` in test source sets,
 *   `api(:kggml-runtime)`, `api(kotlinx-coroutines-core)`, `commonTest` → `kotlinx-coroutines-test`, `:kggml-test-support`.
 * - Kotlin/Native: the engine cinterop (include dirs `native/include` + `kggml-runtime/native/include`), which embeds
 *   the engine's prelinked Apple static library `build/native-apple/<slice>/libkggml_<engine>.a` in the klib
 *   ([embedAppleStaticLibrary], issue #285); ggml in it resolves against `:kggml-runtime`'s `libkggml_runtime.a`.
 * - Tasks in group `kggml native`: `buildNativeHost` (after `:kggml-runtime:buildNativeHost`), `nativeCtest`,
 *   `buildNativeAndroid` (after `:kggml-runtime:buildNativeAndroid`), `buildNativeHostRelease` (after
 *   `:kggml-runtime:buildNativeHostRelease`; installs into the runtime's release prefix
 *   `build/native-release-install`), `stageJvmNativeResources` ([StageJvmEngineNativesTask]) and, with
 *   `bundleNative`, `stageAndroidJniLibs` ([wireAndroidJniLibs]).
 * - `jvmTest`: `kggml.test.requireNative`, and `kggml.native.path` / `kggml.<engine>.native.path` when the host
 *   build trees contain both JNI bridges; the host libraries are tracked as task inputs. With
 *   `-Pkggml.test.bundledNatives=true` (and `bundleNative`) no path is set, so the libraries load from the bundled
 *   JVM resources (issue #389).
 * - Apple test tasks (`iosArm64`, `iosSimulatorArm64`, `macosArm64`: `<target>Test`, `linkDebugTest<Target>`) run only
 *   when the engine's and the runtime's Apple static libraries exist (and throw with `requireNative`).
 *
 * Task actions and `onlyIf` specs capture only plain values (strings, files, booleans), never the project or the
 * build script, so the build stays configuration-cache friendly.
 */
public class KggmlKmpEnginePlugin : Plugin<Project> {
    override fun apply(target: Project): Unit = with(target) {
        pluginManager.apply(KggmlKmpLibraryPlugin::class.java)

        val names = KggmlEngineNames.fromProjectName(name)
        val engine = names.engine
        val catalog = libs

        val requireNative = providers.gradleProperty("kggml.requireNative").map(String::toBoolean).getOrElse(false)
        val bundleNative = providers.gradleProperty("kggml.bundleNative").map(String::toBoolean).getOrElse(false)
        val nativePlatform = providers.gradleProperty("kggml.nativePlatform").orNull?.trim()?.takeIf { it.isNotEmpty() }

        val rootDir = rootProject.layout.projectDirectory
        val nativeDir = layout.projectDirectory.dir("native")
        val rootBuildDir = rootDir.dir("build")
        // CMake puts shared libraries in lib/ on Linux/macOS but DLLs (RUNTIME artifacts) in bin/ on Windows.
        val isWindowsHost = System.getProperty("os.name").lowercase().startsWith("windows")
        val hostLibSubdir = if (isWindowsHost) "bin" else "lib"
        val engineBuildDir = rootBuildDir.dir("native-$engine")
        val runtimeHostLibDir = rootBuildDir.dir("native/$hostLibSubdir").asFile
        val engineHostLibDir = engineBuildDir.dir(hostLibSubdir).asFile
        val androidJniLibsDir = rootBuildDir.dir("native-android-$engine-jniLibs")
        val rootBuildFile = rootBuildDir.asFile
        val appleStaticRequired = AppleStaticLibraries.required(this)
        val buildHostScript = nativeDir.file("scripts/build-host.sh").asFile.absolutePath
        val buildAndroidScript = nativeDir.file("scripts/build-android.sh").asFile.absolutePath

        extensions.configure<KotlinMultiplatformExtension> {
            (this as ExtensionAware).extensions.configure<KotlinMultiplatformAndroidLibraryExtension>("android") {
                optimization {
                    consumerKeepRules.apply {
                        publish = true
                        file("consumer-rules.pro")
                    }
                }
            }

            @OptIn(ExperimentalKotlinGradlePluginApi::class)
            applyDefaultHierarchyTemplate {
                common {
                    group("jni") {
                        withAndroid()
                        withJvm()
                    }
                }
            }

            sourceSets.all {
                languageSettings.optIn("kotlin.concurrent.atomics.ExperimentalAtomicApi")
                // Shared engine plumbing from :kggml-core-api (AbortGate, SerialExecutor, SerialDispatcherFactory).
                languageSettings.optIn("com.donfuldauer.kggml.core.InternalKggmlApi")
                if (name.endsWith("Test")) {
                    languageSettings.optIn("kotlinx.coroutines.ExperimentalCoroutinesApi")
                }
            }
            sourceSets.getByName("commonMain").dependencies {
                // BackendConfig / InferenceEngine / InferenceException are public API (declared directly, issue #204).
                api(project(":kggml-core-api"))
                // Re-exported on purpose: an app depending on one engine also reaches the runtime's API (the
                // whisper-only-minimal sample reads KggmlRuntime with only kggml-whisper declared).
                api(project(":kggml-runtime"))
                api(catalog.findLibrary("kotlinx-coroutines-core").get())
            }
            sourceSets.getByName("commonTest").dependencies {
                implementation(catalog.findLibrary("kotlinx-coroutines-test").get())
                // Shared fakes + EngineLifecycleContract (issue #154); unpublished, test classpath only.
                implementation(project(":kggml-test-support"))
            }

            targets.withType<KotlinNativeTarget>().configureEach {
                val engineArchive = AppleStaticLibraries.archive(rootBuildFile, konanTarget, names.staticLibrary)
                compilations.getByName("main").cinterops.create(names.cinterop) {
                    definitionFile.set(layout.projectDirectory.file("src/nativeInterop/cinterop/${names.cinterop}.def"))
                    includeDirs(nativeDir.dir("include").asFile, rootDir.dir("kggml-runtime/native/include").asFile)
                    embedAppleStaticLibrary(project, engineArchive, appleStaticRequired)
                }
            }
        }

        // -----------------------------------------------------------------------------------------------------
        // Native (CMake) layer: kggml-<engine>/native. Opt-in helper tasks, not wired into `check` / `assemble`
        // unless one of the switches above is set.
        // -----------------------------------------------------------------------------------------------------

        val buildNativeHost = tasks.register<Exec>("buildNativeHost") {
            group = NATIVE_TASK_GROUP
            description = "Builds kggml-$engine/native (${names.upstream} + kggml_$engine + JNI + tests) into " +
                "<root>/build/native-$engine."
            workingDir(rootDir)
            commandLine("bash", buildHostScript, "--skip-ctest")
            // The engine script builds the shared runtime first when it is missing; run the runtime task before it
            // so parallel Gradle workers never configure the same runtime build directory at once.
            dependsOn(":kggml-runtime:buildNativeHost")
        }

        tasks.register<Exec>("nativeCtest") {
            group = NATIVE_TASK_GROUP
            description = "Runs the kggml-$engine native CTest suite (ctest --test-dir build/native-$engine " +
                "--output-on-failure)."
            dependsOn(buildNativeHost)
            workingDir(rootDir)
            commandLine("ctest", "--test-dir", engineBuildDir.asFile.absolutePath, "--output-on-failure")
        }

        val buildNativeAndroid = tasks.register<Exec>("buildNativeAndroid") {
            group = NATIVE_TASK_GROUP
            description = "Cross-compiles $engine for Android (arm64-v8a, x86_64) into " +
                "<root>/build/native-android-$engine-jniLibs."
            workingDir(rootDir)
            commandLine("bash", buildAndroidScript, "arm64-v8a", "x86_64")
            // The engine script builds the shared runtime first when it is missing; run the runtime task before it
            // so parallel Gradle workers never configure the same runtime build directory at once.
            dependsOn(":kggml-runtime:buildNativeAndroid")
        }

        // The release desktop libraries the JVM jar ships (issue #389), linked against the release runtime
        // (build/native-release) and installed into its prefix next to the runtime's own libraries.
        val releaseInstallDir = rootBuildDir.dir("native-release-install")
        val platform = nativePlatform ?: hostJvmPlatformId()
        val buildNativeHostRelease = tasks.register<Exec>("buildNativeHostRelease") {
            group = NATIVE_TASK_GROUP
            description = "Builds and installs the release (no tests, no test hooks) $engine libraries for $platform " +
                "into <root>/build/native-release-install."
            workingDir(rootDir)
            val crossTarget = platform.takeIf { it != hostJvmPlatformId() }
            commandLine(
                listOf(
                    "bash",
                    buildHostScript,
                    "--no-tests",
                    "--runtime-dir",
                    rootBuildDir.dir("native-release").asFile.absolutePath,
                    "--build-dir",
                    rootBuildDir.dir("native-$engine-release").asFile.absolutePath,
                    "--install",
                    releaseInstallDir.asFile.absolutePath,
                ) + listOfNotNull(crossTarget?.let { "--target" }, crossTarget),
            )
            dependsOn(":kggml-runtime:buildNativeHostRelease")
        }
        val stageJvmNativeResources = tasks.register<StageJvmEngineNativesTask>("stageJvmNativeResources") {
            group = NATIVE_TASK_GROUP
            description = "Copies the release $engine libraries into JVM resources (/kggml/native/<platform>/) with " +
                "the load-order index index-$engine.txt."
            dependsOn(buildNativeHostRelease)
            this.engine.set(engine)
            this.platform.set(platform)
            installDir.set(releaseInstallDir)
            installedLibraries.from(
                fileTree(releaseInstallDir) {
                    include("lib/libkggml_$engine*", "lib/kggml_$engine*", "bin/kggml_$engine*", "bin/libkggml_$engine*")
                },
            )
            loadOrder.set(listOf("kggml_$engine", "kggml_${engine}_jni"))
            outputDir.set(layout.buildDirectory.dir("generated/kggml-native/jvm"))
        }

        if (bundleNative) {
            wireAndroidJniLibs(buildNativeAndroid, androidJniLibsDir)
            val jvmResources = extensions.getByType(KotlinMultiplatformExtension::class.java)
                .sourceSets.getByName("jvmMain").resources
            jvmResources.srcDir(stageJvmNativeResources)
            providers.gradleProperty("kggml.extraJvmEngineNativeResources").orNull
                ?.split(',')?.map { it.trim() }?.filter { it.isNotEmpty() }.orEmpty()
                .map { file(it).resolve(engine) }
                .forEach { dir ->
                    val platforms = dir.resolve("kggml/native").listFiles()
                        ?.filter { it.resolve("index-$engine.txt").isFile }.orEmpty()
                    if (platforms.isEmpty()) {
                        throw GradleException(
                            "kggml.extraJvmEngineNativeResources: no kggml/native/<platform>/index-$engine.txt under $dir",
                        )
                    }
                    jvmResources.srcDir(dir)
                }
        }

        // -----------------------------------------------------------------------------------------------------
        // Native-backed tests
        // -----------------------------------------------------------------------------------------------------

        tasks.named<Test>("jvmTest") {
            if (requireNative) dependsOn(buildNativeHost)
            enableCheckJni()
            systemProperty("kggml.test.requireNative", requireNative.toString())
            inputs.property("kggml.requireNative", requireNative)
            // The native-backed tests' results depend on the host libraries they load: track them, so a native-only
            // rebuild reruns the tests and a cached result is never reused for different (or missing) native builds.
            inputs.files(fileTree(runtimeHostLibDir)).withPropertyName("nativeLibs.runtimeDir")
                .withPathSensitivity(PathSensitivity.RELATIVE)
            inputs.files(fileTree(engineHostLibDir)).withPropertyName("nativeLibs.${engine}Dir")
                .withPathSensitivity(PathSensitivity.RELATIVE)
            // Issue #389: -Pkggml.test.bundledNatives=true (with bundleNative) gives the test JVM no native path, so the
            // runtime and the engine load from the bundled JVM resources only, as in an app using the published jars.
            val bundledNatives = providers.gradleProperty("kggml.test.bundledNatives").map(String::toBoolean)
                .getOrElse(false)
            if (bundledNatives) {
                if (!bundleNative) throw GradleException("kggml.test.bundledNatives needs -Pkggml.bundleNative=true")
                systemProperty("kggml.test.bundledNatives", "true")
                // Environment overrides would win over the bundled libraries too: the test JVM must not inherit them.
                environment.keys.removeAll(
                    setOf(
                        "KGGML_NATIVE_PATH",
                        "KGGML_${engine.uppercase()}_NATIVE_PATH",
                    ),
                )
            } else {
                jvmArgumentProviders.add(NativeLibraryPathArguments(engine, runtimeHostLibDir, engineHostLibDir))
            }
        }

        // Apple test executables (iOS, macOS) link the engine's and the runtime's Apple static libraries (macOS only).
        APPLE_TEST_TARGETS.forEach { (target, targetName) ->
            val taskSuffix = targetName.replaceFirstChar(Char::uppercaseChar)
            val spec = AppleStaticLibrariesPresentSpec(
                archives = listOf(names.staticLibrary, "kggml_runtime")
                    .map { AppleStaticLibraries.archive(rootBuildFile, target, it) },
                requireNative = requireNative,
            )
            tasks.matching { it.name == "linkDebugTest$taskSuffix" || it.name == "${targetName}Test" }
                .configureEach {
                    onlyIf("lib${names.staticLibrary}.a is built (${AppleStaticLibraries.BUILD_SCRIPT})", spec)
                }
        }
    }

    private companion object {
        const val NATIVE_TASK_GROUP = "kggml native"

        /** The Kotlin/Native targets whose test tasks need the Apple static libraries, with their target names. */
        val APPLE_TEST_TARGETS = mapOf(
            KonanTarget.IOS_ARM64 to "iosArm64",
            KonanTarget.IOS_SIMULATOR_ARM64 to "iosSimulatorArm64",
            KonanTarget.MACOS_ARM64 to "macosArm64",
        )
    }
}

/**
 * Names derived from an engine module's project name `kggml-<engine>`.
 *
 * @property engine the engine name, e.g. `whisper` (build dirs, library and system property names).
 * @property staticLibrary the Apple static library name, e.g. `kggml_whisper` (`libkggml_whisper.a`).
 * @property cinterop the camelCase cinterop name, e.g. `kggmlWhisper` (and its `.def` file name).
 * @property upstream the upstream C/C++ libraries the native build compiles, used in task descriptions.
 */
public data class KggmlEngineNames(
    val engine: String,
    val staticLibrary: String,
    val cinterop: String,
    val upstream: String,
) {
    public companion object {
        private const val PREFIX = "kggml-"
        private val ENGINE_NAME = Regex("[a-z][a-z0-9]*")

        /** Upstream libraries per known engine; a new engine falls back to `<engine>`. */
        private val UPSTREAM = mapOf(
            "whisper" to "whisper.cpp",
            "llama" to "llama.cpp + libmtmd",
            "diffusion" to "stable-diffusion.cpp",
            "upscaler" to "stable-diffusion.cpp (ESRGAN upscaler)",
            "transcribe" to "transcribe.cpp",
        )

        /** Derives the names from [projectName] (`kggml-<engine>`, `<engine>` lowercase alphanumeric). */
        public fun fromProjectName(projectName: String): KggmlEngineNames {
            val engine = projectName.removePrefix(PREFIX)
            if (!projectName.startsWith(PREFIX) || !ENGINE_NAME.matches(engine)) {
                throw GradleException(
                    "kggml.kmp.engine needs a project named kggml-<engine> (lowercase alphanumeric), got '$projectName'",
                )
            }
            val pascal = engine.replaceFirstChar(Char::uppercaseChar)
            return KggmlEngineNames(
                engine = engine,
                staticLibrary = "kggml_$engine",
                cinterop = "kggml$pascal",
                upstream = UPSTREAM[engine] ?: engine,
            )
        }
    }
}

/**
 * Points the JVM test loaders at the host build trees (`kggml.native.path`, `kggml.<engine>.native.path`) only
 * when both contain their JNI bridge; otherwise native-backed tests skip (or fail with `-Pkggml.requireNative`).
 * Evaluated when the test JVM starts. The directories are already tracked as task inputs, so they are internal here.
 */
internal class NativeLibraryPathArguments(
    @get:Internal val engine: String,
    @get:Internal val runtimeDir: File,
    @get:Internal val engineDir: File,
) : CommandLineArgumentProvider {
    override fun asArguments(): Iterable<String> {
        val runtimeJni = System.mapLibraryName("kggml_runtime_jni")
        val engineJni = System.mapLibraryName("kggml_${engine}_jni")
        if (!runtimeDir.resolve(runtimeJni).isFile || !engineDir.resolve(engineJni).isFile) return emptyList()
        return listOf(
            "-Dkggml.native.path=${runtimeDir.absolutePath}",
            "-Dkggml.$engine.native.path=${engineDir.absolutePath}",
        )
    }
}
