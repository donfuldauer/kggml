package com.donfuldauer.kggml.buildlogic

import com.android.build.api.dsl.KotlinMultiplatformAndroidLibraryExtension
import com.android.build.api.withAndroid
import org.gradle.api.GradleException
import org.gradle.api.Plugin
import org.gradle.api.Project
import org.gradle.api.plugins.ExtensionAware
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.testing.Test
import org.gradle.kotlin.dsl.configure
import org.gradle.kotlin.dsl.named
import org.gradle.kotlin.dsl.register
import org.gradle.kotlin.dsl.withType
import org.jetbrains.kotlin.gradle.ExperimentalKotlinGradlePluginApi
import org.jetbrains.kotlin.gradle.dsl.KotlinMultiplatformExtension
import org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget
import org.jetbrains.kotlin.konan.target.KonanTarget

/**
 * `kggml.kmp.engine-addon` — the shared build of an engine add-on module (#450, `docs/MODULES.md`): an optional,
 * separately published module whose native library is built by its host engine's native project (e.g.
 * `:kggml-llama-multimodal`, libmtmd in `libkggml_llama_mtmd`, built by `kggml-llama/native` and linking the engine's
 * library; the `:kggml-diffusion-tokenizer-<name>` vocabularies, data libraries built by `kggml-diffusion/native`;
 * `:kggml-transcribe-fastconformer`, a model family registered with `libkggml_transcribe`).
 * Applies [KggmlKmpLibraryPlugin].
 *
 * The add-on's names come from [KggmlAddonNames] (a table keyed by project name). What the plugin configures:
 * - `implementation(:kggml-<engine>)` (its `install()` registers the add-on's bridge with the engine; apps declare the
 *   engine themselves), and the `jni` source-set group shared by androidMain + jvmMain, with the engine plugin's opt-ins.
 * - Android: the published consumer keep rules (`consumer-rules.pro`, the JNI entry points).
 * - Kotlin/Native: the add-on's cinterop (`src/nativeInterop/cinterop/<cinterop>.def`, include dirs of the engine and
 *   the runtime), which embeds its prelinked Apple archive `build/native-apple/<slice>/lib<staticLibrary>.a`
 *   ([embedAppleStaticLibrary]); its engine and ggml symbols resolve against the engine's and runtime's klibs.
 * - With `-Pkggml.bundleNative=true`: the Android libraries staged by the engine's `build-android.sh` under
 *   `build/native-android-<jniLibsName>-jniLibs/` go into the AAR, and the release desktop libraries the engine's
 *   `buildNativeHostRelease` installs go into the jar (`/kggml/native/<platform>/index-<library>.txt`, read by the
 *   add-on's [com.donfuldauer.kggml.runtime.JvmEngineLibraryLoader]); `-Pkggml.extraJvmEngineNativeResources` adds
 *   other hosts' staged libraries (`<dir>/<library>/kggml/native/<platform>/`) as for the engines.
 * - `jvmTest`: CheckJNI, `kggml.test.requireNative`, and `kggml.native.path` / `kggml.<engine>.native.path` pointing at
 *   the host build trees (the engine's tree holds the add-on's libraries too); Apple tests run only when the add-on's,
 *   the engine's and the runtime's Apple archives exist.
 */
public class KggmlKmpEngineAddonPlugin : Plugin<Project> {
    override fun apply(target: Project): Unit = with(target) {
        pluginManager.apply(KggmlKmpLibraryPlugin::class.java)

        val names = KggmlAddonNames.fromProjectName(name)
        val engine = names.engine
        val engineProject = ":kggml-$engine"
        val catalog = libs

        val requireNative = providers.gradleProperty("kggml.requireNative").map(String::toBoolean).getOrElse(false)
        val bundleNative = providers.gradleProperty("kggml.bundleNative").map(String::toBoolean).getOrElse(false)
        val nativePlatform = providers.gradleProperty("kggml.nativePlatform").orNull?.trim()?.takeIf { it.isNotEmpty() }

        val rootDir = rootProject.layout.projectDirectory
        val rootBuildDir = rootDir.dir("build")
        val rootBuildFile = rootBuildDir.asFile
        val isWindowsHost = System.getProperty("os.name").lowercase().startsWith("windows")
        val hostLibSubdir = if (isWindowsHost) "bin" else "lib"
        val runtimeHostLibDir = rootBuildDir.dir("native/$hostLibSubdir").asFile
        val engineHostLibDir = rootBuildDir.dir("native-$engine/$hostLibSubdir").asFile
        val appleStaticRequired = AppleStaticLibraries.required(this)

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
                // The engine's add-on interface (e.g. LlamaAddons) and the shared engine plumbing are @InternalKggmlApi.
                languageSettings.optIn("com.donfuldauer.kggml.core.InternalKggmlApi")
                if (name.endsWith("Test")) {
                    languageSettings.optIn("kotlinx.coroutines.ExperimentalCoroutinesApi")
                }
            }
            sourceSets.getByName("commonMain").dependencies {
                // An app declares the engine itself; the add-on's own API (install()) exposes none of its types.
                implementation(project(engineProject))
                implementation(project(":kggml-core-api"))
            }
            sourceSets.getByName("jvmMain").dependencies {
                // JvmEngineLibraryLoader loads the add-on's desktop libraries.
                implementation(project(":kggml-runtime"))
            }
            sourceSets.getByName("commonTest").dependencies {
                implementation(catalog.findLibrary("kotlinx-coroutines-test").get())
            }

            targets.withType<KotlinNativeTarget>().configureEach {
                val archive = AppleStaticLibraries.archive(rootBuildFile, konanTarget, names.staticLibrary)
                compilations.getByName("main").cinterops.create(names.cinterop) {
                    definitionFile.set(layout.projectDirectory.file("src/nativeInterop/cinterop/${names.cinterop}.def"))
                    includeDirs(
                        rootDir.dir("kggml-$engine/native/include").asFile,
                        rootDir.dir("kggml-runtime/native/include").asFile,
                    )
                    embedAppleStaticLibrary(project, archive, appleStaticRequired)
                }
            }
        }

        // The native libraries are built by the engine's native project (its scripts build and stage the add-on's too).
        val buildNativeAndroid = tasks.register("buildNativeAndroid") {
            group = NATIVE_TASK_GROUP
            description = "Builds the Android libraries of $engineProject and this add-on (lib${names.staticLibrary}.so) " +
                "into <root>/build/native-android-${names.jniLibsName}-jniLibs."
            dependsOn("$engineProject:buildNativeAndroid")
        }
        val platform = nativePlatform ?: hostJvmPlatformId()
        val releaseInstallDir = rootBuildDir.dir("native-release-install")
        val library = names.library
        val stageJvmNativeResources = tasks.register<StageJvmEngineNativesTask>("stageJvmNativeResources") {
            group = NATIVE_TASK_GROUP
            description = "Copies this add-on's release libraries into JVM resources (/kggml/native/<platform>/) with " +
                "the load-order index index-$library.txt."
            dependsOn("$engineProject:buildNativeHostRelease")
            this.engine.set(library)
            this.platform.set(platform)
            installDir.set(releaseInstallDir)
            installedLibraries.from(
                fileTree(releaseInstallDir) {
                    include("lib/libkggml_$library*", "lib/kggml_$library*", "bin/kggml_$library*", "bin/libkggml_$library*")
                },
            )
            loadOrder.set(listOf("kggml_$library", "kggml_${library}_jni"))
            outputDir.set(layout.buildDirectory.dir("generated/kggml-native/jvm"))
        }

        if (bundleNative) {
            wireAndroidJniLibs(buildNativeAndroid, rootBuildDir.dir("native-android-${names.jniLibsName}-jniLibs"))
            val jvmResources = extensions.getByType(KotlinMultiplatformExtension::class.java)
                .sourceSets.getByName("jvmMain").resources
            jvmResources.srcDir(stageJvmNativeResources)
            providers.gradleProperty("kggml.extraJvmEngineNativeResources").orNull
                ?.split(',')?.map { it.trim() }?.filter { it.isNotEmpty() }.orEmpty()
                .map { file(it).resolve(library) }
                .forEach { dir ->
                    val platforms = dir.resolve("kggml/native").listFiles()
                        ?.filter { it.resolve("index-$library.txt").isFile }.orEmpty()
                    if (platforms.isEmpty()) {
                        throw GradleException(
                            "kggml.extraJvmEngineNativeResources: no kggml/native/<platform>/index-$library.txt under $dir",
                        )
                    }
                    jvmResources.srcDir(dir)
                }
        }

        tasks.named<Test>("jvmTest") {
            if (requireNative) dependsOn("$engineProject:buildNativeHost")
            enableCheckJni()
            systemProperty("kggml.test.requireNative", requireNative.toString())
            inputs.property("kggml.requireNative", requireNative)
            inputs.files(fileTree(runtimeHostLibDir)).withPropertyName("nativeLibs.runtimeDir")
                .withPathSensitivity(PathSensitivity.RELATIVE)
            inputs.files(fileTree(engineHostLibDir)).withPropertyName("nativeLibs.${engine}Dir")
                .withPathSensitivity(PathSensitivity.RELATIVE)
            jvmArgumentProviders.add(NativeLibraryPathArguments(engine, runtimeHostLibDir, engineHostLibDir))
        }

        APPLE_TEST_TARGETS.forEach { (konanTarget, targetName) ->
            val taskSuffix = targetName.replaceFirstChar(Char::uppercaseChar)
            val spec = AppleStaticLibrariesPresentSpec(
                archives = listOf(names.staticLibrary, "kggml_$engine", "kggml_runtime")
                    .map { AppleStaticLibraries.archive(rootBuildFile, konanTarget, it) },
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

        val APPLE_TEST_TARGETS = mapOf(
            KonanTarget.IOS_ARM64 to "iosArm64",
            KonanTarget.IOS_SIMULATOR_ARM64 to "iosSimulatorArm64",
            KonanTarget.MACOS_ARM64 to "macosArm64",
        )
    }
}

/**
 * The names of an engine add-on module (#450), from a table keyed by its project name: a new add-on adds its row.
 *
 * @property engine the host engine, e.g. `llama` (`:kggml-llama`, `build/native-llama`).
 * @property library the add-on's native library without its `kggml_` prefix, e.g. `llama_mtmd` (`libkggml_llama_mtmd`,
 *   JNI bridge `kggml_llama_mtmd_jni`, JVM index `index-llama_mtmd.txt`).
 * @property staticLibrary the Apple static library name, e.g. `kggml_llama_mtmd`.
 * @property cinterop the cinterop name and `.def` file name, e.g. `kggmlLlamaMtmd`.
 * @property jniLibsName the Android staging directory `build/native-android-<jniLibsName>-jniLibs`.
 */
public data class KggmlAddonNames(
    val engine: String,
    val library: String,
    val staticLibrary: String,
    val cinterop: String,
    val jniLibsName: String,
) {
    public companion object {
        private val ADDONS = mapOf(
            "kggml-llama-multimodal" to KggmlAddonNames(
                engine = "llama",
                library = "llama_mtmd",
                staticLibrary = "kggml_llama_mtmd",
                cinterop = "kggmlLlamaMtmd",
                jniLibsName = "llama-multimodal",
            ),
            "kggml-llama-agent" to KggmlAddonNames(
                engine = "llama",
                library = "llama_agent",
                staticLibrary = "kggml_llama_agent",
                cinterop = "kggmlLlamaAgent",
                jniLibsName = "llama-agent",
            ),
            "kggml-diffusion-tokenizer-t5" to KggmlAddonNames(
                engine = "diffusion",
                library = "diffusion_vocab_t5",
                staticLibrary = "kggml_diffusion_vocab_t5",
                cinterop = "kggmlDiffusionVocabT5",
                jniLibsName = "diffusion-tokenizer-t5",
            ),
            "kggml-diffusion-tokenizer-umt5" to KggmlAddonNames(
                engine = "diffusion",
                library = "diffusion_vocab_umt5",
                staticLibrary = "kggml_diffusion_vocab_umt5",
                cinterop = "kggmlDiffusionVocabUmt5",
                jniLibsName = "diffusion-tokenizer-umt5",
            ),
            "kggml-diffusion-tokenizer-qwen" to KggmlAddonNames(
                engine = "diffusion",
                library = "diffusion_vocab_qwen",
                staticLibrary = "kggml_diffusion_vocab_qwen",
                cinterop = "kggmlDiffusionVocabQwen",
                jniLibsName = "diffusion-tokenizer-qwen",
            ),
            "kggml-diffusion-tokenizer-mistral" to KggmlAddonNames(
                engine = "diffusion",
                library = "diffusion_vocab_mistral",
                staticLibrary = "kggml_diffusion_vocab_mistral",
                cinterop = "kggmlDiffusionVocabMistral",
                jniLibsName = "diffusion-tokenizer-mistral",
            ),
            "kggml-transcribe-fastconformer" to KggmlAddonNames(
                engine = "transcribe",
                library = "transcribe_fastconformer",
                staticLibrary = "kggml_transcribe_fastconformer",
                cinterop = "kggmlTranscribeFastConformer",
                jniLibsName = "transcribe-fastconformer",
            ),
        )

        /** The names of the add-on project [projectName]; fails for a project that is not in the table. */
        public fun fromProjectName(projectName: String): KggmlAddonNames = ADDONS[projectName]
            ?: throw GradleException(
                "kggml.kmp.engine-addon: '$projectName' is not a known engine add-on (add it to KggmlAddonNames)",
            )
    }
}
