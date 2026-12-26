package com.donfuldauer.kggml.buildlogic

import com.android.build.api.dsl.KotlinMultiplatformAndroidLibraryExtension
import com.android.build.api.dsl.KotlinMultiplatformAndroidLibraryTarget
import com.android.build.api.dsl.Lint
import org.gradle.api.Plugin
import org.gradle.api.Project
import org.gradle.api.plugins.ExtensionAware
import org.gradle.api.tasks.testing.Test
import org.gradle.kotlin.dsl.configure
import org.gradle.kotlin.dsl.withType
import org.jetbrains.kotlin.gradle.ExperimentalKotlinGradlePluginApi
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.dsl.KotlinMultiplatformExtension
import org.jetbrains.kotlin.gradle.dsl.ReturnValueCheckerMode
import org.jetbrains.kotlin.gradle.dsl.abi.ExperimentalAbiValidation

/**
 * `kggml.kmp.library` — the single source of truth for Kggml SDK library modules:
 *
 * - Kotlin Multiplatform targets: Android (`com.android.kotlin.multiplatform.library`), `iosArm64`,
 *   `iosSimulatorArm64`, `macosArm64` (Kotlin/Native macOS, issue #93), `jvm` (the Apple targets compile only on macOS
 *   hosts; they are skipped elsewhere). Code shared by the Apple targets lives in `appleMain` / `appleTest`.
 * - Explicit API mode (strict), JVM 17 bytecode, `expect`/`actual` classes enabled.
 * - `-Pkggml.werror=true` turns every Kotlin compiler warning into an error (`allWarningsAsErrors`, issue #140). CI
 *   and `scripts/ci-local.sh` pass it; it is off by default so a new Kotlin version's new warnings don't break a
 *   contributor's local build before the code is fixed.
 * - Unused return value checker (issue #195): `Full` mode for main source sets (an ignored non-`Unit` result is a
 *   warning, so an error under `-Pkggml.werror=true`; consumers with the checker enabled, its default, are warned
 *   too unless the declaration is `@IgnorableReturnValue`), `Disabled` for tests.
 * - `kotlin-test` wired into `commonTest`; JVM tests run on the JUnit Platform.
 * - Android host unit tests (`testAndroidHostTest`) and device instrumented tests (`connectedAndroidDeviceTest`)
 *   join the test source-set tree: `commonTest` (incl. the shared native-engine contracts) also runs on a device /
 *   emulator next to `androidDeviceTest`. Run it with `-Pkggml.bundleNative=true` (the real native libraries are
 *   packaged): the native tests there never skip, so a missing library fails them.
 * - Android library defaults (compile/min SDK from the version catalog, single variant published automatically).
 * - Applies `kggml.publishing` for `com.donfuldauer` coordinates and POM metadata.
 * - Kotlin ABI validation (issue #150): the public API of every published module is dumped to the committed
 *   `api/` directory (`./gradlew updateKotlinAbi`) and compared by `checkKotlinAbi`, which `check` runs. Declarations
 *   annotated with `@InternalKggmlApi` are excluded. The klib dump covers every target. Linux/Windows hosts cannot
 *   compile any (Apple) klib target, so there the committed klib dump is kept as it is (KGP's inference from it would
 *   rewrite target-specific declarations, e.g. iOS-only ones next to `macosArm64`, as common ones); the macOS CI job
 *   checks it for real (`scripts/ci/check-kotlin-abi.sh`). `@ExperimentalKggmlApi` declarations stay in the dumps:
 *   they are public, binary API, and a change to them must show in review (issue #293).
 * - Every source set (main and test) opts in to `@ExperimentalKggmlApi` (issue #293): a module may use experimental
 *   API in its implementation and tests without `@OptIn`. That module-wide opt-in also drops the compiler's check that
 *   an override of an experimental member keeps the marker, so `:architecture-tests` (`ExperimentalApiTest`) checks it.
 *
 * Each module sets its own `kotlin.android.namespace` (see AGENTS.md §1 for the package table). The native engine
 * modules (`:kggml-whisper`, `:kggml-llama`, `:kggml-diffusion`) apply [KggmlKmpEnginePlugin] (`kggml.kmp.engine`)
 * instead, which applies this plugin and adds the shared engine build (cinterop, native tasks, test wiring).
 */
public class KggmlKmpLibraryPlugin : Plugin<Project> {
    override fun apply(target: Project): Unit = with(target) {
        configureKmpLibrary(publish = true)
    }
}

/**
 * The Kotlin Multiplatform / Android setup shared by [KggmlKmpLibraryPlugin] (published SDK modules: explicit API,
 * `kggml.publishing`) and [KggmlKmpTestSupportPlugin] (unpublished shared test code: neither).
 */
@OptIn(ExperimentalKotlinGradlePluginApi::class) // returnValueCheckerMode / returnValueCheckerModeForTests (2.5.0)
internal fun Project.configureKmpLibrary(publish: Boolean) {
    pluginManager.apply("org.jetbrains.kotlin.multiplatform")
    pluginManager.apply("com.android.kotlin.multiplatform.library")
    // Android Lint (issue #204): the KMP library plugin only runs lint with com.android.lint applied (`lint` covers
    // the androidMain variant and the JVM target). NewApi, manifest / uses-native-library and the JNI /
    // UnsafeDynamicallyLoadedCode checks matter most here; warnings are errors.
    pluginManager.apply("com.android.lint")
    extensions.configure<Lint>("lint") { configureKggmlLint() }
    if (publish) pluginManager.apply("kggml.publishing")

    val catalog = libs
    val jvmTarget = JvmTarget.fromTarget(catalog.versionOf("jvmTarget"))

    extensions.configure<KotlinMultiplatformExtension> {
        if (publish) {
            explicitApi()
            configureAbiValidation()
            // Issue #195: an ignored return value of any non-Unit call is a warning in main code (an error under
            // `-Pkggml.werror=true`), and every declaration not marked `@IgnorableReturnValue` is must-use for
            // consumers too (when their checker is enabled, its default). Tests are exempt: they call APIs only to
            // provoke a failure (`assertFailsWith { ... }`) or to drive a lifecycle contract, and discard the result
            // on purpose.
            returnValueCheckerMode.set(ReturnValueCheckerMode.Full)
            returnValueCheckerModeForTests.set(ReturnValueCheckerMode.Disabled)
        }

        (this as ExtensionAware).extensions.configure<KotlinMultiplatformAndroidLibraryExtension>("android") {
            compileSdk = catalog.versionOf("android-compileSdk").toInt()
            minSdk = catalog.versionOf("android-minSdk").toInt()
            lint { configureKggmlLint() }
            withHostTest {
                isReturnDefaultValues = true
            }
            withDeviceTestBuilder {
                sourceSetTreeName = "test"
            }.configure {
                instrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
            }
        }
        targets.withType<KotlinMultiplatformAndroidLibraryTarget>().configureEach {
            compilerOptions { this.jvmTarget.set(jvmTarget) }
        }
        jvm {
            compilerOptions { this.jvmTarget.set(jvmTarget) }
        }
        iosArm64()
        iosSimulatorArm64()
        macosArm64()

        compilerOptions {
            freeCompilerArgs.add("-Xexpect-actual-classes")
            allWarningsAsErrors.set(kggmlWerror())
        }

        // Issue #293: experimental Kggml API needs no opt-in inside Kggml's own library modules (and their tests).
        sourceSets.all { languageSettings.optIn(EXPERIMENTAL_API_ANNOTATION) }

        sourceSets.getByName("commonTest").dependencies {
            implementation(catalog.findLibrary("kotlin-test").get())
        }
        sourceSets.getByName("androidDeviceTest").dependencies {
            listOf("junit4", "androidx-test-core", "androidx-test-runner", "androidx-test-ext-junit").forEach {
                implementation(catalog.findLibrary(it).get())
            }
        }
    }

    tasks.withType<Test>().configureEach {
        if (name.startsWith("jvm")) {
            useJUnitPlatform()
            // Issue #418: OpenFile of :kggml-test-support reads the descriptor number of a java.io.FileDescriptor.
            jvmArgs("--add-opens=java.base/java.io=ALL-UNNAMED")
        }
    }
}

/**
 * Kotlin ABI validation of a published module (issue #150): reference dumps in `api/`, `@InternalKggmlApi` excluded,
 * the committed klib dump kept as it is on hosts without any buildable klib target.
 */
@OptIn(ExperimentalAbiValidation::class)
private fun Project.configureAbiValidation() {
    extensions.configure<KotlinMultiplatformExtension> {
        abiValidation {
            filters {
                exclude {
                    annotatedWith.add(INTERNAL_API_ANNOTATION)
                }
            }
            keepLocallyUnsupportedTargets.set(true)
        }
    }
    if (!isMacHost) keepCommittedKlibDump()
}

internal val isMacHost: Boolean = System.getProperty("os.name").orEmpty().startsWith("Mac", ignoreCase = true)

/**
 * On a host without any buildable klib target, replaces the inferred klib dump with the committed reference dump, so
 * `checkKotlinAbi` compares only the JVM/Android dumps and `updateKotlinAbi` leaves the klib dump untouched.
 */
private fun Project.keepCommittedKlibDump() {
    // KGP's dump task type is internal, so it is matched by name; its reference / output locations are KGP's defaults.
    val reference = layout.projectDirectory.file("api/$name.klib.api")
    val generated = layout.buildDirectory.file("kotlin/abi/$name.klib.api")
    tasks.matching { it.name == "internalDumpKotlinAbi" }.configureEach {
        doLast {
            val referenceFile = reference.asFile
            if (referenceFile.isFile) referenceFile.copyTo(generated.get().asFile, overwrite = true)
        }
    }
}

/** Opt-in marker of public-but-internal SDK plumbing (#144); kept out of the committed ABI dumps. */
private const val INTERNAL_API_ANNOTATION = "com.donfuldauer.kggml.core.InternalKggmlApi"

/**
 * Opt-in marker of experimental public API (#293): opted in module-wide, kept in the ABI dumps and shown by Dokka.
 */
private const val EXPERIMENTAL_API_ANNOTATION = "com.donfuldauer.kggml.core.ExperimentalKggmlApi"

/**
 * Shared Android Lint options (issue #204): every warning is an error. The modules had no finding when lint was
 * enabled, so there is no baseline; fix a new finding, or suppress it with `@SuppressLint("<Id>")` and a comment.
 */
internal fun Lint.configureKggmlLint() {
    warningsAsErrors = true
    abortOnError = true
    checkDependencies = false
    // A newer AGP / SDK than the pinned ones is Dependabot's job, not a lint finding.
    disable += setOf("GradleDependency", "AndroidGradlePluginVersion", "NewerVersionAvailable", "OldTargetApi")
}
