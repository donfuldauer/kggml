package com.donfuldauer.kggml.buildlogic

import java.io.File
import org.gradle.api.Action
import org.gradle.api.GradleException
import org.gradle.api.Project
import org.gradle.api.Task
import org.gradle.api.specs.Spec
import org.gradle.api.tasks.PathSensitivity
import org.jetbrains.kotlin.gradle.plugin.mpp.DefaultCInteropSettings
import org.jetbrains.kotlin.konan.target.KonanTarget

/**
 * Apple static distribution (issue #285): every Apple klib of `:kggml-runtime` and of the engines carries its native
 * code as one prelinked static archive, built by `scripts/ios/build-apple-static.sh` into
 * `build/native-apple/<slice>/libkggml_<name>.a`, so the Kotlin/Native final link of a consumer's framework or test
 * executable pulls it in with nothing to download, embed or configure.
 */
public object AppleStaticLibraries {
    /** The script that builds every Apple static library of the checkout. */
    public const val BUILD_SCRIPT: String = "scripts/ios/build-apple-static.sh"

    /** The `build/native-apple` slice directory of [target] (`ios-arm64`, `ios-arm64-simulator`, `macos-arm64`). */
    public fun slice(target: KonanTarget): String = when (target) {
        KonanTarget.IOS_ARM64 -> "ios-arm64"
        KonanTarget.IOS_SIMULATOR_ARM64 -> "ios-arm64-simulator"
        KonanTarget.MACOS_ARM64 -> "macos-arm64"
        else -> throw GradleException("No Apple static library slice for Kotlin/Native target ${target.name}")
    }

    /** `<root>/build/native-apple/<slice of target>/lib<name>.a`, e.g. `libkggml_runtime.a`. */
    public fun archive(rootBuildDir: File, target: KonanTarget, name: String): File =
        rootBuildDir.resolve("native-apple/${slice(target)}/lib$name.a")

    /**
     * Whether a build must embed the Apple static libraries instead of skipping the ones it cannot find: on a macOS
     * host (the only one that builds Apple targets) with `-Pkggml.requireNative=true` or `-Pkggml.release=true`
     * (Maven Central staging), so a klib is never published or tested without its native code.
     */
    public fun required(project: Project): Boolean {
        val isMacHost = System.getProperty("os.name").lowercase().startsWith("mac")
        fun flag(name: String) = project.providers.gradleProperty(name).map(String::toBoolean).getOrElse(false)
        return isMacHost && (flag("kggml.requireNative") || flag("kggml.release"))
    }
}

/**
 * Embeds [archive] in this cinterop's klib (`-staticLibrary`), so it travels with the published klib and every
 * Kotlin/Native binary that depends on it links it. The archive is an input of the cinterop task, so a rebuilt library
 * is never taken from a stale build-cache entry.
 *
 * A missing archive is not embedded: the klib then has no native code and the Apple test tasks skip
 * ([AppleStaticLibrariesPresentSpec]). When [required], the cinterop task fails instead if the archive is still missing
 * when it runs (not at configuration, so JVM-only builds with `-Pkggml.requireNative=true` are unaffected).
 */
public fun DefaultCInteropSettings.embedAppleStaticLibrary(project: Project, archive: File, required: Boolean) {
    if (!archive.isFile && !required) return
    extraOpts("-libraryPath", archive.parentFile.absolutePath, "-staticLibrary", archive.name)
    project.tasks.named(interopProcessingTaskName).configure {
        inputs.files(archive).withPropertyName("kggml.appleStaticLibrary").withPathSensitivity(PathSensitivity.NONE)
        doFirst(RequireAppleStaticLibrary(archive))
    }
}

/** Fails the cinterop task when the Apple static library it embeds has not been built. */
internal class RequireAppleStaticLibrary(private val archive: File) : Action<Task> {
    override fun execute(task: Task) {
        if (!archive.isFile) {
            throw GradleException(
                "$archive does not exist: build the Apple static libraries first (${AppleStaticLibraries.BUILD_SCRIPT})",
            )
        }
    }
}

/**
 * `onlyIf` spec of the Apple test tasks: true when every archive the test executable links exists; throws instead when
 * [requireNative] is set.
 */
public class AppleStaticLibrariesPresentSpec(
    private val archives: List<File>,
    private val requireNative: Boolean,
) : Spec<Task> {
    override fun isSatisfiedBy(element: Task): Boolean {
        val missing = archives.firstOrNull { !it.isFile } ?: return true
        if (requireNative) throw GradleException("-Pkggml.requireNative=true but $missing does not exist")
        return false
    }
}
