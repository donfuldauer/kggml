package com.donfuldauer.kggml.buildlogic

import java.io.File
import org.gradle.api.Project
import org.gradle.api.tasks.PathSensitivity
import org.jetbrains.kotlin.gradle.plugin.mpp.NativeBinary

/**
 * Links this Kotlin/Native binary against the locally built dynamic frameworks in [sliceDirs] (one xcframework
 * slice each, e.g. `build/native-ios/GgmlRuntime.xcframework/macos-arm64`): `-F` to find them at link time and
 * `-rpath` to find them at run time.
 *
 * The slices' files are also inputs of the link task. The linker options alone name only the directories, so a
 * framework rebuilt in place (new code, or a new install name such as a macOS framework's `Versions/<version>`
 * after a version bump) would otherwise leave the link task's cache key unchanged and a test executable linked
 * against the old framework would be reused from the build cache, failing at launch with `dyld: Library not loaded`.
 * A missing slice is an empty input; the test tasks' `onlyIf` specs decide whether that is an error.
 */
public fun NativeBinary.linkLocalFrameworks(project: Project, sliceDirs: List<File>) {
    sliceDirs.forEach { linkerOpts("-F", it.absolutePath, "-rpath", it.absolutePath) }
    val frameworkFiles = sliceDirs.map { project.fileTree(it) }
    linkTaskProvider.configure {
        inputs.files(frameworkFiles).withPropertyName("kggml.linkedFrameworks").withPathSensitivity(PathSensitivity.RELATIVE)
    }
}
