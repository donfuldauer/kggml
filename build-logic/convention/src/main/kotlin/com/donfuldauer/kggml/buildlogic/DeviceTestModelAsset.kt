package com.donfuldauer.kggml.buildlogic

import com.android.build.api.variant.AndroidTest
import com.android.build.api.variant.HasDeviceTests
import com.android.build.api.variant.KotlinMultiplatformAndroidComponentsExtension
import com.android.build.gradle.tasks.MergeSourceSetFolders
import org.gradle.api.Project
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.tasks.JavaExec
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.PathSensitivity
import org.gradle.kotlin.dsl.getByType
import org.gradle.kotlin.dsl.register
import org.gradle.kotlin.dsl.withType
import org.jetbrains.kotlin.gradle.dsl.KotlinMultiplatformExtension

/** Runs a `main(outputDirectory)` of a module's `jvmTest` that writes generated test assets. */
public abstract class GenerateDeviceTestAssetsTask : JavaExec() {
    /** Passed to `main` as its only argument. */
    @get:OutputDirectory
    public abstract val outputDir: DirectoryProperty

    override fun exec() {
        setArgs(listOf(outputDir.get().asFile.absolutePath))
        super.exec()
    }
}

/**
 * Packages the files that [mainClass] of `jvmTest` writes as assets of the Android device-test APK, those ending in
 * [uncompressed] stored uncompressed: the generated tiny model of the "load from an asset" test (issue #418), so no
 * model file is committed.
 */
public fun Project.generatedDeviceTestAssets(mainClass: String, uncompressed: String) {
    val generate = tasks.register<GenerateDeviceTestAssetsTask>("generateDeviceTestAssets") {
        description = "Generates the model assets of the Android device tests."
        this.mainClass.set(mainClass)
        outputDir.set(layout.buildDirectory.dir("generated/kggml-device-test-assets"))
    }
    extensions.getByType<KotlinMultiplatformExtension>().jvm().compilations.named("test") {
        val test = this
        generate.configure { classpath(test.output.allOutputs, test.runtimeDependencyFiles) }
    }
    extensions.getByType<KotlinMultiplatformAndroidComponentsExtension>().onVariants { variant ->
        (variant as? HasDeviceTests)?.deviceTests?.values?.forEach { deviceTest ->
            (deviceTest as? AndroidTest)?.androidResources?.noCompress?.add(uncompressed)
        }
    }
    // The KMP Android plugin offers no asset sources (`sources.assets` is null) unless Android resources are enabled for
    // the whole module, which would change the published AAR. So the files join the APK's merged assets.
    tasks.withType<MergeSourceSetFolders>().matching { it.name == "mergeAndroidDeviceTestAssets" }.configureEach {
        val generated = generate.flatMap { it.outputDir }
        inputs.dir(generated).withPropertyName("generatedDeviceTestAssets").withPathSensitivity(PathSensitivity.RELATIVE)
        val merged = outputDir
        doLast("addGeneratedDeviceTestAssets") {
            generated.get().asFile.copyRecursively(merged.get().asFile, overwrite = true)
        }
    }
}
