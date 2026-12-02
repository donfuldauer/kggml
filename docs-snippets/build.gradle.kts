import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// README snippet compile check (issue #22). Never published and not part of kggml-bom.
//
// Every Kotlin / Gradle code block in the root README.md is a region of a file in this module, marked with
// `// snippet:start <name>` ... `// snippet:end <name>` (scripts/ci/verify-docs.sh checks that the README text and
// the region are identical). Compiling this module therefore compiles the documented quickstart code.
//
// The module consumes the SDK exactly like an external app: the published coordinates below resolve from the
// build-local `kggmlVerification` Maven repository (filled by `publishAllPublicationsToKggmlVerificationRepository`,
// the same repository `:kggml-bom:verifyBomConsumerResolution` uses), never through `project(...)` dependencies, so
// a wrong artifact id or BOM version in the README fails the build.
plugins {
    alias(libs.plugins.kotlin.multiplatform)
}

val jvmTargetVersion: String = libs.versions.jvmTarget.get()

kotlin {
    jvm {
        compilerOptions { jvmTarget.set(JvmTarget.fromTarget(jvmTargetVersion)) }
    }

    // -Pkggml.werror=true: Kotlin warnings are errors, as in the SDK modules (issue #140).
    compilerOptions {
        allWarningsAsErrors.set(providers.gradleProperty("kggml.werror").map(String::toBoolean).orElse(false))
    }

    // snippet:start gradle-dependencies
    sourceSets {
        commonMain.dependencies {
            // One version for every Kggml module.
            implementation(project.dependencies.platform("com.donfuldauer:kggml-bom:0.1.0"))

            // Pick only the engines you ship; unused engines add no native code to your app.
            implementation("com.donfuldauer:kggml-whisper")        // speech-to-text
            implementation("com.donfuldauer:kggml-llama")          // text generation, embeddings, vision
            implementation("com.donfuldauer:kggml-diffusion")      // text-to-image
            implementation("com.donfuldauer:kggml-model-manager")  // optional: downloads, RAM estimates
            implementation("com.donfuldauer:kggml-runtime-vulkan") // optional: GPU via Vulkan (Android, desktop Linux)
            implementation("com.donfuldauer:kggml-runtime-opencl") // optional: Android GPU (OpenCL, Adreno)
        }
    }
    // snippet:end gradle-dependencies
}

// The Kggml coordinates above resolve from the build-local verification repository: publish the BOM and the JVM
// side of every library there (the root `kotlinMultiplatform` module that points at the `-jvm` variant, and that
// variant) before anything resolves this module's classpaths. Only JVM publications are needed, so this also works
// on macOS hosts without publishing iOS klibs.
val kggmlLibraryModules = listOf(
    ":kggml-core-api",
    ":kggml-runtime",
    ":kggml-runtime-vulkan",
    ":kggml-runtime-opencl",
    ":kggml-whisper",
    ":kggml-llama",
    ":kggml-diffusion",
    ":kggml-model-manager",
)
tasks.matching { it.name.startsWith("compile") }.configureEach {
    dependsOn(":kggml-bom:publishMavenPublicationToKggmlVerificationRepository")
    kggmlLibraryModules.forEach { module ->
        dependsOn("$module:publishKotlinMultiplatformPublicationToKggmlVerificationRepository")
        dependsOn("$module:publishJvmPublicationToKggmlVerificationRepository")
    }
}

// README "Native libraries": the helper a consumer build uses so its Kotlin iOS test executables link the published
// xcframeworks (issue #162). This module has no iOS targets, so here it only compiles; the download task never runs.
// snippet:start gradle-ios-xcframeworks
// Kotlin/Native test executables are linked in full, so they need the Kggml xcframeworks on the -F search path.
val kggmlVersion = "0.1.0"
val kggmlFrameworks = listOf("GgmlRuntime", "KggmlWhisper") // add "KggmlLlama" / "KggmlDiffusion" if you use them
val kggmlXcframeworksDir = layout.buildDirectory.dir("kggml-xcframeworks/$kggmlVersion")

val downloadKggmlXcframeworks = tasks.register("downloadKggmlXcframeworks") {
    description = "Downloads the Kggml $kggmlVersion xcframeworks and checks them against the release's SHA256SUMS."
    val baseUrl = "https://github.com/donfuldauer/kggml/releases/download/v$kggmlVersion"
    val sumsUrl = uri("$baseUrl/SHA256SUMS").toURL()
    val zipUrls = kggmlFrameworks.associateWith { uri("$baseUrl/$it.xcframework.zip").toURL() }
    val outputDir = kggmlXcframeworksDir
    inputs.property("baseUrl", baseUrl)
    inputs.property("frameworks", kggmlFrameworks)
    outputs.dir(outputDir)
    doLast {
        val dest = outputDir.get().asFile.apply { mkdirs() }
        fun run(vararg command: String): String {
            val process = ProcessBuilder(*command).redirectErrorStream(true).start()
            val output = process.inputStream.bufferedReader().readText()
            check(process.waitFor() == 0) { "${command.joinToString(" ")} failed: $output" }
            return output
        }
        val sums = sumsUrl.readText().lines()
            .mapNotNull { line -> line.trim().split(Regex("\\s+")).takeIf { it.size == 2 } }
            .associate { (sha, file) -> file.removePrefix("*") to sha.lowercase() }
        zipUrls.forEach { (name, url) ->
            val zipName = "$name.xcframework.zip"
            val zip = dest.resolve(zipName)
            zip.writeBytes(url.readBytes())
            val sha = run("shasum", "-a", "256", zip.path).substringBefore(" ")
            check(sha == sums[zipName]) { "$zipName: SHA-256 $sha does not match SHA256SUMS (${sums[zipName]})" }
            dest.resolve("$name.xcframework").deleteRecursively()
            run("unzip", "-q", "-o", zip.path, "-d", dest.path) // unzip keeps the macOS slice's framework symlinks
            zip.delete()
        }
    }
}

kotlin {
    targets.withType<org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget>()
        .matching { it.konanTarget.family == org.jetbrains.kotlin.konan.target.Family.IOS }
        .configureEach {
            val slice = if (konanTarget.name.contains("simulator")) "ios-arm64-simulator" else "ios-arm64"
            binaries.withType<org.jetbrains.kotlin.gradle.plugin.mpp.TestExecutable>().configureEach {
                kggmlFrameworks.forEach { name ->
                    val sliceDir = kggmlXcframeworksDir.get().asFile.resolve("$name.xcframework/$slice").path
                    linkerOpts("-F", sliceDir, "-rpath", sliceDir)
                }
                linkTaskProvider.configure { dependsOn(downloadKggmlXcframeworks) }
            }
        }
}
// snippet:end gradle-ios-xcframeworks
