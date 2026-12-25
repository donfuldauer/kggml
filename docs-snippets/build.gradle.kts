import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// README snippet compile check (issue #22). Never published and not part of kggml-bom.
//
// Every Kotlin / Gradle code block in the root README.md is a region of a file in this module, marked with
// `// snippet:start <name>` ... `// snippet:end <name>` (scripts/ci/verify-docs.sh checks that the README text and
// the region are identical). Compiling this module therefore compiles the documented quickstart code.
//
// The README writes the SDK as an external app does: Maven coordinates through the BOM, at LATEST_RELEASE (checked by
// scripts/ci/verify-docs.sh). Here each of those coordinates is substituted with this build's project, so the
// snippets compile against this commit's API (main builds a -SNAPSHOT that no repository holds while Gradle
// configures). Only the real module names are substituted: a wrong artifact id in the README still fails to resolve.
// The published POMs and Gradle module metadata are checked by :kggml-bom:verifyBomConsumerResolution and the
// release dry-run (scripts/ci/stage-release.sh).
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
        // Issue #293: a README snippet that uses @ExperimentalKggmlApi without opting in fails, as users would see
        // the opt-in in the documented code.
        freeCompilerArgs.add("-Xwarning-level=OPT_IN_USAGE:error")
    }

    // snippet:start gradle-dependencies
    sourceSets {
        commonMain.dependencies {
            // One version for every Kggml module.
            implementation(project.dependencies.platform("com.donfuldauer:kggml-bom:0.6.0"))

            // Pick only the engines you ship; unused engines add no native code to your app.
            implementation("com.donfuldauer:kggml-whisper") // speech-to-text
            implementation("com.donfuldauer:kggml-transcribe") // optional: Moonshine streaming speech-to-text (from 0.6.0 on)
            implementation("com.donfuldauer:kggml-llama") // text generation, embeddings
            implementation("com.donfuldauer:kggml-llama-multimodal") // optional: images, audio and video for multimodal models (from 0.6.0 on)
            implementation("com.donfuldauer:kggml-llama-agent") // optional: reasoning separated from the answer, tool calls (from 0.6.0 on)
            implementation("com.donfuldauer:kggml-diffusion") // text-to-image
            implementation("com.donfuldauer:kggml-diffusion-tokenizer-t5") // optional: SD3 / FLUX.1 vocabulary (from 0.6.0 on)
            implementation("com.donfuldauer:kggml-upscaler") // optional: ESRGAN image upscaling (from 0.6.0 on)
            implementation("com.donfuldauer:kggml-model-manager") // optional: downloads, RAM estimates
            implementation("com.donfuldauer:kggml-audio") // optional: microphone capture (from 0.6.0 on)
            implementation("com.donfuldauer:kggml-runtime-vulkan") // optional: GPU via Vulkan (Android, desktop Linux)
            implementation("com.donfuldauer:kggml-runtime-opencl") // optional: Android GPU (OpenCL, Adreno)
        }
    }
    // snippet:end gradle-dependencies
}

// The libraries (the BOM's kggmlLibraryModules), each published as com.donfuldauer:<project name>.
val kggmlProjects = listOf(
    ":kggml-core-api",
    ":kggml-runtime",
    ":kggml-runtime-vulkan",
    ":kggml-runtime-opencl",
    ":kggml-whisper",
    ":kggml-llama",
    ":kggml-llama-multimodal",
    ":kggml-llama-agent",
    ":kggml-diffusion-tokenizer-t5",
    ":kggml-diffusion-tokenizer-umt5",
    ":kggml-diffusion-tokenizer-qwen",
    ":kggml-diffusion-tokenizer-mistral",
    ":kggml-diffusion",
    ":kggml-upscaler",
    ":kggml-transcribe",
    ":kggml-model-manager",
    ":kggml-audio",
)
configurations.configureEach {
    resolutionStrategy.dependencySubstitution {
        val reason = "README snippets compile against this commit's code (VERSION_NAME), not a published release"
        // The README imports the BOM as platform(...): substitute its platform variant.
        substitute(platform(module("com.donfuldauer:kggml-bom"))).using(platform(project(":kggml-bom"))).because(reason)
        kggmlProjects.forEach { path ->
            substitute(module("com.donfuldauer:${path.removePrefix(":")}")).using(project(path)).because(reason)
        }
    }
}
