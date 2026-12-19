pluginManagement {
    includeBuild("build-logic")
    repositories {
        google {
            content {
                includeGroupByRegex("com\\.android.*")
                includeGroupByRegex("com\\.google.*")
                includeGroupByRegex("androidx.*")
            }
        }
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google {
            content {
                includeGroupByRegex("com\\.android.*")
                includeGroupByRegex("com\\.google.*")
                includeGroupByRegex("androidx.*")
            }
        }
        // Build-local repository populated by `publishAllPublicationsToKggmlVerificationRepository`, used by
        // `:kggml-bom:verifyBomConsumerResolution` and `:docs-snippets` to resolve Kggml coordinates exactly as an
        // external consumer would. Exclusive: this build's own coordinates never resolve from Maven Central (the
        // published release would hide the code under test, and a -SNAPSHOT lookup there only costs a request).
        exclusiveContent {
            forRepository {
                maven {
                    name = "kggmlVerification"
                    url = uri(rootDir.resolve("build/kggml-verification-repo"))
                }
            }
            filter { includeGroup("com.donfuldauer") }
        }
        mavenCentral()
    }
}

rootProject.name = "kggml"

// Published SDK coordinates (`com.donfuldauer:<name>`), version-aligned by :kggml-bom.
include(
    ":kggml-bom",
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
    ":kggml-transcribe-fastconformer",
    ":kggml-model-manager",
    ":kggml-audio",
)

// Unpublished test code shared by the engine modules' commonTest source sets (fakes, EngineLifecycleContract).
include(":kggml-test-support")

include(":kggml-benchmark")

include(":kggml-benchmark-app")

// Unpublished nightly benchmark suite over the public engine APIs (issue #288), driven by scripts/ci/benchmark.py.
include(":benchmarks")

// Unpublished cross-engine integration tests (several engines in one process).
include(":integration-tests")

// Unpublished architecture tests: the AGENTS.md module / package / engine rules, checked with Konsist (issue #204).
include(":architecture-tests")

// Unpublished README snippet compile check: consumes the SDK through the BOM like an external app.
include(":docs-snippets")

// Samples (`samples/kggml-showcase` and `samples/whisper-only-minimal`) are standalone Gradle builds that consume
// published `com.donfuldauer:kggml-*` coordinates (the version each sample pins in its own `gradle/libs.versions.toml`) from Maven Central rather than local project references.
