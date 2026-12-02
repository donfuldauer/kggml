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
        mavenCentral()
        // Build-local repository populated by `publishAllPublicationsToKggmlVerificationRepository`.
        // Used only by `:kggml-bom:verifyBomConsumerResolution` to resolve Kggml coordinates
        // exactly as an external consumer would.
        maven {
            name = "kggmlVerification"
            url = uri(rootDir.resolve("build/kggml-verification-repo"))
            content { includeGroup("com.donfuldauer") }
        }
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
    ":kggml-diffusion",
    ":kggml-model-manager",
)

// Unpublished test code shared by the engine modules' commonTest source sets (fakes, EngineLifecycleContract).
include(":kggml-test-support")

// Unpublished cross-engine integration tests (several engines in one process).
include(":integration-tests")

// Unpublished README snippet compile check: consumes the SDK through the BOM like an external app.
include(":docs-snippets")

// Samples (`samples/kggml-showcase` and `samples/whisper-only-minimal`) are standalone Gradle builds that consume
// published `com.donfuldauer:kggml-*` coordinates (the version each sample pins in its own `gradle/libs.versions.toml`) from Maven Central rather than local project references.
