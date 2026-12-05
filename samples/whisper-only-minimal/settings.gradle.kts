pluginManagement {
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
        // Kggml itself from Maven local first, so the sample also builds against a Kggml version that is not on Maven
        // Central yet (the release in preparation): publish it from the repository root with
        // `./gradlew publishToMavenLocal -PVERSION_NAME=<the kggml version in gradle/libs.versions.toml>`
        // (scripts/ci/samples-sdk.sh publish). Without it there, Kggml comes from Maven Central.
        mavenLocal {
            content { includeGroup("com.donfuldauer") }
        }
        google {
            content {
                includeGroupByRegex("com\\.android.*")
                includeGroupByRegex("com\\.google.*")
                includeGroupByRegex("androidx.*")
            }
        }
        // Google's official Maven Central mirror, scoped strictly to Robolectric's pre-instrumented Android SDK jar
        // to avoid repo1.maven.org HTTP 429 rate limits on shared CI runner IPs.
        maven {
            name = "mavenCentralGoogleMirror"
            url = uri("https://maven-central.storage-download.googleapis.com/maven2")
            content { includeModule("org.robolectric", "android-all-instrumented") }
        }
        mavenCentral()
    }
}

rootProject.name = "whisper-only-minimal"

include(":androidApp")
