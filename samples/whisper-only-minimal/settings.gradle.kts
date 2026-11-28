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
