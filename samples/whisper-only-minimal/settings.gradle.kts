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

// Where Kggml comes from: the Gradle property kggml.sdk, else the environment variable KGGML_SDK (samples/README.md).
//   checkout  this Kggml checkout (the one that contains the sample) as an included build: Gradle substitutes its
//             projects for the com.donfuldauer modules (GROUP and the project names match the artifact ids), and the
//             version in gradle/libs.versions.toml is not used. The default inside a checkout whose VERSION_NAME is a
//             -SNAPSHOT: main and every development branch.
//   central   Maven Central, at the kggml version in gradle/libs.versions.toml. The default anywhere else: a release
//             tag or release pull request commit, or the sample copied out of the repository.
// The build scripts read the result from gradle.extra["kggml.sdk"] and gradle.extra["kggml.checkoutRoot"] (empty in
// central mode).
val kggmlCheckoutRoot: File = settingsDir.resolve("../..").normalize()
val kggmlCheckoutProperties: String? = providers.fileContents(layout.rootDirectory.file("../../gradle.properties"))
    .asText.orNull
    ?.takeIf { kggmlCheckoutRoot.resolve("kggml-bom").isDirectory }
val kggmlCheckoutVersion: String? = kggmlCheckoutProperties
    ?.let { Regex("""(?m)^VERSION_NAME=(.*)$""").find(it)?.groupValues?.get(1)?.trim() }
val kggmlSdk: String = providers.gradleProperty("kggml.sdk").orElse(providers.environmentVariable("KGGML_SDK")).orNull
    ?: if (kggmlCheckoutVersion?.endsWith("-SNAPSHOT") == true) "checkout" else "central"
when (kggmlSdk) {
    "central" -> Unit
    "checkout" -> {
        if (kggmlCheckoutProperties == null) {
            throw GradleException(
                "kggml.sdk=checkout needs the sample inside a Kggml checkout (../../gradle.properties not found)",
            )
        }
        // The included build runs inside this build's Gradle and plugin classpath: a different Gradle, Kotlin or AGP
        // version would fail later with an obscure error.
        fun catalogVersion(text: String?, key: String): String? =
            text?.let { Regex("""(?m)^$key\s*=\s*"([^"]+)"""").find(it)?.groupValues?.get(1) }
        val sampleCatalog = providers.fileContents(layout.rootDirectory.file("gradle/libs.versions.toml")).asText.orNull
        val checkoutCatalog =
            providers.fileContents(layout.rootDirectory.file("../../gradle/libs.versions.toml")).asText.orNull
        val checkoutWrapper = layout.rootDirectory.file("../../gradle/wrapper/gradle-wrapper.properties")
        val checkoutGradle = providers.fileContents(checkoutWrapper).asText.orNull
            ?.let { Regex("""gradle-([^-/]+)-(?:bin|all)\.zip""").find(it)?.groupValues?.get(1) }
        val mismatches = listOfNotNull(
            "Gradle".takeIf { checkoutGradle != gradle.gradleVersion }
                ?.let { "Gradle ${gradle.gradleVersion} (sample) vs $checkoutGradle (checkout)" },
            *listOf("kotlin", "agp").map { key ->
                val sample = catalogVersion(sampleCatalog, key)
                val checkout = catalogVersion(checkoutCatalog, key)
                "$key $sample (sample) vs $checkout (checkout)".takeIf { sample != checkout }
            }.toTypedArray(),
        )
        if (mismatches.isNotEmpty()) {
            throw GradleException(
                "kggml.sdk=checkout: the sample's toolchain differs from the checkout's: " +
                    "${mismatches.joinToString()}. " +
                    "Update the sample to the checkout's versions (gradle/libs.versions.toml, gradle/wrapper).",
            )
        }
        includeBuild(kggmlCheckoutRoot)
    }
    else -> throw GradleException("kggml.sdk must be checkout or central, got '$kggmlSdk'")
}
gradle.extra["kggml.sdk"] = kggmlSdk
gradle.extra["kggml.checkoutRoot"] = if (kggmlSdk == "checkout") kggmlCheckoutRoot.absolutePath else ""

rootProject.name = "whisper-only-minimal"

include(":androidApp")
