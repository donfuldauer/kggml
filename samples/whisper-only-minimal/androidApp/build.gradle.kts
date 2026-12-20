import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Minimal Android application shell for `whisper-only-minimal` (AGP 9 built-in Kotlin; plain android.widget
// Activity with zero Compose / AndroidX in the main APK, audited by scripts/ci/audit-minimal-sample.sh).
plugins {
    alias(libs.plugins.android.application)
}

val jvmTargetVersion: String = libs.versions.jvmTarget.get()
val kggmlVersion: String = libs.versions.kggml.get()
val appVersion: String = providers.gradleProperty("APP_VERSION").get()
val requireNative: Boolean = providers.gradleProperty("kggml.requireNative").map(String::toBoolean).getOrElse(false)

android {
    namespace = "com.donfuldauer.kggml.samples.whisper"
    compileSdk {
        version = release(libs.versions.android.compileSdk.get().toInt()) {
            minorApiLevel = libs.versions.android.compileSdkMinor.get().toInt()
        }
    }
    defaultConfig {
        applicationId = "com.donfuldauer.kggml.samples.whisper"
        minSdk = libs.versions.android.minSdk.get().toInt()
        targetSdk = libs.versions.android.compileSdk.get().toInt()
        versionCode = 1
        versionName = appVersion
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        testInstrumentationRunnerArguments["kggml.requireNative"] = requireNative.toString()
    }
    sourceSets {
        getByName("test").kotlin.directories.add("src/sharedTest/kotlin")
        getByName("androidTest").kotlin.directories.add("src/sharedTest/kotlin")
    }
    compileOptions {
        sourceCompatibility = JavaVersion.toVersion(jvmTargetVersion)
        targetCompatibility = JavaVersion.toVersion(jvmTargetVersion)
    }
    testOptions {
        unitTests.isReturnDefaultValues = true
        unitTests.isIncludeAndroidResources = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.fromTarget(jvmTargetVersion))
    }
}

dependencies {
    implementation(platform(libs.kggml.bom))
    implementation(project(":"))

    // Test-only dependencies: they never reach the audited app APK.
    testImplementation(libs.robolectric)
    testImplementation(libs.junit4)
    testImplementation(libs.androidx.test.core)
    testImplementation(libs.androidx.test.ext.junit)
    testImplementation(libs.androidx.test.espresso.core)

    androidTestImplementation(libs.junit4)
    androidTestImplementation(libs.androidx.test.core)
    androidTestImplementation(libs.androidx.test.runner)
    androidTestImplementation(libs.androidx.test.rules)
    androidTestImplementation(libs.androidx.test.ext.junit)
    androidTestImplementation(libs.androidx.test.espresso.core)
}

// Guard: this sample APK must resolve `com.donfuldauer:kggml-whisper` from where kggml.sdk says (central: Maven
// Central at kggmlVersion; checkout: the included Kggml checkout's project, settings.gradle.kts) and never pull in
// llama, diffusion, or GPU add-ons.
val forbiddenKggmlModules = setOf(
    "kggml-llama",
    "kggml-llama-multimodal",
    "kggml-llama-agent",
    "kggml-diffusion",
    "kggml-diffusion-tokenizer-t5",
    "kggml-diffusion-tokenizer-umt5",
    "kggml-diffusion-tokenizer-qwen",
    "kggml-diffusion-tokenizer-mistral",
    "kggml-upscaler",
    "kggml-transcribe",
    "kggml-transcribe-fastconformer",
    "kggml-runtime-vulkan",
    "kggml-runtime-opencl",
    "kggml-audio",
)
val verifyMinimalDependencies = tasks.register("verifyMinimalDependencies") {
    group = "verification"
    description = "Fails if :androidApp resolves forbidden Kggml modules or Kggml from the wrong source."
    val roots = listOf("releaseRuntimeClasspath", "debugRuntimeClasspath")
        .map { configurations.getByName(it).incoming.resolutionResult.rootComponent }
    // Task-local copies: the doLast must not capture the script object (configuration cache).
    val expectedWhisperVersion = kggmlVersion
    val fromCheckout = gradle.extra["kggml.sdk"] == "checkout"
    val forbidden = forbiddenKggmlModules
    doLast {
        roots.forEach { root ->
            val seen = mutableSetOf<String>()
            var sawWhisper = false
            fun visit(c: org.gradle.api.artifacts.result.ResolvedComponentResult) {
                val mv = c.moduleVersion ?: return
                if (!seen.add("${c.id}")) return
                val id = c.id
                if (mv.group == "com.donfuldauer") {
                    val included = id is org.gradle.api.artifacts.component.ProjectComponentIdentifier &&
                        id.build.buildPath != ":"
                    if (fromCheckout) {
                        check(included) { "kggml.sdk=checkout: expected the Kggml checkout's projects, got $id" }
                    } else {
                        check(id is org.gradle.api.artifacts.component.ModuleComponentIdentifier) {
                            "kggml.sdk=central: whisper-only-minimal:androidApp must use Maven Central Kggml " +
                                "dependencies, not $id"
                        }
                    }
                }
                if (mv.group == "com.donfuldauer" && mv.name == "kggml-whisper") {
                    check(fromCheckout || mv.version == expectedWhisperVersion) {
                        "Expected com.donfuldauer:kggml-whisper:$expectedWhisperVersion, got ${mv.version}"
                    }
                    sawWhisper = true
                }
                c.dependencies.filterIsInstance<org.gradle.api.artifacts.result.ResolvedDependencyResult>()
                    .forEach { visit(it.selected) }
            }
            visit(root.get())
            val offenders = seen.filter { id -> forbidden.any { id.contains(it) } }
            check(offenders.isEmpty()) { "whisper-only-minimal:androidApp must not depend on $forbidden: $offenders" }
            check(sawWhisper) { "whisper-only-minimal:androidApp did not resolve com.donfuldauer:kggml-whisper" }
        }
        val source = if (fromCheckout) "the Kggml checkout" else "Maven Central $expectedWhisperVersion"
        logger.lifecycle(
            "whisper-only-minimal:androidApp dependency audit OK ($source, no llama / diffusion / GPU add-on modules)",
        )
    }
}
tasks.named("check") { dependsOn(verifyMinimalDependencies) }
