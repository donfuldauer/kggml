import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Architecture tests (issue #204). Never published and not part of kggml-bom: Konsist parses the repository's Kotlin
// sources (it does not depend on the modules it checks) and asserts the AGENTS.md rules that were only checked in
// review: each module's code lives under its root package (section 1), :kggml-core-api has no native code, the
// engines are AutoCloseable classes rather than singletons (rule 3), every InferenceException lives in core, and no
// code launches work in GlobalScope.
plugins {
    alias(libs.plugins.kotlin.multiplatform)
}

val jvmTargetVersion: String = libs.versions.jvmTarget.get()

kotlin {
    jvm {
        compilerOptions { jvmTarget.set(JvmTarget.fromTarget(jvmTargetVersion)) }
    }

    compilerOptions {
        allWarningsAsErrors.set(providers.gradleProperty("kggml.werror").map(String::toBoolean).orElse(false))
    }

    sourceSets {
        jvmTest {
            dependencies {
                implementation(libs.konsist)
                implementation(libs.kotlin.test)
            }
        }
    }
}

tasks.named<Test>("jvmTest") {
    useJUnitPlatform()
    // Konsist resolves the project from the working directory; the sources it reads are this task's inputs, so a
    // Kotlin change anywhere reruns the rules.
    workingDir = rootProject.projectDir
    inputs.files(
        rootProject.fileTree(rootProject.projectDir) {
            include("**/*.kt", "**/*.kts")
            exclude("**/build/**", "**/.gradle/**", "**/third_party/**")
        },
    ).withPropertyName("kotlinSources").withPathSensitivity(PathSensitivity.RELATIVE)
}
