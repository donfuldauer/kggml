// Root build: plugins are declared here (not applied) so that every module and the
// `build-logic` convention plugins share a single classloader / version of each plugin.
plugins {
    alias(libs.plugins.kotlin.multiplatform) apply false
    alias(libs.plugins.android.kotlin.multiplatform.library) apply false
    // Code coverage of every JVM test task (commonTest + jvmTest / desktopTest, integration tests), merged here.
    alias(libs.plugins.kover)
    // Formatting (ktlint through Spotless) and static analysis (Detekt), issue #141. Both run as part of `check`.
    alias(libs.plugins.spotless)
    alias(libs.plugins.detekt) apply false
    // API reference (issue #153): the library modules apply Dokka through `kggml.publishing`; the root aggregates them.
    alias(libs.plugins.dokka)
    // Dependency hygiene (issue #204): `./gradlew buildHealth`.
    alias(libs.plugins.dependency.analysis)
    // SBOM of every published module (issue #204).
    alias(libs.plugins.cyclonedx) apply false
}

// ---------------------------------------------------------------------------------------------------------
// API reference (Dokka, issue #153). `./gradlew dokkaGenerate` renders the KDoc of every published library module into
// one site at build/dokka/html (each module's own site: <module>/build/dokka/html, also packed into its -javadoc.jar).
// .github/workflows/api-docs.yml publishes the aggregated site to GitHub Pages; the release dry-run builds it on PRs.
//
// Versions: the site shows the version it documents (VERSION_NAME) next to its name, and Dokka's versioning plugin adds a
// version dropdown once older releases are passed in with -Pkggml.dokkaOlderVersionsDir=<dir>: one subdirectory per
// release holding that release's site (the kggml-api-docs-<version>.zip asset of its GitHub release). The site's root
// stays the version built, so the dropdown defaults to it; older releases go under older/<version>/.
// ---------------------------------------------------------------------------------------------------------
val documentedProjects = listOf(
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
val dokkaVersion: String = providers.gradleProperty("VERSION_NAME").get()
val dokkaOlderVersionsDir: Provider<Directory> =
    providers.gradleProperty("kggml.dokkaOlderVersionsDir").map { layout.projectDirectory.dir(it) }
dokka {
    moduleName.set("Kggml")
    moduleVersion.set(dokkaVersion)
    dokkaPublications.html {
        includes.from("docs/api/Kggml.md")
    }
    // Kggml branding: logo (follows Dokka's light / dark theme), accent colour, favicons, link previews, footer and a
    // header link to the repository. The module sites get the same from KggmlPublishingPlugin (DOKKA_BRANDING_*).
    pluginsConfiguration.html {
        customAssets.from(
            "docs/assets/logo/kggml-icon-light.svg",
            "docs/assets/logo/kggml-icon-dark.svg",
            "docs/api/images/logo-icon.svg",
            "docs/api/images/favicon-32.png",
            "docs/api/images/apple-touch-icon.png",
            "docs/api/images/kggml-social.png",
        )
        customStyleSheets.from("docs/api/styles/logo-styles.css")
        templatesDir.set(layout.projectDirectory.dir("docs/api/templates"))
        homepageLink.set(providers.gradleProperty("POM_URL"))
        footerMessage.set(
            providers.fileContents(layout.projectDirectory.file("docs/api/footer.html")).asText.map(String::trim),
        )
    }
    pluginsConfiguration.versioning {
        version.set(dokkaVersion)
        olderVersionsDir.set(dokkaOlderVersionsDir)
    }
}
dependencies {
    documentedProjects.forEach { dokka(project(it)) }
    dokkaHtmlPlugin(libs.dokka.versioning.plugin)
    constraints {
        dokkaHtmlPlugin(libs.plexus.utils) {
            because("the versioning plugin's maven-artifact brings plexus-utils 3.3.0 (GHSA-6fmv-xxpf-w3cw, fixed in 3.6.1)")
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Coverage (Kover). `./gradlew koverHtmlReport koverXmlReport koverLog` measures the JVM test tasks of every
// module below (commonTest + jvmTest, integration tests; with the host native builds present, the JNI paths too) and
// merges them into build/reports/kover. Android-only (androidUnitTest / connected) and iOS code is exercised by
// its own test tasks but not instrumented by Kover. Per-module reports: `./gradlew :<module>:koverHtmlReport`.
// ---------------------------------------------------------------------------------------------------------
val coveredProjects = listOf(
    ":kggml-core-api",
    ":kggml-runtime",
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
    ":integration-tests",
)
subprojects {
    if (path in coveredProjects) pluginManager.apply("org.jetbrains.kotlinx.kover")
}
dependencies {
    coveredProjects.forEach { kover(project(it)) }
}

// `iosSimulatorArm64Test` boots Kotlin's default simulator device by name, which may not exist in a given Xcode.
// CI (and developers) can pin one by UDID or name: -Pkggml.iosSimulatorDevice=<udid|name>.
val iosSimulatorDevice: Provider<String> = providers.gradleProperty("kggml.iosSimulatorDevice")
// A hung simulator test must fail fast with the test's name in the log, not burn the CI job's whole
// timeout silently (PR #46: :kggml-llama:iosSimulatorArm64Test hung for 2.5 h with no output).
// Override per run with -Pkggml.iosTestTimeoutMinutes=<n>.
val iosTestTimeoutMinutes: Provider<Long> =
    providers.gradleProperty("kggml.iosTestTimeoutMinutes").map { it.toLong() }.orElse(20L)

// Every JVM test process gets its own java.io.tmpdir (build/tmp/<task>): Gradle runs test tasks of different modules in
// parallel, and tests that assert "no temporary files left behind" (e.g. JvmNativeWhisperStreamTest) must not see the
// files another module's tests are creating at the same moment in the shared system temp directory.
subprojects {
    tasks.withType<Test>().configureEach {
        val javaTmpDir = temporaryDir.resolve("java-tmp")
        doFirst {
            javaTmpDir.mkdirs()
            systemProperty("java.io.tmpdir", javaTmpDir.absolutePath)
        }
    }
}
subprojects {
    tasks.withType<org.jetbrains.kotlin.gradle.targets.native.tasks.KotlinNativeSimulatorTest>().configureEach {
        if (iosSimulatorDevice.isPresent) device.set(iosSimulatorDevice)
        timeout.set(iosTestTimeoutMinutes.map { java.time.Duration.ofMinutes(it) })
        testLogging {
            events("started", "passed", "skipped", "failed")
            exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
        }
    }
}
// The same cap and per-test logging for the Kotlin/Native host tests (macosArm64Test, issue #93). They share the
// per-user temporary directory (NSTemporaryDirectory() does not follow TMPDIR there), so the engines' Apple tests keep
// their fixtures in subdirectories of their own (AppleNative*Test).
subprojects {
    tasks.withType<org.jetbrains.kotlin.gradle.targets.native.tasks.KotlinNativeHostTest>().configureEach {
        timeout.set(iosTestTimeoutMinutes.map { java.time.Duration.ofMinutes(it) })
        testLogging {
            events("started", "passed", "skipped", "failed")
            exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Lint (issue #141). `./gradlew spotlessApply` formats every Kotlin source and Gradle Kotlin script with ktlint
// (rules: .editorconfig); `spotlessCheck` fails on any unformatted file. Detekt checks the main source sets of the
// published SDK modules with config/detekt/detekt.yml on top of its default rules; findings that predate #141 live
// in each module's detekt-baseline.xml (regenerate with `./gradlew detektBaseline` only to drop fixed entries, never to
// accept a new finding). Both are wired into `check`, so the Linux CI job's `./gradlew check` enforces them;
// scripts/ci/lint.sh runs just these two (ci-local.sh step `lint`).
// Since issue #204 Detekt covers every source set (tests included), the unpublished modules, and the JVM main
// compilation with type resolution (detektMainJvm); the standalone sample builds (samples/) run their own Spotless and
// Detekt (with the Compose rules in kggml-showcase).
// ---------------------------------------------------------------------------------------------------------
val ktlintVersion: String = libs.versions.ktlint.get()
val lintedProjects = coveredProjects + listOf(
    ":kggml-bom",
    ":kggml-runtime-vulkan",
    ":kggml-runtime-opencl",
    ":kggml-test-support",
    ":kggml-benchmark",
    ":kggml-benchmark-app",
    ":benchmarks",
    ":architecture-tests",
    ":docs-snippets",
)
val detektedProjects = listOf(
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
    ":kggml-test-support",
    ":kggml-benchmark",
    ":kggml-benchmark-app",
    ":benchmarks",
    ":integration-tests",
    ":architecture-tests",
    ":docs-snippets",
)

spotless {
    // The root scripts and the `build-logic` included build (which has no `check` of its own in this build).
    kotlin {
        target("build-logic/**/src/**/*.kt")
        targetExclude("**/build/**")
        ktlint(ktlintVersion)
    }
    kotlinGradle {
        target("*.gradle.kts", "build-logic/**/*.gradle.kts", "scripts/gradle/*.gradle.kts")
        targetExclude("**/build/**")
        ktlint(ktlintVersion)
    }
}

subprojects {
    if (path in lintedProjects) {
        pluginManager.apply("com.diffplug.spotless")
        extensions.configure<com.diffplug.gradle.spotless.SpotlessExtension> {
            kotlin {
                target("src/**/*.kt")
                ktlint(ktlintVersion)
            }
            kotlinGradle {
                target("*.gradle.kts")
                ktlint(ktlintVersion)
            }
        }
    }
    if (path in detektedProjects) {
        pluginManager.apply("dev.detekt")
        extensions.configure<dev.detekt.gradle.extensions.DetektExtension> {
            buildUponDefaultConfig.set(true)
            config.setFrom(rootProject.file("config/detekt/detekt.yml"))
            baseline.set(file("detekt-baseline.xml"))
            // Every source set, production and test (issue #204): commonMain, jvmMain, ..., commonTest, jvmTest, ...
            // Detekt's default config already relaxes the test-only rules (MagicNumber, ...) for *Test source sets.
            source.setFrom(
                file("src").listFiles { dir -> dir.isDirectory }.orEmpty().map { it.resolve("kotlin") },
            )
        }
        // Type-resolved Detekt on the JVM main compilation (issue #204): the rules that need types
        // (IgnoredReturnValue, UnsafeCallOnNullableType, InjectDispatcher, RedundantSuspendModifier, ...) only run
        // here. Findings that predate #204 are in detekt-baseline-main.xml (same rules as detekt-baseline.xml).
        tasks.named("check") { dependsOn(tasks.matching { it.name == "detektMainJvm" }) }
        // Detekt's IntelliJ core needs idea.config.path set in the daemon before it starts, or ktlint (Spotless, same JVM)
        // can leave it unset (gradle.properties, issue #486): fail at once instead of crashing now and then.
        tasks.withType<dev.detekt.gradle.Detekt>().configureEach {
            doFirst {
                check(System.getProperty("idea.config.path") != null) {
                    "systemProp.idea.config.path is missing from this build's gradle.properties (issue #486)"
                }
            }
        }
    }
}

// Build-tool guava floor (issue #356, Dependabot alert 65: guava < 33.7.2 uncontrolled allocation on deserialization).
// AGP 9.5.3's Android Lint (androidLintTool) still resolves guava 33.4.0-jre; Detekt's tool classpath is covered as well
// so a Detekt update cannot bring an older guava back. These tools only read Kggml's own sources and nothing the SDK
// ships contains them, but the alert is raised on the dependency graph. Remove this block once the pinned AGP depends
// on guava >= 33.7.2 itself.
allprojects {
    configurations.matching { it.name == "androidLintTool" || it.name == "detekt" }.configureEach {
        dependencyConstraints.add(
            project.dependencies.constraints.create("com.google.guava:guava") {
                version { require("33.7.2-jre") }
                because("Dependabot alert 65 (issue #356): guava < 33.7.2 in the build tools")
            },
        )
    }

    // Detekt's Kotlin analysis API pulls in org.lz4:lz4-java:1.7.1. GHSA-mcr4-qmvw-px4g has no fix under
    // the original coordinates. Remove this substitution once Detekt stops resolving the old module.
    configurations.matching { it.name == "detekt" }.configureEach {
        val lz4 = libs.lz4.java.get()
        resolutionStrategy.dependencySubstitution {
            substitute(module("org.lz4:lz4-java"))
                .using(module("${lz4.module}:${lz4.version}"))
                .because("Use the maintained LZ4 Java implementation on the Detekt classpath")
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Dependency hygiene (issue #204): the Dependency Analysis Gradle Plugin reports unused dependencies, `implementation`
// dependencies that should be `api` (and the reverse) and used-but-undeclared transitives, all of which would leak into
// the published POMs / Gradle module metadata. `./gradlew buildHealth` fails on any of them (scripts/ci/lint.sh, CI).
// ---------------------------------------------------------------------------------------------------------
// Scope (KMP support, DAGP 3.21): the plugin analyses the JVM and Android variants (bytecode); Kotlin/Native (iOS,
// macOS) klibs are not analysed, so the iOS-only source sets rely on the klib ABI dumps (check-kotlin-abi.sh) instead.
// Only the published modules' main source sets are checked, which is what reaches the POMs: KMP test source sets
// (commonTest -> kotlin-test-junit capability, androidDeviceTest's runner wiring) are reported inconsistently by the
// plugin today, and the unpublished modules publish nothing. :kggml-runtime stays `api` in the engines and GPU add-ons
// on purpose (see KggmlKmpEnginePlugin), so that one advice is excluded.
val dependencyAnalysedProjects = listOf(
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
subprojects {
    if (path in dependencyAnalysedProjects) pluginManager.apply("com.autonomousapps.dependency-analysis")
}
dependencyAnalysis {
    issues {
        all {
            onAny { severity("fail") }
            ignoreSourceSet(
                "commonTest", "jvmTest", "androidHostTest", "androidDeviceTest", "appleTest", "iosTest", "iosSimulatorArm64Test",
                "macosTest", "macosArm64Test",
                "nativeTest", "test", "androidTest", "androidUnitTest",
            )
            onIncorrectConfiguration { exclude(":kggml-runtime") }
            // Test-classpath advice that ignoreSourceSet does not catch for KMP test source sets (DAGP 3.21): kotlin-test
            // resolves to its JUnit capability per platform, androidx.test:monitor comes with the runner, and
            // :kggml-test-support *is* declared in the engines' commonTest (KggmlKmpEnginePlugin), and :kggml-llama-multimodal
            // and :kggml-llama-agent in :kggml-llama's (its vision and reasoning tests install the add-ons, #450, #407).
            onUsedTransitiveDependencies {
                exclude(
                    "org.jetbrains.kotlin:kotlin-test-junit",
                    "androidx.test:monitor",
                    ":kggml-test-support",
                    ":kggml-llama-multimodal",
                    ":kggml-llama-agent",
                )
            }
        }
        // :kggml-audio uses only the @ExperimentalKggmlApi marker from :kggml-core-api, which the plugin sees as an
        // implementation detail; it stays `api` so a consumer of kggml-audio alone can write @OptIn(ExperimentalKggmlApi::class).
        project(":kggml-audio") {
            onIncorrectConfiguration { exclude(":kggml-core-api") }
        }
        // :kggml-llama-multimodal declares :kggml-core-api as `api` (SpeechSynthesizer is an InferenceEngine, #414); the
        // plugin still reports the `implementation` that kggml.kmp.engine-addon declares for every add-on.
        project(":kggml-llama-multimodal") {
            onIncorrectConfiguration { exclude(":kggml-core-api") }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// SBOM (issue #204): a CycloneDX bill of materials per published module (`./gradlew cyclonedxDirectBom` ->
// <module>/build/reports/cyclonedx-direct/bom.json) from the runtime classpaths of the published JVM and Android
// variants (the Kotlin/Native klibs depend only on the Kotlin and coroutines libraries already listed there).
// scripts/ci/sbom.py adds the module's pinned native submodules (ggml, whisper.cpp, ...) as components and validates
// it; stage-release.sh writes build/kggml-sbom/<artifact>-<version>.cdx.json, which release.yml attaches to the
// GitHub release.
// ---------------------------------------------------------------------------------------------------------
subprojects {
    if (path in dependencyAnalysedProjects) {
        pluginManager.apply("org.cyclonedx.bom")
        tasks.withType<org.cyclonedx.gradle.CyclonedxDirectTask>().configureEach {
            includeConfigs.set(listOf("jvmRuntimeClasspath", "androidRuntimeClasspath"))
            projectType.set(org.cyclonedx.model.Component.Type.LIBRARY)
            // Reproducible output: no random serial number, no build-environment details.
            includeBomSerialNumber.set(false)
            includeBuildSystem.set(false)
        }
    }
}
