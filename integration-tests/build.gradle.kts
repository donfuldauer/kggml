import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Cross-engine integration tests (issue #20). Never published and not part of kggml-bom: it only hosts tests that
// load several engine modules into ONE process, which no single engine module can do on its own.
//
//   -Pkggml.requireNative=true  FAIL (instead of skip) when the host native builds are missing.
//   -Pkggml.werror=true         Kotlin warnings are errors (issue #140; CI and scripts/ci-local.sh pass it).
//
// The host builds are produced by kggml-{runtime,whisper,llama,diffusion,transcribe}/native/scripts/build-host.sh (CI
// runs them as explicit steps before Gradle).
plugins {
    alias(libs.plugins.kotlin.multiplatform)
}

val jvmTargetVersion: String = libs.versions.jvmTarget.get()
val requireNative = providers.gradleProperty("kggml.requireNative").map(String::toBoolean).getOrElse(false)

// The engines' synthetic model fixtures are `internal` test sources of their modules. They are compiled into this
// module verbatim (same files, same packages) so the coexistence test drives the exact models whose bytes the
// native CTest suites pin by SHA-256, without publishing test fixtures.
val fixtureSources: List<File> = listOf(
    "kggml-whisper/src/commonTest/kotlin/com/donfuldauer/kggml/whisper/TinyWhisperModel.kt",
    "kggml-llama/src/commonTest/kotlin/com/donfuldauer/kggml/llama/TinyLlamaModel.kt",
    "kggml-transcribe/src/commonTest/kotlin/com/donfuldauer/kggml/transcribe/TinyMoonshineModel.kt",
).map { rootProject.layout.projectDirectory.file(it).asFile }
val fixtureDir = layout.buildDirectory.dir("generated/engine-fixtures/kotlin")
val syncEngineFixtures = tasks.register<Sync>("syncEngineFixtures") {
    description =
        "Copies the engines' synthetic model fixtures (TinyWhisperModel, TinyLlamaModel, TinyMoonshineModel) into this module's tests."
    from(fixtureSources)
    into(fixtureDir)
}

kotlin {
    jvm {
        compilerOptions { jvmTarget.set(JvmTarget.fromTarget(jvmTargetVersion)) }
    }

    compilerOptions {
        allWarningsAsErrors.set(providers.gradleProperty("kggml.werror").map(String::toBoolean).orElse(false))
    }

    sourceSets {
        // Issue #293: these are tests of experimental API too (vision, sessions, GPU backends); no @OptIn noise.
        all { languageSettings.optIn("com.donfuldauer.kggml.core.ExperimentalKggmlApi") }
        jvmTest {
            kotlin.srcDir(syncEngineFixtures)
            dependencies {
                implementation(project(":kggml-core-api"))
                implementation(project(":kggml-runtime"))
                implementation(project(":kggml-whisper"))
                implementation(project(":kggml-llama"))
                implementation(project(":kggml-diffusion"))
                implementation(project(":kggml-transcribe"))
                implementation(project(":kggml-audio"))
                implementation(libs.kotlin.test)
                implementation(libs.kotlinx.coroutines.core)
            }
        }
    }
}

// Host runtime / engines built by build-host.sh: shared libraries land in
// build/native(-whisper|-llama|-diffusion|-transcribe)/lib, except Windows DLLs (bin).
val hostLibSubdir: String = if (System.getProperty("os.name").lowercase().startsWith("windows")) "bin" else "lib"
val rootBuild = rootProject.layout.projectDirectory.dir("build")
val hostLibDirs: Map<String, Pair<File, String>> = mapOf(
    "kggml.native.path" to (rootBuild.dir("native/$hostLibSubdir").asFile to "kggml_runtime_jni"),
    "kggml.whisper.native.path" to (rootBuild.dir("native-whisper/$hostLibSubdir").asFile to "kggml_whisper_jni"),
    "kggml.llama.native.path" to (rootBuild.dir("native-llama/$hostLibSubdir").asFile to "kggml_llama_jni"),
    "kggml.diffusion.native.path" to (rootBuild.dir("native-diffusion/$hostLibSubdir").asFile to "kggml_diffusion_jni"),
    "kggml.transcribe.native.path" to (rootBuild.dir("native-transcribe/$hostLibSubdir").asFile to "kggml_transcribe_jni"),
)

tasks.named<Test>("jvmTest") {
    useJUnitPlatform()
    // Like the engine modules: build the host natives first when they are required (CI excludes these with -x
    // because it builds them in explicit steps). The libraries are inputs, so a native-only rebuild reruns the tests.
    if (requireNative) {
        dependsOn(
            ":kggml-runtime:buildNativeHost",
            ":kggml-whisper:buildNativeHost",
            ":kggml-llama:buildNativeHost",
            ":kggml-diffusion:buildNativeHost",
            ":kggml-transcribe:buildNativeHost",
        )
    }
    hostLibDirs.values.forEach { (dir, _) -> inputs.files(fileTree(dir)).withPropertyName("nativeLibs-${dir.parentFile.name}").optional() }
    // CheckJNI on every JNI call of the tests; a CheckJNI warning fails the task (issue #204). Same as build-logic's
    // Test.enableCheckJni() (CheckJni.kt), which this project, applying no Kggml convention plugin, cannot see.
    jvmArgs("-Xcheck:jni")
    val checkJniReports = reports.junitXml.outputLocation
    doLast("failOnCheckJniWarnings") {
        val markers = listOf("WARNING in native method", "FATAL ERROR in native method")
        val findings = checkJniReports.get().asFile.walkTopDown()
            .filter { it.isFile && it.extension == "xml" }
            .flatMap { report ->
                report.readLines().filter { line -> markers.any { it in line } }.map { "${report.name}: ${it.trim()}" }
            }
            .toList()
        if (findings.isNotEmpty()) {
            throw GradleException("CheckJNI (-Xcheck:jni) reported JNI misuse:\n" + findings.joinToString("\n"))
        }
    }
    // One test JVM loads every engine: one process == the one shared ggml runtime under test.
    maxParallelForks = 1
    // EngineCoexistenceTest finds native leaks by the growth of the resident set, so nothing else may grow it (#555):
    // the Java heap has its full size from the start, and glibc (these variables do nothing on other hosts) uses one
    // arena instead of one per thread and returns the engines' large compute buffers to the system when they are freed.
    minHeapSize = "512m"
    maxHeapSize = "512m"
    jvmArgs("-XX:+AlwaysPreTouch")
    environment("MALLOC_ARENA_MAX", "1")
    environment("MALLOC_MMAP_THRESHOLD_", "131072")
    environment("MALLOC_TRIM_THRESHOLD_", "131072")
    systemProperty("kggml.test.requireNative", requireNative.toString())
    inputs.property("kggml.requireNative", requireNative)
    testLogging {
        events("passed", "skipped", "failed")
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
    // Task-local copy: the doFirst must not capture the script object (configuration cache).
    val libDirs = hostLibDirs
    doFirst {
        // Only when every host build tree holds its JNI bridge; otherwise the tests skip (or fail when required).
        if (libDirs.values.all { (dir, jni) -> dir.resolve(System.mapLibraryName(jni)).isFile }) {
            libDirs.forEach { (property, entry) -> systemProperty(property, entry.first.absolutePath) }
        }
    }
}
