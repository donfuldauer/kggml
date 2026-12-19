package com.donfuldauer.kggml.architecture

import com.lemonappdev.konsist.api.Konsist
import com.lemonappdev.konsist.api.verify.assertFalse
import com.lemonappdev.konsist.api.verify.assertTrue
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue as kotlinAssertTrue

/**
 * The `AGENTS.md` architecture rules that were only checked in review, as tests over the repository's Kotlin sources
 * (issue #204). Konsist parses the sources; nothing here depends on the modules it checks.
 */
class ArchitectureTest {
    /** Every Kotlin module and its root package (`AGENTS.md` section 1). */
    private val rootPackages = mapOf(
        "kggml-core-api" to "com.donfuldauer.kggml.core",
        "kggml-runtime" to "com.donfuldauer.kggml.runtime",
        "kggml-runtime-vulkan" to "com.donfuldauer.kggml.runtime.vulkan",
        "kggml-runtime-opencl" to "com.donfuldauer.kggml.runtime.opencl",
        "kggml-whisper" to "com.donfuldauer.kggml.whisper",
        "kggml-llama" to "com.donfuldauer.kggml.llama",
        "kggml-llama-multimodal" to "com.donfuldauer.kggml.llama.multimodal",
        "kggml-llama-agent" to "com.donfuldauer.kggml.llama.agent",
        "kggml-diffusion" to "com.donfuldauer.kggml.diffusion",
        "kggml-diffusion-tokenizer-t5" to "com.donfuldauer.kggml.diffusion.tokenizer.t5",
        "kggml-diffusion-tokenizer-umt5" to "com.donfuldauer.kggml.diffusion.tokenizer.umt5",
        "kggml-diffusion-tokenizer-qwen" to "com.donfuldauer.kggml.diffusion.tokenizer.qwen",
        "kggml-diffusion-tokenizer-mistral" to "com.donfuldauer.kggml.diffusion.tokenizer.mistral",
        "kggml-upscaler" to "com.donfuldauer.kggml.upscaler",
        "kggml-transcribe" to "com.donfuldauer.kggml.transcribe",
        "kggml-transcribe-fastconformer" to "com.donfuldauer.kggml.transcribe.fastconformer",
        "kggml-model-manager" to "com.donfuldauer.kggml.models",
        "kggml-audio" to "com.donfuldauer.kggml.audio",
        "kggml-test-support" to "com.donfuldauer.kggml.testing",
        "kggml-benchmark" to "com.donfuldauer.kggml.benchmark",
        "kggml-benchmark-app" to "com.donfuldauer.kggml.benchmark.app",
        "benchmarks" to "com.donfuldauer.kggml.benchmarks",
        "integration-tests" to "com.donfuldauer.kggml.integration",
        "architecture-tests" to "com.donfuldauer.kggml.architecture",
        "docs-snippets" to "com.donfuldauer.kggml.docs",
        "samples/kggml-showcase" to "com.donfuldauer.kggml.samples.showcase",
        "samples/kggml-showcase/androidApp" to "com.donfuldauer.kggml.samples.showcase",
        "samples/whisper-only-minimal" to "com.donfuldauer.kggml.samples.whisper",
        "samples/whisper-only-minimal/androidApp" to "com.donfuldauer.kggml.samples.whisper",
    )

    private fun sources(module: String) = Konsist.scopeFromDirectory("$module/src")

    @Test
    fun everyModuleIsListed() {
        // A new Kotlin module must get a root package here (and in the AGENTS.md table).
        val modules = File(".").walkTopDown()
            .onEnter { it.name !in setOf("build", ".gradle", "third_party", "node_modules", ".git") }
            .filter { it.isDirectory && File(it, "src").isDirectory && File(it, "build.gradle.kts").isFile }
            .map { it.relativeTo(File(".")).invariantSeparatorsPath }
            .filter { it != "build-logic/convention" && it != "" }
            .toSet()
        assertEquals(rootPackages.keys, modules, "modules with Kotlin sources vs. the root-package table")
    }

    @Test
    fun moduleSourcesLiveUnderTheModuleRootPackage() {
        rootPackages.forEach { (module, root) ->
            val files = sources(module).files
            kotlinAssertTrue(files.isNotEmpty(), "$module has no Kotlin sources")
            files.assertTrue(additionalMessage = "$module code must live under $root") {
                it.packagee?.name.let { name -> name == root || name?.startsWith("$root.") == true }
            }
        }
    }

    @Test
    fun coreApiHasNoNativeCode() {
        sources("kggml-core-api").functions(includeNested = true, includeLocal = true)
            .assertFalse(additionalMessage = ":kggml-core-api must stay pure Kotlin") { it.hasExternalModifier }
    }

    @Test
    fun enginesAreAutoCloseableClassesNotSingletons() {
        val engines = listOf("WhisperEngine", "LlamaEngine", "DiffusionEngine", "ImageUpscaler", "TranscribeEngine")
        val scope = Konsist.scopeFromProduction()
        val classes = scope.classes().filter { it.name in engines }
        assertEquals(engines.toSet(), classes.map { it.name }.toSet(), "every engine is a class")
        classes.assertTrue(additionalMessage = "engines implement InferenceEngine (AutoCloseable)") {
            it.hasParentWithName("InferenceEngine", indirectParents = true)
        }
        scope.objects().assertFalse(additionalMessage = "no engine singletons (AGENTS.md rule 3)") {
            it.name.endsWith("Engine") || it.name.endsWith("Upscaler")
        }
    }

    @Test
    fun inferenceExceptionsLiveInCore() {
        // Transitive subclasses of InferenceException, resolved by declared parent names (Konsist parses, it does
        // not type-check, so the hierarchy is walked explicitly).
        val classes = Konsist.scopeFromProduction().classes()
        val hierarchy = mutableSetOf("InferenceException")
        do {
            val before = hierarchy.size
            classes.filter { c -> c.parents().any { it.name in hierarchy } }.forEach { hierarchy += it.name }
        } while (hierarchy.size != before)
        val subclasses = classes.filter { it.name in hierarchy && it.name != "InferenceException" }
        kotlinAssertTrue(subclasses.isNotEmpty(), "no InferenceException subclasses found")
        subclasses.assertTrue(additionalMessage = "InferenceException subclasses belong to :kggml-core-api") {
            it.resideInPackage("com.donfuldauer.kggml.core..")
        }
    }

    @Test
    fun noGlobalScope() {
        // This file names GlobalScope to look for it. Paths use the host's separator (backslashes on Windows).
        val files =
            Konsist.scopeFromProject().files.filterNot {
                it.path.replace('\\', '/').contains("/architecture-tests/")
            }
        files.assertFalse(additionalMessage = "launch work in a scoped CoroutineScope") {
            it.hasImport { import -> import.name == "kotlinx.coroutines.GlobalScope" } ||
                it.text.contains("GlobalScope.")
        }
    }
}
