package com.donfuldauer.kggml.architecture

import com.lemonappdev.konsist.api.KoModifier
import com.lemonappdev.konsist.api.Konsist
import com.lemonappdev.konsist.api.container.KoScope
import com.lemonappdev.konsist.api.declaration.KoAnnotationDeclaration
import com.lemonappdev.konsist.api.declaration.KoConstructorDeclaration
import com.lemonappdev.konsist.api.declaration.KoFileDeclaration
import com.lemonappdev.konsist.api.declaration.KoPropertyDeclaration
import com.lemonappdev.konsist.api.declaration.combined.KoClassAndInterfaceAndObjectDeclaration
import com.lemonappdev.konsist.api.provider.KoAnnotationProvider
import com.lemonappdev.konsist.api.provider.KoContainingDeclarationProvider
import com.lemonappdev.konsist.api.provider.KoLocationProvider
import com.lemonappdev.konsist.api.provider.KoNameProvider
import com.lemonappdev.konsist.api.provider.KoParentProvider
import com.lemonappdev.konsist.api.provider.modifier.KoModifierProvider
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The `@ExperimentalKggmlApi` rules of issue #293 over the main source sets of the published modules. The library
 * builds opt in to the marker module-wide, which also turns off the compiler's own checks (an override keeps the
 * requirement, ...), so these rules restore them. Konsist parses without resolving types: supertypes, overrides and
 * type references are matched by name. Each rule also runs over a fixture in `src/jvmTest/resources` (parsed, never
 * compiled) and must report exactly the violations planted there.
 */
class ExperimentalApiTest {
    /** The published modules whose main source sets (`src/<name>Main`) make up the public API. */
    private val publishedModules = listOf(
        "kggml-core-api",
        "kggml-runtime",
        "kggml-runtime-vulkan",
        "kggml-runtime-opencl",
        "kggml-whisper",
        "kggml-llama",
        "kggml-llama-multimodal",
        "kggml-llama-agent",
        "kggml-diffusion-tokenizer-t5",
        "kggml-diffusion-tokenizer-umt5",
        "kggml-diffusion-tokenizer-qwen",
        "kggml-diffusion-tokenizer-mistral",
        "kggml-diffusion",
        "kggml-upscaler",
        "kggml-transcribe",
        "kggml-transcribe-fastconformer",
        "kggml-model-manager",
        "kggml-audio",
    )

    private val library: KoScope by lazy {
        val mainDirs = publishedModules.flatMap { module ->
            File(module, "src").listFiles().orEmpty()
                .filter { it.isDirectory && it.name.endsWith("Main") }
                .map { it.invariantSeparatorsPath }
        }
        Konsist.scopeFromDirectories(mainDirs.sorted())
    }

    private fun fixture(name: String) =
        Konsist.scopeFromFile("architecture-tests/src/jvmTest/resources/experimental-api-fixtures/$name.kt")

    @Test
    fun onlyTwoOptInMarkersExist() {
        val result = ExperimentalApiRules.onlyTwoOptInMarkers(library)
        assertNoViolations(result)
        assertEquals(ExperimentalApiRules.allowedMarkers, result.checked.toSet(), "the markers found")
        assertEquals(setOf("ExperimentalWhisperApi"), names(ExperimentalApiRules.onlyTwoOptInMarkers(fixture("OptInMarkers"))))
    }

    @Test
    fun libraryMainCodeHasNoExplicitOptIn() {
        assertNoViolations(ExperimentalApiRules.noExplicitOptIn(library))
        val fixture = ExperimentalApiRules.noExplicitOptIn(fixture("ExplicitOptIn"))
        assertEquals(setOf("ExplicitOptIn.kt", "usesExperimental", "Holder.usesInternal"), names(fixture))
    }

    @Test
    fun overridesKeepTheRequirement() {
        val result = ExperimentalApiRules.overridesKeepTheRequirement(library)
        assertNoViolations(result)
        val engines = setOf("WhisperEngine", "LlamaEngine", "DiffusionEngine", "ImageUpscaler", "TranscribeEngine")
        assertTrue(
            engines.map { "$it.backendFallbackReason" }.all { it in result.checked },
            "the engines' backendFallbackReason overrides were checked: ${result.checked}",
        )
        val fixture = ExperimentalApiRules.overridesKeepTheRequirement(fixture("Overrides"))
        assertEquals(setOf("UnmarkedEngine.reason", "UnmarkedEngine.snapshot", "UnmarkedSession.save"), names(fixture))
        assertEquals(5, fixture.checked.size, "marked overrides in the fixture: ${fixture.checked}")
    }

    @Test
    fun experimentalAndInternalAreExclusive() {
        val result = ExperimentalApiRules.experimentalAndInternalAreExclusive(library)
        assertNoViolations(result)
        assertTrue("ComputeBackend.GPU_VULKAN" in result.checked, "experimental declarations found: ${result.checked}")
        val fixture = ExperimentalApiRules.experimentalAndInternalAreExclusive(fixture("ExperimentalAndInternal"))
        assertEquals(setOf("both", "Holder.flag"), names(fixture))
    }

    @Test
    fun signaturesNamingExperimentalClassesAreExperimental() {
        val result = ExperimentalApiRules.signaturesStayMarked(library)
        assertNoViolations(result)
        listOf("LlamaEngine.generate", "LlamaEngine.generateText", "DiffusionEngine", "DiffusionEngine.model").forEach {
            assertTrue(it in result.checked, "$it names an experimental class: ${result.checked}")
        }
        val fixture = ExperimentalApiRules.signaturesStayMarked(fixture("Signatures"))
        assertEquals(
            setOf(
                "unmarkedParameter",
                "unmarkedReceiver",
                "unmarkedReturn",
                "Options.<init>",
                "Options.image",
                "Engine.last",
            ),
            names(fixture),
        )
    }

    @Test
    fun optionObjectsAreComplete() {
        val result = ExperimentalApiRules.optionObjectsAreComplete(library)
        assertNoViolations(result)
        // #298's option objects and the stable classes holding them.
        listOf("GenerationOptions.sampler", "TokenEvent.Token.logprobs").forEach {
            assertTrue(it in result.checked, "$it holds an option object: ${result.checked}")
        }
        val fixture = ExperimentalApiRules.optionObjectsAreComplete(fixture("OptionObjects"))
        assertEquals(
            setOf(
                "SamplerOptions.topK",
                "SamplerOptions.<init>",
                "SamplerOptions.unmarked",
                "MarkedOptions",
                "GenerationOptions.fallback",
            ),
            names(fixture),
        )
        assertTrue("GenerationOptions.sampler" in fixture.checked, "holders checked: ${fixture.checked}")
    }

    private fun names(result: RuleResult) = result.violations.map { it.name }.toSet()

    private fun assertNoViolations(result: RuleResult) =
        assertTrue(result.violations.isEmpty(), result.violations.joinToString("\n", prefix = "violations:\n"))
}

/** A declaration that breaks a rule: its name (enclosing types included), where it is and why. */
data class Violation(val name: String, val location: String, val reason: String) {
    override fun toString(): String = "$location ($name): $reason"
}

/** What a rule found: [violations], and the [checked] declarations it accepted (for the sanity checks). */
data class RuleResult(val violations: List<Violation>, val checked: List<String>)

/** The rules, as functions over a Konsist scope (the library sources or a fixture). */
object ExperimentalApiRules {
    private const val EXPERIMENTAL = "ExperimentalKggmlApi"
    private const val INTERNAL = "InternalKggmlApi"

    /** Fully qualified names of the only `@RequiresOptIn` markers (rule 1). */
    val allowedMarkers = setOf("com.donfuldauer.kggml.core.$INTERNAL", "com.donfuldauer.kggml.core.$EXPERIMENTAL")

    private val kggmlOptIn = Regex("""\b(?:$EXPERIMENTAL|$INTERNAL)::class""")

    /** Rule 1: the only annotation classes annotated `@RequiresOptIn` are [allowedMarkers]. */
    fun onlyTwoOptInMarkers(scope: KoScope): RuleResult {
        val markers = scope.classes(includeNested = true, includeLocal = true)
            .filter { KoModifier.ANNOTATION in it.modifiers && it.hasMarker("RequiresOptIn") }
        val (allowed, other) = markers.partition { it.fullyQualifiedName in allowedMarkers }
        return RuleResult(
            other.map { violation(it, "a new opt-in marker needs its own build, Dokka and ABI wiring") },
            allowed.mapNotNull { it.fullyQualifiedName },
        )
    }

    /** Rule 2: no `@OptIn(ExperimentalKggmlApi::class)` / `@OptIn(InternalKggmlApi::class)`: the build opts in. */
    fun noExplicitOptIn(scope: KoScope): RuleResult {
        val reason = "library builds opt in module-wide; annotate the declaration to propagate the requirement"
        val fileOptIns = scope.files.filter { file -> file.annotations.any { it.isKggmlOptIn() } }
            .map { Violation(it.nameWithExtension, it.path, reason) }
        val declarationOptIns = annotatedDeclarations(scope)
            .filter { declaration -> declaration.annotations.any { it.isKggmlOptIn() } }
            .map { violation(it, reason) }
        return RuleResult(fileOptIns + declarationOptIns, emptyList())
    }

    /**
     * Rule 3: an override of a member declared `@ExperimentalKggmlApi` in a supertype, or of any member of an
     * experimental supertype, is experimental too.
     */
    fun overridesKeepTheRequirement(scope: KoScope): RuleResult {
        val types = scope.classesAndInterfacesAndObjects(includeNested = true, includeLocal = false)
        // Experimental members by declaring type (marked themselves, or members of an experimental type), and each
        // type's direct supertypes, all by simple name.
        val experimentalMembers = types.associate { type -> type.name to members(type).filter { isExperimental(it) } }
            .mapValues { (_, members) -> members.map { it.declarationName() }.toSet() }
            .filterValues { it.isNotEmpty() }
        val parents = types.groupBy({ it.name }, { type -> (type as KoParentProvider).parentNames() })
            .mapValues { (_, lists) -> lists.flatten().toSet() }
        val violations = mutableListOf<Violation>()
        val checked = mutableListOf<String>()
        types.forEach { type ->
            val inherited = ancestors(type.name, parents).flatMap { experimentalMembers[it].orEmpty() }.toSet()
            members(type)
                .filter { it.hasModifier(KoModifier.OVERRIDE) && it.declarationName() in inherited }
                .forEach { member ->
                    if (isExperimental(member)) {
                        checked += qualifiedName(member)
                    } else {
                        violations += violation(member, "overrides an experimental member: add @$EXPERIMENTAL")
                    }
                }
        }
        return RuleResult(violations, checked)
    }

    /** Rule 4: no declaration is both `@ExperimentalKggmlApi` and `@InternalKggmlApi`. */
    fun experimentalAndInternalAreExclusive(scope: KoScope): RuleResult {
        val experimental = annotatedDeclarations(scope).filter { it.hasMarker(EXPERIMENTAL) }
        val (both, onlyExperimental) = experimental.partition { it.hasMarker(INTERNAL) }
        return RuleResult(
            both.map { violation(it, "experimental and internal at once: pick one") },
            onlyExperimental.map { qualifiedName(it) },
        )
    }

    /**
     * Rule 5: a public function, property or constructor whose parameter, receiver or return type names an
     * experimental class (annotated, or nested in one) is experimental itself or sits in an experimental class.
     */
    fun signaturesStayMarked(scope: KoScope): RuleResult {
        val names = experimentalClassReferences(scope)
        if (names.isEmpty()) return RuleResult(emptyList(), emptyList())
        val reference = Regex(names.joinToString("|"))
        val functions = scope.functions(includeNested = true, includeLocal = false).map { function ->
            function to listOfNotNull(function.receiverType, function.returnType).map { it.text } +
                function.parameters.map { it.type.text }
        }
        val properties = allProperties(scope).map { property ->
            property to listOfNotNull(property.receiverType, property.type).map { it.text }
        }
        val constructors = scope.classes(includeNested = true, includeLocal = false)
            .flatMap { it.constructors }
            .map { constructor -> constructor to constructor.parameters.map { it.type.text } }
        val violations = mutableListOf<Violation>()
        val checked = mutableListOf<String>()
        (functions + properties + constructors)
            .filter { (declaration, types) -> isPublicApi(declaration) && types.any { reference.containsMatchIn(it) } }
            .forEach { (declaration, _) ->
                if (isExperimental(declaration)) {
                    checked += qualifiedName(declaration)
                } else {
                    violations += violation(declaration, "its signature names an experimental class: add @$EXPERIMENTAL")
                }
            }
        return RuleResult(violations, checked)
    }

    /**
     * Rule 6: a class with an `@ExperimentalKggmlApi` constructor (an option object) is not annotated itself, all
     * its public constructors and properties are, and every public property of its type elsewhere is experimental.
     */
    fun optionObjectsAreComplete(scope: KoScope): RuleResult {
        val optionClasses = scope.classes(includeNested = true, includeLocal = false)
            .filter { type -> type.constructors.any { it.hasMarker(EXPERIMENTAL) } }
        val violations = mutableListOf<Violation>()
        val checked = mutableListOf<String>()
        optionClasses.forEach { type ->
            if (type.hasMarker(EXPERIMENTAL)) {
                violations += violation(type, "an option object annotates its constructors and properties, not the class")
            }
            (type.constructors + type.properties(includeNested = false))
                .filter { isPublicApi(it) && !it.hasMarker(EXPERIMENTAL) }
                .forEach { violations += violation(it, "every public constructor and property of an option object is experimental") }
        }
        if (optionClasses.isNotEmpty()) {
            val reference = Regex("""\b(?:${optionClasses.joinToString("|") { Regex.escape(it.name) }})\b""")
            allProperties(scope)
                .filter { property ->
                    val type = property.type?.text
                    type != null && reference.containsMatchIn(type) && isPublicApi(property) &&
                        enclosingTypes(property).none { it in optionClasses }
                }
                .forEach { property ->
                    if (isExperimental(property)) {
                        checked += qualifiedName(property)
                    } else {
                        violations += violation(property, "holds an option object: add @property:$EXPERIMENTAL")
                    }
                }
        }
        return RuleResult(violations, checked)
    }

    /**
     * Patterns for references to the classes, interfaces, objects and type aliases that are experimental or nested in
     * one: a top-level name anywhere as a
     * word; a nested one either alone (imported, e.g. `Encoded`) or qualified by its own enclosing classes
     * (`Image.Encoded`), never qualified by another class (`UpscaleEvent.Progress` is not `DiffusionEvent.Progress`).
     */
    fun experimentalClassReferences(scope: KoScope): List<String> {
        val types = scope.classesAndInterfacesAndObjects(includeNested = true, includeLocal = false)
            .filter { isExperimental(it) }
            .map { type ->
                val outer = enclosingTypes(type).reversed().map { it.name }
                val name = Regex.escape(type.name)
                if (outer.isEmpty()) {
                    """\b$name\b"""
                } else {
                    """(?<![\w.])$name\b|\b${Regex.escape(outer.joinToString("."))}\.$name\b"""
                }
            }
        val aliases = scope.typeAliases.filter { it.hasMarker(EXPERIMENTAL) }.map { """\b${Regex.escape(it.name)}\b""" }
        return (types + aliases).distinct()
    }

    private fun members(type: KoClassAndInterfaceAndObjectDeclaration): List<KoAnnotationProvider> =
        type.properties(includeNested = false) + type.functions(includeNested = false, includeLocal = false)

    /** Every top-level and member property, constructor properties included, once each. */
    private fun allProperties(scope: KoScope): List<KoPropertyDeclaration> {
        val members = scope.classesAndInterfacesAndObjects(includeNested = true, includeLocal = false)
            .flatMap { it.properties(includeNested = false) }
        return (scope.properties(includeNested = true) + members).distinctBy { it.location }
    }

    /** Everything that can carry an annotation (outside function bodies' expressions), once each. */
    private fun annotatedDeclarations(scope: KoScope): List<KoAnnotationProvider> {
        val classes = scope.classes(includeNested = true, includeLocal = true)
        val declarations = scope.declarations(includeNested = true, includeLocal = true) +
            allProperties(scope) + classes.flatMap { it.constructors } + classes.flatMap { it.enumConstants }
        return declarations.filter { it !is KoFileDeclaration }.filterIsInstance<KoAnnotationProvider>()
            .distinctBy { (it as KoLocationProvider).location }
    }

    private fun ancestors(type: String, parents: Map<String, Set<String>>): Set<String> {
        val result = mutableSetOf<String>()
        var frontier = parents[type].orEmpty()
        while (frontier.isNotEmpty()) {
            result += frontier
            frontier = frontier.flatMap { parents[it].orEmpty() }.filter { it !in result }.toSet()
        }
        return result
    }

    private fun KoParentProvider.parentNames(): List<String> =
        parents(indirectParents = false).map { it.name.substringBefore('<').substringAfterLast('.') }

    private fun KoAnnotationProvider.hasMarker(marker: String) =
        annotations.any { it.name.substringAfterLast(':').substringAfterLast('.') == marker }

    private fun KoAnnotationDeclaration.isKggmlOptIn() =
        name.substringAfterLast('.') == "OptIn" && kggmlOptIn.containsMatchIn(text)

    private fun Any.hasModifier(modifier: KoModifier) = (this as? KoModifierProvider)?.modifiers?.contains(modifier) == true

    private fun Any.declarationName(): String = when (this) {
        is KoConstructorDeclaration -> "<init>"
        is KoNameProvider -> name
        else -> toString()
    }

    /**
     * The declarations around [declaration], innermost first, up to the file. A constructor property sits in its
     * class, not in the constructor (whose visibility does not apply to it).
     */
    private fun enclosing(declaration: Any): List<Any> {
        val result = mutableListOf<Any>()
        var current = (declaration as? KoContainingDeclarationProvider)?.containingDeclaration
        while (current != null && current !is KoFileDeclaration) {
            if (current !is KoConstructorDeclaration || declaration !is KoPropertyDeclaration) result += current
            current = (current as? KoContainingDeclarationProvider)?.containingDeclaration
        }
        return result
    }

    private fun enclosingTypes(declaration: Any) = enclosing(declaration).filterIsInstance<KoClassAndInterfaceAndObjectDeclaration>()

    /** Not internal or private, and neither is anything around it (a local declaration is never API). */
    private fun isPublicApi(declaration: Any): Boolean {
        val around = enclosing(declaration)
        return around.all { it is KoClassAndInterfaceAndObjectDeclaration } &&
            (around + declaration).none { it.hasModifier(KoModifier.INTERNAL) || it.hasModifier(KoModifier.PRIVATE) }
    }

    /** Annotated itself, or inside an annotated class. */
    private fun isExperimental(declaration: Any): Boolean =
        (enclosing(declaration) + declaration).any { (it as? KoAnnotationProvider)?.hasMarker(EXPERIMENTAL) == true }

    private fun qualifiedName(declaration: Any): String =
        (enclosingTypes(declaration).reversed().map { it.name } + declaration.declarationName()).joinToString(".")

    private fun violation(declaration: Any, reason: String) =
        Violation(qualifiedName(declaration), (declaration as? KoLocationProvider)?.location.orEmpty(), reason)
}
