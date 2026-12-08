package com.donfuldauer.kggml.core

/**
 * Marks Kggml API that is experimental: it may change or be removed in any minor release, without a deprecation
 * cycle, with a CHANGELOG entry (README, "Versioning and API stability"). Opt in with
 * `@OptIn(ExperimentalKggmlApi::class)` at the narrowest scope that uses it.
 *
 * Using it without opting in is a compiler warning (not an error) by default, so annotating API that already shipped
 * does not break a consumer's build unless it treats warnings, or opt-in warnings, as errors. Java callers are not
 * checked: the requirement is visible to Kotlin only.
 *
 * An experimental option on a stable options class (`GenerationOptions`, `LlamaEngineOptions`, `WhisperOptions`, ...)
 * follows one pattern, so existing call sites stay warning-free (CONTRIBUTING.md, "Experimental API"):
 * - a scalar or enum option is a defaulted constructor property annotated `@property:ExperimentalKggmlApi`. Reading
 *   it requires the opt-in; passing it to the constructor or to `copy` cannot be gated by the compiler, so its KDoc
 *   says that doing so uses experimental API. An experimental enum type marks its entries, never the enum class;
 * - an option object is a class whose constructors and properties are annotated, never the class itself
 *   (`class SamplerOptions @ExperimentalKggmlApi constructor(@property:ExperimentalKggmlApi val ...)`), held by the
 *   stable class as a defaulted `@property:ExperimentalKggmlApi val sampler: SamplerOptions? = null`;
 * - new standalone API (a new engine method, a class not stored in a stable class) annotates the declaration itself.
 *
 * A Kggml library module never contains the requirement with `@OptIn`: its build opts in module-wide, and an
 * override or a declaration whose signature names an experimental class carries the marker itself
 * (`:architecture-tests`, `ExperimentalApiTest`).
 */
@RequiresOptIn(
    level = RequiresOptIn.Level.WARNING,
    message = "This Kggml API is experimental: it may change or be removed in a minor release without a deprecation " +
        "cycle (README, 'Versioning and API stability'). Opt in with @OptIn(ExperimentalKggmlApi::class).",
)
@Retention(AnnotationRetention.BINARY)
@MustBeDocumented
@Target(
    AnnotationTarget.CLASS,
    AnnotationTarget.FUNCTION,
    AnnotationTarget.PROPERTY,
    AnnotationTarget.CONSTRUCTOR,
    AnnotationTarget.TYPEALIAS,
)
public annotation class ExperimentalKggmlApi
