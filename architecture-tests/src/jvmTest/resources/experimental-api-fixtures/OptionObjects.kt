// Fixture of ExperimentalApiTest (rule 6), parsed by Konsist and never compiled.
package com.donfuldauer.kggml.architecture.fixtures.options

/** An option object: an experimental constructor, so all of it must be experimental. */
public class SamplerOptions @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi
    public val temperature: Float = 1f,
    /** Violation: not annotated. */
    public val topK: Int = 40,
) {
    /** Violation: a public constructor without the marker. */
    public constructor(seed: Long) : this(1f, seed.toInt())

    /** Fine. */
    @ExperimentalKggmlApi
    public val label: String
        get() = "sampler"

    /** Violation: not annotated. */
    public val unmarked: Int
        get() = 0

    private val hidden: Int = 0
}

/** Violation: an option object annotates its constructors and properties, not the class. */
@ExperimentalKggmlApi
public class MarkedOptions @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi
    public val strength: Int,
)

/** A stable class holding the option object. */
public data class GenerationOptions(
    val maxTokens: Int = 0,
    /** Fine. */
    @property:ExperimentalKggmlApi
    val sampler: SamplerOptions? = null,
    /** Violation: not annotated. */
    val fallback: SamplerOptions? = null,
    private val internalCopy: SamplerOptions? = null,
)
