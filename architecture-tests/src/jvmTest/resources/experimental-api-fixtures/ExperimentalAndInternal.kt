// Fixture of ExperimentalApiTest (rule 4), parsed by Konsist and never compiled.
package com.donfuldauer.kggml.architecture.fixtures.exclusive

/** Violation: both markers. */
@ExperimentalKggmlApi
@InternalKggmlApi
public fun both(): Unit = Unit

/** Fine: one marker. */
@ExperimentalKggmlApi
public fun experimental(): Unit = Unit

/** Holds constructor properties. */
public class Holder(
    /** Violation: both markers. */
    @property:ExperimentalKggmlApi
    @property:InternalKggmlApi
    public val flag: Boolean,
    /** Fine: one marker. */
    @property:InternalKggmlApi
    public val count: Int,
)
