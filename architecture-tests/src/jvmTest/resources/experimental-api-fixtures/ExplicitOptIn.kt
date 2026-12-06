// Fixture of ExperimentalApiTest (rule 2), parsed by Konsist and never compiled.
@file:OptIn(InternalKggmlApi::class)

package com.donfuldauer.kggml.architecture.fixtures.optin

/** Violation: contains the requirement instead of propagating it. */
@OptIn(ExperimentalKggmlApi::class)
public fun usesExperimental(): Unit = Unit

/** Fine: an opt-in to a marker that is not Kggml's. */
@OptIn(ExperimentalUnsignedTypes::class)
public fun usesOther(): Unit = Unit

/** Fine: names `@OptIn(ExperimentalKggmlApi::class)` in documentation only. */
public fun documented(): String = "@OptIn(ExperimentalKggmlApi::class)"

/** Holds a member that opts in. */
public class Holder {
    /** Violation: one of several opt-ins is Kggml's. */
    @OptIn(ExperimentalUnsignedTypes::class, InternalKggmlApi::class)
    public fun usesInternal(): Unit = Unit
}
