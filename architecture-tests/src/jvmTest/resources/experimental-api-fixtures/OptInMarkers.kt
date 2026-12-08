// Fixture of ExperimentalApiTest (rule 1), parsed by Konsist and never compiled.
package com.donfuldauer.kggml.architecture.fixtures.markers

/** Violation: a module-specific opt-in marker. */
@RequiresOptIn(level = RequiresOptIn.Level.WARNING)
@Retention(AnnotationRetention.BINARY)
public annotation class ExperimentalWhisperApi

/** Fine: an annotation that is not an opt-in marker. */
public annotation class PlainAnnotation
