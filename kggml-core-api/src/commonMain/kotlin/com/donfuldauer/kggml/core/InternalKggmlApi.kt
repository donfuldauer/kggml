package com.donfuldauer.kggml.core

/**
 * Marks Kggml plumbing shared between Kggml modules. Not part of the public API: it may change or disappear in any
 * release.
 */
@RequiresOptIn(level = RequiresOptIn.Level.ERROR, message = "Internal Kggml API; do not use outside Kggml modules.")
@Retention(AnnotationRetention.BINARY)
@Target(AnnotationTarget.CLASS, AnnotationTarget.FUNCTION, AnnotationTarget.PROPERTY, AnnotationTarget.CONSTRUCTOR)
public annotation class InternalKggmlApi
