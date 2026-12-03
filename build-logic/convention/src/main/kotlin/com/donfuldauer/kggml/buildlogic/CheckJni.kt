package com.donfuldauer.kggml.buildlogic

import org.gradle.api.GradleException
import org.gradle.api.tasks.testing.Test

/** The markers HotSpot's CheckJNI prints for a misused JNI call (`-Xcheck:jni`). */
private val CHECK_JNI_MARKERS = listOf("WARNING in native method", "FATAL ERROR in native method")

/**
 * Runs this JVM test task with CheckJNI (issue #204): the JVM validates every JNI call the native-backed tests make
 * (calls with a pending exception, wrong reference types, JNI calls inside a `Get/Release*Critical` region) and aborts
 * on fatal misuse. CheckJNI's warnings do not stop the JVM, so the task also fails when a test's captured output (its
 * JUnit XML report) contains one. Complements `scripts/ci/check-jni-critical.sh` and rule 4 of `AGENTS.md`.
 */
fun Test.enableCheckJni() {
    jvmArgs("-Xcheck:jni")
    // Task-local copy: the action must not capture the script or project (configuration cache).
    val junitXmlDir = reports.junitXml.outputLocation
    doLast("failOnCheckJniWarnings") {
        val findings = junitXmlDir.get().asFile.walkTopDown()
            .filter { it.isFile && it.extension == "xml" }
            .flatMap { report ->
                report.readLines().filter { line -> CHECK_JNI_MARKERS.any { it in line } }
                    .map { "${report.name}: ${it.trim()}" }
            }
            .toList()
        if (findings.isNotEmpty()) {
            throw GradleException("CheckJNI (-Xcheck:jni) reported JNI misuse:\n" + findings.joinToString("\n"))
        }
    }
}
