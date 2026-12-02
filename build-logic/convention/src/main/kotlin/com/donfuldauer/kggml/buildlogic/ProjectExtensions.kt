package com.donfuldauer.kggml.buildlogic

import org.gradle.api.Project
import org.gradle.api.artifacts.VersionCatalog
import org.gradle.api.artifacts.VersionCatalogsExtension
import org.gradle.api.provider.Provider
import org.gradle.kotlin.dsl.getByType

/** The shared `gradle/libs.versions.toml` catalog. */
internal val Project.libs: VersionCatalog
    get() = extensions.getByType<VersionCatalogsExtension>().named("libs")

internal fun VersionCatalog.versionOf(alias: String): String =
    findVersion(alias).orElseThrow { IllegalStateException("Missing version '$alias' in libs.versions.toml") }.requiredVersion

/** Reads a required Gradle property (e.g. from `gradle.properties`). */
internal fun Project.requiredProperty(name: String): String =
    providers.gradleProperty(name).orNull
        ?: error("Missing required Gradle property '$name' (expected in gradle.properties)")

/** `-Pkggml.werror=true`: Kotlin warnings fail the compilation (issue #140). Off unless the property is `true`. */
internal fun Project.kggmlWerror(): Provider<Boolean> =
    providers.gradleProperty("kggml.werror").map(String::toBoolean).orElse(false)
