package com.donfuldauer.kggml.buildlogic

import org.gradle.api.Plugin
import org.gradle.api.Project

/**
 * `kggml.kmp.test-support` — the same Kotlin Multiplatform targets and Android setup as `kggml.kmp.library`
 * ([configureKmpLibrary]), for `:kggml-test-support`: test code shared by the engine modules' `commonTest` source sets
 * (issue #154). It is never published (no `kggml.publishing`, so no Maven coordinates, not in `kggml-bom` or the
 * release staging) and skips explicit API mode.
 */
public class KggmlKmpTestSupportPlugin : Plugin<Project> {
    override fun apply(target: Project): Unit = with(target) {
        configureKmpLibrary(publish = false)
    }
}
