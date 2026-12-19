package com.donfuldauer.kggml.runtime

import com.donfuldauer.kggml.core.ComputeBackend
import kotlin.experimental.ExperimentalNativeApi
import kotlin.native.CpuArchitecture
import kotlin.native.OsFamily
import kotlin.native.Platform
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Exercises the cinterop bindings against the real libkggml_runtime.a (iosSimulatorArm64Test, macosArm64Test).
 * The test binary only links when the Apple static library has been built (scripts/ios/build-apple-static.sh);
 * otherwise Gradle skips the Apple test tasks.
 */
class AppleNativeRuntimeTest {
    @AfterTest
    fun noLeakedReferences() {
        assertEquals(0, KggmlRuntime.client.refCount())
    }

    @Test
    fun repeatedInitTeardownIsSafe() {
        repeat(100) {
            KggmlRuntime.acquire().use { assertTrue(KggmlRuntime.isInitialized()) }
        }
        assertFalse(KggmlRuntime.isInitialized())
    }

    @Test
    fun handleCloseIsIdempotent() {
        val a = KggmlRuntime.acquire()
        val b = KggmlRuntime.acquire()
        a.close()
        a.close()
        assertEquals(1, KggmlRuntime.client.refCount())
        b.close()
    }

    @Test
    fun reportsCpuAndAppleBackends() {
        val backends = KggmlRuntime.backends()
        assertEquals(
            listOf(
                ComputeBackend.CPU_ONLY,
                ComputeBackend.GPU_METAL,
                ComputeBackend.GPU_VULKAN,
                ComputeBackend.NPU_COREML,
                ComputeBackend.GPU_OPENCL,
            ),
            backends.map { it.backend },
        )
        assertTrue(backends.first().available)
        // The Apple static libraries are built with Metal and without Vulkan.
        assertTrue(backends[1].compiled, "Metal must be compiled into libkggml_runtime.a")
        assertFalse(backends[2].compiled, "Vulkan is never built for Apple platforms")
        val available = KggmlRuntime.availableBackends()
        assertTrue(ComputeBackend.CPU_ONLY in available)
        assertFalse(ComputeBackend.GPU_VULKAN in available)
        assertEquals(KggmlRuntime.info().hasCoreMl, backends[3].compiled)
    }

    @Test
    fun threadCountsAndVersionsAreReported() {
        val hardware = KggmlRuntime.hardwareThreadCount()
        assertTrue(KggmlRuntime.recommendedThreadCount() in 1..hardware)
        val info = KggmlRuntime.info()
        // The version comes from VERSION_NAME in gradle.properties (kggml-version.cmake); JVM and Android tests compare
        // it exactly, Kotlin/Native tests get no build properties.
        assertTrue(Regex("""\d+\.\d+\.\d+""").matches(info.runtimeVersion), info.runtimeVersion)
        assertEquals(40, info.ggmlCommit.length)
        assertTrue(info.ggmlVersion.isNotEmpty())
    }

    @Test
    @OptIn(ExperimentalNativeApi::class)
    fun cpuBackendVariantIsChosenOnIos() {
        val variant = KggmlRuntime.acquire().use { KggmlRuntime.info().cpuBackendVariant }
        if (Platform.osFamily == OsFamily.IOS) {
            // libkggml_runtime.a for iOS links the ARMv8.0 baseline plus the A11 / A13 / A15 variants (#161) and
            // picks the best this CPU supports: on the simulator (Apple silicon) at least the A13 one.
            assertTrue(variant in setOf("armv8.0", "apple_a11", "apple_a13", "apple_a15"), "variant: $variant")
            if (Platform.cpuArchitecture == CpuArchitecture.ARM64) {
                assertTrue(variant == "apple_a13" || variant == "apple_a15", "Apple silicon simulator: $variant")
            }
        } else {
            assertNull(variant) // the macOS framework links one CPU backend (Apple silicon: the compiler default)
        }
    }

    @Test
    @OptIn(ExperimentalNativeApi::class)
    fun kleidiAiIsActiveOnAppleSilicon() {
        val kleidiAi = KggmlRuntime.acquire().use { KggmlRuntime.info().cpuKleidiAi }
        // The Apple arm64 libraries compile KleidiAI into every CPU backend (baseline and variants, #412), and every
        // Apple silicon core has the dot product instructions its kernels need.
        if (Platform.cpuArchitecture == CpuArchitecture.ARM64) {
            assertTrue(kleidiAi, "KleidiAI not active on Apple silicon")
        } else {
            assertFalse(kleidiAi)
        }
    }
}
