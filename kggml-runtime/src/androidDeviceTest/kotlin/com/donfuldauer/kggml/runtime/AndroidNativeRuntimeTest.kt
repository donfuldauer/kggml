package com.donfuldauer.kggml.runtime

import androidx.test.platform.app.InstrumentationRegistry
import com.donfuldauer.kggml.core.ComputeBackend
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * The JNI runtime bridge against the real `libkggml_runtime_jni.so` / `libggml*.so` packaged into the test APK
 * (`connectedDebugAndroidTest -Pkggml.bundleNative=true`) on an Android device or emulator: the on-device
 * counterpart of `AndroidRuntimeBindingTest` (host JVM, library absent) and `IosNativeRuntimeTest`.
 */
class AndroidNativeRuntimeTest {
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
    fun reportsTheAndroidBuildsBackends() {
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
        val cpu = backends.first()
        assertTrue(cpu.compiled && cpu.available, "the CPU backend is always compiled and available: $cpu")
        // The Android presets (CMakePresets.json android-base) build the CPU backend only.
        assertFalse(backends[1].compiled, "Metal is Apple-only")
        assertFalse(backends[2].compiled, "Vulkan is off in the Android build (KGGML_ENABLE_VULKAN=OFF)")
        assertFalse(backends[3].compiled, "Core ML is Apple-only")
        assertEquals(setOf(ComputeBackend.CPU_ONLY), KggmlRuntime.availableBackends())
        assertFalse(KggmlRuntime.info().hasCoreMl)
    }

    @Test
    fun threadCountsAreSane() {
        val hardware = KggmlRuntime.hardwareThreadCount()
        // std::thread::hardware_concurrency() and the JVM can disagree about parked cores, so only bound it.
        assertTrue(hardware >= 1, "hardware=$hardware")
        assertTrue(KggmlRuntime.recommendedThreadCount() in 1..hardware)
    }

    @Test
    fun infoMatchesThePinnedVersions() {
        // Passed by kggml-runtime/build.gradle.kts from the same values the JVM test (JvmNativeRuntimeTest) uses.
        val args = InstrumentationRegistry.getArguments()
        val info = KggmlRuntime.info()
        assertEquals(args.getString("kggml.expectedRuntimeVersion"), info.runtimeVersion)
        assertEquals(args.getString("kggml.expectedGgmlVersion"), info.ggmlVersion)
        assertEquals(args.getString("kggml.expectedGgmlCommit"), info.ggmlCommit)
        assertTrue(info.ggmlBuildCommit.isNotEmpty())
    }

    @Test
    fun aCpuBackendVariantSupportedByThisCpuIsLoaded() {
        // Issue #159: the CPU backend is a module per CPU variant; the runtime loads one this CPU runs (an ARMv8.0
        // device or emulator gets armv8.0_1 instead of a SIGILL), so the runtime initializes and reports it.
        KggmlRuntime.acquire().use {
            val variant = KggmlRuntime.info().cpuBackendVariant
            assertTrue(variant != null && Regex("""libggml-cpu(-android_armv[0-9._]+)?\.so""").matches(variant), "$variant")
            assertTrue(ComputeBackend.CPU_ONLY in KggmlRuntime.availableBackends())
        }
    }

    @Test
    fun kleidiAiIsActiveWithTheDotProductVariants() {
        // Issue #412: every arm64-v8a CPU module carries KleidiAI; its kernels need the dot product instructions, which
        // every variant above armv8.0 is built for. x86_64 (the emulator) has none.
        KggmlRuntime.acquire().use {
            val info = KggmlRuntime.info()
            val variant = info.cpuBackendVariant.orEmpty()
            val dotProductVariant = variant.startsWith("libggml-cpu-android_armv") && "armv8.0" !in variant
            assertEquals(dotProductVariant, info.cpuKleidiAi, "variant $variant")
        }
    }
}
