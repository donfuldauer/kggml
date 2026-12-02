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
            listOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL, ComputeBackend.GPU_VULKAN, ComputeBackend.NPU_COREML, ComputeBackend.GPU_OPENCL),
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
    fun loadsACpuBackendVariantForThisDevice() {
        // Issue #159: the CPU backend is a runtime-loaded module; arm64 picks one of the bundled variants
        // (libggml-cpu-android_<arch>.so), x86_64 the single libggml-cpu.so.
        val module = KggmlRuntime.info().cpuBackendModule
        val abi = android.os.Build.SUPPORTED_ABIS.first()
        if (abi == "arm64-v8a") {
            assertTrue(module.matches(Regex("libggml-cpu-android_armv[0-9.]+_[0-9]+\\.so")), "module=$module")
        } else {
            assertEquals("libggml-cpu.so", module)
        }
        assertTrue(KggmlRuntime.availableBackends().contains(ComputeBackend.CPU_ONLY))
    }
}
