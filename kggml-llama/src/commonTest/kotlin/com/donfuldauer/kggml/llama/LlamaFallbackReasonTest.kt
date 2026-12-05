package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.testing.FakeBackendDiagnostics
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlinx.coroutines.test.runTest

/** `backendFallbackReason` / `activeDeviceName` of [LlamaEngine] (#244). */
class LlamaFallbackReasonTest {
    private val powerVr = "PowerVR excluded (set KGGML_VULKAN_ALLOW_POWERVR=1 to allow): PowerVR C-Series CXTP-48-1536"
    private val diagnostics = FakeBackendDiagnostics(
        reasons = mapOf(ComputeBackend.GPU_VULKAN to powerVr, ComputeBackend.GPU_OPENCL to "no OpenCL device"),
        devices = mapOf(ComputeBackend.GPU_VULKAN to listOf("Adreno (TM) 730")),
    )
    private val vulkan = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN)

    @Test
    fun requestedBackendInUseHasNoReasonAndNamesItsDevice() = runTest {
        openTestEngine(FakeLlamaBridge(), BackendConfig(ComputeBackend.GPU_VULKAN), vulkan, diagnostics = diagnostics).use { engine ->
            assertEquals(ComputeBackend.GPU_VULKAN, engine.activeBackend)
            assertNull(engine.backendFallbackReason)
            assertEquals("Adreno (TM) 730", engine.activeDeviceName)
        }
        assertEquals(emptyList(), diagnostics.logged)
    }

    @Test
    fun cpuHasNoReasonAndNoDevice() = runTest {
        openTestEngine(FakeLlamaBridge(), diagnostics = diagnostics).use { engine ->
            assertNull(engine.backendFallbackReason)
            assertNull(engine.activeDeviceName)
        }
    }

    @Test
    fun unavailableBackendReportsTheRuntimeReason() = runTest {
        openTestEngine(FakeLlamaBridge(), BackendConfig(ComputeBackend.GPU_VULKAN), diagnostics = diagnostics).use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertEquals(powerVr, engine.backendFallbackReason)
            assertNull(engine.activeDeviceName)
        }
        assertEquals(listOf("GPU_VULKAN requested, using CPU_ONLY: $powerVr"), diagnostics.logged)
    }

    @Test
    fun nativeLoadFailureIsTheReason() = runTest {
        val bridge = FakeLlamaBridge(loadStatus = {
            if (it ==
                LlamaBackendKind.VULKAN
            ) {
                LlamaStatus.BACKEND_UNAVAILABLE
            } else {
                LlamaStatus.OK
            }
        })
        openTestEngine(bridge, BackendConfig(ComputeBackend.GPU_VULKAN), vulkan, diagnostics = diagnostics).use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertEquals("cannot load /models/tiny.gguf", engine.backendFallbackReason)
        }
    }

    @Test
    fun warmUpFailureIsTheReason() = runTest {
        // Galaxy S22+ (#223): the Vulkan context fails its load-time warm-up, the engine reloads on the CPU.
        val bridge = FakeLlamaBridge(contextStatus = {
            if (it ==
                LlamaBackendKind.VULKAN
            ) {
                LlamaStatus.BACKEND_UNAVAILABLE
            } else {
                LlamaStatus.OK
            }
        })
        openTestEngine(bridge, BackendConfig(ComputeBackend.GPU_VULKAN), vulkan, diagnostics = diagnostics).use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertEquals("warm-up failed", engine.backendFallbackReason)
            assertNull(engine.activeDeviceName)
        }
        assertEquals(listOf("GPU_VULKAN requested, using CPU_ONLY: warm-up failed"), diagnostics.logged)
    }

    @Test
    fun projectorTheGpuRefusedIsTheReason() = runTest {
        // #276: the GPU refuses the libmtmd projector's weight buffer, the engine reloads on the CPU.
        val bridge = FakeLlamaBridge(projectorStatus = {
            if (it ==
                LlamaBackendKind.VULKAN
            ) {
                LlamaStatus.BACKEND_UNAVAILABLE
            } else {
                LlamaStatus.OK
            }
        })
        val options = LlamaEngineOptions(projectorPath = "/models/mmproj.gguf")
        openTestEngine(
            bridge,
            BackendConfig(ComputeBackend.GPU_VULKAN),
            vulkan,
            options = options,
            diagnostics = diagnostics,
        ).use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertEquals(
                "libmtmd could not allocate the projector weight buffer for '/models/mmproj.gguf'",
                engine.backendFallbackReason,
            )
        }
    }

    @Test
    fun autoOnTheCpuReportsWhyTheGpuIsUnavailable() = runTest {
        diagnostics.accelerators = listOf(ComputeBackend.GPU_VULKAN)
        openTestEngine(FakeLlamaBridge(), BackendConfig.DEFAULT, diagnostics = diagnostics).use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertEquals(powerVr, engine.backendFallbackReason)
        }
    }

    @Test
    fun autoUnderTheAndroidCpuPolicyReportsThePolicyWhenAGpuIsAvailable() = runTest {
        // #245: AUTO stays on the CPU on Android even with OpenCL available.
        val opencl = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_OPENCL)
        openTestEngine(
            FakeLlamaBridge(),
            BackendConfig.DEFAULT,
            opencl,
            autoPolicy = LlamaAutoPolicy.CPU,
            diagnostics = diagnostics,
        ).use { engine ->
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
            assertEquals(LlamaAutoPolicy.CPU.autoReason, engine.backendFallbackReason)
        }
        assertEquals(listOf("AUTO requested, using CPU_ONLY: ${LlamaAutoPolicy.CPU.autoReason}"), diagnostics.logged)
    }

    @Test
    fun autoOnAGpuHasNoReason() = runTest {
        openTestEngine(FakeLlamaBridge(), BackendConfig.DEFAULT, vulkan, diagnostics = diagnostics).use { engine ->
            assertEquals(ComputeBackend.GPU_VULKAN, engine.activeBackend)
            assertNull(engine.backendFallbackReason)
            assertEquals("Adreno (TM) 730", engine.activeDeviceName)
        }
    }
}
