package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.testing.FakeBackendDiagnostics
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlinx.coroutines.test.runTest

/** `backendFallbackReason` / `activeDeviceName` of [DiffusionEngine] (#244). */
class DiffusionFallbackReasonTest {
    private val diagnostics = FakeBackendDiagnostics(
        reasons = mapOf(ComputeBackend.GPU_METAL to "Metal excluded: simulator"),
        devices = mapOf(
            ComputeBackend.GPU_VULKAN to listOf("Adreno (TM) 730"),
            ComputeBackend.GPU_OPENCL to listOf("QUALCOMM Adreno(TM) 730"),
        ),
    )

    @Test
    fun requestedBackendInUseHasNoReasonAndNamesItsDevice() = runTest {
        val engine = openTestEngine(
            FakeDiffusionBridge(),
            BackendConfig(ComputeBackend.GPU_VULKAN),
            setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN),
            diagnostics = diagnostics,
        )
        assertEquals(ComputeBackend.GPU_VULKAN, engine.activeBackend)
        assertNull(engine.backendFallbackReason)
        assertEquals("Adreno (TM) 730", engine.activeDeviceName)
        engine.close()
    }

    @Test
    fun unavailableBackendReportsTheRuntimeReason() = runTest {
        val engine = openTestEngine(FakeDiffusionBridge(), BackendConfig(ComputeBackend.GPU_METAL), diagnostics = diagnostics)
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertEquals("Metal excluded: simulator", engine.backendFallbackReason)
        assertNull(engine.activeDeviceName)
        assertEquals(listOf("GPU_METAL requested, using CPU_ONLY: Metal excluded: simulator"), diagnostics.logged)
        engine.close()
    }

    @Test
    fun nativeCreateFailureIsTheReason() = runTest {
        val bridge = FakeDiffusionBridge(createStatus = {
            if (it == DiffusionBackendKind.VULKAN) DiffusionStatus.BACKEND_UNAVAILABLE else DiffusionStatus.OK
        })
        val engine = openTestEngine(
            bridge,
            BackendConfig(ComputeBackend.GPU_VULKAN),
            setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN),
            diagnostics = diagnostics,
        )
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertEquals("create failed for backend ${DiffusionBackendKind.VULKAN}", engine.backendFallbackReason)
        engine.close()
    }

    @Test
    fun autoSkippingAnExcludedGpuReportsThePolicy() = runTest {
        val opencl = setOf(ComputeBackend.GPU_OPENCL)
        val engine = openTestEngine(
            FakeDiffusionBridge(),
            BackendConfig.DEFAULT,
            setOf(ComputeBackend.CPU_ONLY) + opencl,
            autoExcluded = opencl,
            diagnostics = diagnostics,
        )
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertEquals(DiffusionEngine.autoPolicyReason(opencl), engine.backendFallbackReason)
        engine.close()
    }

    @Test
    fun autoPolicyReasonNamesTheExcludedBackends() {
        assertNull(DiffusionEngine.autoPolicyReason(emptySet()))
        assertEquals(
            "AUTO skips GPU_OPENCL for diffusion on this platform (missing kernels, #238)",
            DiffusionEngine.autoPolicyReason(setOf(ComputeBackend.GPU_OPENCL)),
        )
    }
}
