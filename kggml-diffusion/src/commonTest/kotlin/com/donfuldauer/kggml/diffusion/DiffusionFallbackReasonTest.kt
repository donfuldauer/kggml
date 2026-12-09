package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.testing.FakeBackendDiagnostics
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue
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

    /** #318: ggml-vulkan cannot build a pipeline during new_sd_ctx() (SD 2.x v-prediction probe) on an Adreno 730. */
    private val vulkanLoadFailure = "Vulkan backend failed while loading the model: " +
        "vk::Device::createComputePipeline: ErrorUnknown"

    private fun vulkanFailsWhileLoading(cpuStatus: Int = DiffusionStatus.OK) = FakeDiffusionBridge(
        createStatus = { if (it == DiffusionBackendKind.VULKAN) DiffusionStatus.BACKEND_UNAVAILABLE else cpuStatus },
        createError = {
            if (it == DiffusionBackendKind.VULKAN) {
                vulkanLoadFailure
            } else {
                "stable-diffusion.cpp could not parse the model: [json.exception.parse_error.101]"
            }
        },
    )

    @Test
    fun gpuFailureWhileLoadingFallsBackToTheCpuWithTheDriverError() = runTest {
        val android = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN, ComputeBackend.GPU_OPENCL)
        for (config in listOf(BackendConfig.DEFAULT, BackendConfig(ComputeBackend.GPU_VULKAN))) {
            val bridge = vulkanFailsWhileLoading()
            val engine = openTestEngine(
                bridge,
                config,
                android,
                autoExcluded = setOf(ComputeBackend.GPU_OPENCL),
                diagnostics = diagnostics,
            )
            assertEquals(listOf(DiffusionBackendKind.VULKAN, DiffusionBackendKind.CPU), bridge.creates.items.map { it.backend })
            assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend, "$config")
            assertEquals(vulkanLoadFailure, engine.backendFallbackReason, "$config")
            engine.close()
        }
    }

    @Test
    fun gpuFailureWhileLoadingWithoutFallbackIsBackendUnavailable() = runTest {
        val bridge = vulkanFailsWhileLoading()
        val e = assertFailsWith<BackendUnavailableException> {
            openTestEngine(
                bridge,
                BackendConfig(ComputeBackend.GPU_VULKAN),
                setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN),
                options = DiffusionEngineOptions(allowBackendFallback = false),
                diagnostics = diagnostics,
            )
        }
        assertEquals(ComputeBackend.GPU_VULKAN, e.backend)
        assertTrue(e.message!!.contains("createComputePipeline"), e.message)
        assertEquals(listOf(DiffusionBackendKind.VULKAN), bridge.creates.items.map { it.backend })
    }

    @Test
    fun malformedModelStillFailsAsAModelLoadErrorAfterTheCpuRetry() = runTest {
        val bridge = vulkanFailsWhileLoading(cpuStatus = DiffusionStatus.MODEL_LOAD_FAILED)
        val e = assertFailsWith<ModelLoadException> {
            openTestEngine(
                bridge,
                BackendConfig(ComputeBackend.GPU_VULKAN),
                setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN),
                diagnostics = diagnostics,
            )
        }
        assertTrue(e.message!!.contains("could not parse the model"), e.message)
        assertEquals(listOf(DiffusionBackendKind.VULKAN, DiffusionBackendKind.CPU), bridge.creates.items.map { it.backend })
        awaitCondition { bridge.live.isEmpty() }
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
