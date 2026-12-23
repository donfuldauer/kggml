package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.testing.FakeBackendDiagnostics
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlinx.coroutines.test.runTest

/** `backendFallbackReason` / `activeDeviceName` of [WhisperEngine] (#244). */
class WhisperFallbackReasonTest {
    private val powerVr = "PowerVR excluded (set KGGML_VULKAN_ALLOW_POWERVR=1 to allow): PowerVR C-Series CXTP-48-1536"
    private val diagnostics = FakeBackendDiagnostics(
        reasons = mapOf(ComputeBackend.GPU_VULKAN to powerVr),
        devices = mapOf(ComputeBackend.GPU_VULKAN to listOf("Adreno (TM) 730", "llvmpipe"), ComputeBackend.GPU_METAL to listOf("Apple M2")),
    )

    @Test
    fun requestedBackendInUseHasNoReasonAndNamesItsDevice() = runTest {
        val engine = openTestEngine(
            FakeWhisperBridge(),
            config = BackendConfig(backend = ComputeBackend.GPU_VULKAN),
            available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN),
            options = WhisperEngineOptions(gpuDevice = 1),
            diagnostics = diagnostics,
        )
        assertEquals(ComputeBackend.GPU_VULKAN, engine.activeBackend)
        assertNull(engine.backendFallbackReason)
        assertEquals("llvmpipe", engine.activeDeviceName)
        assertEquals(emptyList(), diagnostics.logged)
        engine.close()
    }

    @Test
    fun cpuHasNoDeviceName() = runTest {
        val engine = openTestEngine(FakeWhisperBridge(), diagnostics = diagnostics)
        assertNull(engine.backendFallbackReason)
        assertNull(engine.activeDeviceName)
        engine.close()
    }

    @Test
    fun powerVrExclusionIsTheReasonForAnExplicitVulkanRequest() = runTest {
        // Pixel 11 Pro: the runtime offers no Vulkan device, so GPU_VULKAN resolves to the CPU before any native init.
        val engine = openTestEngine(
            FakeWhisperBridge(),
            config = BackendConfig(backend = ComputeBackend.GPU_VULKAN),
            diagnostics = diagnostics,
        )
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertEquals(powerVr, engine.backendFallbackReason)
        assertNull(engine.activeDeviceName)
        assertEquals(listOf("GPU_VULKAN requested, using CPU_ONLY: $powerVr"), diagnostics.logged)
        engine.close()
    }

    @Test
    fun warmUpFailureIsTheReason() = runTest {
        // Galaxy S22+ (#219): the Vulkan context fails its load-time warm-up, the engine loads on the CPU.
        val bridge = FakeWhisperBridge(initStatus = {
            if (it == WhisperBackendKind.VULKAN) WhisperStatus.BACKEND_UNAVAILABLE else WhisperStatus.OK
        })
        val engine = openTestEngine(
            bridge,
            config = BackendConfig(backend = ComputeBackend.GPU_VULKAN),
            available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN),
            diagnostics = diagnostics,
        )
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertEquals("fake init failure for kind ${WhisperBackendKind.VULKAN}", engine.backendFallbackReason)
        assertNull(engine.activeDeviceName)
        assertEquals(1, diagnostics.logged.size)
        engine.close()
    }

    @Test
    fun autoUnderTheAndroidCpuPolicyReportsThePolicyWhenAGpuIsAvailable() = runTest {
        val engine = openTestEngine(
            FakeWhisperBridge(),
            config = BackendConfig.DEFAULT,
            available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_OPENCL),
            autoPolicy = WhisperAutoPolicy.CPU,
            diagnostics = diagnostics,
        )
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertEquals(WhisperAutoPolicy.CPU.autoReason, engine.backendFallbackReason)
        engine.close()
    }

    @Test
    fun autoWithoutAUsableGpuReportsWhyTheGpuIsUnavailable() = runTest {
        diagnostics.accelerators = listOf(ComputeBackend.GPU_VULKAN)
        val engine = openTestEngine(
            FakeWhisperBridge(),
            config = BackendConfig.DEFAULT,
            autoPolicy = WhisperAutoPolicy.CPU,
            diagnostics = diagnostics,
        )
        assertEquals(powerVr, engine.backendFallbackReason)
        assertEquals(listOf("AUTO requested, using CPU_ONLY: $powerVr"), diagnostics.logged)
        engine.close()
    }

    @Test
    fun autoOnAGpuHasNoReason() = runTest {
        val engine = openTestEngine(
            FakeWhisperBridge(),
            config = BackendConfig.DEFAULT,
            available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL),
            diagnostics = diagnostics,
        )
        assertEquals(ComputeBackend.GPU_METAL, engine.activeBackend)
        assertNull(engine.backendFallbackReason)
        assertEquals("Apple M2", engine.activeDeviceName)
        engine.close()
    }

    @Test
    fun missingCoreMlEncoderIsTheReasonAndTheMetalDeviceIsNamed() = runTest {
        val bridge = FakeWhisperBridge(coreMl = true).apply { coreMlEncoderPresent = false }
        val engine = openTestEngine(
            bridge,
            config = BackendConfig(backend = ComputeBackend.NPU_COREML),
            available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.NPU_COREML, ComputeBackend.GPU_METAL),
            path = "/models/ggml-base.en.bin",
            diagnostics = diagnostics,
        )
        assertEquals(ComputeBackend.GPU_METAL, engine.activeBackend)
        assertEquals("the Core ML encoder (ggml-base.en-encoder.mlmodelc) could not be loaded", engine.backendFallbackReason)
        assertEquals("Apple M2", engine.activeDeviceName)
        engine.close()
    }

    @Test
    fun missingCoreMlEncoderIsNamedLikeWhisperCppLooksItUp() = runTest {
        // whisper_get_coreml_path_encoder(): the extension and a `-qX_Y` suffix (exactly 5 characters) are dropped.
        val encoders = mapOf(
            "/models/ggml-base-q5_1.bin" to "ggml-base-encoder.mlmodelc",
            "/models/ggml-base.en-q8_0.bin" to "ggml-base.en-encoder.mlmodelc",
            "/models/ggml-large-v3.bin" to "ggml-large-v3-encoder.mlmodelc",
            "/models/ggml-base-q4_k_m.bin" to "ggml-base-q4_k_m-encoder.mlmodelc",
            "/models/ggml-base-q5_1.gguf" to "ggml-base-encoder.mlmodelc",
            "ggml-base" to "ggml-base-encoder.mlmodelc",
        )
        for ((path, encoder) in encoders) {
            val engine = openTestEngine(
                FakeWhisperBridge(coreMl = true).apply { coreMlEncoderPresent = false },
                config = BackendConfig(backend = ComputeBackend.NPU_COREML),
                available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.NPU_COREML, ComputeBackend.GPU_METAL),
                path = path,
                diagnostics = diagnostics,
            )
            assertEquals("the Core ML encoder ($encoder) could not be loaded", engine.backendFallbackReason, path)
            engine.close()
        }
    }

    @Test
    fun reinitializeRecomputesTheReason() = runTest {
        val engine = openTestEngine(
            FakeWhisperBridge(),
            config = BackendConfig(backend = ComputeBackend.GPU_VULKAN),
            diagnostics = diagnostics,
        )
        assertEquals(powerVr, engine.backendFallbackReason)
        engine.reinitialize(BackendConfig.CPU)
        assertNull(engine.backendFallbackReason)
        assertNull(engine.activeDeviceName)
        engine.close()
    }
}
