package com.donfuldauer.kggml.samples.showcase

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import kotlin.test.Test
import kotlin.test.assertEquals

@OptIn(ExperimentalKggmlApi::class)
class EngineConfigTest {
    @Test
    fun configsAreDescribedSettingBySetting() {
        assertEquals("Auto · threads auto · flash attention engine default · GPU layers all", describeConfig(BackendConfig()))
        assertEquals(
            "CPU · threads 4 · flash attention on",
            describeConfig(BackendConfig(backend = ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 4, useFlashAttention = true)),
        )
        assertEquals(
            "Vulkan · threads auto · flash attention off · GPU layers 12",
            describeConfig(BackendConfig(backend = ComputeBackend.GPU_VULKAN, gpuLayers = 12, useFlashAttention = false)),
        )
    }

    @Test
    fun theAppliedLineNamesWhatTheDeviceProfileFilledIn() {
        val requested = BackendConfig()
        assertEquals(
            "Runs with: ${describeConfig(requested)} (device profile: no change for this device)",
            appliedConfigLine(requested, requested),
        )
        val applied = requested.copy(backend = ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 4, useFlashAttention = false)
        assertEquals(
            "Runs with: CPU · threads 4 · flash attention off (device profile set backend CPU, threads 4, flash attention off)",
            appliedConfigLine(requested, applied),
        )
        val off = BackendConfig(useDeviceProfile = false)
        assertEquals("Runs with: ${describeConfig(off)} (device profile off)", appliedConfigLine(off, off))
    }
}
