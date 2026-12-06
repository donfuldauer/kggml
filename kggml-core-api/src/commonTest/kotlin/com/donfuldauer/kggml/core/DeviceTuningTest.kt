package com.donfuldauer.kggml.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertSame

@OptIn(InternalKggmlApi::class)
class DeviceTuningTest {
    private val cpuTuning = DeviceTuning(ComputeBackend.CPU_ONLY, cpuThreads = 4, useFlashAttention = false, source = "test")

    @Test
    fun fillsOnlyTheAutomaticSettings() {
        val tuned = BackendConfig.DEFAULT.withDeviceTuning(cpuTuning)
        assertEquals(ComputeBackend.CPU_ONLY, tuned.backend)
        assertEquals(4, tuned.cpuThreads)
        assertEquals(false, tuned.useFlashAttention)
        assertEquals(BackendConfig.ALL_GPU_LAYERS, tuned.gpuLayers)
    }

    @Test
    fun explicitSettingsWin() {
        val explicit = BackendConfig(backend = ComputeBackend.GPU_VULKAN, cpuThreads = 2, useFlashAttention = true)
        assertEquals(explicit, explicit.withDeviceTuning(cpuTuning))
        val partlyExplicit = BackendConfig(cpuThreads = 6)
        val tuned = partlyExplicit.withDeviceTuning(cpuTuning)
        assertEquals(ComputeBackend.CPU_ONLY, tuned.backend)
        assertEquals(6, tuned.cpuThreads)
        assertEquals(false, tuned.useFlashAttention)
    }

    @Test
    fun switchedOffOrNoProfileKeepsTheConfiguration() {
        val off = BackendConfig(useDeviceProfile = false)
        assertSame(off, off.withDeviceTuning(cpuTuning))
        assertSame(BackendConfig.DEFAULT, BackendConfig.DEFAULT.withDeviceTuning(null))
    }

    @Test
    fun partialTuningLeavesTheRestAutomatic() {
        val tuned = BackendConfig.DEFAULT.withDeviceTuning(DeviceTuning(cpuThreads = 2))
        assertEquals(ComputeBackend.AUTO, tuned.backend)
        assertEquals(2, tuned.cpuThreads)
        assertEquals(null, tuned.useFlashAttention)
    }

    @Test
    fun anExplicitPartialOffloadKeepsItsBackend() {
        val partial = BackendConfig(gpuLayers = 12)
        val tuned = partial.withDeviceTuning(cpuTuning)
        assertEquals(ComputeBackend.AUTO, tuned.backend)
        assertEquals(12, tuned.gpuLayers)
        assertEquals(4, tuned.cpuThreads)
    }

    @Test
    fun rejectsInvalidTunings() {
        assertFailsWith<IllegalArgumentException> { DeviceTuning(backend = ComputeBackend.AUTO) }
        assertFailsWith<IllegalArgumentException> { DeviceTuning(cpuThreads = 0) }
    }
}
