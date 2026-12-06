package com.donfuldauer.kggml.runtime

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.DeviceTuning
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertSame

class DeviceProfilesTest {
    private val cpu4 = DeviceTuning(ComputeBackend.CPU_ONLY, cpuThreads = 4, useFlashAttention = false, source = "soc")
    private val board = DeviceTuning(ComputeBackend.GPU_VULKAN, source = "board")
    private val table = mapOf(
        "android:soc:SM8450" to mapOf(DeviceProfiles.LLAMA to cpu4),
        "android:board:taro" to mapOf(DeviceProfiles.LLAMA to board, DeviceProfiles.WHISPER to board),
    )

    @Test
    fun theMostSpecificKeyWins() {
        val keys = listOf("android:soc:SM8450", "android:board:taro")
        assertEquals(cpu4, DeviceProfiles.lookup(DeviceProfiles.LLAMA, keys, table))
        // No SoC entry for whisper: the board's applies.
        assertEquals(board, DeviceProfiles.lookup(DeviceProfiles.WHISPER, keys, table))
        assertNull(DeviceProfiles.lookup(DeviceProfiles.DIFFUSION, keys, table))
        assertNull(DeviceProfiles.lookup(DeviceProfiles.LLAMA, listOf("apple:machine:arm64"), table))
        assertNull(DeviceProfiles.lookup(DeviceProfiles.LLAMA, emptyList(), table))
    }

    @Test
    fun theGeneratedTableIsValid() {
        // DeviceTuning validates itself; every entry's source names its own key, and engines are known.
        val engines = setOf(DeviceProfiles.WHISPER, DeviceProfiles.LLAMA, DeviceProfiles.DIFFUSION)
        DeviceProfileTable.entries.forEach { (key, byEngine) ->
            byEngine.forEach { (engine, tuning) ->
                assertEquals(key, tuning.source)
                assertEquals(true, engine in engines, "unknown engine $engine")
            }
        }
    }

    @Test
    fun applyHonoursTheSwitch() {
        val off = BackendConfig(useDeviceProfile = false)
        assertSame(off, DeviceProfiles.apply(DeviceProfiles.LLAMA, off))
    }
}
