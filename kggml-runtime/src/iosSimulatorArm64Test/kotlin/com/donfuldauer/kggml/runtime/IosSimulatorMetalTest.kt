package com.donfuldauer.kggml.runtime

import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * #242: the iOS simulator's Metal device aborts on ggml's buffer allocations and computes garbage, so the runtime
 * reports Metal as compiled but unavailable there and `AUTO` resolves to the CPU. Runs only in the simulator
 * (`iosSimulatorArm64Test`); real devices keep Metal.
 */
class IosSimulatorMetalTest {
    @AfterTest
    fun noLeakedReferences() {
        assertEquals(0, KggmlRuntime.client.refCount())
    }

    @Test
    fun metalIsCompiledButHasNoUsableDeviceInTheSimulator() {
        KggmlRuntime.acquire().use {
            val metal = KggmlRuntime.backends().single { it.backend == ComputeBackend.GPU_METAL }
            assertTrue(metal.compiled, "Metal must be compiled into GgmlRuntime.framework")
            assertFalse(metal.available, "the simulator's Metal device must not be offered")
            assertEquals(0, metal.deviceCount)
            assertFalse(ComputeBackend.GPU_METAL in KggmlRuntime.availableBackends())
        }
    }

    @Test
    fun autoAndMetalResolveToTheCpuInTheSimulator() {
        KggmlRuntime.acquire().use {
            assertEquals(ComputeBackend.CPU_ONLY, KggmlRuntime.resolveBackend(ComputeBackend.AUTO))
            assertEquals(ComputeBackend.CPU_ONLY, KggmlRuntime.resolveBackend(ComputeBackend.GPU_METAL))
            val e = assertFailsWith<BackendUnavailableException> {
                KggmlRuntime.resolveBackend(ComputeBackend.GPU_METAL, allowFallback = false)
            }
            assertEquals(ComputeBackend.GPU_METAL, e.backend)
        }
    }
}
