package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.runtime.KggmlRuntime
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import platform.Foundation.NSProcessInfo
import platform.Foundation.NSTemporaryDirectory

/**
 * #242: in the iOS simulator the runtime offers no Metal device, so diffusion's `AUTO` resolves to the CPU and an
 * explicit `GPU_METAL` falls back to it, or throws without fallback. No diffusion model fixture is small enough to
 * generate with here, so the loads use a missing file: what matters is the backend chosen before the load. Runs only
 * in the simulator (`iosSimulatorArm64Test`).
 */
class IosSimulatorDiffusionBackendTest {
    private val missing = NSTemporaryDirectory() + "kggml-diffusion-sim-" + NSProcessInfo.processInfo.globallyUniqueString + ".gguf"

    private fun nativeTest(block: suspend () -> Unit) = runTest(timeout = 120.seconds) { withContext(Dispatchers.Default) { block() } }

    @Test
    fun autoAndMetalResolveToTheCpu() {
        KggmlRuntime.acquire().use {
            val available = platformAvailableBackends()
            assertFalse(ComputeBackend.GPU_METAL in available)
            val autoCandidates = available - platformDiffusionAutoExcludedBackends()
            assertEquals(ComputeBackend.CPU_ONLY, ComputeBackend.resolve(ComputeBackend.AUTO, autoCandidates))
            assertEquals(ComputeBackend.CPU_ONLY, ComputeBackend.resolve(ComputeBackend.GPU_METAL, available))
        }
    }

    @Test
    fun autoAndFallingBackMetalReachTheLoad() = nativeTest {
        for (requested in listOf(ComputeBackend.AUTO, ComputeBackend.GPU_METAL)) {
            // A missing file, not a missing backend: the request resolved to the CPU and got as far as the load.
            assertFailsWith<ModelLoadException>("$requested") { DiffusionEngine(missing, BackendConfig(backend = requested)) }
        }
    }

    @Test
    fun explicitMetalWithoutFallbackIsUnavailable() = nativeTest {
        val e = assertFailsWith<BackendUnavailableException> {
            DiffusionEngine(missing, BackendConfig(ComputeBackend.GPU_METAL), DiffusionEngineOptions(allowBackendFallback = false))
        }
        assertEquals(ComputeBackend.GPU_METAL, e.backend)
    }
}
