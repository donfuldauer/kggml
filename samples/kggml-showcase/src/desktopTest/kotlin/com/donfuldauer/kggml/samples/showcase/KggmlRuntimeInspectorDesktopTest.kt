package com.donfuldauer.kggml.samples.showcase

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.runtime.KggmlRuntime
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlin.test.fail

/**
 * Runs the production [KggmlRuntimeInspector] against the real JNI runtime (loaded from the published
 * `kggml-runtime` jar's bundled native libraries or an explicit `-Dkggml.native.path`).
 */
class KggmlRuntimeInspectorDesktopTest {
    private val requireNative = System.getProperty("kggml.test.requireNative").toBoolean()
    private val requireRuntime = requireNative || System.getProperty("kggml.test.requireRuntime").toBoolean()
    private val nativeAvailable = runCatching { KggmlRuntime.info() }.isSuccess

    @Test
    fun inspectorReflectsTheHostRuntime() {
        if (requireRuntime &&
            !nativeAvailable
        ) {
            fail(
                "native runtime is required (-Pkggml.requireRuntime=true / -Pkggml.requireNative=true) but KggmlRuntime failed to load",
            )
        }
        val state = loadInspectorState(KggmlRuntimeInspector)
        if (nativeAvailable) {
            assertIs<BackendInspectorState.Ready>(state, "unexpected state: $state")
            val cpu = state.rows.single { it.backend == ComputeBackend.CPU_ONLY }
            assertEquals(BackendStatus.AVAILABLE, cpu.status)
            assertEquals(listOf("CPU", "Metal", "Vulkan", "OpenCL", "Core ML"), state.rows.map { it.label })
            assertTrue(state.recommendedThreadCount in 1..state.hardwareThreadCount)
            assertFalse(state.info.runtimeVersion.isBlank())
            assertEquals(40, state.info.ggmlCommit.length)
        } else {
            assertIs<BackendInspectorState.Failed>(state, "unexpected state: $state")
            assertTrue(state.message.isNotBlank())
        }
    }
}
