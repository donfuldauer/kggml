package com.donfuldauer.kggml.runtime

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InternalKggmlApi
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/** Deterministic [BackendDiagnostics] for the tracker and the engines' tests. */
@OptIn(InternalKggmlApi::class)
internal class FakeBackendDiagnostics(
    var reasons: Map<ComputeBackend, String> = emptyMap(),
    var accelerators: List<ComputeBackend> = emptyList(),
    var devices: Map<ComputeBackend, List<String>> = emptyMap(),
    var failing: Boolean = false,
) : BackendDiagnostics {
    val logged: MutableList<String> = mutableListOf()

    override fun unavailableReason(backend: ComputeBackend): String? = check().let { reasons[backend] }

    override fun unavailableAccelerators(): List<ComputeBackend> = check().let { accelerators }

    override fun deviceName(backend: ComputeBackend, index: Int): String? = check().let { devices[backend]?.getOrNull(index) }

    override fun log(message: String) {
        check()
        logged += message
    }

    private fun check() {
        if (failing) throw IllegalStateException("runtime unavailable")
    }
}

@OptIn(InternalKggmlApi::class)
class BackendFallbackTrackerTest {
    private val powerVr = "PowerVR excluded (set KGGML_VULKAN_ALLOW_POWERVR=1 to allow): PowerVR C-Series CXTP-48-1536"
    private val diagnostics = FakeBackendDiagnostics(reasons = mapOf(ComputeBackend.GPU_VULKAN to powerVr))

    @Test
    fun requestedBackendInUseHasNoReasonAndLogsNothing() {
        val tracker = BackendFallbackTracker(ComputeBackend.GPU_VULKAN, diagnostics)
        tracker.resolved(ComputeBackend.GPU_VULKAN, setOf(ComputeBackend.GPU_VULKAN))
        assertNull(tracker.finish(ComputeBackend.GPU_VULKAN))
        assertEquals(emptyList(), diagnostics.logged)
    }

    @Test
    fun unavailableBackendReportsTheRuntimeReasonAndLogsOneLine() {
        val tracker = BackendFallbackTracker(ComputeBackend.GPU_VULKAN, diagnostics)
        tracker.resolved(ComputeBackend.CPU_ONLY, emptySet())
        assertEquals(powerVr, tracker.finish(ComputeBackend.CPU_ONLY))
        assertEquals(listOf("GPU_VULKAN requested, using CPU_ONLY: $powerVr"), diagnostics.logged)
    }

    @Test
    fun fallbackChainJoinsTheReasonsOfEverySkippedBackend() {
        diagnostics.reasons = mapOf(
            ComputeBackend.NPU_COREML to "CoreML needs Metal: Metal excluded: simulator",
            ComputeBackend.GPU_METAL to "Metal excluded: simulator",
        )
        val tracker = BackendFallbackTracker(ComputeBackend.NPU_COREML, diagnostics)
        tracker.resolved(ComputeBackend.CPU_ONLY, emptySet())
        assertEquals("CoreML needs Metal: Metal excluded: simulator; Metal excluded: simulator", tracker.finish(ComputeBackend.CPU_ONLY))
    }

    @Test
    fun warmUpFailureIsTheReason() {
        val tracker = BackendFallbackTracker(ComputeBackend.GPU_VULKAN, diagnostics)
        tracker.resolved(ComputeBackend.GPU_VULKAN, setOf(ComputeBackend.GPU_VULKAN))
        tracker.failed(ComputeBackend.GPU_VULKAN) { "Vulkan backend failed the load-time warm-up: ErrorUnknown" }
        assertEquals("Vulkan backend failed the load-time warm-up: ErrorUnknown", tracker.finish(ComputeBackend.CPU_ONLY))
        tracker.failed(ComputeBackend.GPU_VULKAN) { " " }
        assertEquals(
            "Vulkan backend failed the load-time warm-up: ErrorUnknown; GPU_VULKAN failed to load",
            tracker.finish(ComputeBackend.CPU_ONLY),
        )
        tracker.failed(ComputeBackend.GPU_METAL) { throw IllegalStateException("no diagnostic") }
        assertEquals(
            "Vulkan backend failed the load-time warm-up: ErrorUnknown; GPU_VULKAN failed to load; GPU_METAL failed to load",
            tracker.finish(ComputeBackend.CPU_ONLY),
        )
    }

    @Test
    fun missingRuntimeReasonFallsBackToAGenericOne() {
        val tracker = BackendFallbackTracker(ComputeBackend.GPU_OPENCL, diagnostics)
        tracker.resolved(ComputeBackend.CPU_ONLY, emptySet())
        assertEquals("GPU_OPENCL is not available", tracker.finish(ComputeBackend.CPU_ONLY))
        // A backend the engine reports on its own, without any recorded step.
        assertEquals(
            "GPU_OPENCL is not available",
            BackendFallbackTracker(ComputeBackend.GPU_OPENCL, diagnostics).finish(ComputeBackend.CPU_ONLY),
        )
    }

    @Test
    fun autoPolicyReasonOnlyWhenItLeftOutAnAvailableAccelerator() {
        val policy = "AUTO prefers the CPU for Whisper on Android"
        val withGpu = BackendFallbackTracker(ComputeBackend.AUTO, diagnostics)
        withGpu.resolved(ComputeBackend.CPU_ONLY, setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_OPENCL), policy)
        assertEquals(policy, withGpu.finish(ComputeBackend.CPU_ONLY))

        diagnostics.accelerators = listOf(ComputeBackend.GPU_VULKAN)
        val withoutGpu = BackendFallbackTracker(ComputeBackend.AUTO, diagnostics)
        withoutGpu.resolved(ComputeBackend.CPU_ONLY, setOf(ComputeBackend.CPU_ONLY), policy)
        assertEquals(powerVr, withoutGpu.finish(ComputeBackend.CPU_ONLY))
        assertEquals("AUTO requested, using CPU_ONLY: $powerVr", diagnostics.logged.last())
    }

    @Test
    fun autoOnTheCpuWithoutAnyAcceleratorHasNoReason() {
        val tracker = BackendFallbackTracker(ComputeBackend.AUTO, diagnostics)
        tracker.resolved(ComputeBackend.CPU_ONLY, setOf(ComputeBackend.CPU_ONLY))
        assertNull(tracker.finish(ComputeBackend.CPU_ONLY))
        assertEquals(emptyList(), diagnostics.logged)
    }

    @Test
    fun autoOnAGpuHasNoReasonUnlessALoadFellBack() {
        val onGpu = BackendFallbackTracker(ComputeBackend.AUTO, diagnostics)
        onGpu.resolved(ComputeBackend.GPU_METAL, setOf(ComputeBackend.GPU_METAL))
        assertNull(onGpu.finish(ComputeBackend.GPU_METAL))

        val warmUp = BackendFallbackTracker(ComputeBackend.AUTO, diagnostics)
        warmUp.resolved(ComputeBackend.GPU_VULKAN, setOf(ComputeBackend.GPU_VULKAN))
        warmUp.failed(ComputeBackend.GPU_VULKAN) { "Vulkan backend failed the load-time warm-up: x" }
        assertEquals("Vulkan backend failed the load-time warm-up: x", warmUp.finish(ComputeBackend.CPU_ONLY))
    }

    @Test
    fun failingDiagnosticsNeverFailTheLoad() {
        diagnostics.failing = true
        val tracker = BackendFallbackTracker(ComputeBackend.GPU_VULKAN, diagnostics)
        tracker.resolved(ComputeBackend.CPU_ONLY, emptySet())
        assertEquals("GPU_VULKAN is not available", tracker.finish(ComputeBackend.CPU_ONLY))
        val auto = BackendFallbackTracker(ComputeBackend.AUTO, diagnostics)
        auto.resolved(ComputeBackend.CPU_ONLY, setOf(ComputeBackend.CPU_ONLY))
        assertNull(auto.finish(ComputeBackend.CPU_ONLY))
        assertNull(BackendFallbackTracker.activeDeviceName(ComputeBackend.GPU_VULKAN, 0, diagnostics))
    }

    @Test
    fun noteAddsAnEngineReason() {
        val tracker = BackendFallbackTracker(ComputeBackend.NPU_COREML, diagnostics)
        tracker.resolved(ComputeBackend.NPU_COREML, setOf(ComputeBackend.NPU_COREML))
        tracker.note("Core ML encoder model not found")
        assertEquals("Core ML encoder model not found", tracker.finish(ComputeBackend.GPU_METAL))
    }

    @Test
    fun activeDeviceNameIsTheGpuDeviceAndNullOnTheCpu() {
        diagnostics.devices = mapOf(
            ComputeBackend.GPU_VULKAN to listOf("Adreno (TM) 730", "llvmpipe"),
            ComputeBackend.GPU_METAL to listOf("Apple M2"),
        )
        assertEquals("llvmpipe", BackendFallbackTracker.activeDeviceName(ComputeBackend.GPU_VULKAN, 1, diagnostics))
        assertEquals("Apple M2", BackendFallbackTracker.activeDeviceName(ComputeBackend.NPU_COREML, 0, diagnostics))
        assertNull(BackendFallbackTracker.activeDeviceName(ComputeBackend.GPU_VULKAN, 2, diagnostics))
        assertNull(BackendFallbackTracker.activeDeviceName(ComputeBackend.CPU_ONLY, 0, diagnostics))
        assertNull(BackendFallbackTracker.activeDeviceName(ComputeBackend.GPU_OPENCL, 0, diagnostics))
    }
}
