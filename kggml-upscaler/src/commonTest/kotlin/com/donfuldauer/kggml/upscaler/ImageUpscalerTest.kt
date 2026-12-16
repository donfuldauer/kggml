package com.donfuldauer.kggml.upscaler

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.OutOfMemoryException
import com.donfuldauer.kggml.testing.FakeBackendDiagnostics
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest

/** [ImageUpscaler] over [FakeUpscalerBridge]: validation, events, failures, backend selection (#292). */
class ImageUpscalerTest {
    private val image = FakeUpscalerBridge.rgb(8, 6)

    @Test
    fun upscalesByTheModelScaleAndPassesTheCallersPixelArray() = runTest {
        val bridge = FakeUpscalerBridge(scale = 2)
        val upscaler = openTestUpscaler(bridge)
        assertEquals(2, upscaler.scale)
        assertEquals(4, upscaler.threads)
        assertFalse(upscaler.usesGpu)
        val out = upscaler.upscaleImage(image)
        assertEquals(16, out.width)
        assertEquals(12, out.height)
        assertEquals(out.pixels[out.offsetOf(3, 5)], image.pixels[image.offsetOf(1, 2)])
        assertSame(image.pixels, bridge.upscales.items.single().input.pixels, "no Kotlin-side copy (rule 4)")
        assertEquals(1, bridge.imagesAllocated.load())
        assertEquals(1, bridge.imagesFreed.load())
        upscaler.closeAndAwait()
        assertTrue(bridge.live.isEmpty())
    }

    @Test
    fun progressIsReportedPerTileThenTheImage() = runTest {
        val upscaler = openTestUpscaler(FakeUpscalerBridge(tiles = 3))
        val events = upscaler.upscale(image).toList()
        assertEquals(
            listOf(0, 1, 2, 3),
            events.filterIsInstance<UpscaleEvent.Progress>().map { it.tile },
        )
        assertTrue(events.filterIsInstance<UpscaleEvent.Progress>().all { it.totalTiles == 3 && it.secondsPerTile == 0.25f })
        assertIs<UpscaleEvent.Completed>(events.last())
        val seen = mutableListOf<UpscaleEvent.Progress>()
        upscaler.upscaleImage(image) { seen += it }
        assertEquals(4, seen.size)
        upscaler.close()
    }

    @Test
    fun noTilesNoProgress() = runTest {
        val upscaler = openTestUpscaler(FakeUpscalerBridge(tiles = 0))
        val events = upscaler.upscale(image).toList()
        assertEquals(1, events.size)
        assertIs<UpscaleEvent.Completed>(events.single())
        upscaler.close()
    }

    @Test
    fun tooLargeOutputsFailBeforeAnyNativeCall() = runTest {
        val bridge = FakeUpscalerBridge(scale = 4)
        val upscaler = openTestUpscaler(bridge)
        val wide = UpscalerImage(ImageUpscaler.MAX_OUTPUT_DIMENSION / 4 + 1, 1, ByteArray((ImageUpscaler.MAX_OUTPUT_DIMENSION / 4 + 1) * 3))
        val error = assertFailsWith<IllegalArgumentException> { upscaler.upscale(wide) }
        assertContains(error.message.orEmpty(), "16384")
        val tall = UpscalerImage(1, ImageUpscaler.MAX_OUTPUT_DIMENSION / 4 + 1, ByteArray((ImageUpscaler.MAX_OUTPUT_DIMENSION / 4 + 1) * 3))
        assertFailsWith<IllegalArgumentException> { upscaler.upscale(tall) }
        // The largest allowed size passes the check (4096 x 4 = 16384).
        val edge = UpscalerImage(ImageUpscaler.MAX_OUTPUT_DIMENSION / 4, 1, ByteArray(ImageUpscaler.MAX_OUTPUT_DIMENSION / 4 * 3))
        assertEquals(ImageUpscaler.MAX_OUTPUT_DIMENSION, upscaler.upscaleImage(edge).width)
        assertEquals(1, bridge.upscales.items.size)
        upscaler.close()
    }

    @Test
    fun aClosedUpscalerRejectsCalls() = runTest {
        val bridge = FakeUpscalerBridge()
        val upscaler = openTestUpscaler(bridge)
        upscaler.close()
        assertTrue(upscaler.isClosed)
        assertFailsWith<IllegalStateException> { upscaler.upscale(image) }
        assertTrue(bridge.upscales.items.isEmpty())
    }

    @Test
    fun wrongOutputDimensionsAreANativeFailure() = runTest {
        val bridge = FakeUpscalerBridge(scale = 2, imageDims = { Triple(it.width * 4, it.height * 4, 3) })
        val upscaler = openTestUpscaler(bridge)
        val error = (upscaler.upscale(image).toList().last() as UpscaleEvent.Error).exception
        assertIs<NativeFailureException>(error)
        assertContains(error.message.orEmpty(), "expected 16x12x3")
        assertEquals(bridge.imagesAllocated.load(), bridge.imagesFreed.load())
        upscaler.close()
    }

    @Test
    fun nativeFailuresBecomeTypedErrors() = runTest {
        val bridge = FakeUpscalerBridge(upscaleStatus = UpscalerStatus.OUT_OF_MEMORY)
        val upscaler = openTestUpscaler(bridge)
        val error = (upscaler.upscale(image).toList().last() as UpscaleEvent.Error).exception
        assertIs<OutOfMemoryException>(error)
        assertContains(error.message.orEmpty(), "kggml_upscaler_upscale failed")
        assertFailsWith<OutOfMemoryException> { upscaler.upscaleImage(image) }
        upscaler.close()
    }

    @Test
    fun abortActiveUpscaleEndsWithACancelledError() = runTest {
        lateinit var upscaler: ImageUpscaler
        val bridge = FakeUpscalerBridge(tiles = 5, onTile = { _, _, tile -> if (tile == 2) upscaler.abortActiveUpscale() })
        upscaler = openTestUpscaler(bridge)
        val error = (upscaler.upscale(image).toList().last() as UpscaleEvent.Error).exception
        assertIs<InferenceCancelledException>(error)
        assertEquals(listOf(2), bridge.cancelledAtTile.items)
        // Usable afterwards: the latch is cleared on entry.
        bridge.onTile = { _, _, _ -> }
        assertEquals(32, upscaler.upscaleImage(image).width)
        assertFalse(upscaler.abortActiveUpscale(), "nothing is running")
        upscaler.close()
    }

    @Test
    fun loadFailuresAreTypedAndFreeNothingTwice() = runTest {
        val bridge = FakeUpscalerBridge(createStatus = { UpscalerStatus.MODEL_LOAD_FAILED }, createError = { "not an ESRGAN model" })
        val error = assertFailsWith<ModelLoadException> { openTestUpscaler(bridge) }
        assertContains(error.message.orEmpty(), "not an ESRGAN model")
        assertTrue(bridge.live.isEmpty())

        val badScale = FakeUpscalerBridge(scale = 3)
        assertFailsWith<ModelLoadException> { openTestUpscaler(badScale) }
        assertTrue(badScale.live.isEmpty(), "the native upscaler is freed when its info is unusable")
    }

    @Test
    fun backendFallsBackToTheCpuWithTheNativeReason() = runTest {
        val bridge = FakeUpscalerBridge(
            createStatus = { if (it == UpscalerBackendKind.VULKAN) UpscalerStatus.BACKEND_UNAVAILABLE else UpscalerStatus.OK },
            createError = { "Vulkan device 0 not found" },
        )
        val upscaler = openTestUpscaler(
            bridge,
            BackendConfig(ComputeBackend.GPU_VULKAN),
            setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN),
        )
        assertEquals(ComputeBackend.CPU_ONLY, upscaler.activeBackend)
        assertEquals("Vulkan device 0 not found", upscaler.backendFallbackReason)
        assertEquals(listOf(UpscalerBackendKind.VULKAN, UpscalerBackendKind.CPU), bridge.creates.items.map { it.backend })
        upscaler.close()

        val strict = FakeUpscalerBridge(createStatus = { UpscalerStatus.BACKEND_UNAVAILABLE })
        assertFailsWith<BackendUnavailableException> {
            openTestUpscaler(
                strict,
                BackendConfig(ComputeBackend.GPU_VULKAN),
                setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN),
                ImageUpscalerOptions(allowBackendFallback = false),
            )
        }
    }

    @Test
    fun theRequestedGpuIsUsedWithItsDeviceName() = runTest {
        val diagnostics = FakeBackendDiagnostics(devices = mapOf(ComputeBackend.GPU_VULKAN to listOf("gpu0", "gpu1")))
        val upscaler = openTestUpscaler(
            FakeUpscalerBridge(),
            BackendConfig(ComputeBackend.GPU_VULKAN),
            setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN),
            ImageUpscalerOptions(gpuDevice = 1),
            diagnostics = diagnostics,
        )
        assertEquals(ComputeBackend.GPU_VULKAN, upscaler.activeBackend)
        assertTrue(upscaler.usesGpu)
        assertNull(upscaler.backendFallbackReason)
        assertEquals("gpu1", upscaler.activeDeviceName)
        upscaler.close()
    }

    @Test
    fun autoSkipsExcludedBackends() = runTest {
        val bridge = FakeUpscalerBridge()
        val upscaler = openTestUpscaler(
            bridge,
            BackendConfig.DEFAULT,
            setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_OPENCL),
            autoExcluded = setOf(ComputeBackend.GPU_OPENCL),
        )
        assertEquals(ComputeBackend.CPU_ONLY, upscaler.activeBackend)
        assertEquals(UpscalerBackendKind.CPU, bridge.creates.items.single().backend)
        assertContains(upscaler.backendFallbackReason.orEmpty(), "AUTO skips GPU_OPENCL")
        upscaler.close()
    }

    @Test
    fun paramsMapTheBackendConfig() = runTest {
        val bridge = FakeUpscalerBridge()
        val upscaler = openTestUpscaler(
            bridge,
            BackendConfig(ComputeBackend.GPU_VULKAN, gpuLayers = 0, cpuThreads = 3),
            setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_VULKAN),
            ImageUpscalerOptions(tileSize = 64, gpuDevice = 2),
            modelPath = "/m/x.pth",
        )
        val p = bridge.creates.items.single()
        assertEquals(RawUpscalerParams("/m/x.pth", UpscalerBackendKind.VULKAN, 2, 3, 64, offloadParamsToCpu = true), p)
        assertFalse(upscaler.params(ComputeBackend.CPU_ONLY).offloadParamsToCpu, "never offloads on the CPU")
        upscaler.close()

        val autoThreads = FakeUpscalerBridge()
        openTestUpscaler(autoThreads).close()
        assertEquals(0, autoThreads.creates.items.single().threads, "AUTO_THREADS = performance cores natively")
        assertFalse(autoThreads.creates.items.single().offloadParamsToCpu)
    }

    @Test
    fun nativeInfoComesFromTheBridge() {
        val info = ImageUpscaler.nativeInfo(FakeUpscalerBridge())
        assertEquals(UpscalerNativeInfo("1.0.0", "fake-sd", "0".repeat(40)), info)
    }
}
