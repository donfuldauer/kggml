package com.donfuldauer.kggml.samples.showcase.diffusion

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.diffusion.DiffusionImage
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/** The Diffusion Studio's "Sketch / edges" input (#419). */
@OptIn(ExperimentalCoroutinesApi::class, ExperimentalKggmlApi::class)
class DiffusionStudioControlTest {
    private val line = listOf(SketchPoint(0f, 0.5f), SketchPoint(1f, 0.5f))

    private fun TestScope.controller(factory: FakeImageGeneratorFactory) = DiffusionStudioController(
        scope = CoroutineScope(StandardTestDispatcher(testScheduler) + Job()),
        factory = factory,
        residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver()),
        ioDispatcher = StandardTestDispatcher(testScheduler),
        writeFile = { _, _ -> },
        exportDirectory = "/exports",
        initialModelPath = "/m.gguf",
    )

    @Test
    fun aSketchSteersTheImageOnlyWithAControlNet() = runTest {
        val factory = FakeImageGeneratorFactory()
        val controller = controller(factory)
        controller.addSketchStroke(line)
        controller.generate()
        advanceUntilIdle()
        assertNull(factory.opened.single().requests.single().control, "no ControlNet, no control image")

        controller.setControlNetPath(" /control/scribble.safetensors ")
        controller.setControlStrength(0.62f)
        controller.generate()
        advanceUntilIdle()
        assertEquals(listOf(null, "/control/scribble.safetensors"), factory.controlNets, "the engine reloads with it")
        assertTrue(factory.opened.first().awaitedClose)
        val control = assertNotNull(factory.opened.last().requests.single().control)
        assertEquals(0.6f, control.strength)
        assertEquals(rasterizeSketch(listOf(line), 512, 512), control.image)

        controller.clearControl()
        controller.generate()
        advanceUntilIdle()
        assertNull(factory.opened.last().requests.last().control)
        controller.close()
    }

    @Test
    fun theEdgesOfTheResultReplaceTheSketchAndTheOtherWayRound() = runTest {
        val factory = FakeImageGeneratorFactory()
        val controller = controller(factory)
        controller.setControlNetPath("/control/canny.safetensors")
        controller.useResultEdges()
        assertFalse(controller.state.value.isBusy, "nothing to take edges from yet")
        controller.addSketchStroke(line)
        controller.generate()
        advanceUntilIdle()
        val result = assertNotNull(controller.state.value.result).image

        controller.useResultEdges()
        assertEquals(DiffusionActivity.FINDING_EDGES, controller.state.value.activity)
        advanceUntilIdle()
        assertEquals(fakeEdges(result), controller.state.value.edges)
        assertTrue(controller.state.value.sketch.isEmpty())
        controller.generate()
        advanceUntilIdle()
        assertEquals(fakeEdges(result), factory.opened.single().requests.last().control?.image)

        controller.addSketchStroke(emptyList())
        assertNotNull(controller.state.value.edges, "an empty stroke changes nothing")
        controller.addSketchStroke(line)
        assertNull(controller.state.value.edges)

        factory.edgesFailure = NativeFailureException(message = "no edges")
        controller.useResultEdges()
        advanceUntilIdle()
        assertTrue("no edges" in controller.state.value.error.orEmpty(), controller.state.value.error)
        assertEquals(listOf(line), controller.state.value.sketch)
        assertFalse(controller.state.value.isBusy)
        controller.close()
    }

    @Test
    fun aSketchIsDrawnWhiteOnBlackAtTheRequestedSize() {
        fun white(image: DiffusionImage, x: Int, y: Int) = image.pixels[image.offsetOf(x, y)] == (-1).toByte()
        val image = rasterizeSketch(listOf(line, listOf(SketchPoint(1f, 1f))), 256, 128)
        assertEquals(listOf(256, 128, 3), listOf(image.width, image.height, image.channels))
        // 256 px wide: lines are 2 px thick.
        for (x in listOf(0, 100, 255)) {
            assertEquals(listOf(false, true, true, false), (62..65).map { white(image, x, it) }, "column $x")
        }
        assertTrue(white(image, 255, 127), "a one-point stroke is a dot, clipped at the border")
        assertFalse(white(image, 250, 127))
        assertTrue(image.pixels.all { it == 0.toByte() || it == (-1).toByte() })
        // The centre of a small image is a pixel corner: the dot still shows.
        val dot = rasterizeSketch(listOf(listOf(SketchPoint(0.5f, 0.5f))), 128, 128)
        assertTrue(white(dot, 64, 64))
        assertTrue(rasterizeSketch(emptyList(), 8, 8).pixels.all { it == 0.toByte() })
    }

    @Test
    fun largeResultsAreShrunkBeforeFindingEdges() {
        // 4x4 blocks of one colour each, as after a 4x upscale of 2x1 pixels.
        val upscaled = DiffusionImage(8, 4, 3, ByteArray(8 * 4 * 3) { i -> if (i / 3 % 8 < 4) (200 + i % 3).toByte() else 7 })
        val small = upscaled.shrunkTowards(2, 1)
        assertEquals(listOf(2, 1, 3), listOf(small.width, small.height, small.channels))
        assertEquals(listOf(200, 201, 202, 7, 7, 7), small.pixels.map { it.toUByte().toInt() })
        assertSame(upscaled, upscaled.shrunkTowards(5, 4), "less than twice as large")
    }

    @Test
    fun controlStrengthIsClamped() {
        assertEquals(2f, DiffusionStudioController.normalizeControlStrength(9f))
        assertEquals(0f, DiffusionStudioController.normalizeControlStrength(-1f))
        assertEquals(0.9f, DiffusionStudioController.normalizeControlStrength(0.91f))
    }
}
