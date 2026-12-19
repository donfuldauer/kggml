package com.donfuldauer.kggml.samples.showcase.diffusion

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.diffusion.DiffusionPreviewMode
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/** Live previews (#410) in the Diffusion Image Studio, with the deterministic [FakeImageGenerator]. */
@OptIn(ExperimentalCoroutinesApi::class)
class DiffusionStudioPreviewTest {
    @OptIn(ExperimentalKggmlApi::class)
    @Test
    fun livePreviewsAreShownWhileDenoisingAndClearedAfterwards() = runTest {
        val gate = Channel<Unit>(Channel.UNLIMITED)
        val factory = FakeImageGeneratorFactory { it.stepGate = gate }
        val controller = DiffusionStudioController(
            scope = CoroutineScope(StandardTestDispatcher(testScheduler) + Job()),
            factory = factory,
            residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver()),
            ioDispatcher = StandardTestDispatcher(testScheduler),
            writeFile = { _, _ -> },
            exportDirectory = "/exports",
            initialModelPath = "/models/sd15.gguf",
            random = Random(7),
        )
        val state = { controller.state.value }
        controller.setSteps(3)
        controller.setSize(256)
        assertTrue(state().livePreview, "live previews are on by default")
        controller.generate()
        advanceUntilIdle()
        assertNull(state().preview, "no preview before the first step")
        gate.send(Unit)
        advanceUntilIdle()
        val preview = assertNotNull(state().preview)
        assertEquals(1, preview.step)
        assertEquals(3, preview.totalSteps)
        assertContentEquals(fakeImage(256, 256, 1).pixels, preview.image.pixels)
        val generator = factory.opened.single()
        val requested = assertNotNull(generator.requests.single().preview)
        assertEquals(DiffusionPreviewMode.PROJECTION, requested.mode)
        assertEquals(1, requested.everySteps)
        repeat(2) { gate.send(Unit) }
        advanceUntilIdle()
        assertNull(state().preview, "the finished image replaces the preview")
        assertNotNull(state().result)

        controller.setLivePreview(false)
        controller.generate()
        repeat(3) { gate.send(Unit) }
        advanceUntilIdle()
        assertNull(generator.requests.last().preview, "no previews requested when switched off")
        assertNull(state().preview)
        controller.close()
    }
}
