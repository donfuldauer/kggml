package com.donfuldauer.kggml.samples.showcase.diffusion

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/** The Diffusion Studio's LoRA field and strength slider (#411). */
@OptIn(ExperimentalCoroutinesApi::class)
class DiffusionStudioLoraTest {
    @OptIn(ExperimentalKggmlApi::class)
    @Test
    fun theLoraPathAndStrengthReachTheEngine() = runTest {
        val factory = FakeImageGeneratorFactory()
        val controller = DiffusionStudioController(
            scope = CoroutineScope(StandardTestDispatcher(testScheduler) + Job()),
            factory = factory,
            residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver()),
            ioDispatcher = StandardTestDispatcher(testScheduler),
            writeFile = { _, _ -> },
            exportDirectory = "/exports",
            initialModelPath = "/m.gguf",
        )
        controller.generate()
        advanceUntilIdle()
        val generator = factory.opened.last()
        assertTrue(generator.requests.single().loras.isEmpty(), "no LoRA by default")

        controller.setLoraPath("  /loras/style.safetensors ")
        controller.setLoraWeight(0.73f)
        assertEquals(0.75f, controller.state.value.loraWeight, "rounded to 0.05")
        controller.generate()
        advanceUntilIdle()
        val lora = generator.requests.last().loras.single()
        assertEquals("/loras/style.safetensors", lora.path)
        assertEquals(0.75f, lora.weight)

        controller.setLoraPath(" ")
        controller.generate()
        advanceUntilIdle()
        assertTrue(generator.requests.last().loras.isEmpty(), "a blank path removes the LoRA")
        controller.close()
    }

    @Test
    fun loraWeightIsClamped() {
        assertEquals(2f, DiffusionStudioController.normalizeLoraWeight(5f))
        assertEquals(-2f, DiffusionStudioController.normalizeLoraWeight(-9f))
        assertEquals(0f, DiffusionStudioController.normalizeLoraWeight(0.01f))
    }
}
