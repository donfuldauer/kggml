package com.donfuldauer.kggml.samples.showcase

import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.samples.showcase.diffusion.DiffusionActivity
import com.donfuldauer.kggml.samples.showcase.diffusion.DiffusionStudioController
import com.donfuldauer.kggml.samples.showcase.diffusion.FakeImageGeneratorFactory
import com.donfuldauer.kggml.samples.showcase.diffusion.FakeResultUpscalerFactory
import com.donfuldauer.kggml.samples.showcase.llm.FakeChatModelFactory
import com.donfuldauer.kggml.samples.showcase.llm.FakeImageSource
import com.donfuldauer.kggml.samples.showcase.llm.LlmChatController
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/**
 * Closing a controller while its work runs, with the [ResidentModels] staying open. Regression: the work still leased
 * the engine, so `close()` could not remove it and it stayed resident after its controller was gone.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class ControllerCloseTest {
    private val residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver())

    private fun TestScope.dispatcher() = StandardTestDispatcher(testScheduler)

    private fun TestScope.diffusionStudio(generators: FakeImageGeneratorFactory, upscalers: FakeResultUpscalerFactory) =
        DiffusionStudioController(
            scope = CoroutineScope(dispatcher() + Job()),
            factory = generators,
            residents = residents,
            ioDispatcher = dispatcher(),
            writeFile = { _, _ -> },
            exportDirectory = "/exports",
            initialModelPath = "/models/sd15.gguf",
            upscalerFactory = upscalers,
        ).apply { setPrompt("a cat") }

    @Test
    fun closeDuringAReplyReleasesTheEngine() = runTest {
        val factory = FakeChatModelFactory { it.tokenGate = Channel(Channel.UNLIMITED) }
        val controller = LlmChatController(
            scope = CoroutineScope(dispatcher() + Job()),
            factory = factory,
            residents = residents,
            ioDispatcher = dispatcher(),
            imageSource = FakeImageSource(),
            readFile = { ByteArray(0) },
            initialModelPath = "/models/qwen.gguf",
        )
        controller.setDraft("hi")
        controller.send()
        advanceUntilIdle()
        assertTrue(controller.state.value.isBusy)
        controller.close()
        advanceUntilIdle()
        assertTrue(factory.opened.single().closed)
        assertTrue(residents.state.value.entries.isEmpty())
    }

    @Test
    fun closeDuringAGenerationReleasesTheEngine() = runTest {
        val generators = FakeImageGeneratorFactory { it.stepGate = Channel(Channel.UNLIMITED) }
        val controller = diffusionStudio(generators, FakeResultUpscalerFactory())
        controller.generate()
        advanceUntilIdle()
        assertEquals(DiffusionActivity.GENERATING, controller.state.value.activity)
        controller.close()
        advanceUntilIdle()
        assertTrue(generators.opened.single().closed)
        assertTrue(residents.state.value.entries.isEmpty())
    }

    @Test
    fun closeDuringAnUpscaleReleasesTheEngineAndTheUpscaler() = runTest {
        val generators = FakeImageGeneratorFactory()
        val upscalers = FakeResultUpscalerFactory { it.tileGate = Channel(Channel.UNLIMITED) }
        val controller = diffusionStudio(generators, upscalers)
        controller.useUpscaler("/models/RealESRGAN_x4plus.pth")
        controller.generate()
        advanceUntilIdle()
        controller.upscale()
        advanceUntilIdle()
        assertEquals(DiffusionActivity.UPSCALING, controller.state.value.activity)
        controller.close()
        advanceUntilIdle()
        assertTrue(generators.opened.single().closed)
        assertTrue(upscalers.opened.single().closed)
        assertTrue(residents.state.value.entries.isEmpty())
    }
}
