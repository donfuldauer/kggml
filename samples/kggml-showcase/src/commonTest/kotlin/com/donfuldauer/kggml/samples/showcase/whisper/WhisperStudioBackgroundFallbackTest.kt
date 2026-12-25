package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.ComputeBackend
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/** When the Whisper Studio installs the background fallback of a loaded model (#551). */
@OptIn(ExperimentalCoroutinesApi::class)
class WhisperStudioBackgroundFallbackTest {
    private val factory = FakeTranscriberFactory()

    private fun TestScope.studio(factory: FakeTranscriberFactory) = WhisperStudioController(
        scope = CoroutineScope(StandardTestDispatcher(testScheduler) + Job()),
        factory = factory,
        capture = FakeAudioCapture(),
        readFile = { wavBytes(ShortArray(16_000)) },
        ioDispatcher = StandardTestDispatcher(testScheduler),
        initialModelPath = "/models/ggml-tiny.en.bin",
    ).apply { setFilePath("/a.wav") }

    @Test
    fun everyInferenceStartsWithTheFallbackInstalled() = runTest {
        // Installing it queues the move to the CPU when the app went to the background while the model loaded.
        val controller = studio(factory)
        controller.transcribeFile()
        advanceUntilIdle()
        controller.detectFileLanguage()
        advanceUntilIdle()
        val transcriber = factory.opened.single()
        // Kept between calls: a new one would not know the configuration to restore in the foreground.
        assertEquals(1, transcriber.fallbackInstalls)
        assertEquals(0, transcriber.fallbackCloses)

        controller.selectBackend(ComputeBackend.GPU_METAL) // replaces the configuration to restore
        advanceUntilIdle()
        assertEquals(2, transcriber.fallbackInstalls)
        assertEquals(1, transcriber.fallbackCloses)
        controller.startLive()
        advanceUntilIdle()
        assertEquals(listOf(true, true, true), transcriber.fallbackAtInference)
        assertEquals(1, factory.opened.size)
    }

    @Test
    fun aFailedBackendChangeKeepsTheModelObserved() = runTest {
        val controller = studio(factory)
        controller.transcribeFile()
        advanceUntilIdle()
        val transcriber = factory.opened.single()
        transcriber.reinitializeFailure = IllegalStateException("no memory")
        controller.selectBackend(ComputeBackend.GPU_METAL)
        advanceUntilIdle()
        assertEquals("IllegalStateException: no memory", controller.state.value.error)
        assertEquals(2, transcriber.fallbackInstalls)
        assertEquals(1, transcriber.fallbackCloses)

        // The kept model may be the CPU fallback: going back to the first backend opens the model on it again.
        controller.selectBackend(ComputeBackend.AUTO)
        advanceUntilIdle()
        assertEquals(2, factory.opened.size)
        assertEquals(ComputeBackend.AUTO, factory.opened.last().config.backend)
        assertEquals(1, factory.opened.last().fallbackInstalls)
    }

    @Test
    fun nothingRunsOnTheGpuAfterTheCpuReloadFailed() = runTest {
        // The app is in the background: the reload on the CPU fails and the engine keeps its GPU model (#554).
        val factory = FakeTranscriberFactory { it.fallbackFailure = IllegalStateException("no memory") }
        val controller = studio(factory)
        listOf(controller::transcribeFile, controller::detectFileLanguage, controller::startLive).forEach { start ->
            start()
            advanceUntilIdle()
            assertEquals(StudioActivity.IDLE, controller.state.value.activity)
            assertTrue("no memory" in controller.state.value.error.orEmpty(), "${controller.state.value.error}")
        }
        assertTrue(factory.opened.single().usesGpu)
        assertEquals(emptyList(), factory.opened.single().fallbackAtInference)
    }

    @Test
    fun aFailedReturnToTheGpuIsShownWhileDictationContinuesOnTheCpu() = runTest {
        val controller = studio(factory)
        controller.selectBackend(ComputeBackend.CPU_ONLY) // stands for the CPU fallback the engine keeps
        controller.startLive()
        advanceUntilIdle()
        factory.opened.last().reportFallbackFailure(IllegalStateException("no memory"))
        advanceUntilIdle()
        assertEquals("Background fallback failed: IllegalStateException: no memory", controller.state.value.error)
        assertEquals(StudioActivity.LISTENING, controller.state.value.activity)
    }

    @Test
    fun dictationEndsWhenTheModelCannotLeaveTheGpuInTheBackground() = runTest {
        val controller = studio(factory)
        controller.startLive()
        advanceUntilIdle()
        assertTrue(factory.opened.last().usesGpu)
        factory.opened.last().reportFallbackFailure(IllegalStateException("no memory"))
        advanceUntilIdle()
        assertEquals("Background fallback failed: IllegalStateException: no memory", controller.state.value.error)
        assertEquals(StudioActivity.IDLE, controller.state.value.activity)
    }
}
