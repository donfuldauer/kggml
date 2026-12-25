package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.ComputeBackend
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/** When the Whisper Studio installs the background fallback of a loaded model (#551). */
@OptIn(ExperimentalCoroutinesApi::class)
class WhisperStudioBackgroundFallbackTest {
    @Test
    fun everyInferenceStartsWithTheFallbackInstalled() = runTest {
        // Installing it queues the move to the CPU when the app went to the background while the model loaded.
        val factory = FakeTranscriberFactory()
        val controller = WhisperStudioController(
            scope = CoroutineScope(StandardTestDispatcher(testScheduler) + Job()),
            factory = factory,
            capture = FakeAudioCapture(),
            readFile = { wavBytes(ShortArray(16_000)) },
            ioDispatcher = StandardTestDispatcher(testScheduler),
            initialModelPath = "/models/ggml-tiny.en.bin",
        )
        controller.setFilePath("/a.wav")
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
}
