package com.donfuldauer.kggml.samples.showcase.whisper

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/**
 * Whisper Studio's stream chunk size picker (#506): a model with chunk sizes to choose (Nemotron 3.5 ASR) shows them
 * once loaded, a choice opens the model again with `TranscribeEngineOptions.streamChunkMs`, and another model goes
 * back to its default.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class WhisperStudioStreamChunkTest {
    private class Harness(scope: TestScope, sizes: List<Int> = NEMOTRON_CHUNKS) {
        val factory = FakeTranscriberFactory(streamChunkSizesMs = sizes)
        val capture = FakeAudioCapture()
        val controller = WhisperStudioController(
            // Not backgroundScope: advanceUntilIdle() only drives foreground tasks.
            scope = CoroutineScope(StandardTestDispatcher(scope.testScheduler) + Job()),
            factory = factory,
            capture = capture,
            readFile = { throw IllegalArgumentException("No such file: $it") },
            ioDispatcher = StandardTestDispatcher(scope.testScheduler),
            initialModelPath = NEMOTRON,
            timeSource = scope.testScheduler.timeSource,
        )
        val state get() = controller.state.value
        val transcriber get() = factory.opened.last()

        /** One live dictation of a single 100 ms chunk, stopped so its turn is committed. */
        fun TestScope.dictate() {
            controller.startLive()
            advanceUntilIdle()
            capture.sendMs(100)
            advanceUntilIdle()
            controller.stop()
            advanceUntilIdle()
        }
    }

    private companion object {
        const val NEMOTRON = "/models/nemotron-3.5-asr-streaming-0.6b-Q4_K_M.gguf"
        val NEMOTRON_CHUNKS = listOf(1120, 560, 320, 80)
    }

    @Test
    fun theLoadedModelsChunkSizesAreOfferedWithItsDefaultSelected() = runTest {
        val h = Harness(this)
        assertEquals(emptyList(), h.state.streamChunkSizesMs, "unknown before the model is loaded")
        h.controller.selectStreamChunk(320)
        assertNull(h.state.streamChunkMs, "no size to choose before the model is loaded")
        with(h) { dictate() }
        assertEquals(NEMOTRON_CHUNKS, h.state.streamChunkSizesMs)
        assertNull(h.state.streamChunkMs)
        assertEquals(1120, h.state.effectiveStreamChunkMs, "the default is the first size")
        assertNull(h.transcriber.streamChunkMs, "opened with the model's default")
        assertTrue(h.state.committed.isNotEmpty())
    }

    @Test
    fun choosingAChunkSizeOpensTheLoadedModelAgainWithIt() = runTest {
        val h = Harness(this)
        with(h) { dictate() }
        val first = h.transcriber
        h.controller.selectStreamChunk(320)
        advanceUntilIdle()
        assertEquals(2, h.factory.opened.size, "the chunk size is a construction option: the model is opened again")
        assertTrue(first.closed)
        assertEquals(320, h.transcriber.streamChunkMs)
        assertEquals(320, h.state.streamChunkMs)
        assertEquals(320, h.state.effectiveStreamChunkMs)

        // The same choice again, or one the model does not offer, changes nothing.
        h.controller.selectStreamChunk(320)
        h.controller.selectStreamChunk(100)
        advanceUntilIdle()
        assertEquals(2, h.factory.opened.size)
        assertEquals(320, h.state.streamChunkMs)

        // Dictation keeps the engine opened with the chosen size; the default opens it again without one.
        with(h) { dictate() }
        assertEquals(2, h.factory.opened.size)
        h.controller.selectStreamChunk(null)
        advanceUntilIdle()
        assertEquals(3, h.factory.opened.size)
        assertNull(h.transcriber.streamChunkMs)
        assertEquals(1120, h.state.effectiveStreamChunkMs)
    }

    @Test
    fun anotherModelForgetsTheChunkSizeChosenForThePreviousOne() = runTest {
        val h = Harness(this)
        with(h) { dictate() }
        h.controller.selectStreamChunk(80)
        advanceUntilIdle()
        assertEquals(80, h.transcriber.streamChunkMs)

        h.controller.setModelPath("/models/parakeet-tdt-0.6b-v3-Q4_K_M.gguf")
        assertNull(h.state.streamChunkMs, "a size of one model is never passed to another (it would fail to load)")
        assertEquals(emptyList(), h.state.streamChunkSizesMs)
        h.factory.streamChunkSizesMs = emptyList() // Parakeet TDT v3: no size to choose
        with(h) { dictate() }
        assertNull(h.state.error)
        assertNull(h.transcriber.streamChunkMs)
        assertEquals(emptyList(), h.state.streamChunkSizesMs, "no picker for a model without chunk sizes")
    }

    @Test
    fun theChunkSizeCannotChangeWhileBusy() = runTest {
        val h = Harness(this)
        with(h) { dictate() }
        h.controller.startLive()
        advanceUntilIdle()
        h.controller.selectStreamChunk(560)
        assertNull(h.state.streamChunkMs, "the running stream keeps its engine")
        h.controller.stop()
        advanceUntilIdle()
        assertEquals(1, h.factory.opened.size)
    }
}
