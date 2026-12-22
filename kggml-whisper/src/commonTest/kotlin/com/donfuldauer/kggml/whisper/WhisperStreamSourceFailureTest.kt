package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionEvent.CommittedSegment
import com.donfuldauer.kggml.core.TranscriptionEvent.Completed
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.InternalCoroutinesApi
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.job
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/** How a [WhisperEngine.transcribeStream] ends when its audio flow fails, or delivers a chunk the pipeline rejects. */
class WhisperStreamSourceFailureTest {
    private suspend fun <T> real(block: suspend CoroutineScope.() -> T): T =
        withContext(Dispatchers.Default) { withTimeout(20.seconds, block) }

    private fun speech(ms: Int) = FloatArray(ms * 16) { if (it % 2 == 0) 0.1f else -0.1f }
    private fun silence(ms: Int) = FloatArray(ms * 16)
    private val noPartials = StreamingOptions(partialStepMs = 0)

    @Test
    fun aTurnReceivedDuringADecodeIsCommittedBeforeTheMalformedChunkError() = runTest {
        val bridge = FakeWhisperBridge()
        val default = bridge.streamSegments
        bridge.streamSegments = { call ->
            // The first turn decodes until the producer has failed, which frees its resampler.
            val deadline = TimeSource.Monotonic.markNow() + 10.seconds
            while (bridge.freedResamplers.items.isEmpty()) check(deadline.hasNotPassedNow()) { "the producer never failed" }
            default(call)
        }
        val engine = openTestEngine(bridge)
        val mono = silence(480) + speech(960) + silence(990)
        val stereo = FloatArray(mono.size * 2) { mono[it / 2] }
        val source = flow {
            emit(stereo)
            awaitCondition { bridge.stateTranscribes.items.size == 1 }
            emit(stereo)
            emit(FloatArray(3))
        }
        val events = real {
            engine.transcribeStream(source, channels = 2, options = noPartials).toList()
        }
        assertEquals(2, events.count { it is CommittedSegment }, "$events")
        assertIs<InvalidInputException>(assertIs<TranscriptionEvent.Error>(events.last()).exception)
        engine.close()
    }

    @Test
    fun timeoutOfTheAudioSourcePropagatesInsteadOfCompleting() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val events = mutableListOf<TranscriptionEvent>()
        val source = flow {
            emit(speech(900))
            withTimeout(50) { awaitCancellation() }
        }
        real {
            assertFailsWith<TimeoutCancellationException> { engine.transcribeStream(source).collect { events += it } }
            ensureActive() // the source's own cancellation, not the collector's
        }
        assertTrue(events.none { it is Completed || it is TranscriptionEvent.Error }, "$events")
        awaitCondition { bridge.liveStateCount == 0 }
        engine.close()
    }

    @OptIn(InternalCoroutinesApi::class)
    @Test
    fun anUnexpectedFailureOfTheAudioSourceIsNeverPrecededByCompleted() = runTest {
        val engine = openTestEngine(FakeWhisperBridge())
        val completed = CompletableDeferred<Unit>()
        val source = flow {
            // Runs after the producer has ended and before its failure cancels the collection: gives the consumer time to
            // take the failed source for the end of the audio.
            currentCoroutineContext().job.invokeOnCompletion(onCancelling = true) {
                val deadline = TimeSource.Monotonic.markNow() + 300.milliseconds
                while (!completed.isCompleted && deadline.hasNotPassedNow()) { // the consumer runs on another thread
                }
            }
            emit(silence(100))
            throw IllegalStateException("microphone gone")
        }
        val events = mutableListOf<TranscriptionEvent>()
        real {
            val failure = assertFailsWith<IllegalStateException> {
                engine.transcribeStream(source, options = noPartials).collect {
                    events += it
                    if (it is Completed) completed.complete(Unit)
                }
            }
            assertEquals("microphone gone", failure.message)
        }
        assertEquals(emptyList(), events)
        engine.close()
    }

    @Test
    fun aSourceThatCancelsItsOwnCoroutineEndsTheStream() = runTest {
        val engine = openTestEngine(FakeWhisperBridge())
        val source = flow {
            emit(silence(100))
            currentCoroutineContext().cancel(CancellationException("source gone"))
            awaitCancellation()
        }
        real {
            val failure = assertFailsWith<CancellationException> { engine.transcribeStream(source).toList() }
            assertEquals("source gone", failure.message)
        }
        engine.close()
    }
}
