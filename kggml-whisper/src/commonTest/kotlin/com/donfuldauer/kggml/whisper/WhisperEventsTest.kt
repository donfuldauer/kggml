package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.flow.transformWhile
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/** [WhisperEngine.transcribeEvents] (#409) against [FakeWhisperBridge]. */
@OptIn(ExperimentalKggmlApi::class)
class WhisperEventsTest {
    private val twoSeconds = FloatArray(32_000) { 0.1f }

    @Test
    fun eventsInterleaveProgressAndSegmentsAndEndWithCompleted() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val events = engine.transcribeEvents(twoSeconds).toList()
        assertEquals(
            listOf(
                TranscriptionEvent.Progress(0, 0),
                TranscriptionEvent.CommittedSegment(0, " hello", 0, 1000),
                TranscriptionEvent.Progress(50, 1000),
                TranscriptionEvent.CommittedSegment(1, " world", 1000, 2000),
                TranscriptionEvent.Progress(100, 2000),
                TranscriptionEvent.Completed(2, 2000),
            ),
            events.untimed(),
        )
        assertEquals(1, bridge.callbacks.calls.items.size, "one native call through the callback entry point")
        assertFalse(engine.isTranscribing)
        engine.close()
    }

    @Test
    fun segmentsEqualTranscribeIncludingWords() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val options = TranscriptionOptions(timestamps = TimestampOptions())
        val expected = engine.transcribe(twoSeconds, options = options).segments.map { it.toEvent() }
        val segments = engine.transcribeEvents(twoSeconds, options = options).toList()
            .filterIsInstance<TranscriptionEvent.CommittedSegment>()
        assertEquals(expected, segments)
        assertTrue(segments.all { it.words.isNotEmpty() }, "words are carried when timestamps ask for them")
        engine.close()
    }

    @Test
    fun progressStrictlyIncreasesAndEndsAtOneHundredOnce() = runTest {
        val bridge = FakeWhisperBridge().apply { callbacks.progress = listOf(0, 0, 30, 20, 100, 100) }
        val engine = openTestEngine(bridge)
        val progress = engine.transcribeEvents(twoSeconds).toList().filterIsInstance<TranscriptionEvent.Progress>()
        assertEquals(listOf(0, 30, 100), progress.map { it.percent })
        assertEquals(listOf(0L, 600L, 2000L), progress.map { it.processedMs })
        engine.close()
    }

    @Test
    fun segmentsWhisperDidNotAnnounceArriveBeforeCompletion() = runTest {
        val bridge = FakeWhisperBridge().apply {
            callbacks.announceSegments = false
            callbacks.progress = listOf(0)
        }
        val engine = openTestEngine(bridge)
        val events = engine.transcribeEvents(twoSeconds).toList()
        assertEquals(
            listOf(
                TranscriptionEvent.Progress(0, 0),
                TranscriptionEvent.CommittedSegment(0, " hello", 0, 1000),
                TranscriptionEvent.CommittedSegment(1, " world", 1000, 2000),
                TranscriptionEvent.Progress(100, 2000),
                TranscriptionEvent.Completed(2, 2000),
            ),
            events.untimed(),
        )
        engine.close()
    }

    @Test
    fun cancellingAfterTheFirstSegmentAbortsTheDecodeAndKeepsIt() = runTest {
        val bridge = FakeWhisperBridge().apply { callbacks.blockAfterAnnounced = 1 }
        val engine = openTestEngine(bridge)
        val collected = withContext(Dispatchers.Default) {
            engine.transcribeEvents(twoSeconds)
                .transformWhile {
                    emit(it)
                    it !is TranscriptionEvent.CommittedSegment
                }.toList()
        }
        assertEquals(TranscriptionEvent.CommittedSegment(0, " hello", 0, 1000), collected.last())
        assertTrue(bridge.abortRequests.items.isNotEmpty(), "collector cancellation requested the native abort")
        awaitCondition { !engine.isTranscribing }

        // The engine stays usable.
        bridge.callbacks.blockAfterAnnounced = -1
        assertIs<TranscriptionEvent.Completed>(engine.transcribeEvents(twoSeconds).toList().last())
        engine.close()
    }

    @Test
    fun abortActiveTranscriptionEndsWithACancelledError() = runTest {
        val bridge = FakeWhisperBridge().apply { callbacks.blockAfterAnnounced = 1 }
        val engine = openTestEngine(bridge)
        val events = ConcurrentLog<TranscriptionEvent>()
        val job = launch(Dispatchers.Default) { engine.transcribeEvents(twoSeconds).collect { events.add(it) } }
        awaitCondition { events.items.any { it is TranscriptionEvent.CommittedSegment } }
        assertTrue(engine.abortActiveTranscription())
        job.join()
        val last = events.items.last()
        assertIs<TranscriptionEvent.Error>(last)
        assertIs<InferenceCancelledException>(last.exception)
        assertEquals(1, events.items.count { it is TranscriptionEvent.CommittedSegment }, "the emitted segment stays")
        engine.close()
    }

    @Test
    fun nativeFailureIsATerminalErrorEvent() = runTest {
        val bridge = FakeWhisperBridge(transcribeStatus = WhisperStatus.NATIVE_FAILURE)
        val engine = openTestEngine(bridge)
        val events = engine.transcribeEvents(twoSeconds).toList()
        val error = assertIs<TranscriptionEvent.Error>(events.single())
        assertIs<NativeFailureException>(error.exception)
        engine.close()
    }

    @Test
    fun aFailingSegmentReadStopsTheDecodeWithItsError() = runTest {
        // The first announcement claims segment 5: segments 0 and 1 read fine, reading segment 2 fails.
        val bridge = FakeWhisperBridge().apply { callbacks.announcedIndexOffset = 5 }
        val engine = openTestEngine(bridge)
        val events = engine.transcribeEvents(twoSeconds).toList()
        assertEquals(
            listOf(TranscriptionEvent.Progress(0, 0), " hello", " world"),
            events.dropLast(1).map { if (it is TranscriptionEvent.CommittedSegment) it.text else it },
            "no event after the failed read but the error",
        )
        val error = assertIs<TranscriptionEvent.Error>(events.last())
        assertIs<InferenceException>(error.exception)
        assertEquals(1, bridge.callbacks.calls.items.size, "the decode stopped at the failed read")
        engine.close()
    }

    @Test
    fun anUnexpectedFailureWhileReadingASegmentReachesTheCaller() = runTest {
        val fake = FakeWhisperBridge()
        val bridge = object : NativeWhisperBridge by fake {
            override fun segment(handle: Long, index: Int): RawSegmentResult = throw UnsupportedOperationException("segment read")
        }
        val engine = openTestEngine(bridge)
        val failure = assertFailsWith<UnsupportedOperationException> { engine.transcribe(twoSeconds) {} }
        assertEquals("segment read", failure.message)
        assertEquals(1, fake.callbacks.calls.items.size, "the decode stopped at the failed read")
        engine.close()
    }

    @Test
    fun closingTheEngineBeforeCollectionReportsACancelledError() = runTest {
        val engine = openTestEngine(FakeWhisperBridge())
        val flow = engine.transcribeEvents(twoSeconds)
        engine.close()
        val error = assertIs<TranscriptionEvent.Error>(flow.toList().single())
        assertIs<InferenceCancelledException>(error.exception)
    }

    @Test
    fun invalidCallsThrowBeforeAnyEvent() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        assertFailsWith<InvalidInputException> { engine.transcribeEvents(FloatArray(3), channels = 2) }
        assertFailsWith<InvalidInputException> { engine.transcribeEvents(ShortArray(4), sampleRate = 10) }
        assertFailsWith<IllegalArgumentException> {
            engine.transcribeEvents(twoSeconds, options = TranscriptionOptions(vad = SileroVadOptions()))
        }
        engine.close()
        assertFailsWith<IllegalStateException> { engine.transcribeEvents(twoSeconds) }
        assertTrue(bridge.callbacks.calls.items.isEmpty())
    }

    @Test
    fun shortArrayInputIsConvertedNatively() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val events = engine.transcribeEvents(ShortArray(96_000), sampleRate = 48_000, channels = 2).toList()
        assertEquals(TranscriptionEvent.Completed(2, 1000), events.last().untimed())
        assertEquals(1, bridge.conversions.items.size)
        engine.close()
    }

    // ---- transcribe(..., onEvent) ------------------------------------------------------------------------------

    @Test
    fun transcribeWithOnEventReturnsTheResultAndReportsTheEvents() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge)
        val events = mutableListOf<TranscriptionEvent>()
        val result = engine.transcribe(twoSeconds) { events += it }
        assertEquals(engine.transcribe(twoSeconds), result)
        assertEquals(
            listOf(
                TranscriptionEvent.Progress(0, 0),
                TranscriptionEvent.CommittedSegment(0, " hello", 0, 1000),
                TranscriptionEvent.Progress(50, 1000),
                TranscriptionEvent.CommittedSegment(1, " world", 1000, 2000),
                TranscriptionEvent.Progress(100, 2000),
            ),
            events.untimed(),
        )
        val pcm16 = mutableListOf<TranscriptionEvent>()
        assertEquals(1000L, engine.transcribe(ShortArray(16_000)) { pcm16 += it }.audioDurationMs)
        assertEquals(TranscriptionEvent.Progress(100, 1000), pcm16.last())
        engine.close()
    }

    @Test
    fun throwingFromOnEventAbortsTheDecode() = runTest {
        val bridge = FakeWhisperBridge().apply { callbacks.blockAfterAnnounced = 1 }
        val engine = openTestEngine(bridge)
        val e = assertFailsWith<IllegalStateException> {
            withContext(Dispatchers.Default) {
                engine.transcribe(twoSeconds) { if (it is TranscriptionEvent.CommittedSegment) error("enough") }
            }
        }
        assertEquals("enough", e.message)
        assertTrue(bridge.abortRequests.items.isNotEmpty())
        awaitCondition { !engine.isTranscribing }
        engine.close()
    }

    @Test
    fun eventsQueuedBeforeAFailureAreDeliveredFirst() = runTest {
        val bridge = FakeWhisperBridge().apply { callbacks.blockAfterAnnounced = 1 }
        val engine = openTestEngine(bridge)
        val events = ConcurrentLog<TranscriptionEvent>()
        val job = launch(Dispatchers.Default) {
            assertFailsWith<InferenceCancelledException> { engine.transcribe(twoSeconds) { events.add(it) } }
        }
        awaitCondition { events.items.any { it is TranscriptionEvent.CommittedSegment } }
        assertTrue(engine.abortActiveTranscription())
        job.join()
        assertEquals(
            listOf(TranscriptionEvent.Progress(0, 0), TranscriptionEvent.CommittedSegment(0, " hello", 0, 1000)),
            events.items,
        )
        engine.close()
    }

    @Test
    fun transcribeWithOnEventValidatesLikeTranscribe() = runTest {
        val engine = openTestEngine(FakeWhisperBridge())
        assertFailsWith<InvalidInputException> { engine.transcribe(FloatArray(3), channels = 2) {} }
        engine.close()
        assertFailsWith<IllegalStateException> { engine.transcribe(twoSeconds) {} }
    }
}
