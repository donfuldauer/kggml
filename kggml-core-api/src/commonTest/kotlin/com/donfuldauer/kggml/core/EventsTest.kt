package com.donfuldauer.kggml.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotEquals

class EventsTest {

    @Test
    fun transcriptionEventsAcceptValidSpans() {
        TranscriptionEvent.PartialHypothesis("he", 0, 0)
        TranscriptionEvent.PartialHypothesis("hello", 100, 900)
        TranscriptionEvent.CommittedSegment(0, "hello", 0, 1_000)
        TranscriptionEvent.Completed(segmentCount = 0, audioDurationMs = 0)
    }

    @Test
    fun transcriptionEventsRejectInvalidSpans() {
        assertFailsWith<IllegalArgumentException> { TranscriptionEvent.PartialHypothesis("x", -1, 10) }
        assertFailsWith<IllegalArgumentException> { TranscriptionEvent.PartialHypothesis("x", 10, 9) }
        assertFailsWith<IllegalArgumentException> { TranscriptionEvent.CommittedSegment(0, "x", -5, 0) }
        assertFailsWith<IllegalArgumentException> { TranscriptionEvent.CommittedSegment(0, "x", 500, 100) }
        assertFailsWith<IllegalArgumentException> { TranscriptionEvent.CommittedSegment(-1, "x", 0, 100) }
        assertFailsWith<IllegalArgumentException> { TranscriptionEvent.Completed(-1, 0) }
        assertFailsWith<IllegalArgumentException> { TranscriptionEvent.Completed(0, -1) }
    }

    @Test
    fun transcriptionWordsValidateTheirSpanAndProbability() {
        val word = TranscriptionWord("hi", 100, 200, 0.5f)
        assertEquals(TranscriptionWord("hi", 100, 200, 0.5f), word)
        TranscriptionWord("", 0, 0, 0f)
        TranscriptionWord("x", 0, 0, 1f)
        assertFailsWith<IllegalArgumentException> { TranscriptionWord("x", -1, 0, 0.5f) }
        assertFailsWith<IllegalArgumentException> { TranscriptionWord("x", 10, 9, 0.5f) }
        assertFailsWith<IllegalArgumentException> { TranscriptionWord("x", 0, 1, 1.01f) }
        assertFailsWith<IllegalArgumentException> { TranscriptionWord("x", 0, 1, -0.01f) }
        assertFailsWith<IllegalArgumentException> { TranscriptionWord("x", 0, 1, Float.NaN) }
    }

    @Test
    fun committedSegmentsCarryWordsWithoutChangingTheOldShape() {
        val plain = TranscriptionEvent.CommittedSegment(0, "hello", 0, 1_000)
        assertEquals(emptyList(), plain.words)
        val words = listOf(TranscriptionWord("hello", 0, 900, 0.9f))
        val timed = TranscriptionEvent.CommittedSegment(0, "hello", 0, 1_000, words)
        assertEquals(words, timed.words)
        assertNotEquals(plain, timed)
        assertEquals(timed, plain.copy(words = words))
        val (index, text, start, end) = timed
        assertEquals(listOf<Any>(0, "hello", 0L, 1_000L), listOf(index, text, start, end))
        assertEquals(plain, timed.copy(words = emptyList()))
    }

    @Test
    fun transcriptionEventsAreExhaustive() {
        fun kind(event: TranscriptionEvent): String = when (event) {
            is TranscriptionEvent.PartialHypothesis -> "partial"
            is TranscriptionEvent.CommittedSegment -> "segment"
            is TranscriptionEvent.Completed -> "completed"
            is TranscriptionEvent.Error -> "error"
            is TranscriptionEvent.Progress -> "progress"
        }
        assertEquals(
            listOf("partial", "segment", "progress", "completed", "error"),
            listOf(
                TranscriptionEvent.PartialHypothesis("a", 0, 1),
                TranscriptionEvent.CommittedSegment(0, "a", 0, 1),
                TranscriptionEvent.Progress(50, 500),
                TranscriptionEvent.Completed(1, 1),
                TranscriptionEvent.Error(InvalidInputException("bad pcm")),
            ).map(::kind),
        )
    }

    @Test
    fun progressIsAPercentageOfProcessedAudio() {
        val progress = TranscriptionEvent.Progress(percent = 25, processedMs = 15_000)
        assertEquals(25, progress.percent)
        assertEquals(15_000L, progress.processedMs)
        assertEquals(progress, TranscriptionEvent.Progress(25, 15_000))
        TranscriptionEvent.Progress(0, 0)
        TranscriptionEvent.Progress(100, 0)
        assertFailsWith<IllegalArgumentException> { TranscriptionEvent.Progress(-1, 0) }
        assertFailsWith<IllegalArgumentException> { TranscriptionEvent.Progress(101, 0) }
        assertFailsWith<IllegalArgumentException> { TranscriptionEvent.Progress(10, -1) }
    }

    @Test
    fun errorEventsWrapTypedException() {
        val e = OutOfMemoryException("oom")
        assertEquals(e, TranscriptionEvent.Error(e).exception)
        assertEquals(e, TokenEvent.Error(e).exception)
    }

    @Test
    fun tokenEventsValidate() {
        TokenEvent.Token(index = 0, tokenId = 0, text = "")
        TokenEvent.Completed(tokenCount = 0, stopReason = StopReason.MAX_TOKENS)
        assertFailsWith<IllegalArgumentException> { TokenEvent.Token(index = -1, tokenId = 1, text = "a") }
        assertFailsWith<IllegalArgumentException> { TokenEvent.Completed(tokenCount = -1, StopReason.END_OF_GENERATION) }
    }

    @Test
    fun tokenEventsAreExhaustiveAndStructurallyEqual() {
        fun kind(event: TokenEvent): String = when (event) {
            is TokenEvent.Token -> "token"
            is TokenEvent.Completed -> "completed:${event.stopReason}"
            is TokenEvent.Error -> "error"
        }
        assertEquals("token", kind(TokenEvent.Token(0, 7, "hi")))
        assertEquals("completed:STOP_SEQUENCE", kind(TokenEvent.Completed(3, StopReason.STOP_SEQUENCE)))
        assertEquals("error", kind(TokenEvent.Error(InferenceCancelledException("x"))))
        assertEquals(TokenEvent.Token(1, 2, "x"), TokenEvent.Token(1, 2, "x"))
    }

    @Test
    fun stopReasons() {
        assertEquals(
            listOf("END_OF_GENERATION", "MAX_TOKENS", "STOP_SEQUENCE", "CONTEXT_FULL"),
            StopReason.entries.map { it.name },
        )
    }

    @OptIn(ExperimentalKggmlApi::class)
    @Test
    fun tokenLogprobsDefaultToNullAndTakePartInEquality() {
        val plain = TokenEvent.Token(0, 7, "hi")
        assertEquals(null, plain.logprobs)
        val logprobs = TokenLogprobs(-0.5f, listOf(TokenAlternative(7, "hi", -0.5f), TokenAlternative(3, "\uFFFD", -1.5f)))
        val withLogprobs = TokenEvent.Token(0, 7, "hi", logprobs)
        assertEquals(logprobs, withLogprobs.logprobs)
        assertEquals(TokenEvent.Token(0, 7, "hi", TokenLogprobs(-0.5f, logprobs.top.toList())), withLogprobs)
        assertEquals(withLogprobs.hashCode(), withLogprobs.copy().hashCode())
        assertNotEquals(plain, withLogprobs)
        assertNotEquals(withLogprobs, withLogprobs.copy(logprobs = TokenLogprobs(-0.4f, logprobs.top)))
        assertEquals(plain, withLogprobs.copy(logprobs = null))
        assertEquals(TokenAlternative(3, "\uFFFD", -1.5f), logprobs.top[1])
    }
}
