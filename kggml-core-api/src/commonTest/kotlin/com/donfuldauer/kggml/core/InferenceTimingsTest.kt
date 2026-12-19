package com.donfuldauer.kggml.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

class InferenceTimingsTest {

    @Test
    fun derivesTokenSpeeds() {
        val timings = InferenceTimings(
            promptTokens = 64,
            promptMs = 32.0,
            generatedTokens = 10,
            generationMs = 250.0,
            timeToFirstTokenMs = 40.0,
            totalMs = 282.0,
        )
        assertEquals(2_000.0, timings.promptTokensPerSecond)
        assertEquals(40.0, timings.generationTokensPerSecond)
        assertNull(timings.realTimeFactor)
    }

    @Test
    fun speedsAreNullWithoutTokensOrTime() {
        val empty = InferenceTimings()
        assertNull(empty.promptTokensPerSecond)
        assertNull(empty.generationTokensPerSecond)
        assertNull(InferenceTimings(generatedTokens = 3, generationMs = 0.0).generationTokensPerSecond)
        assertNull(InferenceTimings(promptTokens = 0, promptMs = 5.0).promptTokensPerSecond)
    }

    @Test
    fun derivesRealTimeFactor() {
        val timings = InferenceTimings(encodeMs = 100.0, decodeMs = 150.0, totalMs = 500.0, audioDurationMs = 2_000)
        assertEquals(0.25, timings.realTimeFactor)
        assertNull(InferenceTimings(totalMs = 10.0, audioDurationMs = 0).realTimeFactor)
        assertNull(timings.promptTokensPerSecond)
    }

    @Test
    fun rejectsNegativeOrNonFiniteValues() {
        assertFailsWith<IllegalArgumentException> { InferenceTimings(promptTokens = -1) }
        assertFailsWith<IllegalArgumentException> { InferenceTimings(generatedTokens = -1) }
        assertFailsWith<IllegalArgumentException> { InferenceTimings(promptMs = -0.5) }
        assertFailsWith<IllegalArgumentException> { InferenceTimings(generationMs = Double.NaN) }
        assertFailsWith<IllegalArgumentException> { InferenceTimings(totalMs = Double.POSITIVE_INFINITY) }
        assertFailsWith<IllegalArgumentException> { InferenceTimings(timeToFirstTokenMs = -1.0) }
        assertFailsWith<IllegalArgumentException> { InferenceTimings(encodeMs = -1.0) }
        assertFailsWith<IllegalArgumentException> { InferenceTimings(decodeMs = -1.0) }
        assertFailsWith<IllegalArgumentException> { InferenceTimings(audioDurationMs = -1) }
    }

    @Test
    fun completedEventsCarryTimings() {
        val timings = InferenceTimings(generatedTokens = 2, generationMs = 4.0)
        assertEquals(timings, TokenEvent.Completed(2, StopReason.MAX_TOKENS, timings).timings)
        assertNull(TokenEvent.Completed(2, StopReason.MAX_TOKENS).timings)
        val speech = InferenceTimings(totalMs = 1.0, audioDurationMs = 1_000)
        assertEquals(speech, TranscriptionEvent.Completed(1, 1_000, speech).timings)
        assertNull(TranscriptionEvent.Completed(1, 1_000).timings)
    }
}
