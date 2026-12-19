package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceTimings
import com.donfuldauer.kggml.core.TranscriptionEvent
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TestTimeSource
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/** Transcription timings (#413) on the fake bridge, with a test clock advanced by every decode. */
class WhisperTimingsTest {
    private val clock = TestTimeSource()

    /**
     * A bridge whose every decode takes [DECODE_MS] on the test clock (advanced when the engine reads its timings) and
     * reports encode 20 ms / decode 30 ms.
     */
    private fun timedBridge() = FakeWhisperBridge().apply {
        timings = {
            clock += DECODE_MS.milliseconds
            FAKE_TIMINGS
        }
    }

    @Test
    fun transcriptionReportsEncoderDecoderAndRealTimeFactor() = runTest {
        val bridge = timedBridge()
        openTestEngine(bridge, timeSource = clock).use { engine ->
            val result = engine.transcribe(FloatArray(32_000))
            val expected =
                InferenceTimings(encodeMs = 20.0, decodeMs = 30.0, totalMs = DECODE_MS.toDouble(), audioDurationMs = 2_000)
            assertEquals(expected, result.timings)
            assertEquals(0.25, result.timings?.realTimeFactor)
            assertEquals(0, result.timings?.generatedTokens)
            val completed = assertIs<TranscriptionEvent.Completed>(result.toEvents().last())
            assertEquals(expected, completed.timings)
        }
    }

    @Test
    fun aFailedTimingsReadLeavesTheTimingsOutNotTheResult() = runTest {
        val bridge = timedBridge().apply { timings = { RawTimings(WhisperStatus.NATIVE_FAILURE) } }
        openTestEngine(bridge, timeSource = clock).use { engine ->
            val result = engine.transcribe(FloatArray(16_000))
            assertNull(result.timings)
            assertEquals(1_000, result.audioDurationMs)
            val events = withContext(Dispatchers.Default) {
                withTimeout(10.seconds) {
                    engine.transcribeStream(
                        chunked(speech(960) + FloatArray(990 * 16)),
                        options = StreamingOptions(partialStepMs = 0),
                    ).toList()
                }
            }
            assertNull(assertIs<TranscriptionEvent.Completed>(events.last()).timings)
        }
    }

    @Test
    fun streamSumsTheTimingsOfItsDecodes() = runTest {
        val bridge = timedBridge()
        openTestEngine(bridge, timeSource = clock).use { engine ->
            val audio = speech(960) + FloatArray(990 * 16) + speech(810) + FloatArray(990 * 16)
            val options = StreamingOptions(partialStepMs = 0)
            val events = withContext(Dispatchers.Default) {
                withTimeout(10.seconds) { engine.transcribeStream(chunked(audio), options = options).toList() }
            }
            val decodes = bridge.stateTranscribes.items.size
            assertTrue(decodes >= 2, "one decode per turn: $decodes")
            val timings = assertNotNull(assertIs<TranscriptionEvent.Completed>(events.last()).timings)
            assertEquals(20.0 * decodes, timings.encodeMs)
            assertEquals(30.0 * decodes, timings.decodeMs)
            assertEquals(DECODE_MS.toDouble() * decodes, timings.totalMs)
            assertEquals(audio.size / 16L, timings.audioDurationMs)
        }
    }

    @Test
    fun loadTimeIsMeasured() = runTest {
        openTestEngine(FakeWhisperBridge(), timeSource = clock).use { engine -> assertEquals(0.0, engine.loadMs) }
        openTestEngine(FakeWhisperBridge()).use { engine -> assertTrue(engine.loadMs >= 0.0) }
    }

    @Test
    fun resultEqualityIgnoresTimingsButComparesEverythingElseLikeADataClass() {
        val segment = WhisperSegment(0, "hi", 0, 1000, 0.1f)
        val base = TranscriptionResult(listOf(segment), 1000, ComputeBackend.CPU_ONLY, "en", 0.5f)
        val timed = base.copy(timings = InferenceTimings(encodeMs = 20.0, decodeMs = 30.0, totalMs = 60.0))
        assertEquals(base, timed)
        assertEquals(base.hashCode(), timed.hashCode())
        assertNotEquals(base, base.copy(language = "de"))
        assertNotEquals(base, base.copy(segments = emptyList()))

        // languageProbability as Float.equals: NaN equals NaN, 0.0f differs from -0.0f; hashCode agrees.
        val nan = base.copy(languageProbability = Float.NaN)
        assertEquals(nan, nan.copy(timings = timed.timings))
        assertEquals(nan.hashCode(), nan.copy().hashCode())
        assertNotEquals(base.copy(languageProbability = 0.0f), base.copy(languageProbability = -0.0f))
        assertNotEquals(base.copy(languageProbability = null), base.copy(languageProbability = 0.0f))
    }

    private fun speech(ms: Int) = FloatArray(ms * 16) { if (it % 2 == 0) 0.1f else -0.1f }

    private fun chunked(audio: FloatArray, chunk: Int = 320): Flow<FloatArray> =
        flowOf(*(audio.indices step chunk).map { audio.copyOfRange(it, minOf(audio.size, it + chunk)) }.toTypedArray())

    private companion object {
        const val DECODE_MS = 500L
    }
}
