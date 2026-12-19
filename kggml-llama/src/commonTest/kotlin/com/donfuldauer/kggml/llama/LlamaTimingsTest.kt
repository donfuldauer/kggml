package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InferenceTimings
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.TestTimeSource
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/** Generation timings (#413) on the fake bridge, with a test clock advanced by every decode. */
class LlamaTimingsTest {
    private val clock = TestTimeSource()

    /** A bridge whose prompt decode (at position 0) takes 40 ms and every later decode 10 ms. */
    private fun timedBridge(reply: String) = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf(reply)).apply {
        onDecode = { _, _, pos0 ->
            clock += if (pos0 == 0) PROMPT_MS.milliseconds else TOKEN_MS.milliseconds
            LlamaStatus.OK
        }
    }

    @Test
    fun completedCarriesPromptAndGenerationTimings() = runTest {
        val bridge = timedBridge("ok!")
        openTestEngine(bridge, timeSource = clock).use { engine ->
            val events = withContext(Dispatchers.Default) { engine.generate("hi", GenerationOptions.GREEDY).toList() }
            val timings = assertNotNull(assertIs<TokenEvent.Completed>(events.last()).timings)
            val decodes = bridge.decodes.items
            assertEquals(decodes.first().tokens.size, timings.promptTokens)
            assertEquals(3, timings.generatedTokens)
            assertEquals(PROMPT_MS.toDouble(), timings.promptMs)
            // One decode per emitted token; the end-of-generation token is never evaluated.
            val generationMs = (TOKEN_MS * (decodes.size - 1)).toDouble()
            assertEquals(generationMs, timings.generationMs)
            assertEquals(PROMPT_MS + generationMs, timings.totalMs)
            // The first token is sampled right after the prompt evaluation.
            assertEquals(PROMPT_MS.toDouble(), timings.timeToFirstTokenMs)
            assertEquals(timings.promptTokens * 1_000.0 / PROMPT_MS, timings.promptTokensPerSecond)
            assertEquals(3 * 1_000.0 / generationMs, timings.generationTokensPerSecond)
            assertNull(timings.encodeMs)
            assertNull(timings.realTimeFactor)
        }
    }

    @Test
    fun generateTextReturnsTheTimingsAndAReusedPrefixIsNotCounted() = runTest {
        val bridge = timedBridge("ab")
        openTestEngine(bridge, timeSource = clock).use { engine ->
            val first = withContext(Dispatchers.Default) { engine.generateText("hello", GenerationOptions.GREEDY) }
            val firstTimings = assertNotNull(first.timings)
            assertEquals(2, firstTimings.generatedTokens)
            assertEquals(bridge.decodes.items.first().tokens.size, firstTimings.promptTokens)

            bridge.script = FakeLlamaBridge.tokensOf("ab")
            val reuse = GenerationOptions.GREEDY.copy(reusePromptCache = true)
            val decodesBefore = bridge.decodes.items.size
            val second = withContext(Dispatchers.Default) { engine.generateText("hello", reuse) }
            val secondTimings = assertNotNull(second.timings)
            // Only the part of the prompt not in the KV cache is evaluated and counted.
            assertEquals(bridge.decodes.items[decodesBefore].tokens.size, secondTimings.promptTokens)
            assertEquals(1, secondTimings.promptTokens)
        }
    }

    @Test
    fun nothingGeneratedHasNoTimeToFirstToken() = runTest {
        val bridge = timedBridge("")
        openTestEngine(bridge, timeSource = clock).use { engine ->
            val result = withContext(Dispatchers.Default) { engine.generateText("hi", GenerationOptions.GREEDY) }
            val timings = assertNotNull(result.timings)
            assertEquals(0, timings.generatedTokens)
            assertNull(timings.timeToFirstTokenMs)
            assertNull(timings.generationTokensPerSecond)
        }
    }

    @Test
    fun timingsDoNotTakePartInResultEquality() {
        val plain = GenerationResult("x", intArrayOf(1), StopReason.MAX_TOKENS)
        val timed = plain.copy(timings = InferenceTimings(generatedTokens = 1, generationMs = 3.0))
        assertEquals(plain, timed)
        assertEquals(plain.hashCode(), timed.hashCode())
        assertNull(plain.timings)
    }

    @Test
    fun loadTimeIsMeasured() = runTest {
        val bridge = FakeLlamaBridge()
        openTestEngine(bridge, timeSource = clock).use { engine ->
            assertEquals(0.0, engine.loadMs) // the test clock did not move during the load
        }
        openTestEngine(FakeLlamaBridge()).use { engine -> assertTrue(engine.loadMs >= 0.0) }
    }

    private companion object {
        const val PROMPT_MS = 40L
        const val TOKEN_MS = 10L
    }
}
