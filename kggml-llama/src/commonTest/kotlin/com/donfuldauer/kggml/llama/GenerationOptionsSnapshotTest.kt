package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

/** A generation reads a validated copy of the options' collections, taken when it is requested (B030). */
@OptIn(ExperimentalKggmlApi::class)
class GenerationOptionsSnapshotTest {
    @Test
    fun aStopSequenceListChangedToHoldAnEmptyStringIsRejected() = runTest {
        val stops = mutableListOf("User:")
        val options = GenerationOptions.GREEDY.copy(stopSequences = stops)
        stops += "" // would match any text and stop after the first token
        openTestEngine(FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("abc"))).use { engine ->
            val e = assertFailsWith<IllegalArgumentException> { engine.generateText("p", options) }
            assertEquals("stopSequences must not contain empty strings", e.message)
            assertFailsWith<IllegalArgumentException> { engine.generate("p", options) }
        }
    }

    @Test
    fun changesAfterTheGenerationIsRequestedDoNotAffectIt() = runTest {
        val stops = mutableListOf("User:")
        val bias = mutableMapOf(1 to -1f)
        val options = GenerationOptions.GREEDY.copy(stopSequences = stops, sampler = SamplerOptions(logitBias = bias))
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("one\n\nUser: two"))
        openTestEngine(bridge).use { engine ->
            val flow = engine.generate("p", options)
            stops.clear()
            bias[2] = Float.NaN
            val events = withContext(Dispatchers.Default) { withTimeout(10.seconds) { flow.toList() } }
            assertEquals(StopReason.STOP_SEQUENCE, assertIs<TokenEvent.Completed>(events.last()).stopReason)
            assertEquals(mapOf(1 to -1f), bridge.samplers.items.single().logitBias)
        }
    }

    @Test
    fun samplerCollectionsChangedAfterConstructionAreValidatedAgain() = runTest {
        val bias = mutableMapOf<Int, Float>()
        val biased = GenerationOptions.GREEDY.copy(sampler = SamplerOptions(logitBias = bias))
        bias[-1] = 1f
        val breakers = mutableListOf("\n")
        val dry = GenerationOptions.GREEDY.copy(sampler = SamplerOptions(dry = DryOptions(0.8f, sequenceBreakers = breakers)))
        breakers += ""
        openTestEngine(FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("abc"))).use { engine ->
            val biasError = assertFailsWith<IllegalArgumentException> { engine.generateText("p", biased) }
            assertEquals("logitBias token ids must be >= 0, was -1", biasError.message)
            val dryError = assertFailsWith<IllegalArgumentException> { engine.generateText("p", dry) }
            assertTrue(dryError.message!!.startsWith("sequenceBreakers must be non-empty"), dryError.message)
        }
    }
}
