package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.TokenAlternative
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.core.TokenLogprobs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/** [SamplerOptions] and friends (#298): validation, the raw mapping, the prompt history and log-probabilities. */
@OptIn(ExperimentalKggmlApi::class)
class SamplerOptionsTest {
    private fun invalid(block: () -> Unit) {
        assertFailsWith<IllegalArgumentException> { block() }
    }

    // ---- validation ---------------------------------------------------------------------------------------

    @Test
    fun samplerOptionsRejectOutOfRangeValues() {
        for (bad in listOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            invalid { SamplerOptions(presencePenalty = bad) }
            invalid { SamplerOptions(frequencyPenalty = bad) }
            invalid { SamplerOptions(typicalP = bad) }
            invalid { SamplerOptions(topNSigma = bad) }
            invalid { SamplerOptions(dynamicTemperatureRange = bad) }
            invalid { SamplerOptions(dynamicTemperatureExponent = bad) }
        }
        invalid { SamplerOptions(presencePenalty = -100.01f) }
        invalid { SamplerOptions(frequencyPenalty = 100.01f) }
        invalid { SamplerOptions(logitBias = mapOf(-1 to 1f)) }
        invalid { SamplerOptions(logitBias = mapOf(5 to Float.NaN)) }
        invalid { SamplerOptions(logitBias = mapOf(5 to Float.POSITIVE_INFINITY)) }
        invalid { SamplerOptions(typicalP = 0f) }
        invalid { SamplerOptions(typicalP = 1.0001f) }
        invalid { SamplerOptions(topNSigma = -0.1f) }
        invalid { SamplerOptions(dynamicTemperatureRange = -0.1f) }
        invalid { SamplerOptions(dynamicTemperatureExponent = 0f) }
        invalid { SamplerOptions(topLogprobs = -1) }
        invalid { SamplerOptions(topLogprobs = SamplerOptions.MAX_TOP_LOGPROBS + 1) }

        // Boundaries that are accepted.
        SamplerOptions(
            presencePenalty = -SamplerOptions.MAX_PENALTY,
            frequencyPenalty = SamplerOptions.MAX_PENALTY,
            logitBias = mapOf(0 to Float.NEGATIVE_INFINITY, 1_000_000 to -3f),
            typicalP = 1f,
            topNSigma = 0f,
            dynamicTemperatureRange = 0f,
            topLogprobs = SamplerOptions.MAX_TOP_LOGPROBS,
        )
        SamplerOptions(typicalP = Float.MIN_VALUE, topNSigma = 0.01f, dynamicTemperatureExponent = 0.01f)
    }

    @Test
    fun dryXtcAndMirostatRejectOutOfRangeValues() {
        invalid { DryOptions(multiplier = 0f) }
        invalid { DryOptions(multiplier = Float.NaN) }
        invalid { DryOptions(multiplier = Float.POSITIVE_INFINITY) }
        invalid { DryOptions(multiplier = 1f, base = 0.99f) }
        invalid { DryOptions(multiplier = 1f, base = Float.POSITIVE_INFINITY) }
        invalid { DryOptions(multiplier = 1f, allowedLength = -1) }
        invalid { DryOptions(multiplier = 1f, penaltyLastN = 0) }
        invalid { DryOptions(multiplier = 1f, sequenceBreakers = List(DryOptions.MAX_SEQUENCE_BREAKERS + 1) { "b$it" }) }
        invalid { DryOptions(multiplier = 1f, sequenceBreakers = listOf("x", "x")) }
        invalid { DryOptions(multiplier = 1f, sequenceBreakers = listOf("")) }
        invalid { DryOptions(multiplier = 1f, sequenceBreakers = listOf("a\u0000b")) }
        invalid { DryOptions(multiplier = 1f, sequenceBreakers = listOf("é".repeat(21))) } // 42 UTF-8 bytes
        DryOptions(multiplier = 1f, base = 1f, allowedLength = 0, penaltyLastN = 1, sequenceBreakers = emptyList())
        DryOptions(multiplier = 1f, sequenceBreakers = List(DryOptions.MAX_SEQUENCE_BREAKERS) { "b$it" } + emptyList())
        DryOptions(multiplier = 1f, sequenceBreakers = listOf("é".repeat(20))) // 40 UTF-8 bytes
        assertEquals(listOf("\n", ":", "\"", "*"), DryOptions(multiplier = 1f).sequenceBreakers)

        invalid { XtcOptions(probability = 0f) }
        invalid { XtcOptions(probability = 1.01f) }
        invalid { XtcOptions(probability = Float.NaN) }
        invalid { XtcOptions(probability = 0.5f, threshold = 0f) }
        invalid { XtcOptions(probability = 0.5f, threshold = 0.51f) }
        XtcOptions(probability = 1f, threshold = 0.5f)

        for (bad in listOf(0f, -1f, Float.NaN, Float.POSITIVE_INFINITY)) {
            invalid { Mirostat.V1(tau = bad) }
            invalid { Mirostat.V1(eta = bad) }
            invalid { Mirostat.V2(tau = bad) }
            invalid { Mirostat.V2(eta = bad) }
        }
        assertEquals(5f, Mirostat.V2().tau)
        assertEquals(0.1f, Mirostat.V1().eta)
    }

    @Test
    fun mirostatNeedsSampling() {
        invalid { GenerationOptions(temperature = 0f, sampler = SamplerOptions(mirostat = Mirostat.V2())) }
        GenerationOptions(temperature = 0.7f, sampler = SamplerOptions(mirostat = Mirostat.V2()))
        // Everything else is allowed with greedy decoding (and ignored where documented).
        GenerationOptions(temperature = 0f, sampler = SamplerOptions(xtc = XtcOptions(0.5f), typicalP = 0.5f, topNSigma = 1f))
    }

    @Test
    fun defaultsAreTheClassicChain() {
        assertEquals(SamplerOptions.DEFAULT, GenerationOptions().sampler)
        assertEquals(SamplerOptions(), SamplerOptions.DEFAULT)
        assertEquals(
            RawSamplerParams(0.8f, 40, 0.95f, 0.05f, 1f, 64, -1, null, null),
            GenerationOptions().toRaw(),
            "the #298 raw fields keep their neutral defaults",
        )
        assertNotEquals(GenerationOptions(), GenerationOptions(sampler = SamplerOptions(topLogprobs = 1)))
    }

    // ---- raw mapping ---------------------------------------------------------------------------------------

    @Test
    fun toRawMapsEveryField() {
        val options = GenerationOptions(
            temperature = 0.7f,
            seed = 3,
            sampler = SamplerOptions(
                presencePenalty = 0.25f,
                frequencyPenalty = 0.5f,
                logitBias = mapOf(7 to -1.5f, 3 to Float.NEGATIVE_INFINITY),
                dry = DryOptions(multiplier = 0.8f, base = 2f, allowedLength = 3, penaltyLastN = 32, sequenceBreakers = listOf("\n")),
                xtc = XtcOptions(probability = 0.4f, threshold = 0.2f),
                typicalP = 0.9f,
                topNSigma = 1.5f,
                dynamicTemperatureRange = 0.3f,
                dynamicTemperatureExponent = 1.2f,
                mirostat = Mirostat.V1(tau = 4f, eta = 0.2f),
                topLogprobs = 5,
            ),
        )
        val raw = options.toRaw()
        assertEquals(
            RawSamplerParams(
                temperature = 0.7f,
                topK = 40,
                topP = 0.95f,
                minP = 0.05f,
                repeatPenalty = 1f,
                repeatLastN = 64,
                seed = 3,
                grammar = null,
                grammarRoot = null,
                frequencyPenalty = 0.5f,
                presencePenalty = 0.25f,
                logitBias = mapOf(7 to -1.5f, 3 to Float.NEGATIVE_INFINITY),
                dryMultiplier = 0.8f,
                dryBase = 2f,
                dryAllowedLength = 3,
                dryPenaltyLastN = 32,
                drySequenceBreakers = listOf("\n"),
                xtcProbability = 0.4f,
                xtcThreshold = 0.2f,
                typicalP = 0.9f,
                topNSigma = 1.5f,
                dynamicTemperatureRange = 0.3f,
                dynamicTemperatureExponent = 1.2f,
                mirostat = RawSamplerParams.MIROSTAT_V1,
                mirostatTau = 4f,
                mirostatEta = 0.2f,
                topLogprobs = 5,
            ),
            raw,
        )
        assertEquals(RawSamplerParams.MIROSTAT_V2, GenerationOptions(sampler = SamplerOptions(mirostat = Mirostat.V2())).toRaw().mirostat)
        val defaultDry = GenerationOptions(sampler = SamplerOptions(dry = DryOptions(1f))).toRaw()
        assertEquals(DryOptions.DEFAULT_SEQUENCE_BREAKERS, defaultDry.drySequenceBreakers)
        assertEquals(64, defaultDry.dryPenaltyLastN)
    }

    // ---- engine: prompt history ------------------------------------------------------------------------------

    @Test
    fun promptHistoryIsOneBulkAcceptOfTheRightSlice() = runTest {
        val prompt = "abcdefgh" // BOS + 8 byte tokens
        val all = listOf(FakeLlamaBridge.BOS) + FakeLlamaBridge.tokensOf(prompt)
        data class Case(val options: GenerationOptions, val expected: Int)
        val cases = listOf(
            Case(GenerationOptions.GREEDY, 0),
            Case(GenerationOptions(temperature = 0f, repeatPenalty = 1.2f, repeatLastN = 3), 3),
            Case(GenerationOptions(temperature = 0f, repeatLastN = 4, sampler = SamplerOptions(frequencyPenalty = 0.5f)), 4),
            Case(GenerationOptions(temperature = 0f, repeatLastN = 5, sampler = SamplerOptions(presencePenalty = 0.5f)), 5),
            Case(GenerationOptions(temperature = 0f, repeatLastN = 0, repeatPenalty = 1.2f), 0), // an empty window
            Case(GenerationOptions(temperature = 0f, sampler = SamplerOptions(dry = DryOptions(1f, penaltyLastN = 6))), 6),
            Case(
                GenerationOptions(
                    temperature = 0f,
                    repeatPenalty = 1.2f,
                    repeatLastN = 2,
                    sampler = SamplerOptions(dry = DryOptions(1f, penaltyLastN = 7)),
                ),
                7,
            ),
            Case(
                GenerationOptions(
                    temperature = 0f,
                    repeatLastN = 7,
                    sampler = SamplerOptions(presencePenalty = 1f, dry = DryOptions(1f, penaltyLastN = 2)),
                ),
                7,
            ),
            Case(GenerationOptions(temperature = 0f, repeatPenalty = 1.2f, repeatLastN = 100), all.size), // whole prompt
        )
        for ((i, case) in cases.withIndex()) {
            val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("z"))
            openTestEngine(bridge).use { engine ->
                engine.generateText(prompt, case.options)
                val calls = bridge.acceptCalls.items
                if (case.expected == 0) {
                    assertTrue(calls.isEmpty(), "case $i: no history call, was $calls")
                } else {
                    assertEquals(listOf(all.takeLast(case.expected) to false), calls, "case $i")
                }
            }
        }
    }

    // ---- engine: log-probabilities ---------------------------------------------------------------------------

    @Test
    fun logprobsAreEmittedWithEveryTokenAndCollected() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("xyz"))
        openTestEngine(bridge).use { engine ->
            val options = GenerationOptions(temperature = 0f, sampler = SamplerOptions(topLogprobs = 3))
            val tokens = withContext(Dispatchers.Default) { engine.generate("hi", options).toList() }
                .filterIsInstance<TokenEvent.Token>()
            assertEquals(3, tokens.size)
            val expectedTop = listOf(
                TokenAlternative(FakeLlamaBridge.tokensOf("a").single(), "a", -0.1f),
                TokenAlternative(FakeLlamaBridge.tokensOf("b").single(), "b", -0.2f),
                TokenAlternative(FakeLlamaBridge.tokensOf("c").single(), "c", -0.3f),
            )
            tokens.forEachIndexed { i, token ->
                assertEquals(TokenLogprobs(-(i + 1) / 10f, expectedTop), token.logprobs, "token $i")
            }

            // Each alternative's piece was decoded once for the whole engine (the sampled tokens' own pieces aside).
            val alternativeIds = expectedTop.map { it.tokenId }.toSet()
            assertEquals(alternativeIds.toList(), bridge.pieces.items.filter { it in alternativeIds })

            val result = engine.generateText("hi", options)
            assertEquals(3, result.tokens.size)
            assertEquals(List(3) { TokenLogprobs(-(it + 1) / 10f, expectedTop) }, result.logprobs)
            assertEquals(alternativeIds.toList(), bridge.pieces.items.filter { it in alternativeIds }, "still cached")
        }
    }

    @Test
    fun noLogprobsUnlessRequested() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("xy"))
        openTestEngine(bridge).use { engine ->
            val events = withContext(Dispatchers.Default) { engine.generate("hi", GenerationOptions.GREEDY).toList() }
            events.filterIsInstance<TokenEvent.Token>().forEach { assertNull(it.logprobs) }
            assertNull(engine.generateText("hi", GenerationOptions.GREEDY).logprobs)
            // Requested but no token generated: an empty list, not null.
            bridge.script = emptyList()
            assertEquals(emptyList(), engine.generateText("hi", GenerationOptions(sampler = SamplerOptions(topLogprobs = 2))).logprobs)
        }
    }

    @Test
    fun invalidSamplerSettingsEndTheFlowWithInvalidInput() = runTest {
        val bridge = FakeLlamaBridge(script = FakeLlamaBridge.tokensOf("x"), samplerStatus = LlamaStatus.INVALID_ARGUMENT)
        openTestEngine(bridge).use { engine ->
            val options = GenerationOptions(sampler = SamplerOptions(logitBias = mapOf(100_000 to 1f)))
            val events = withContext(Dispatchers.Default) { engine.generate("hi", options).toList() }
            val error = assertIs<TokenEvent.Error>(events.single())
            assertIs<InvalidInputException>(error.exception)
            assertEquals(mapOf(100_000 to 1f), bridge.samplers.items.single().logitBias)
            assertTrue(bridge.live.values.none { it == "sampler" })
        }
    }

    @Test
    fun generationResultEqualityIncludesLogprobs() {
        val logprobs = listOf(TokenLogprobs(-0.5f, emptyList()))
        val a = GenerationResult("x", intArrayOf(1), com.donfuldauer.kggml.core.StopReason.MAX_TOKENS, logprobs)
        val b = GenerationResult("x", intArrayOf(1), com.donfuldauer.kggml.core.StopReason.MAX_TOKENS, logprobs.toList())
        val plain = GenerationResult("x", intArrayOf(1), com.donfuldauer.kggml.core.StopReason.MAX_TOKENS)
        assertEquals(a, b)
        assertEquals(a.hashCode(), b.hashCode())
        assertNotEquals(a, plain)
        assertNull(plain.logprobs)
        assertEquals(TokenEvent.Token(0, 1, "x", logprobs.single()), TokenEvent.Token(0, 1, "x", TokenLogprobs(-0.5f, emptyList())))
        assertNotEquals(TokenEvent.Token(0, 1, "x", logprobs.single()), TokenEvent.Token(0, 1, "x"))
    }
}
