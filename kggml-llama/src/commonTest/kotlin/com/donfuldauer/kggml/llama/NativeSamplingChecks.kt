package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import kotlin.math.exp
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.toList

/**
 * The #298 checks of [NativeLlamaEngineContract] (advanced samplers and log-probabilities on the real library), each
 * run on a fresh CPU engine over the tiny model; kept apart so the contract class stays readable.
 */
@OptIn(ExperimentalKggmlApi::class)
internal object NativeSamplingChecks {
    private val LETTERS: LlamaGrammar = LlamaGrammar.gbnf("root ::= [a-z] root")

    /** Every check, in order (one contract test runs them all). */
    val all: List<suspend (LlamaEngine) -> Unit> = listOf(
        ::everyAdvancedSamplerGeneratesReproducibly,
        ::defaultSamplerOptionsAndLogprobsDoNotChangeTheTokens,
        ::logitBiasBansAndForcesTokens,
        ::invalidBiasesEndTheFlowWithInvalidInput,
        ::logprobsAreTheRawLogSoftmaxOfTheModel,
    )

    private suspend fun LlamaEngine.greedy(prompt: String, maxTokens: Int): GenerationResult =
        generateText(prompt, GenerationOptions.GREEDY.copy(maxTokens = maxTokens))

    suspend fun everyAdvancedSamplerGeneratesReproducibly(engine: LlamaEngine) {
        val all = SamplerOptions(
            presencePenalty = 0.3f,
            frequencyPenalty = 0.2f,
            logitBias = mapOf(TinyLlamaModel.LETTER_BASE to 0.5f),
            dry = DryOptions(multiplier = 0.8f),
            xtc = XtcOptions(probability = 0.5f),
            typicalP = 0.9f,
            topNSigma = 1.5f,
            dynamicTemperatureRange = 0.3f,
        )
        for (sampler in listOf(all, all.copy(mirostat = Mirostat.V1()), all.copy(mirostat = Mirostat.V2()))) {
            val options = GenerationOptions(temperature = 0.9f, seed = 11, repeatPenalty = 1.1f, maxTokens = 12, sampler = sampler)
            val first = engine.generateText("ab", options)
            assertTrue(first.tokens.isNotEmpty() || first.stopReason == StopReason.END_OF_GENERATION)
            assertEquals(first, engine.generateText("ab", options), "same seed, same tokens: $sampler")
        }
        // Greedy decoding with every sampler that applies to it is still deterministic.
        val greedy = GenerationOptions.GREEDY.copy(maxTokens = 12, sampler = all)
        assertEquals(engine.generateText("ab", greedy), engine.generateText("ab", greedy))
    }

    suspend fun defaultSamplerOptionsAndLogprobsDoNotChangeTheTokens(engine: LlamaEngine) {
        for (base in listOf(
            GenerationOptions(seed = 5, maxTokens = 12),
            GenerationOptions.GREEDY.copy(maxTokens = 12, repeatPenalty = 1.3f),
        )) {
            val classic = engine.generateText("ab z", base)
            assertNull(classic.logprobs)
            assertEquals(classic, engine.generateText("ab z", base.copy(sampler = SamplerOptions.DEFAULT)))
            val withLogprobs = engine.generateText("ab z", base.copy(sampler = SamplerOptions(topLogprobs = 4)))
            assertContentEquals(classic.tokens, withLogprobs.tokens, "log-probabilities never change the sampling")
            assertEquals(classic.tokens.size, withLogprobs.logprobs?.size)
        }
    }

    suspend fun logitBiasBansAndForcesTokens(engine: LlamaEngine) {
        val greedy = engine.generateText("ab", GenerationOptions.GREEDY.copy(maxTokens = 8))
        assertTrue(greedy.tokens.isNotEmpty())
        val banned = greedy.tokens.toSet().associateWith { Float.NEGATIVE_INFINITY }
        for (temperature in listOf(0f, 1.5f)) {
            val options =
                GenerationOptions(temperature = temperature, seed = 3, maxTokens = 8, sampler = SamplerOptions(logitBias = banned))
            val result = engine.generateText("ab", options)
            assertTrue(result.tokens.none { it in banned }, "banned tokens were sampled: ${result.tokens.toList()}")
        }
        val forced = TinyLlamaModel.LETTER_BASE + 25
        val forcing = GenerationOptions.GREEDY.copy(maxTokens = 4, sampler = SamplerOptions(logitBias = mapOf(forced to 100f)))
        assertContentEquals(IntArray(4) { forced }, engine.generateText("ab", forcing).tokens)
    }

    suspend fun invalidBiasesEndTheFlowWithInvalidInput(engine: LlamaEngine) {
        val outOfVocabulary = GenerationOptions(sampler = SamplerOptions(logitBias = mapOf(TinyLlamaModel.VOCAB to 1f)))
        val eosBanned = GenerationOptions(
            grammar = LETTERS,
            sampler = SamplerOptions(logitBias = mapOf(engine.modelInfo.eosToken to Float.NEGATIVE_INFINITY)),
        )
        for (options in listOf(outOfVocabulary, eosBanned)) {
            val error = assertIs<TokenEvent.Error>(engine.generate("ab", options).toList().single())
            assertIs<InvalidInputException>(error.exception)
        }
        engine.greedy("ab", 2) // still usable
    }

    suspend fun logprobsAreTheRawLogSoftmaxOfTheModel(engine: LlamaEngine) {
        val n = 5
        val options = GenerationOptions.GREEDY.copy(maxTokens = 6, sampler = SamplerOptions(topLogprobs = n))
        val events = engine.generate("ab", options).toList().filterIsInstance<TokenEvent.Token>()
        assertTrue(events.isNotEmpty())
        for (event in events) {
            val logprobs = assertNotNull(event.logprobs)
            assertEquals(n, logprobs.top.size)
            assertTrue((1 until n).all { logprobs.top[it - 1].logprob >= logprobs.top[it].logprob }, "sorted")
            assertTrue(logprobs.top.sumOf { exp(it.logprob.toDouble()) } <= 1.0 + 1e-4, "normalized")
            assertTrue(logprobs.logprob <= 0f)
            assertEquals(logprobs.top.first().tokenId, event.tokenId, "greedy picks the most likely token")
            assertEquals(logprobs.top.first().logprob, logprobs.logprob, 1e-6f)
        }

        // The same log-probabilities as scoring the generated text (llama.cpp's raw distribution).
        val result = engine.generateText("ab", options)
        val prompt = engine.tokenize("ab", addSpecial = true, parseSpecial = true)
        val scores = engine.score(prompt + result.tokens, firstScored = prompt.size, topK = 1)
        val logprobs = assertNotNull(result.logprobs)
        assertEquals(result.tokens.size, logprobs.size)
        logprobs.forEachIndexed { i, lp -> assertEquals(scores.tokenLogProbabilities[i], lp.logprob, 1e-4f, "token $i") }

        // Temperature, grammar and bias change the choice, never the reported distribution of the first token.
        val variants = listOf(
            GenerationOptions(temperature = 0.9f, seed = 1, maxTokens = 1),
            GenerationOptions(temperature = 0f, maxTokens = 1, grammar = LETTERS),
            GenerationOptions(
                temperature = 0f,
                maxTokens = 1,
                sampler = SamplerOptions(logitBias = mapOf(TinyLlamaModel.LETTER_BASE to 30f)),
            ),
        ).map { engine.generateText("ab", it.copy(sampler = it.sampler.copy(topLogprobs = n))).logprobs!!.single().top }
        variants.forEach { assertEquals(logprobs.first().top, it) }
    }
}
