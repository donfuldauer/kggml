package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.TokenEvent
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

// The timing checks of NativeLlamaEngineContract (#413), apart so the contract stays readable. A chat reply's timings
// are checked with the reasoning (NativeLlamaReasoningChecks.kt).

/**
 * The token count and timings of a streamed generation's [completed] event on a real CPU engine [this] (the tiny
 * model), which streamed [tokens] tokens; then the load time, and a fresh generation's prompt / generation split, which
 * adds up to the total and puts the first token after the prompt.
 */
internal suspend fun LlamaEngine.checkGenerationTimings(completed: TokenEvent.Completed, tokens: Int) {
    assertEquals(completed.tokenCount, tokens)
    assertEquals(tokens, assertNotNull(completed.timings).generatedTokens)
    assertTrue(loadMs > 0.0, "load: $loadMs")
    val result = generateText("ab z ab", GenerationOptions.GREEDY.copy(maxTokens = 6, reusePromptCache = false))
    val timings = assertNotNull(result.timings)
    assertEquals(result.tokens.size, timings.generatedTokens)
    assertTrue(timings.promptTokens > 0, "$timings")
    assertTrue(timings.promptMs > 0.0 && timings.generationMs > 0.0, "$timings")
    assertEquals(timings.promptMs + timings.generationMs, timings.totalMs, 1e-6)
    val firstToken = assertNotNull(timings.timeToFirstTokenMs)
    assertTrue(firstToken > timings.promptMs && firstToken <= timings.totalMs, "$timings")
    assertNotNull(timings.generationTokensPerSecond)
}
