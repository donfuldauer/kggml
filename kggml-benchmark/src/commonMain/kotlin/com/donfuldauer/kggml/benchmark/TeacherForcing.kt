package com.donfuldauer.kggml.benchmark

import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.llama.GenerationOptions
import com.donfuldauer.kggml.llama.LlamaEngine

/**
 * Feeds [engine] the [reference]'s tokens one step at a time after [prompt] and records the greedy token it predicts
 * after each prefix ([teacherForcing], #344). The reuse of the session's common prefix
 * ([GenerationOptions.reusePromptCache]) makes each step evaluate about one token. A reference that stopped before
 * [maxTokens] adds a step that expects [END_OF_GENERATION]. A step whose context text does not tokenize back to the
 * prompt's and the reference's tokens is not scored: the engine takes text, not tokens.
 */
internal suspend fun teacherForce(engine: LlamaEngine, prompt: String, reference: IntArray, maxTokens: Int): TeacherForcing {
    val step = GenerationOptions.GREEDY.copy(maxTokens = 1, reusePromptCache = true)
    val promptTokens = engine.tokenize(prompt, step.addSpecialTokens, step.parseSpecialTokens)
    val expected = if (reference.size < maxTokens) reference + END_OF_GENERATION else reference
    val predicted = expected.indices.map { i ->
        val prefix = reference.copyOf(i)
        val context = prompt + engine.detokenize(prefix)
        val tokens = engine.tokenize(context, step.addSpecialTokens, step.parseSpecialTokens)
        if (tokens.contentEquals(promptTokens + prefix)) nextToken(engine, context, step) else null
    }
    return teacherForcing(expected, predicted)
}

/** The greedy token [engine] generates after [context], or [END_OF_GENERATION]. */
private suspend fun nextToken(engine: LlamaEngine, context: String, options: GenerationOptions): Int {
    var token = END_OF_GENERATION
    engine.generate(context, options).collect { event ->
        when (event) {
            is TokenEvent.Token -> if (token == END_OF_GENERATION) token = event.tokenId
            is TokenEvent.Error -> throw event.exception
            is TokenEvent.Completed -> Unit
        }
    }
    return token
}
