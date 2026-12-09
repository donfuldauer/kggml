package com.donfuldauer.kggml.benchmark

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.GenerationOptions
import com.donfuldauer.kggml.llama.LlamaEngine
import com.donfuldauer.kggml.llama.TokenScores

/**
 * The CPU reference's next-token distribution at every teacher-forced step (#347), recorded once on the reference run
 * and compared with each candidate's ([teacherForce]).
 *
 * @property promptTokens the prompt's tokens, as generation tokenizes them.
 * @property reference the reference's greedy tokens.
 * @property expected the token expected at each step: [reference], plus [END_OF_GENERATION] when the reference stopped
 *   before its token limit.
 * @property endToken the token the reference predicts after its last token (the end-of-generation token it stopped
 *   on when [expected] ends with [END_OF_GENERATION]).
 * @property topTokens per row (one per step, plus the row after the last token), the reference's [LLAMA_SCORE_TOP_K]
 *   most likely tokens.
 * @property topLogProbabilities their log-probabilities, row by row.
 * @property logProbabilities per step, the reference's log-probability of the expected token.
 */
class ReferenceDistribution(
    val promptTokens: IntArray,
    val reference: IntArray,
    val expected: IntArray,
    val endToken: Int,
    val topTokens: List<IntArray>,
    val topLogProbabilities: List<FloatArray>,
    val logProbabilities: List<Double>,
)

/** The scoring options of the teacher-forced steps: the prompt is tokenized as greedy generation does. */
private val STEP: GenerationOptions = GenerationOptions.GREEDY

/**
 * Scores [reference] (the greedy tokens [engine] generated after [prompt]) on [engine] itself: its distribution at every
 * step ([ReferenceDistribution]). A reference that stopped before [maxTokens] adds a step expecting
 * [END_OF_GENERATION].
 */
@OptIn(ExperimentalKggmlApi::class)
internal suspend fun referenceDistribution(
    engine: LlamaEngine,
    prompt: String,
    reference: IntArray,
    maxTokens: Int,
): ReferenceDistribution {
    val promptTokens = engine.tokenize(prompt, STEP.addSpecialTokens, STEP.parseSpecialTokens)
    val scores = engine.score(promptTokens + reference, firstScored = promptTokens.size, topK = LLAMA_SCORE_TOP_K)
    val expected = if (reference.size < maxTokens) reference + END_OF_GENERATION else reference
    val rows = List(scores.rows) { it }
    val endToken = scores.topTokens(reference.size).first()
    return ReferenceDistribution(
        promptTokens = promptTokens,
        reference = reference,
        expected = expected,
        endToken = endToken,
        topTokens = rows.map(scores::topTokens),
        topLogProbabilities = rows.map(scores::topLogProbabilities),
        logProbabilities = expected.indices.map { i ->
            if (i < reference.size) scores.tokenLogProbabilities[i].toDouble() else scores.topLogProbabilities(i).first().toDouble()
        },
    )
}

/**
 * Teacher-forces [engine] on the reference's tokens in one [LlamaEngine.score] pass (#347): at every step the candidate
 * predicts its most likely next token after the prompt and the reference's first `i` tokens ([teacherForcing], #344),
 * and its distribution is compared with the [reference]'s ([klDivergence], perplexity of the reference's tokens). At an
 * end step the candidate stops when its most likely token is the reference's [ReferenceDistribution.endToken].
 */
@OptIn(ExperimentalKggmlApi::class)
internal suspend fun teacherForce(engine: LlamaEngine, reference: ReferenceDistribution): TeacherForcing {
    val tokens = reference.promptTokens + reference.reference
    val scores = engine.score(tokens, firstScored = reference.promptTokens.size, topK = 1, queries = reference.topTokens)
    return compareScores(reference, scores)
}

/** The [TeacherForcing] of a candidate's [scores] against the [reference]'s distribution. */
@OptIn(ExperimentalKggmlApi::class)
internal fun compareScores(reference: ReferenceDistribution, scores: TokenScores): TeacherForcing {
    val expected = reference.expected
    val predicted = expected.indices.map { i ->
        val top = scores.topTokens(i).first()
        if (expected[i] == END_OF_GENERATION && top == reference.endToken) END_OF_GENERATION else top
    }
    val logProbabilities = expected.indices.map { i ->
        // The end step's expected token is the reference's end token, its first queried (top) token.
        if (i < reference.reference.size) scores.tokenLogProbabilities[i].toDouble() else scores.queryLogProbabilities(i).first().toDouble()
    }
    return teacherForcing(expected, predicted).copy(
        klDivergences = expected.indices.map { i -> klDivergence(reference.topLogProbabilities[i], scores.queryLogProbabilities(i)) },
        referencePerplexity = perplexity(reference.logProbabilities),
        perplexity = perplexity(logProbabilities),
    )
}
