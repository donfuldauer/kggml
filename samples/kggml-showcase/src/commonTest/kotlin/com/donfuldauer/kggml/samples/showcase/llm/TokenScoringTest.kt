package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.ChatOptions
import com.donfuldauer.kggml.llama.ChatTemplate
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class TokenScoringTest {
    private val pieces = mapOf(1 to "<s>", 10 to "The", 11 to " sky", 12 to " is", 13 to " blue", 14 to " grey", 15 to " red")

    @Test
    fun rowsMapToTheTokensTheyPredictAndTheLastRowIsDropped() {
        // tokens: <s> The | sky is blue  (context = 2 tokens, so 3 scored tokens and 4 rows)
        val tokens = intArrayOf(1, 10, 11, 12, 13)
        val logProbs = floatArrayOf(-0.5f, -0.1f, -1.5f, Float.NaN)
        val top = mapOf(0 to intArrayOf(11, 14), 1 to intArrayOf(12, 15), 2 to intArrayOf(14, 13), 3 to intArrayOf(1, 10))
        val topLog = mapOf(
            0 to floatArrayOf(-0.5f, -2f),
            1 to floatArrayOf(-0.1f, -3f),
            2 to floatArrayOf(-0.4f, -1.5f),
            3 to floatArrayOf(-1f, -2f),
        )
        val scored = scoredTokens(tokens, 2, logProbs, { top.getValue(it) }, { topLog.getValue(it) }, { pieces.getValue(it) })
        assertEquals(listOf(" sky", " is", " blue"), scored.map { it.text })
        assertEquals(listOf(-0.5f, -0.1f, -1.5f), scored.map { it.logProbability })
        assertEquals(listOf(true, true, false), scored.map { it.isTopChoice })
        assertEquals(listOf(TokenAlternative(14, " grey", -0.4f), TokenAlternative(13, " blue", -1.5f)), scored[2].alternatives)
        assertTrue(abs(scored[0].probability - exp(-0.5)) < 1e-6)
    }

    @Test
    fun theTopChoiceComparesTokenIdsNotTheirText() {
        // Two byte tokens that both decode to U+FFFD: the model's top choice is the other one.
        val token = ScoredToken(7, "\uFFFD", -2f, listOf(TokenAlternative(8, "\uFFFD", -0.5f)))
        assertFalse(token.isTopChoice)
        assertTrue(token.copy(alternatives = listOf(TokenAlternative(7, "\uFFFD", -0.5f))).isTopChoice)
    }

    @Test
    fun badShapesAreRejected() {
        val tokens = intArrayOf(1, 10, 11)
        assertFailsWith<IllegalArgumentException> {
            scoredTokens(tokens, 0, floatArrayOf(0f, 0f, 0f, 0f), { IntArray(0) }, { FloatArray(0) }, { "" })
        }
        assertFailsWith<IllegalArgumentException> { scoredTokens(tokens, 1, floatArrayOf(0f), { IntArray(0) }, { FloatArray(0) }, { "" }) }
    }

    @Test
    fun perplexityIsTheExponentOfTheNegativeMeanLogProbability() {
        val score = TextScore(3, listOf(ScoredToken(1, "a", ln(0.5f), emptyList()), ScoredToken(2, "b", ln(0.25f), emptyList())))
        assertTrue(abs(score.perplexity!! - exp(-(ln(0.5) + ln(0.25)) / 2)) < 1e-4)
        assertEquals("2 token(s) after 3 context token(s) · mean log-prob -1.04 · perplexity 2.83 · 0 top-1", score.summary)
        val empty = TextScore(1, emptyList())
        assertNull(empty.perplexity)
        assertEquals("0 token(s) after 1 context token(s) · 0 top-1", empty.summary)
        assertEquals(
            "0 token(s) after 0 context token(s) · first token not scored (no context) · 0 top-1",
            TextScore(contextTokens = 0, tokens = emptyList()).summary,
        )
    }

    @Test
    fun visibleTokensShowTheirWhitespace() {
        assertEquals("\"·Paris\"", visibleToken(" Paris"))
        assertEquals("\"\\n\"", visibleToken("\n"))
        assertEquals("50.0%", formatPercent(ln(0.5f)))
    }

    @OptIn(ExperimentalKggmlApi::class)
    @Test
    fun templateSettingsBecomeChatOptions() {
        assertEquals(ChatOptions.DEFAULT, ChatTemplateSettings().chatOptions(modelTemplate = "{{ x }}"))
        assertEquals(
            ChatTemplate.Builtin(ChatTemplateSettings.FALLBACK_BUILTIN_TEMPLATE),
            ChatTemplateSettings().chatOptions(modelTemplate = null).template,
        )
        val jinja = ChatTemplateSettings(choice = TemplateChoice.JINJA, jinjaSource = "{{ m }}", thinking = ThinkingMode.ON)
        assertEquals(ChatOptions(ChatTemplate.Jinja("{{ m }}"), enableThinking = true), jinja.chatOptions(null))
        assertEquals("Chat template: custom Jinja (7 chars)", jinja.describe(hasModelTemplate = false))
        assertEquals("Model has no chat template: using ChatML", ChatTemplateSettings().describe(hasModelTemplate = false))
        val blank = ChatTemplateSettings(choice = TemplateChoice.BUILTIN, builtinName = " ")
        assertEquals("Pick a builtin chat format", blank.problem)
        assertFailsWith<IllegalStateException> { blank.chatOptions(null) }
    }
}
