package com.donfuldauer.kggml.samples.showcase.llm

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.ChatRole
import com.donfuldauer.kggml.samples.showcase.SectionTitle
import com.donfuldauer.kggml.samples.showcase.Stepper
import com.donfuldauer.kggml.samples.showcase.formatDecimal
import kotlin.math.exp

/** The "Token scoring" panel: `LlamaEngine.score` of a text after a context, token by token. */
@Composable
internal fun ScoringPanel(state: LlmChatState, actions: LlmChatController) {
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        SectionTitle("Teacher-forced token scoring")
        Text(
            "LlamaEngine.score evaluates the text after the context in one pass, without sampling: how likely the model " +
                "found each token, and what it would have picked there instead. Lower perplexity means less surprising text.",
            style = MaterialTheme.typography.bodySmall,
        )
        ScoringInputs(state, actions)
        state.textScore?.let { ScoreResult(it) }
    }
}

@OptIn(ExperimentalKggmlApi::class, ExperimentalLayoutApi::class)
@Composable
private fun ScoringInputs(state: LlmChatState, actions: LlmChatController) {
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        OutlinedTextField(
            value = state.scoreContext,
            onValueChange = actions::setScoreContext,
            label = { Text("Context (not scored)") },
            modifier = Modifier.fillMaxWidth().testTag(LlmChatTags.SCORE_CONTEXT),
        )
        OutlinedTextField(
            value = state.scoreText,
            onValueChange = actions::setScoreText,
            label = { Text("Text to score") },
            modifier = Modifier.fillMaxWidth().testTag(LlmChatTags.SCORE_TEXT),
        )
        Stepper(
            label = "Alternatives",
            valueText = state.scoreTopK.toString(),
            tag = LlmChatTags.SCORE_TOP_K,
            enabled = !state.isBusy,
            onDecrement = { actions.setScoreTopK(state.scoreTopK - 1) },
            onIncrement = { actions.setScoreTopK(state.scoreTopK + 1) },
        )
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = actions::score, enabled = state.canScore, modifier = Modifier.testTag(LlmChatTags.SCORE)) {
                Text("Score")
            }
            OutlinedButton(
                onClick = actions::useLastReplyForScoring,
                enabled = !state.isBusy && state.messages.any { it.role == ChatRole.ASSISTANT },
                modifier = Modifier.testTag(LlmChatTags.SCORE_LAST_REPLY),
            ) { Text("Use the last chat reply") }
        }
    }
}

/** The summary line, then one line per scored token; a token the model would not have picked first is in red. */
@Composable
private fun ScoreResult(score: TextScore) {
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text(score.summary, fontWeight = FontWeight.Medium, modifier = Modifier.testTag(LlmChatTags.SCORE_SUMMARY))
        score.tokens.forEachIndexed { index, token ->
            val alternatives = token.alternatives.joinToString("  ") { "${visibleToken(it.text)} ${formatPercent(it.logProbability)}" }
            val logProbability = formatDecimal(token.logProbability.toDouble(), 2)
            Text(
                "${visibleToken(token.text)}  ${formatPercent(token.logProbability)} (log-prob $logProbability)" +
                    if (alternatives.isEmpty()) "" else "  ·  top: $alternatives",
                style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
                color = if (token.isTopChoice) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.error,
                modifier = Modifier.testTag(LlmChatTags.scoredToken(index)),
            )
        }
    }
}

/** A token's text with its whitespace visible: `"·Paris"` for `" Paris"`, `"\\n"` for a newline. */
internal fun visibleToken(text: String): String = "\"" + text.replace(" ", "·").replace("\n", "\\n") + "\""

/** The probability of a log-probability as a percentage: `"87.5%"`. */
internal fun formatPercent(logProbability: Float): String = "${formatDecimal(exp(logProbability.toDouble()) * TokenFormat.PERCENT, 1)}%"

private object TokenFormat {
    const val PERCENT = 100.0
}
