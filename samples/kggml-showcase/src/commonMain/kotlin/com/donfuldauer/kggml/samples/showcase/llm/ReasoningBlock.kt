package com.donfuldauer.kggml.samples.showcase.llm

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontStyle

/**
 * A reasoning model's thinking (#407): a "Thinking" toggle and, when expanded, the text in a smaller italic style, so a
 * long chain of thought does not bury the answer.
 */
@Composable
internal fun ReasoningBlock(reasoning: String, owner: String, initiallyExpanded: Boolean) {
    var expanded by rememberSaveable(owner) { mutableStateOf(initiallyExpanded) }
    Column(Modifier.fillMaxWidth().testTag(LlmChatTags.reasoning(owner))) {
        TextButton(onClick = { expanded = !expanded }, modifier = Modifier.testTag(LlmChatTags.reasoningToggle(owner))) {
            Text(if (expanded) "Thinking ▾" else "Thinking ▸", style = MaterialTheme.typography.labelSmall)
        }
        if (expanded) {
            Text(reasoning.trim(), style = MaterialTheme.typography.bodySmall, fontStyle = FontStyle.Italic)
        }
    }
}
