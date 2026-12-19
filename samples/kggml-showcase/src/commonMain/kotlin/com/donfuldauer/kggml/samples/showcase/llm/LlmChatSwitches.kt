package com.donfuldauer.kggml.samples.showcase.llm

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp

/** The switches of the conversation: context shifting and tools. */
@Composable
internal fun ChatSwitches(state: LlmChatState, actions: LlmChatController) {
    Column {
        ContextShiftSwitch(state, actions)
        ToolsSwitch(state, actions)
    }
}

/** "Continue when the context is full": chat turns shift the context (#290) instead of stopping. */
@Composable
private fun ContextShiftSwitch(state: LlmChatState, actions: LlmChatController) {
    val label = "Continue when the context is full (drops the oldest exchanges)"
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Switch(
            checked = state.continueWhenFull,
            onCheckedChange = actions::setContinueWhenFull,
            enabled = !state.isBusy,
            // The label next to it is a sibling: name the switch itself for accessibility services.
            modifier = Modifier.testTag(LlmChatTags.CONTEXT_SHIFT).semantics { contentDescription = label },
        )
        Text(label)
    }
}

/** "Tools": the model may call the demo's calculator and clock (#408). */
@Composable
private fun ToolsSwitch(state: LlmChatState, actions: LlmChatController) {
    val label = "Tools: let the model call a calculator and a clock (needs a Jinja chat template)"
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Switch(
            checked = state.toolsEnabled,
            onCheckedChange = actions::setToolsEnabled,
            enabled = !state.isBusy,
            modifier = Modifier.testTag(LlmChatTags.TOOLS).semantics { contentDescription = label },
        )
        Text(label)
    }
}
