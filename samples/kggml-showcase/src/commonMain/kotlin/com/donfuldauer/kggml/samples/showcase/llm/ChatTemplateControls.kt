package com.donfuldauer.kggml.samples.showcase.llm

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

/**
 * Chat-template controls (`ChatOptions`): the template (the model's, a builtin format or custom Jinja), the
 * `enable_thinking` variable, extra template variables, and the rendered prompt.
 */
@Composable
internal fun TemplateControls(state: LlmChatState, actions: LlmChatController) {
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Chat template", fontWeight = FontWeight.Bold)
        state.loaded?.let { loaded ->
            Text(
                state.templates.describe(loaded.hasChatTemplate),
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag(LlmChatTags.CHAT_TEMPLATE),
            )
        }
        TemplateSource(state, actions)
        ThinkingAndVariables(state, actions)
        RenderedPrompt(state, actions)
    }
}

/** Where the template comes from, and the builtin format's name or the Jinja source. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun TemplateSource(state: LlmChatState, actions: LlmChatController) {
    val editable = !state.isBusy
    val templates = state.templates
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            TemplateChoice.entries.forEach { choice ->
                FilterChip(
                    selected = templates.choice == choice,
                    onClick = { actions.setTemplateChoice(choice) },
                    enabled = editable,
                    label = { Text(choice.label) },
                    modifier = Modifier.testTag(LlmChatTags.templateChoice(choice)),
                )
            }
        }
        when (templates.choice) {
            TemplateChoice.MODEL -> Unit
            TemplateChoice.BUILTIN -> FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                state.builtinTemplates.forEach { name ->
                    FilterChip(
                        selected = templates.builtinName == name,
                        onClick = { actions.setBuiltinTemplate(name) },
                        enabled = editable,
                        label = { Text(name) },
                        modifier = Modifier.testTag(LlmChatTags.builtinTemplate(name)),
                    )
                }
            }
            TemplateChoice.JINJA -> {
                OutlinedTextField(
                    value = templates.jinjaSource,
                    onValueChange = actions::setJinjaTemplate,
                    label = { Text("Jinja chat template") },
                    enabled = editable,
                    textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
                    modifier = Modifier.fillMaxWidth().heightIn(min = 100.dp).testTag(LlmChatTags.JINJA),
                )
                if (state.loaded?.modelTemplate != null) {
                    OutlinedButton(
                        onClick = actions::copyModelTemplate,
                        enabled = editable,
                        modifier = Modifier.testTag(LlmChatTags.COPY_MODEL_TEMPLATE),
                    ) { Text("Start from the model's template") }
                }
            }
        }
    }
}

/** The `enable_thinking` choice, the extra template variables, and why the settings cannot be used. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ThinkingAndVariables(state: LlmChatState, actions: LlmChatController) {
    val editable = !state.isBusy
    val templates = state.templates
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Thinking (enable_thinking)", style = MaterialTheme.typography.bodySmall)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            ThinkingMode.entries.forEach { mode ->
                FilterChip(
                    selected = templates.thinking == mode,
                    onClick = { actions.setThinking(mode) },
                    enabled = editable,
                    label = { Text(mode.label) },
                    modifier = Modifier.testTag(LlmChatTags.thinking(mode)),
                )
            }
        }
        OutlinedTextField(
            value = templates.variablesJson,
            onValueChange = actions::setTemplateVariables,
            label = { Text("Template variables (JSON object, optional)") },
            placeholder = { Text("""{"date_string": "10 Dec 2026"}""") },
            enabled = editable,
            singleLine = true,
            textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
            modifier = Modifier.fillMaxWidth().testTag(LlmChatTags.TEMPLATE_VARIABLES),
        )
        templates.problem?.let {
            Text(it, color = MaterialTheme.colorScheme.error, modifier = Modifier.testTag(LlmChatTags.TEMPLATE_PROBLEM))
        }
    }
}

/** "Show rendered prompt" and the prompt `LlamaEngine.formatChat` renders for the conversation. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun RenderedPrompt(state: LlmChatState, actions: LlmChatController) {
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(
                onClick = actions::showRenderedPrompt,
                enabled = state.canRenderPrompt,
                modifier = Modifier.testTag(LlmChatTags.SHOW_PROMPT),
            ) { Text("Show rendered prompt") }
            if (state.renderedPrompt != null) {
                OutlinedButton(onClick = actions::hideRenderedPrompt, modifier = Modifier.testTag(LlmChatTags.HIDE_PROMPT)) {
                    Text("Hide prompt")
                }
            }
        }
        if (state.renderedPrompt != null && state.continueWhenFull) {
            Text(
                "The whole conversation as the template renders it. When a turn no longer fits the context, the next " +
                    "chat drops the oldest messages first, so its prompt can be shorter than this.",
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag(LlmChatTags.RENDERED_PROMPT_NOTE),
            )
        }
        state.renderedPrompt?.let { prompt ->
            Card(
                modifier = Modifier.fillMaxWidth().semantics(mergeDescendants = true) {}.testTag(LlmChatTags.RENDERED_PROMPT),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
            ) {
                Text(
                    prompt,
                    style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
                    modifier = Modifier.padding(12.dp),
                )
            }
        }
    }
}
