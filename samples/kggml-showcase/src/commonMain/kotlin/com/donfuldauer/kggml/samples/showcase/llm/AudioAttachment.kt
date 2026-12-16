package com.donfuldauer.kggml.samples.showcase.llm

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp

/**
 * "Attach audio" (tap to start recording, tap again to stop; at most [LlmChatController.MAX_AUDIO_CLIP_SECONDS]) and
 * the pending clip with its remove button. Enabled once a model whose projector takes audio is loaded.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun AudioAttachment(state: LlmChatState, actions: LlmChatController) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        val recordingMs = state.recordingMs
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(
                onClick = actions::toggleAudioRecording,
                enabled = state.isRecordingAudio || state.canRecordAudio,
                modifier = Modifier.testTag(LlmChatTags.ATTACH_AUDIO),
            ) {
                val maxMs = LlmChatController.MAX_AUDIO_CLIP_SECONDS * LlmChatController.MS_PER_SECOND
                Text(if (recordingMs != null) "Stop recording (${clipSeconds(recordingMs)} / ${clipSeconds(maxMs)})" else "Attach audio")
            }
            state.audio?.let { audio ->
                Text(audio.label, modifier = Modifier.testTag(LlmChatTags.AUDIO_CLIP))
                OutlinedButton(
                    onClick = actions::clearAudio,
                    enabled = !state.isRecordingAudio,
                    modifier = Modifier.testTag(LlmChatTags.AUDIO_REMOVE),
                ) { Text("Remove") }
            }
        }
        if (state.loaded?.supportsAudio != true && state.micAvailable) {
            Text("Audio clips need a model whose projector has an audio encoder.", style = MaterialTheme.typography.bodySmall)
        }
    }
}
