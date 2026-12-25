package com.donfuldauer.kggml.samples.showcase.speech

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.donfuldauer.kggml.samples.showcase.ErrorCard
import com.donfuldauer.kggml.samples.showcase.InfoCard
import com.donfuldauer.kggml.samples.showcase.SectionTitle
import com.donfuldauer.kggml.samples.showcase.Stepper
import com.donfuldauer.kggml.samples.showcase.llm.clipSeconds
import com.donfuldauer.kggml.samples.showcase.models.ModelChoice
import com.donfuldauer.kggml.samples.showcase.models.ModelPathPicker
import com.donfuldauer.kggml.samples.showcase.models.ModelSlot

/** "Speak" under an assistant message, "Stop" while that message is spoken. */
@Composable
internal fun SpeakButton(message: SpokenMessage, text: String, controller: SpeechController, recording: Boolean) {
    val state by controller.state.collectAsState()
    val speaking = state.speakingMessage == message
    TextButton(
        onClick = { if (speaking) controller.stop() else controller.speak(message.index, text) },
        enabled = speaking || (state.canSpeak && !recording),
        modifier = Modifier.testTag(SpeechTags.speak(message.index)),
    ) { Text(if (speaking) "Stop" else "Speak") }
}

/** The voice conversation and the models behind it: speech-to-text, the chat above, text-to-speech. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun SpeechPanel(
    controller: SpeechController,
    chatBusy: Boolean,
    voiceChoices: List<ModelChoice>,
    transcriberChoices: List<ModelChoice>,
) {
    val state by controller.state.collectAsState()
    val listening = state.stage == SpeechStage.LISTENING
    InfoCard(SpeechTags.PANEL, merge = false) {
        SectionTitle("Voice conversation")
        Text(
            "Talk to the chat model and hear its answer: Whisper, llama.cpp and the text-to-speech model all run on this device.",
            style = MaterialTheme.typography.bodySmall,
        )
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                onClick = controller::talk,
                enabled = listening || (state.canTalk && !chatBusy),
                modifier = Modifier.testTag(SpeechTags.TALK),
            ) { Text(if (listening) "Send question (${clipSeconds(state.recordingMs)})" else "Talk") }
            OutlinedButton(onClick = controller::stop, enabled = state.isBusy, modifier = Modifier.testTag(SpeechTags.STOP)) {
                Text("Stop")
            }
        }
        Text(state.stage.label, style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag(SpeechTags.STAGE))
        state.status?.let { Text(it, style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag(SpeechTags.STATUS)) }
        state.error?.let { ErrorCard(it, SpeechTags.ERROR) }
        Stepper(
            label = "Voice",
            valueText = state.voice ?: "Default",
            tag = SpeechTags.VOICE,
            enabled = !state.isBusy && state.voices.size > 1,
            onDecrement = { controller.stepVoice(-1) },
            onIncrement = { controller.stepVoice(1) },
        )
        SpeechModels(state, controller, voiceChoices, transcriberChoices)
    }
}

@Composable
private fun SpeechModels(
    state: SpeechState,
    controller: SpeechController,
    voiceChoices: List<ModelChoice>,
    transcriberChoices: List<ModelChoice>,
) {
    ModelPathPicker(
        title = "Text-to-speech model",
        fieldLabel = "Speech model (Kokoro or Pocket TTS GGUF)",
        slot = ModelSlot.TEXT_TO_SPEECH,
        choices = voiceChoices,
        path = state.modelPath,
        enabled = !state.isBusy,
        fieldTag = SpeechTags.MODEL_PATH,
        onPathChange = controller::setModelPath,
        onChoose = { controller.useModel(it.path, it.projectorPath) },
    )
    OutlinedTextField(
        value = state.projectorPath,
        onValueChange = controller::setProjectorPath,
        label = { Text("Its projector (mmproj GGUF)") },
        singleLine = true,
        enabled = !state.isBusy,
        modifier = Modifier.fillMaxWidth().testTag(SpeechTags.PROJECTOR_PATH),
    )
    ModelPathPicker(
        title = "Speech-to-text model",
        fieldLabel = "Whisper model of the voice conversation",
        slot = ModelSlot.WHISPER,
        choices = transcriberChoices,
        path = state.transcriberPath,
        enabled = !state.isBusy,
        fieldTag = SpeechTags.TRANSCRIBER_PATH,
        onPathChange = controller::setTranscriberPath,
        onChoose = { controller.setTranscriberPath(it.path) },
    )
}
