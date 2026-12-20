package com.donfuldauer.kggml.samples.showcase.whisper

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.samples.showcase.DeviceProfileToggle
import com.donfuldauer.kggml.samples.showcase.ShowcaseDestination
import com.donfuldauer.kggml.samples.showcase.appliedConfigLine
import com.donfuldauer.kggml.samples.showcase.displayName
import com.donfuldauer.kggml.samples.showcase.models.ModelChoice
import com.donfuldauer.kggml.samples.showcase.models.ModelPathPicker
import com.donfuldauer.kggml.samples.showcase.models.ModelSlot

/** Test tags of the Whisper Studio controls. */
object WhisperStudioTags {
    const val MODEL_PATH = "whisper-model-path"
    const val FILE_PATH = "whisper-file-path"
    const val START = "whisper-start"
    const val STOP = "whisper-stop"
    const val CANCEL = "whisper-cancel"
    const val TRANSCRIBE_FILE = "whisper-transcribe-file"
    const val DETECT_LANGUAGE = "whisper-detect-language"
    const val TRANSCRIPT_LANGUAGE = "whisper-transcript-language"
    const val BACKGROUND_STRESS = "whisper-background-stress"
    const val WAVEFORM = "whisper-waveform"
    const val ACTIVITY = "whisper-activity"
    const val FILE_PROGRESS = "whisper-file-progress"
    const val ACTIVE_BACKEND = "whisper-active-backend"
    const val FALLBACK_REASON = "whisper-fallback-reason"
    const val DEVICE_PROFILE = "whisper-device-profile"
    const val APPLIED_CONFIG = "whisper-applied-config"
    const val PARTIAL = "whisper-partial"
    const val STATUS = "whisper-status"
    const val ERROR = "whisper-error"
    const val MIC_UNAVAILABLE = "whisper-mic-unavailable"
    const val DECODING_GREEDY = "whisper-decoding-greedy"
    const val DECODING_BEAM = "whisper-decoding-beam"
    const val BEAM_SIZE_DOWN = "whisper-beam-size-down"
    const val BEAM_SIZE_UP = "whisper-beam-size-up"
    const val BEAM_SIZE = "whisper-beam-size"
    const val WORD_TIMESTAMPS = "whisper-word-timestamps"
    const val FIT_AUDIO = "whisper-fit-audio"
    const val SILERO_VAD = "whisper-silero-vad"
    const val SILERO_VAD_MISSING = "whisper-silero-vad-missing"
    const val STREAM_CHUNK = "whisper-stream-chunk"

    /** The stream chunk size chip of [chunkMs] milliseconds, or of the model's default for `null` (#506). */
    fun streamChunkChip(chunkMs: Int?): String = "whisper-stream-chunk-${chunkMs ?: "default"}"

    /** The word list of the committed line tagged [lineTag] (`TranscriptLine.testTag`). */
    fun words(lineTag: String): String = "$lineTag-words"

    /** Word [wordIndex] of the committed line tagged [lineTag]. */
    fun word(lineTag: String, wordIndex: Int): String = "$lineTag-word-$wordIndex"

    fun backendChip(backend: ComputeBackend): String = "whisper-backend-${backend.name.lowercase()}"

    /** The [rank]-th (0 = most likely) language shown by Detect language. */
    fun detectedLanguage(rank: Int): String = "whisper-detected-language-$rank"
}

@Composable
fun WhisperStudioScreen(controller: WhisperStudioController, modelChoices: List<ModelChoice> = emptyList()) {
    val state by controller.state.collectAsState()
    WhisperStudioContent(
        state = state,
        modelChoices = modelChoices,
        onModelPathChange = controller::setModelPath,
        onFilePathChange = controller::setFilePath,
        onSelectBackend = controller::selectBackend,
        onBackgroundStressChange = controller::setBackgroundStress,
        onUseDeviceProfileChange = controller::setUseDeviceProfile,
        onBeamSearchChange = controller::setBeamSearch,
        onBeamSizeChange = controller::setBeamSize,
        onWordTimestampsChange = controller::setWordTimestamps,
        onFitAudioChange = controller::setFitAudio,
        onSileroVadChange = controller::setSileroVad,
        onStreamChunkChange = controller::selectStreamChunk,
        onStart = controller::startLive,
        onStop = controller::stop,
        onCancel = controller::cancel,
        onTranscribeFile = controller::transcribeFile,
        onDetectLanguage = controller::detectFileLanguage,
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun WhisperStudioContent(
    state: WhisperStudioState,
    /** Downloaded whisper models to offer next to the custom path. */
    modelChoices: List<ModelChoice> = emptyList(),
    onModelPathChange: (String) -> Unit = {},
    onFilePathChange: (String) -> Unit = {},
    onSelectBackend: (ComputeBackend) -> Unit = {},
    onBackgroundStressChange: (Boolean) -> Unit = {},
    onUseDeviceProfileChange: (Boolean) -> Unit = {},
    onBeamSearchChange: (Boolean) -> Unit = {},
    onBeamSizeChange: (Int) -> Unit = {},
    onWordTimestampsChange: (Boolean) -> Unit = {},
    onFitAudioChange: (Boolean) -> Unit = {},
    onSileroVadChange: (Boolean) -> Unit = {},
    onStreamChunkChange: (Int?) -> Unit = {},
    onStart: () -> Unit = {},
    onStop: () -> Unit = {},
    onCancel: () -> Unit = {},
    onTranscribeFile: () -> Unit = {},
    onDetectLanguage: () -> Unit = {},
) {
    val destination = ShowcaseDestination.WHISPER_STUDIO
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp)
            .testTag(destination.screenTag),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(destination.title, style = MaterialTheme.typography.headlineSmall)
        Text(destination.summary, style = MaterialTheme.typography.bodyMedium)

        ModelPathPicker(
            title = "Model",
            fieldLabel = "Speech model (Whisper .bin; Moonshine, Nemotron, Parakeet .gguf)",
            slot = ModelSlot.WHISPER,
            choices = modelChoices,
            path = state.modelPath,
            enabled = !state.isBusy,
            fieldTag = WhisperStudioTags.MODEL_PATH,
            onPathChange = onModelPathChange,
            onChoose = { onModelPathChange(it.path) },
        )

        Text("Compute backend", fontWeight = FontWeight.Bold)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            STUDIO_BACKENDS.forEach { backend ->
                FilterChip(
                    selected = state.selectedBackend == backend,
                    onClick = { onSelectBackend(backend) },
                    enabled = !state.isBusy,
                    label = { Text(backend.displayName()) },
                    modifier = Modifier.testTag(WhisperStudioTags.backendChip(backend)),
                )
            }
        }
        DeviceProfileToggle(state.useDeviceProfile, WhisperStudioTags.DEVICE_PROFILE, !state.isBusy, onUseDeviceProfileChange)
        ActiveBackendLines(state)
        DecodingControls(state, onBeamSearchChange, onBeamSizeChange)
        WordTimestampsToggle(state.wordTimestamps, enabled = !state.isBusy, onChange = onWordTimestampsChange)
        FitAudioToggle(state.fitAudio, enabled = !state.isBusy, onChange = onFitAudioChange)
        SileroVadToggle(state, onChange = onSileroVadChange)
        StreamChunkPicker(state, onChange = onStreamChunkChange)

        if (state.backgroundStressSupported) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Switch(
                    checked = state.backgroundStress,
                    onCheckedChange = onBackgroundStressChange,
                    enabled = !state.isBusy,
                    modifier = Modifier.testTag(WhisperStudioTags.BACKGROUND_STRESS),
                )
                Column {
                    Text("Background stress test", fontWeight = FontWeight.Bold)
                    Text(
                        "Keeps the selected backend in the background (no automatic CPU fallback): CPU stays " +
                            "transcribing, Metal is cut off by iOS.",
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
            }
        }

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            Button(onClick = onStart, enabled = state.canStartLive, modifier = Modifier.testTag(WhisperStudioTags.START)) {
                Text("Start dictation")
            }
            OutlinedButton(onClick = onStop, enabled = state.canStop, modifier = Modifier.testTag(WhisperStudioTags.STOP)) {
                Text("Stop")
            }
            OutlinedButton(onClick = onCancel, enabled = state.canCancel, modifier = Modifier.testTag(WhisperStudioTags.CANCEL)) {
                Text("Cancel")
            }
        }
        if (!state.micAvailable) {
            Text(
                "Live capture is not available on this platform.",
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag(WhisperStudioTags.MIC_UNAVAILABLE),
            )
        }
        Text(
            text = buildString {
                append(state.activity.label)
                state.captureFormat?.takeIf { state.source == TranscriptSource.LIVE }?.let {
                    append(" · ${it.sampleRate} Hz × ${it.channels} ch · ${formatDuration(state.capturedMs)} captured")
                }
            },
            style = MaterialTheme.typography.bodySmall,
            modifier = Modifier.testTag(WhisperStudioTags.ACTIVITY),
        )

        FileProgress(state)

        Waveform(state.levels)

        state.partial?.let { partial ->
            Card(
                modifier = Modifier.fillMaxWidth().semantics(mergeDescendants = true) {}.testTag(WhisperStudioTags.PARTIAL),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
            ) {
                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(partial.text.ifEmpty { "…" }, fontStyle = FontStyle.Italic)
                    Text(
                        "Partial · ${formatTimestamp(partial.startMs)} → ${formatTimestamp(partial.endMs)} · " +
                            "lag ${partial.lagMs} ms (target < 400 ms)",
                        style = MaterialTheme.typography.labelSmall,
                    )
                }
            }
        }

        if (state.committed.isNotEmpty()) {
            Text(
                if (state.source == TranscriptSource.FILE) "File transcript" else "Committed segments",
                fontWeight = FontWeight.Bold,
            )
        }
        state.transcriptLanguage?.takeIf { state.source == TranscriptSource.FILE }?.let {
            Text(
                "Detected language: $it",
                style = MaterialTheme.typography.labelMedium,
                modifier = Modifier.testTag(WhisperStudioTags.TRANSCRIPT_LANGUAGE),
            )
        }
        state.committed.forEach { line ->
            Row(
                modifier = Modifier.fillMaxWidth().semantics(mergeDescendants = true) {}.testTag(line.testTag),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text(line.timeLabel, style = MaterialTheme.typography.labelMedium)
                Text(line.text, fontWeight = FontWeight.Medium)
            }
            if (line.words.isNotEmpty()) WordTimings(line)
        }

        state.status?.let {
            Text(it, style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag(WhisperStudioTags.STATUS))
        }
        state.error?.let {
            Card(
                modifier = Modifier.fillMaxWidth().semantics(mergeDescendants = true) {}.testTag(WhisperStudioTags.ERROR),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer),
            ) {
                Text(it, modifier = Modifier.padding(12.dp))
            }
        }

        Text("Audio file", fontWeight = FontWeight.Bold)
        OutlinedTextField(
            value = state.filePath,
            onValueChange = onFilePathChange,
            label = { Text("WAV (16-bit / float) or raw 16 kHz PCM") },
            singleLine = true,
            enabled = !state.isBusy,
            modifier = Modifier.fillMaxWidth().testTag(WhisperStudioTags.FILE_PATH),
        )
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                onClick = onTranscribeFile,
                enabled = state.canTranscribeFile,
                modifier = Modifier.testTag(WhisperStudioTags.TRANSCRIBE_FILE),
            ) {
                Text("Transcribe file")
            }
            OutlinedButton(
                onClick = onDetectLanguage,
                enabled = state.canDetectLanguage,
                modifier = Modifier.testTag(WhisperStudioTags.DETECT_LANGUAGE),
            ) {
                Text("Detect language")
            }
        }
        if (state.detectedLanguages.isNotEmpty()) {
            Text("Most likely languages", fontWeight = FontWeight.Bold)
            state.detectedLanguages.forEachIndexed { rank, guess ->
                Text(
                    "${rank + 1}. ${guess.label}",
                    modifier = Modifier.testTag(WhisperStudioTags.detectedLanguage(rank)),
                )
            }
        }
    }
}

/** The backend the loaded model runs on (and its GPU), and why the engine fell back when it did. */
@Composable
private fun ActiveBackendLines(state: WhisperStudioState) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(
            text = state.activeBackend?.let { backend ->
                "Active: ${backend.displayName()}" + state.activeDevice?.let { " on $it" }.orEmpty() +
                    " (use_gpu=${state.usesGpu})"
            } ?: "Model not loaded",
            style = MaterialTheme.typography.bodySmall,
            modifier = Modifier.testTag(WhisperStudioTags.ACTIVE_BACKEND),
        )
        val requested = state.requestedConfig
        val applied = state.appliedConfig
        if (state.activeBackend != null && requested != null && applied != null) {
            Text(
                text = appliedConfigLine(requested, applied),
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag(WhisperStudioTags.APPLIED_CONFIG),
            )
        }
        state.fallbackReason?.let { reason ->
            Text(
                text = "Fallback: $reason",
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag(WhisperStudioTags.FALLBACK_REASON),
            )
        }
    }
}

/** Requests word timestamps (#303) for file transcription and live dictation. */
@Composable
private fun WordTimestampsToggle(checked: Boolean, enabled: Boolean, onChange: (Boolean) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        Checkbox(
            checked = checked,
            onCheckedChange = onChange,
            enabled = enabled,
            // The label is a sibling Text: name the checkbox itself for screen readers.
            modifier = Modifier.semantics { contentDescription = "Word timestamps" }.testTag(WhisperStudioTags.WORD_TIMESTAMPS),
        )
        Text(
            "Word timestamps (each transcript line lists its words with their start times; unsure words are dimmed)",
            style = MaterialTheme.typography.bodySmall,
        )
    }
}

/** Fits live dictation's encoder window to each turn's audio (#399). */
@Composable
private fun FitAudioToggle(checked: Boolean, enabled: Boolean, onChange: (Boolean) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        Checkbox(
            checked = checked,
            onCheckedChange = onChange,
            enabled = enabled,
            // The label is a sibling Text: name the checkbox itself for screen readers.
            modifier = Modifier.semantics { contentDescription = "Fit encoder window" }.testTag(WhisperStudioTags.FIT_AUDIO),
        )
        Text(
            "Fit encoder window (live dictation encodes each turn's audio instead of 30 s: faster, may cost accuracy)",
            style = MaterialTheme.typography.bodySmall,
        )
    }
}

/**
 * The stream chunk size of a cache-aware streaming model (Nemotron 3.5 ASR, #506; `TranscribeEngineOptions.streamChunkMs`):
 * one chip per size the loaded model offers, the first its default. Shown only for such a model, once it is loaded.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun StreamChunkPicker(state: WhisperStudioState, onChange: (Int?) -> Unit) {
    val sizes = state.streamChunkSizesMs
    if (sizes.isEmpty()) return
    Column(verticalArrangement = Arrangement.spacedBy(4.dp), modifier = Modifier.testTag(WhisperStudioTags.STREAM_CHUNK)) {
        Text("Stream chunk size", fontWeight = FontWeight.Bold)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            sizes.forEachIndexed { index, chunkMs ->
                // The default is selected as `null` (the model's own choice), the others by size.
                val value = chunkMs.takeIf { index > 0 }
                FilterChip(
                    selected = state.effectiveStreamChunkMs == chunkMs,
                    onClick = { onChange(value) },
                    enabled = !state.isBusy,
                    label = { Text(if (index == 0) "$chunkMs ms (default)" else "$chunkMs ms") },
                    modifier = Modifier.testTag(WhisperStudioTags.streamChunkChip(value)),
                )
            }
        }
        Text(
            "Audio encoded per step: smaller chunks commit text sooner, larger ones are more accurate. Changing it " +
                "reloads the model.",
            style = MaterialTheme.typography.bodySmall,
        )
    }
}

/**
 * Silero VAD (#302) for file transcription (only detected speech is decoded) and live dictation (neural turn detection);
 * disabled until the Silero VAD model is downloaded in the Models tab.
 */
@Composable
private fun SileroVadToggle(state: WhisperStudioState, onChange: (Boolean) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        Checkbox(
            checked = state.sileroVad,
            onCheckedChange = onChange,
            enabled = state.canToggleSileroVad,
            // The label is a sibling Text: name the checkbox itself for screen readers.
            modifier = Modifier.semantics { contentDescription = "Silero VAD" }.testTag(WhisperStudioTags.SILERO_VAD),
        )
        Column {
            Text(
                "Silero VAD (files: decode only detected speech; dictation: neural turn detection, robust in noise)",
                style = MaterialTheme.typography.bodySmall,
            )
            if (state.vadModelPath == null) {
                Text(
                    "Download the Silero VAD model in the Models tab to use it.",
                    style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier.testTag(WhisperStudioTags.SILERO_VAD_MISSING),
                )
            }
            state.pendingSileroVad?.let { pending ->
                Text(
                    "Silero VAD turns ${if (pending) "on" else "off"} when the current operation ends.",
                    style = MaterialTheme.typography.labelSmall,
                )
            }
        }
    }
}

/** The words of a committed [line] with their start times; words Whisper was unsure of are dimmed. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun WordTimings(line: TranscriptLine) {
    FlowRow(
        modifier = Modifier.fillMaxWidth().testTag(WhisperStudioTags.words(line.testTag)),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        line.words.forEachIndexed { i, word ->
            val color = if (word.isLowConfidence) {
                MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = WordTimingStyle.LOW_CONFIDENCE_ALPHA)
            } else {
                MaterialTheme.colorScheme.onSurface
            }
            Column(
                modifier = Modifier
                    .semantics(mergeDescendants = true) {
                        if (word.isLowConfidence) stateDescription = "low confidence"
                    }
                    .testTag(WhisperStudioTags.word(line.testTag, i)),
            ) {
                Text(word.text, color = color, style = MaterialTheme.typography.bodyMedium)
                Text(word.startLabel, color = color, style = MaterialTheme.typography.labelSmall)
            }
        }
    }
}

private object WordTimingStyle {
    /** Alpha of words Whisper was unsure of. */
    const val LOW_CONFIDENCE_ALPHA = 0.6f
}

/** Scrolling bar visualizer of recent microphone RMS levels. */
@Composable
private fun Waveform(levels: List<Float>) {
    val color = MaterialTheme.colorScheme.primary
    val baseline = MaterialTheme.colorScheme.outlineVariant
    Canvas(
        modifier = Modifier
            .fillMaxWidth()
            .height(64.dp)
            .testTag(WhisperStudioTags.WAVEFORM)
            .semantics { contentDescription = "Microphone level, ${levels.size} samples" },
    ) {
        val mid = size.height / 2
        drawLine(baseline, Offset(0f, mid), Offset(size.width, mid), strokeWidth = 1f)
        if (levels.isEmpty()) return@Canvas
        val step = size.width / WhisperStudioController.DEFAULT_MAX_LEVELS
        val stroke = (step * 0.6f).coerceAtLeast(1f)
        val start = size.width - levels.size * step
        levels.forEachIndexed { i, level ->
            // Speech RMS is small; a square-root curve keeps quiet input visible.
            val half = (kotlin.math.sqrt(level) * mid).coerceAtLeast(1f)
            val x = start + i * step + step / 2
            drawLine(color, Offset(x, mid - half), Offset(x, mid + half), strokeWidth = stroke)
        }
    }
}

/** Greedy / beam search choice and beam size of file transcriptions (#300). */
@Composable
private fun DecodingControls(state: WhisperStudioState, onBeamSearchChange: (Boolean) -> Unit, onBeamSizeChange: (Int) -> Unit) {
    val decoding = state.decoding
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Decoding (file transcription)", fontWeight = FontWeight.Bold)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            FilterChip(
                selected = !decoding.beamSearch,
                onClick = { onBeamSearchChange(false) },
                enabled = !state.isBusy,
                label = { Text("Greedy") },
                modifier = Modifier.testTag(WhisperStudioTags.DECODING_GREEDY),
            )
            FilterChip(
                selected = decoding.beamSearch,
                onClick = { onBeamSearchChange(true) },
                enabled = !state.isBusy,
                label = { Text("Beam search") },
                modifier = Modifier.testTag(WhisperStudioTags.DECODING_BEAM),
            )
        }
        if (decoding.beamSearch) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                OutlinedButton(
                    onClick = { onBeamSizeChange(decoding.beamSize - 1) },
                    enabled = !state.isBusy && decoding.beamSize > 1,
                    modifier = Modifier.testTag(WhisperStudioTags.BEAM_SIZE_DOWN),
                ) { Text("−") }
                Text("Beam size ${decoding.beamSize}", modifier = Modifier.testTag(WhisperStudioTags.BEAM_SIZE))
                OutlinedButton(
                    onClick = { onBeamSizeChange(decoding.beamSize + 1) },
                    enabled = !state.isBusy && decoding.beamSize < StudioDecoding.MAX_BEAM_SIZE,
                    modifier = Modifier.testTag(WhisperStudioTags.BEAM_SIZE_UP),
                ) { Text("+") }
            }
        }
        Text(
            "Beam search is slower and uses more memory; compare both on the same file. Live dictation stays greedy.",
            style = MaterialTheme.typography.bodySmall,
        )
    }
}

/** The file transcription's progress (#409), while one runs; its segments appear as soon as each is final. */
@Composable
private fun FileProgress(state: WhisperStudioState) {
    val percent = state.fileProgress?.takeIf { state.activity == StudioActivity.TRANSCRIBING_FILE } ?: return
    LinearProgressIndicator(
        progress = { percent / PERCENT },
        modifier = Modifier.fillMaxWidth().semantics { contentDescription = "$percent % transcribed" }
            .testTag(WhisperStudioTags.FILE_PROGRESS),
    )
}

/** [WhisperStudioState.fileProgress] of a finished transcription: divides it to the indicator's fraction. */
private const val PERCENT = 100f
