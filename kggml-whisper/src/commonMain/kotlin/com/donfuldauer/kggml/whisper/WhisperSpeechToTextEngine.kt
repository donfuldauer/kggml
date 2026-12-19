package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.SpeechOptions
import com.donfuldauer.kggml.core.SpeechResult
import com.donfuldauer.kggml.core.SpeechStreamOptions
import com.donfuldauer.kggml.core.SpeechToTextEngine
import com.donfuldauer.kggml.core.SpeechVadConfig
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionSegment
import com.donfuldauer.kggml.whisper.streaming.VadConfig as WhisperVadConfig
import kotlinx.coroutines.flow.Flow

/**
 * [WhisperEngine.asSpeechToTextEngine]: a [SpeechToTextEngine] view of [engine] that maps the engine-neutral options and
 * results to and from Whisper's own. Holds no state of its own; closing it closes [engine].
 */
internal class WhisperSpeechToTextEngine(private val engine: WhisperEngine) : SpeechToTextEngine {
    override val backendConfig: BackendConfig get() = engine.backendConfig
    override val activeBackend: ComputeBackend get() = engine.activeBackend

    @ExperimentalKggmlApi
    override val backendFallbackReason: String? get() = engine.backendFallbackReason
    override val activeDeviceName: String? get() = engine.activeDeviceName
    override val isClosed: Boolean get() = engine.isClosed

    @ExperimentalKggmlApi
    override val supportedLanguages: List<String> get() = engine.supportedLanguages

    @ExperimentalKggmlApi
    override val isMultilingual: Boolean get() = engine.isMultilingual

    @ExperimentalKggmlApi
    override val isTranscribing: Boolean get() = engine.isTranscribing

    @ExperimentalKggmlApi
    override suspend fun transcribe(
        samples: FloatArray,
        sampleRate: Int,
        channels: Int,
        options: SpeechOptions,
    ): SpeechResult = engine.transcribe(samples, sampleRate, channels, options.toWhisper()).toSpeechResult()

    @ExperimentalKggmlApi
    override fun transcribeStream(
        audioFlow: Flow<FloatArray>,
        sampleRate: Int,
        channels: Int,
        options: SpeechStreamOptions,
    ): Flow<TranscriptionEvent> = engine.transcribeStream(audioFlow, sampleRate, channels, options.toWhisper())

    @ExperimentalKggmlApi
    @IgnorableReturnValue
    override fun abortActiveTranscription(): Boolean = engine.abortActiveTranscription()

    override fun close() = engine.close()

    override suspend fun closeAndAwait() = engine.closeAndAwait()

    internal companion object {
        /** Whisper's encoder window, the longest turn [WhisperVadConfig] accepts. */
        private const val WHISPER_WINDOW_MS = 30_000

        fun SpeechOptions.toWhisper(): TranscriptionOptions = TranscriptionOptions(language = language)

        fun SpeechStreamOptions.toWhisper(): StreamingOptions = StreamingOptions(
            transcription = transcription.toWhisper(),
            vad = vad?.toWhisper() ?: WhisperVadConfig(),
            partialStepMs = partialIntervalMs,
        )

        /** The energy gate of [this], with turns split at Whisper's 30 s window at most. */
        fun SpeechVadConfig.toWhisper(): WhisperVadConfig = WhisperVadConfig(
            frameMs = frameMs,
            speechThreshold = speechThreshold,
            minSpeechMs = minSpeechMs,
            trailingSilenceMs = trailingSilenceMs,
            preRollMs = preRollMs,
            maxTurnMs = minOf(maxTurnMs, WHISPER_WINDOW_MS),
        )

        fun TranscriptionResult.toSpeechResult(): SpeechResult = SpeechResult(
            text = text,
            segments = segments.map { TranscriptionSegment(it.text, it.startMs, it.endMs) },
            language = language,
            audioDurationMs = audioDurationMs,
        )
    }
}
