package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.samples.showcase.models.ReleasableEngine
import com.donfuldauer.kggml.whisper.StreamingOptions
import com.donfuldauer.kggml.whisper.TimestampOptions
import com.donfuldauer.kggml.whisper.TranscriptionOptions
import com.donfuldauer.kggml.whisper.WhisperDecoding
import com.donfuldauer.kggml.whisper.WhisperEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.Flow

/** A loaded speech-to-text model used by the Whisper Studio ([WhisperTranscriber] in the app, fakes in tests). */
interface Transcriber : ReleasableEngine {
    val modelPath: String

    /** The backend the model actually runs on (never [ComputeBackend.AUTO]). */
    val activeBackend: ComputeBackend

    /** Whether the loaded model submits GPU work (always `false` for [ComputeBackend.CPU_ONLY]). */
    val usesGpu: Boolean

    /** Why [activeBackend] is not the requested backend, or `null` (`InferenceEngine.backendFallbackReason`). */
    val backendFallbackReason: String? get() = null

    /** The GPU the model runs on, or `null` on the CPU (`InferenceEngine.activeDeviceName`). */
    val activeDeviceName: String? get() = null

    /**
     * What the model runs with (`InferenceEngine.backendConfig`): the requested configuration with the device profile
     * applied when it was opened; `null` when unknown.
     */
    val appliedConfig: BackendConfig? get() = null

    /**
     * Streams [audio] (interleaved float PCM in [format]) into transcription events; with [wordTimestamps] the
     * committed segments carry their words.
     */
    fun stream(audio: Flow<FloatArray>, format: CaptureFormat, wordTimestamps: Boolean = false): Flow<TranscriptionEvent>

    /**
     * Transcribes a decoded file in one pass with [decoding] and returns its segments in order; with
     * [wordTimestamps] each segment carries its words.
     */
    suspend fun transcribe(
        audio: PcmAudio,
        decoding: StudioDecoding = StudioDecoding(),
        wordTimestamps: Boolean = false,
    ): List<TranscriptionEvent.CommittedSegment>

    /** Reloads the model with [config]; returns the new [activeBackend]. */
    suspend fun reinitialize(config: BackendConfig): ComputeBackend

    /**
     * Installs the platform's background-safety fallback (iOS: switch to `CPU_ONLY` while the app is in the
     * background), or returns `null` when the platform needs none.
     */
    fun installBackgroundFallback(scope: CoroutineScope, onError: (Throwable) -> Unit): AutoCloseable?
}

/** Opens [Transcriber]s; the suspend call loads the model and may block on native code. */
fun interface TranscriberFactory {
    suspend fun open(modelPath: String, config: BackendConfig): Transcriber
}

/** Production [TranscriberFactory] backed by `:kggml-whisper`. */
object WhisperTranscriberFactory : TranscriberFactory {
    override suspend fun open(modelPath: String, config: BackendConfig): Transcriber =
        WhisperTranscriber(WhisperEngine(modelPath, config))
}

/** [Transcriber] over a [WhisperEngine]. */
class WhisperTranscriber(private val engine: WhisperEngine) : Transcriber {
    override val modelPath: String get() = engine.modelPath
    override val activeBackend: ComputeBackend get() = engine.activeBackend
    override val usesGpu: Boolean get() = engine.usesGpu

    @OptIn(ExperimentalKggmlApi::class)
    override val backendFallbackReason: String? get() = engine.backendFallbackReason
    override val activeDeviceName: String? get() = engine.activeDeviceName
    override val appliedConfig: BackendConfig get() = engine.backendConfig

    override fun stream(audio: Flow<FloatArray>, format: CaptureFormat, wordTimestamps: Boolean): Flow<TranscriptionEvent> =
        engine.transcribeStream(
            audio,
            sampleRate = format.sampleRate,
            channels = format.channels,
            options = studioStreamingOptions(wordTimestamps),
        )

    override suspend fun transcribe(
        audio: PcmAudio,
        decoding: StudioDecoding,
        wordTimestamps: Boolean,
    ): List<TranscriptionEvent.CommittedSegment> {
        val options = decoding.toTranscriptionOptions(wordTimestamps)
        val result = when (audio) {
            is PcmAudio.F32 -> engine.transcribe(audio.samples, audio.sampleRate, audio.channels, options)
            is PcmAudio.S16 -> engine.transcribe(audio.samples, audio.sampleRate, audio.channels, options)
        }
        // toEvent() keeps the segment's words.
        return result.segments.map { it.toEvent() }
    }

    override suspend fun reinitialize(config: BackendConfig): ComputeBackend = engine.reinitialize(config)

    override fun installBackgroundFallback(scope: CoroutineScope, onError: (Throwable) -> Unit): AutoCloseable? =
        platformBackgroundFallback(engine, scope, onError)

    override suspend fun closeAndAwait() = engine.closeAndAwait()

    override fun close() = engine.close()
}

/**
 * The Whisper Studio's decoding choice for file transcription (#300): greedy, or beam search with [beamSize] beams.
 * Live dictation always uses the default (greedy); its partial hypotheses would be greedy anyway.
 */
data class StudioDecoding(val beamSearch: Boolean = false, val beamSize: Int = DEFAULT_BEAM_SIZE) {
    init {
        require(beamSize in 1..MAX_BEAM_SIZE) { "beamSize must be in 1..$MAX_BEAM_SIZE, was $beamSize" }
    }

    /** Short label for the status line, e.g. `greedy` or `beam search × 5`. */
    val label: String get() = if (beamSearch) "beam search × $beamSize" else "greedy"

    /**
     * The SDK options for this choice, with word timestamps (#303) when [wordTimestamps] is set; decoding strategies
     * and word timestamps are experimental Kggml API.
     */
    @OptIn(ExperimentalKggmlApi::class)
    fun toTranscriptionOptions(wordTimestamps: Boolean = false): TranscriptionOptions = TranscriptionOptions(
        decoding = if (beamSearch) WhisperDecoding.BeamSearch(beamSize = beamSize) else WhisperDecoding.Greedy(),
        timestamps = if (wordTimestamps) TimestampOptions() else null,
    )

    companion object {
        const val DEFAULT_BEAM_SIZE: Int = 5

        /** whisper.cpp's `WHISPER_MAX_DECODERS` (`WhisperDecoding.MAX_DECODERS`). */
        const val MAX_BEAM_SIZE: Int = 8
    }
}

/**
 * The streaming options of live dictation: the defaults (greedy decoding), with word timestamps (#303) on the committed
 * segments when [wordTimestamps] is set. Word timestamps are experimental Kggml API.
 */
@OptIn(ExperimentalKggmlApi::class)
fun studioStreamingOptions(wordTimestamps: Boolean): StreamingOptions =
    if (wordTimestamps) {
        StreamingOptions(transcription = TranscriptionOptions(timestamps = TimestampOptions()))
    } else {
        StreamingOptions.DEFAULT
    }

/**
 * `true` on platforms where GPU work is revoked in the background (iOS), so the studio offers the background
 * stress toggle comparing `CPU_ONLY` against Metal.
 */
expect val supportsBackgroundStress: Boolean

/** iOS: `WhisperEngine.observeAppLifecycle`; elsewhere `null`. */
expect fun platformBackgroundFallback(
    engine: WhisperEngine,
    scope: CoroutineScope,
    onError: (Throwable) -> Unit,
): AutoCloseable?
