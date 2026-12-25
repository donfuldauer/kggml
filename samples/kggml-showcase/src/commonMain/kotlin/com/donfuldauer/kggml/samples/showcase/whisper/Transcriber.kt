package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceTimings
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.samples.showcase.describe
import com.donfuldauer.kggml.samples.showcase.formatDecimal
import com.donfuldauer.kggml.samples.showcase.models.ReleasableEngine
import com.donfuldauer.kggml.whisper.SileroVadOptions
import com.donfuldauer.kggml.whisper.StreamingOptions
import com.donfuldauer.kggml.whisper.TimestampOptions
import com.donfuldauer.kggml.whisper.TranscriptionOptions
import com.donfuldauer.kggml.whisper.WhisperDecoding
import com.donfuldauer.kggml.whisper.WhisperEncoderWindow
import com.donfuldauer.kggml.whisper.WhisperEngine
import com.donfuldauer.kggml.whisper.WhisperEngineOptions
import com.donfuldauer.kggml.whisper.streaming.VadConfig
import com.donfuldauer.kggml.whisper.streaming.VadDetector
import com.donfuldauer.kggml.whisper.transcribe
import kotlinx.coroutines.CancellationException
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

    /** The Silero VAD model loaded with the Whisper model (`WhisperEngineOptions.vadModelPath`, #302), or `null`. */
    val vadModelPath: String? get() = null

    /** Whether the engine can detect speech with Silero VAD ([vadModelPath]); `false` for Moonshine (#402). */
    val supportsSileroVad: Boolean get() = true

    /**
     * Whether [detectLanguage] analyses the audio; `false` when it only reports the model's declared languages
     * (Moonshine, #402).
     */
    val detectsLanguage: Boolean get() = true

    /**
     * The stream chunk sizes the model was trained with, in milliseconds, its default first
     * (`TranscribeModelInfo.streamChunkSizesMs`: Nemotron 3.5 ASR, #403); empty when there is none to choose (Whisper,
     * Moonshine, Parakeet).
     */
    val streamChunkSizesMs: List<Int> get() = emptyList()

    /** The stream chunk size the model was opened with (`TranscribeEngineOptions.streamChunkMs`), `null` for its default. */
    val streamChunkMs: Int? get() = null

    /**
     * Streams [audio] (interleaved float PCM in [format]) into transcription events; with [wordTimestamps] the
     * committed segments carry their words, with [fitAudio] every decode encodes a window fitted to its audio
     * (`WhisperEncoderWindow.FitAudio`, #399) instead of 30 s, and with [sileroVad] turns are detected by Silero VAD
     * (`VadDetector.Silero`, #302; needs [vadModelPath]) instead of by energy.
     */
    fun stream(
        audio: Flow<FloatArray>,
        format: CaptureFormat,
        wordTimestamps: Boolean = false,
        fitAudio: Boolean = false,
        sileroVad: Boolean = false,
    ): Flow<TranscriptionEvent>

    /**
     * Transcribes a decoded file in one pass with [decoding] (language detected by the model), segments in order; with
     * [wordTimestamps] each segment carries its words, and with [sileroVad] only the speech Silero VAD detects is
     * decoded (`TranscriptionOptions.vad`, #302; needs [vadModelPath]). [onEvent] receives the transcription's
     * progress and each segment as soon as it is final (`TranscriptionEvent.Progress` / `CommittedSegment`, #409).
     */
    suspend fun transcribe(
        audio: PcmAudio,
        decoding: StudioDecoding = StudioDecoding(),
        wordTimestamps: Boolean = false,
        sileroVad: Boolean = false,
        onEvent: suspend (TranscriptionEvent) -> Unit = {},
    ): FileTranscript

    /** Detects the spoken language of a decoded file: every language the model supports, most likely first. */
    suspend fun detectLanguage(audio: PcmAudio): List<LanguageGuess>

    /** Reloads the model with [config]; returns the new [activeBackend]. */
    suspend fun reinitialize(config: BackendConfig): ComputeBackend

    /**
     * Installs the platform's background-safety fallback (iOS: switch to `CPU_ONLY` while the app is in the
     * background), or returns `null` when the platform needs none. Call it on the main thread before transcribing: when
     * the app is already in the background, [BackgroundFallback.awaitReady] then waits for the switch (#551).
     */
    fun installBackgroundFallback(scope: CoroutineScope, onError: (Throwable) -> Unit): BackgroundFallback?
}

/** An installed background-safety fallback (`WhisperBackgroundFallback` on iOS); closing it stops the switching. */
interface BackgroundFallback : AutoCloseable {
    /**
     * Waits for a switch that is under way; throws when the app is in the background and the model could not be moved to
     * the CPU.
     */
    suspend fun awaitReady()
}

/** The app is in the background and the model could not be moved off the GPU ([cause]), so nothing was started (#554). */
class BackgroundSwitchException(override val cause: Throwable) :
    IllegalStateException("The app is in the background and the model could not be moved to the CPU (${cause.describe()})", cause)

/** Call before every inference: [BackgroundFallback.awaitReady], failing with [BackgroundSwitchException]. */
suspend fun BackgroundFallback.awaitOffGpu() {
    runCatching { awaitReady() }.exceptionOrNull()?.let { failure ->
        throw failure as? CancellationException ?: BackgroundSwitchException(failure)
    }
}

/**
 * A file transcription: its segments and the language it was decoded with, with the detection probability when the
 * model detected it (`TranscriptionResult.language` / `languageProbability`).
 *
 * @property speechRegions with Silero VAD, how many speech regions were decoded (`TranscriptionResult.speechRegions`,
 *   #302); `null` without VAD.
 * @property timings the engine's timings of the transcription (`TranscriptionResult.timings`, #413), `null` when it
 *   reported none.
 */
data class FileTranscript(
    val segments: List<TranscriptionEvent.CommittedSegment>,
    val language: String? = null,
    val languageProbability: Float? = null,
    val speechRegions: Int? = null,
    val timings: InferenceTimings? = null,
)

/** One language of a detection (`LanguageProbability`): whisper's code and English name, and its probability. */
data class LanguageGuess(val code: String, val name: String, val probability: Float) {
    /** `german (de) 87.5 %`. */
    val label: String get() = "$name ($code) ${formatPercent(probability)}"
}

/** `87.5 %` for a probability in `[0, 1]`. */
fun formatPercent(probability: Float): String = "${formatDecimal(probability * PERCENT, 1)} %"

private const val PERCENT = 100.0

/**
 * Opens [Transcriber]s; the suspend call loads the model (and the Silero VAD model at [vadModelPath], if given) and may
 * block on native code. [streamChunkMs] is the stream chunk size of a model that offers a choice
 * ([Transcriber.streamChunkSizesMs], #506), `null` for the model's default; engines without one ignore `null`.
 */
fun interface TranscriberFactory {
    suspend fun open(modelPath: String, config: BackendConfig, vadModelPath: String?, streamChunkMs: Int?): Transcriber
}

/** Production [TranscriberFactory] backed by `:kggml-whisper` (no stream chunk sizes: [streamChunkMs] is ignored). */
object WhisperTranscriberFactory : TranscriberFactory {
    @OptIn(ExperimentalKggmlApi::class) // WhisperEngineOptions.vadModelPath (#302)
    override suspend fun open(modelPath: String, config: BackendConfig, vadModelPath: String?, streamChunkMs: Int?): Transcriber =
        WhisperTranscriber(WhisperEngine(modelPath, config, WhisperEngineOptions(vadModelPath = vadModelPath)), vadModelPath)
}

/** [Transcriber] over a [WhisperEngine] opened with the Silero VAD model at [vadModelPath] (or without one). */
class WhisperTranscriber(private val engine: WhisperEngine, override val vadModelPath: String? = null) : Transcriber {
    override val modelPath: String get() = engine.modelPath
    override val activeBackend: ComputeBackend get() = engine.activeBackend
    override val usesGpu: Boolean get() = engine.usesGpu

    @OptIn(ExperimentalKggmlApi::class)
    override val backendFallbackReason: String? get() = engine.backendFallbackReason
    override val activeDeviceName: String? get() = engine.activeDeviceName
    override val appliedConfig: BackendConfig get() = engine.backendConfig

    override fun stream(
        audio: Flow<FloatArray>,
        format: CaptureFormat,
        wordTimestamps: Boolean,
        fitAudio: Boolean,
        sileroVad: Boolean,
    ): Flow<TranscriptionEvent> = engine.transcribeStream(
        audio,
        sampleRate = format.sampleRate,
        channels = format.channels,
        options = studioStreamingOptions(wordTimestamps, fitAudio, sileroVad),
    )

    // TranscriptionResult.language (#301), speechRegions (#302), timings (#413) and transcribe with progress events (#409)
    @OptIn(ExperimentalKggmlApi::class)
    override suspend fun transcribe(
        audio: PcmAudio,
        decoding: StudioDecoding,
        wordTimestamps: Boolean,
        sileroVad: Boolean,
        onEvent: suspend (TranscriptionEvent) -> Unit,
    ): FileTranscript {
        val options = decoding.toTranscriptionOptions(wordTimestamps, sileroVad)
        val result = when (audio) {
            is PcmAudio.F32 -> engine.transcribe(audio.samples, audio.sampleRate, audio.channels, options, onEvent)
            is PcmAudio.S16 -> engine.transcribe(audio.samples, audio.sampleRate, audio.channels, options, onEvent)
        }
        return FileTranscript(
            segments = result.segments.map { it.toEvent() }, // toEvent() keeps the segment's words,
            language = result.language,
            languageProbability = result.languageProbability,
            speechRegions = result.speechRegions?.size,
            timings = result.timings,
        )
    }

    @OptIn(ExperimentalKggmlApi::class) // WhisperEngine.detectLanguage (#301)
    override suspend fun detectLanguage(audio: PcmAudio): List<LanguageGuess> {
        val detection = when (audio) {
            is PcmAudio.F32 -> engine.detectLanguage(audio.samples, audio.sampleRate, audio.channels)
            is PcmAudio.S16 -> engine.detectLanguage(audio.samples, audio.sampleRate, audio.channels)
        }
        return detection.probabilities.map { LanguageGuess(it.language, it.name, it.probability) }
    }

    override suspend fun reinitialize(config: BackendConfig): ComputeBackend = engine.reinitialize(config)

    override fun installBackgroundFallback(scope: CoroutineScope, onError: (Throwable) -> Unit): BackgroundFallback? =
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
     * The SDK options for this choice, with word timestamps (#303) when [wordTimestamps] is set and Silero VAD (#302,
     * the default [SileroVadOptions]: only detected speech is decoded) when [sileroVad] is set; decoding strategies,
     * word timestamps and VAD are experimental Kggml API.
     */
    @OptIn(ExperimentalKggmlApi::class)
    fun toTranscriptionOptions(wordTimestamps: Boolean = false, sileroVad: Boolean = false): TranscriptionOptions =
        TranscriptionOptions(
            decoding = if (beamSearch) WhisperDecoding.BeamSearch(beamSize = beamSize) else WhisperDecoding.Greedy(),
            timestamps = if (wordTimestamps) TimestampOptions() else null,
            vad = if (sileroVad) SileroVadOptions() else null,
        )

    companion object {
        const val DEFAULT_BEAM_SIZE: Int = 5

        /** whisper.cpp's `WHISPER_MAX_DECODERS` (`WhisperDecoding.MAX_DECODERS`). */
        const val MAX_BEAM_SIZE: Int = 8
    }
}

/**
 * The streaming options of live dictation: the defaults (greedy decoding, energy turn detection), with word timestamps
 * (#303) on the committed segments when [wordTimestamps] is set, an encoder window fitted to each turn's audio (#399)
 * when [fitAudio] is set, and turns detected by Silero VAD (#302, `VadDetector.Silero()`; the engine needs a VAD model)
 * when [sileroVad] is set. `StreamingOptions.transcription.vad` stays `null`: streams detect speech with
 * `VadConfig.detector`. Word timestamps, the encoder window and the VAD detector are experimental Kggml API.
 */
@OptIn(ExperimentalKggmlApi::class)
fun studioStreamingOptions(wordTimestamps: Boolean, fitAudio: Boolean = false, sileroVad: Boolean = false): StreamingOptions =
    if (wordTimestamps || fitAudio || sileroVad) {
        StreamingOptions(
            transcription = TranscriptionOptions(
                timestamps = if (wordTimestamps) TimestampOptions() else null,
                encoderWindow = if (fitAudio) WhisperEncoderWindow.FitAudio() else WhisperEncoderWindow.Full,
            ),
            vad = VadConfig(detector = if (sileroVad) VadDetector.Silero() else VadDetector.Energy),
        )
    } else {
        StreamingOptions.DEFAULT
    }

/**
 * `true` on platforms where GPU work is revoked in the background (iOS), so the studio offers the background
 * stress toggle comparing `CPU_ONLY` against Metal.
 */
expect val supportsBackgroundStress: Boolean

/** iOS: a `WhisperBackgroundFallback` that observes the app lifecycle; elsewhere `null`. */
expect fun platformBackgroundFallback(
    engine: WhisperEngine,
    scope: CoroutineScope,
    onError: (Throwable) -> Unit,
): BackgroundFallback?
