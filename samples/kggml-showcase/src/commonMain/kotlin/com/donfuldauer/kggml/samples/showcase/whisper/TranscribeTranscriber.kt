package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.SpeechStreamOptions
import com.donfuldauer.kggml.core.SpeechVadConfig
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.samples.showcase.models.isFastConformerFile
import com.donfuldauer.kggml.samples.showcase.models.isMoonshineFile
import com.donfuldauer.kggml.transcribe.TranscribeEngine
import com.donfuldauer.kggml.transcribe.TranscribeEngineOptions
import com.donfuldauer.kggml.transcribe.fastconformer.FastConformer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.withContext

/**
 * The Whisper Studio's engine choice (#402, #506): a transcribe.cpp GGUF opens a [TranscribeTranscriber] over
 * `kggml-transcribe`'s `TranscribeEngine` through [transcribe], every other model a Whisper one through [whisper]. A
 * FastConformer model ([isFastConformerFile]: Nemotron 3.5 ASR, Parakeet TDT v3) first installs the
 * `kggml-transcribe-fastconformer` add-on with [installFastConformer] (`FastConformer.install()`, idempotent); a
 * Moonshine model ([isMoonshineFile]) needs no add-on.
 */
class SpeechTranscriberFactory(
    private val whisper: TranscriberFactory = WhisperTranscriberFactory,
    private val transcribe: TranscriberFactory = TranscribeTranscriberFactory,
    private val installFastConformer: () -> Unit = ::installFastConformerAddOn,
) : TranscriberFactory {
    override suspend fun open(modelPath: String, config: BackendConfig, vadModelPath: String?, streamChunkMs: Int?): Transcriber =
        when {
            isFastConformerFile(modelPath) -> {
                installFastConformer()
                transcribe.open(modelPath, config, vadModelPath, streamChunkMs)
            }

            isMoonshineFile(modelPath) -> transcribe.open(modelPath, config, vadModelPath, streamChunkMs)

            else -> whisper.open(modelPath, config, vadModelPath, streamChunkMs)
        }
}

/** Registers the FastConformer family with `kggml-transcribe` (`FastConformer.install()`, #403); idempotent. */
@OptIn(ExperimentalKggmlApi::class) // FastConformer (#403)
fun installFastConformerAddOn() = FastConformer.install()

/**
 * Opens [TranscribeTranscriber]s with the stream chunk size `streamChunkMs` (`TranscribeEngineOptions.streamChunkMs`,
 * `null` for the model's default); the Silero VAD model is a whisper.cpp model and is not used.
 */
object TranscribeTranscriberFactory : TranscriberFactory {
    @OptIn(ExperimentalKggmlApi::class) // TranscribeEngine (#402), TranscribeEngineOptions.streamChunkMs (#403)
    override suspend fun open(modelPath: String, config: BackendConfig, vadModelPath: String?, streamChunkMs: Int?): Transcriber {
        val options = TranscribeEngineOptions(streamChunkMs = streamChunkMs)
        return TranscribeTranscriber(TranscribeEngine(modelPath, config, options)) { TranscribeEngine(modelPath, it, options) }
    }
}

/**
 * [Transcriber] over `kggml-transcribe`'s [TranscribeEngine] (Moonshine streaming, #402; FastConformer through its
 * add-on, #403 / #506). Live dictation streams into one native stream per speech turn (the energy gate of
 * [SpeechVadConfig]), committing text while the user speaks; a model that does not stream (Parakeet TDT v3) is
 * transcribed turn by turn. A cache-aware streaming model (Nemotron 3.5 ASR) encodes [streamChunkMs] of audio per step,
 * one of [streamChunkSizesMs]. transcribe.cpp has no word timestamps, encoder window, Silero VAD, beam search or
 * language probabilities, so those Whisper Studio options are ignored ([supportsSileroVad] and [detectsLanguage] are
 * `false`; [detectLanguage] reports the model's declared languages). [reinitialize] opens the model again with [reopen]
 * (the engine has no in-place reload) and then closes the previous engine.
 */
@OptIn(ExperimentalKggmlApi::class) // TranscribeEngine and the engine-neutral speech API (#402)
class TranscribeTranscriber(
    private var engine: TranscribeEngine,
    private val reopen: suspend (BackendConfig) -> TranscribeEngine,
) : Transcriber {
    override val modelPath: String get() = engine.modelPath
    override val activeBackend: ComputeBackend get() = engine.activeBackend
    override val usesGpu: Boolean get() = engine.activeBackend != ComputeBackend.CPU_ONLY
    override val backendFallbackReason: String? get() = engine.backendFallbackReason
    override val activeDeviceName: String? get() = engine.activeDeviceName
    override val appliedConfig: BackendConfig get() = engine.backendConfig
    override val supportsSileroVad: Boolean get() = false
    override val detectsLanguage: Boolean get() = false
    override val streamChunkSizesMs: List<Int> get() = engine.modelInfo.streamChunkSizesMs
    override val streamChunkMs: Int? get() = engine.options.streamChunkMs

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
        options = SpeechStreamOptions(vad = SpeechVadConfig()),
    )

    override suspend fun transcribe(
        audio: PcmAudio,
        decoding: StudioDecoding,
        wordTimestamps: Boolean,
        sileroVad: Boolean,
        onEvent: suspend (TranscriptionEvent) -> Unit,
    ): FileTranscript {
        val samples = when (audio) {
            is PcmAudio.F32 -> audio.samples
            is PcmAudio.S16 -> FloatArray(audio.samples.size) { audio.samples[it] / S16_SCALE }
        }
        // Streamed through the VAD rather than transcribe(): one Moonshine decode covers at most 81.92 s, a turn far
        // less, and the segments arrive while the file is decoded (an offline model such as Parakeet turn by turn).
        val segments = mutableListOf<TranscriptionEvent.CommittedSegment>()
        engine.transcribeStream(
            flowOf(samples),
            sampleRate = audio.sampleRate,
            channels = audio.channels,
            options = SpeechStreamOptions(vad = SpeechVadConfig(), partialIntervalMs = 0),
        ).collect { event ->
            when (event) {
                is TranscriptionEvent.CommittedSegment -> {
                    segments += event
                    onEvent(event)
                }
                is TranscriptionEvent.Error -> throw event.exception
                else -> Unit
            }
        }
        return FileTranscript(segments = segments, language = engine.supportedLanguages.singleOrNull())
    }

    override suspend fun detectLanguage(audio: PcmAudio): List<LanguageGuess> =
        engine.supportedLanguages.map { LanguageGuess(it, LANGUAGE_NAMES[it] ?: it, 1f / engine.supportedLanguages.size) }

    override suspend fun reinitialize(config: BackendConfig): ComputeBackend {
        // Opened first: a backend that fails to load leaves the current engine in place.
        val reopened = reopen(config)
        // Adopted before the old engine is released, and released even if the caller is cancelled meanwhile: neither
        // engine leaks and this transcriber never points at a closed one.
        val previous = engine
        engine = reopened
        withContext(NonCancellable) { previous.closeAndAwait() }
        return reopened.activeBackend
    }

    // No background fallback: kggml-transcribe has no app-lifecycle hook (docs/KNOWN_LIMITATIONS.md).
    override fun installBackgroundFallback(scope: CoroutineScope, onError: (Throwable) -> Unit): BackgroundFallback? = null

    override suspend fun closeAndAwait() = engine.closeAndAwait()

    override fun close() = engine.close()

    private companion object {
        const val S16_SCALE = 32_768f
        val LANGUAGE_NAMES = mapOf("en" to "english")
    }
}
