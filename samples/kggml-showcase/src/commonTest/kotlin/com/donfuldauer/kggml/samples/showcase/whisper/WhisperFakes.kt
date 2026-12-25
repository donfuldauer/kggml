package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionWord
import com.donfuldauer.kggml.whisper.StreamingOptions
import com.donfuldauer.kggml.whisper.TranscriptionOptions
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.receiveAsFlow

/** Microphone fake: the test pushes chunks with [send]; [finish] ends the capture. */
class FakeAudioCapture(val format: CaptureFormat = CaptureFormat(48_000, 1)) : AudioCapture {
    private val chunks = Channel<FloatArray>(Channel.UNLIMITED)
    var prepareCount = 0
        private set
    var prepareFailure: Throwable? = null

    fun send(chunk: FloatArray) {
        chunks.trySend(chunk)
    }

    /** A chunk of [ms] milliseconds at a constant [amplitude]. */
    fun sendMs(ms: Int, amplitude: Float = 0.25f) = send(FloatArray(format.sampleRate * format.channels * ms / 1000) { amplitude })

    fun finish() {
        chunks.close()
    }

    override suspend fun prepare(): CaptureFormat {
        prepareCount++
        prepareFailure?.let { throw it }
        return format
    }

    override fun frames(): Flow<FloatArray> = chunks.receiveAsFlow()
}

/**
 * Deterministic transcriber: after every audio chunk it emits a [TranscriptionEvent.PartialHypothesis] covering the
 * audio so far ("word1 word2 …", one word per chunk); when the audio ends it commits the turn as one segment and
 * completes. With word timestamps requested, the committed segment carries one word per chunk spanning that chunk,
 * with the probability [wordProbability] gives its 0-based index. [streamError] instead ends the stream with an
 * in-band error after the first chunk. A file [transcribe] returns [fileSegments], without their words unless word
 * timestamps were requested (as the engine does), and with Silero VAD reports [fileSpeechRegions] speech regions. Like
 * the engine, Silero VAD without a [vadModelPath] throws `IllegalArgumentException`. The SDK options each call maps to
 * (`studioStreamingOptions` / `StudioDecoding.toTranscriptionOptions`) are recorded in [streamOptions] and
 * [transcribeOptions].
 */
class FakeTranscriber(
    override val modelPath: String,
    var config: BackendConfig,
    private val available: Set<ComputeBackend> = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL),
    var streamError: InferenceException? = null,
    var fileSegments: List<TranscriptionEvent.CommittedSegment> = emptyList(),
    /** Language and detection probability a file transcription reports. */
    var fileLanguage: String? = null,
    var fileLanguageProbability: Float? = null,
    /** What [detectLanguage] returns, most likely first; [detectionFailure] makes it throw instead. */
    var languages: List<LanguageGuess> = listOf(
        LanguageGuess("de", "german", 0.7f),
        LanguageGuess("en", "english", 0.2f),
        LanguageGuess("nl", "dutch", 0.06f),
        LanguageGuess("fr", "french", 0.04f),
    ),
    var detectionFailure: Throwable? = null,
    /**
     * The app is in the background when the fallback is installed and the reload on the CPU fails with this: reported
     * through `onError` and thrown by [BackgroundFallback.awaitReady].
     */
    var fallbackFailure: Throwable? = null,
    /** Virtual time a file [transcribe] takes on the test scheduler. */
    var transcribeDelayMs: Long = 0,
    /** What the device profile filled in when the model was opened; `null` reports [config] unchanged. */
    var profileConfig: BackendConfig? = null,
    var wordProbability: (Int) -> Float = { 0.9f },
    override val vadModelPath: String? = null,
    /** Speech regions a file transcription with Silero VAD reports. */
    var fileSpeechRegions: Int = 1,
    override val streamChunkMs: Int? = null,
    override val streamChunkSizesMs: List<Int> = emptyList(),
) : Transcriber {
    override var supportsSileroVad: Boolean = true
    override var detectsLanguage: Boolean = true

    /** Thrown by [reinitialize], which then keeps the previous configuration. */
    var reinitializeFailure: Throwable? = null

    val reinitialized = mutableListOf<BackendConfig>()
    val transcribedFiles = mutableListOf<PcmAudio>()
    val detectedFiles = mutableListOf<PcmAudio>()
    val transcribeDecodings = mutableListOf<StudioDecoding>()

    /** `wordTimestamps` of every [stream] and [transcribe] call, in order. */
    val streamWordTimestamps = mutableListOf<Boolean>()

    /** `fitAudio` of every [stream] call, in order. */
    val streamFitAudio = mutableListOf<Boolean>()

    /** The SDK streaming options of every [stream] call, in order. */
    val streamOptions = mutableListOf<StreamingOptions>()

    /** The SDK transcription options of every [transcribe] call, in order. */
    val transcribeOptions = mutableListOf<TranscriptionOptions>()
    val transcribeWordTimestamps = mutableListOf<Boolean>()
    var closed = false
        private set
    var awaitedClose = false
        private set
    var fallbackInstalls = 0
        private set
    var fallbackCloses = 0
        private set

    /** Whether a background fallback was installed at each [stream], [transcribe] and [detectLanguage] call, in order. */
    val fallbackAtInference = mutableListOf<Boolean>()

    private fun recordInference() {
        fallbackAtInference += fallbackInstalls > fallbackCloses
    }

    override val activeBackend: ComputeBackend
        get() = ComputeBackend.resolve(config.backend, available)

    override val usesGpu: Boolean get() = activeBackend != ComputeBackend.CPU_ONLY

    override val backendFallbackReason: String?
        get() = if (activeBackend == config.backend || config.backend == ComputeBackend.AUTO) null else "no ${config.backend} device"

    override val activeDeviceName: String? get() = if (usesGpu) "Fake GPU" else null
    override val appliedConfig: BackendConfig get() = profileConfig ?: config

    @OptIn(ExperimentalKggmlApi::class)
    override fun stream(
        audio: Flow<FloatArray>,
        format: CaptureFormat,
        wordTimestamps: Boolean,
        fitAudio: Boolean,
        sileroVad: Boolean,
    ): Flow<TranscriptionEvent> = flow {
        recordInference()
        streamWordTimestamps += wordTimestamps
        streamFitAudio += fitAudio
        streamOptions += studioStreamingOptions(wordTimestamps, fitAudio, sileroVad)
        require(!sileroVad || vadModelPath != null) { "VadDetector.Silero needs WhisperEngineOptions.vadModelPath" }
        var samples = 0L
        val words = mutableListOf<String>()
        val timedWords = mutableListOf<TranscriptionWord>()
        var failed = false
        audio.collect { chunk ->
            if (failed) return@collect
            val startMs = format.durationMs(samples.toInt())
            samples += chunk.size
            words += "word${words.size + 1}"
            val endMs = format.durationMs(samples.toInt())
            if (wordTimestamps) timedWords += TranscriptionWord(words.last(), startMs, endMs, wordProbability(timedWords.size))
            val error = streamError
            if (error != null) {
                emit(TranscriptionEvent.Error(error))
                failed = true
            } else {
                emit(TranscriptionEvent.PartialHypothesis(" ${words.joinToString(" ")}", 0, endMs))
            }
        }
        if (failed) return@flow
        val endMs = format.durationMs(samples.toInt())
        if (words.isNotEmpty()) emit(TranscriptionEvent.CommittedSegment(0, " ${words.joinToString(" ")}.", 0, endMs, timedWords))
        emit(TranscriptionEvent.Completed(if (words.isEmpty()) 0 else 1, endMs))
    }

    @OptIn(ExperimentalKggmlApi::class)
    override suspend fun transcribe(
        audio: PcmAudio,
        decoding: StudioDecoding,
        wordTimestamps: Boolean,
        sileroVad: Boolean,
        onEvent: suspend (TranscriptionEvent) -> Unit,
    ): FileTranscript {
        recordInference()
        transcribedFiles += audio
        transcribeDecodings += decoding
        transcribeWordTimestamps += wordTimestamps
        transcribeOptions += decoding.toTranscriptionOptions(wordTimestamps, sileroVad)
        require(!sileroVad || vadModelPath != null) { "TranscriptionOptions.vad needs WhisperEngineOptions.vadModelPath" }
        val segments = if (wordTimestamps) fileSegments else fileSegments.map { it.copy(words = emptyList()) }

        // Like WhisperEngine.transcribe(..., onEvent) (#409): progress and each segment while the delay runs.
        fun progress(percent: Int) = TranscriptionEvent.Progress(percent, audio.durationMs * percent / 100)
        onEvent(progress(0))
        val step = transcribeDelayMs / (segments.size + 1)
        segments.forEachIndexed { i, segment ->
            delay(step)
            onEvent(segment)
            onEvent(progress((i + 1) * 100 / (segments.size + 1)))
        }
        delay(transcribeDelayMs - step * segments.size)
        onEvent(progress(100))
        return FileTranscript(segments, fileLanguage, fileLanguageProbability, if (sileroVad) fileSpeechRegions else null)
    }

    override suspend fun detectLanguage(audio: PcmAudio): List<LanguageGuess> {
        recordInference()
        detectedFiles += audio
        delay(transcribeDelayMs)
        detectionFailure?.let { throw it }
        return languages
    }

    override suspend fun reinitialize(config: BackendConfig): ComputeBackend {
        reinitialized += config
        reinitializeFailure?.let { throw it }
        this.config = config
        profileConfig = null // reinitialize takes the configuration as given
        return activeBackend
    }

    override fun installBackgroundFallback(scope: CoroutineScope, onError: (Throwable) -> Unit): BackgroundFallback {
        fallbackInstalls++
        reportFallbackFailure = onError
        fallbackFailure?.let(onError)
        return object : BackgroundFallback {
            override suspend fun awaitReady() {
                fallbackFailure?.let { throw it }
            }

            override fun close() {
                fallbackCloses++
            }
        }
    }

    /** The `onError` of the fallback installed last. */
    var reportFallbackFailure: (Throwable) -> Unit = {}
        private set

    override suspend fun closeAndAwait() {
        awaitedClose = true
        close()
    }

    override fun close() {
        closed = true
    }
}

/**
 * Records every [open] and hands out [FakeTranscriber]s (or throws [failure]; [vadFailure] only when a VAD model is
 * passed, like an unreadable VAD file). The transcribers offer [streamChunkSizesMs] as stream chunk sizes; like
 * `TranscribeEngine`, a requested chunk size that is not one of them throws [InvalidInputException].
 */
class FakeTranscriberFactory(
    var failure: Throwable? = null,
    var vadFailure: Throwable? = null,
    var streamChunkSizesMs: List<Int> = emptyList(),
    private val configure: (FakeTranscriber) -> Unit = {},
) : TranscriberFactory {
    val opened = mutableListOf<FakeTranscriber>()

    override suspend fun open(modelPath: String, config: BackendConfig, vadModelPath: String?, streamChunkMs: Int?): Transcriber {
        val chunkFailure = InvalidInputException("streamChunkMs = $streamChunkMs is not one of $streamChunkSizesMs")
            .takeIf { streamChunkMs != null && streamChunkMs !in streamChunkSizesMs }
        (failure ?: vadFailure?.takeIf { vadModelPath != null } ?: chunkFailure)?.let { throw it }
        return FakeTranscriber(
            modelPath,
            config,
            vadModelPath = vadModelPath,
            streamChunkMs = streamChunkMs,
            streamChunkSizesMs = streamChunkSizesMs,
        ).also(configure).also { opened += it }
    }
}

/** A mono 16-bit RIFF/WAVE file of [samples]. */
fun wavBytes(samples: ShortArray, sampleRate: Int = 16_000): ByteArray {
    val out = ArrayList<Byte>()
    fun ascii(s: String) = s.forEach { out += it.code.toByte() }
    fun le16(v: Int) {
        out += (v and 0xFF).toByte()
        out += ((v shr 8) and 0xFF).toByte()
    }
    fun le32(v: Int) {
        le16(v and 0xFFFF)
        le16((v ushr 16) and 0xFFFF)
    }
    val dataBytes = samples.size * 2
    ascii("RIFF")
    le32(36 + dataBytes)
    ascii("WAVE")
    ascii("fmt ")
    le32(16)
    le16(1)
    le16(1)
    le32(sampleRate)
    le32(sampleRate * 2)
    le16(2)
    le16(16)
    ascii("data")
    le32(dataBytes)
    samples.forEach { le16(it.toInt()) }
    return out.toByteArray()
}
