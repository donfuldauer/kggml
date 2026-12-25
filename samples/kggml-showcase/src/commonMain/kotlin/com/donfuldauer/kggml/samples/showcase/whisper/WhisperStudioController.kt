package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceTimings
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.samples.showcase.formatDecimal
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.DurationUnit
import kotlin.time.TimeSource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** What the Whisper Studio is currently doing. */
enum class StudioActivity(val label: String) {
    IDLE("Idle"),
    LOADING_MODEL("Loading model…"),
    LISTENING("Listening"),
    STOPPING("Finishing the last turn…"),
    TRANSCRIBING_FILE("Transcribing file…"),
    DETECTING_LANGUAGE("Detecting language…"),
}

/** Where the transcript on screen came from. */
enum class TranscriptSource { LIVE, FILE }

/**
 * A locked, timestamped transcript entry (a `CommittedSegment`).
 *
 * @property words the segment's words with their times when word timestamps were requested (#303), otherwise empty.
 */
data class TranscriptLine(
    val index: Int,
    val text: String,
    val startMs: Long,
    val endMs: Long,
    val words: List<TranscriptWord> = emptyList(),
) {
    val timeLabel: String get() = "${formatTimestamp(startMs)} → ${formatTimestamp(endMs)}"
    val testTag: String get() = "committed-$index"
}

/**
 * One word of a [TranscriptLine] with its timing (the SDK's experimental `TranscriptionWord`, #303).
 *
 * @property probability the mean probability of the word's tokens, in `0..1`.
 */
data class TranscriptWord(val text: String, val startMs: Long, val endMs: Long, val probability: Float) {
    /** Start time as `m:ss.cc`. */
    val startLabel: String get() = formatWordTimestamp(startMs)

    /** Whisper was unsure of this word (probability below [LOW_CONFIDENCE_PROBABILITY]); the screen dims it. */
    val isLowConfidence: Boolean get() = probability < LOW_CONFIDENCE_PROBABILITY

    companion object {
        const val LOW_CONFIDENCE_PROBABILITY: Float = 0.5f
    }
}

/**
 * The unstable hypothesis of the turn in progress.
 *
 * @property lagMs captured audio duration when the hypothesis arrived minus its [endMs]: how far the displayed
 *   text trails the microphone (target < 400 ms).
 */
data class PartialLine(val text: String, val startMs: Long, val endMs: Long, val lagMs: Long)

/** View state of the Live Whisper Dictation & Audio Studio. */
data class WhisperStudioState(
    val modelPath: String = "",
    val filePath: String = "",
    val selectedBackend: ComputeBackend = ComputeBackend.AUTO,
    /** Backend of the loaded model, or `null` before the first load. */
    val activeBackend: ComputeBackend? = null,
    val usesGpu: Boolean = false,
    /** Why [activeBackend] is not the selected backend (#244), or `null`. */
    val fallbackReason: String? = null,
    /** The GPU of the loaded model, or `null` on the CPU. */
    val activeDevice: String? = null,
    /** `BackendConfig.useDeviceProfile` of the next load. */
    val useDeviceProfile: Boolean = true,
    /** Decoding strategy of file transcriptions (live dictation stays greedy). */
    val decoding: StudioDecoding = StudioDecoding(),
    /** Request word timestamps (#303) for file transcriptions and live dictation. */
    val wordTimestamps: Boolean = false,
    /** Live dictation encodes a window fitted to each turn's audio instead of 30 s (#399). */
    val fitAudio: Boolean = false,
    /**
     * The downloaded Silero VAD model (the catalog's `ModelKind.VAD` entry), loaded with every Whisper model it is set
     * for, or `null` when it is not downloaded (the Silero VAD toggle is then disabled).
     */
    val vadModelPath: String? = null,
    /**
     * Silero VAD (#302): file transcriptions decode only detected speech (`TranscriptionOptions.vad`) and live dictation
     * detects turns with `VadDetector.Silero` instead of by energy. Only `true` while [vadModelPath] is set.
     */
    val sileroVad: Boolean = false,
    /**
     * A Silero VAD choice made while busy ("Use in Whisper" in the Models tab), applied to [sileroVad] when the running
     * operation ends; the running operation keeps its detector. `null`: nothing queued.
     */
    val pendingSileroVad: Boolean? = null,
    /**
     * The stream chunk size of the next load in milliseconds (`TranscribeEngineOptions.streamChunkMs`, #506), `null` for
     * the model's default; one of [streamChunkSizesMs]. Reset when the model path changes.
     */
    val streamChunkMs: Int? = null,
    /**
     * The stream chunk sizes of the loaded model, its default first (Nemotron 3.5 ASR: 1120, 560, 320 and 80 ms); empty
     * before a load, after the model path changes, and for models without a choice. The chunk size picker shows them.
     */
    val streamChunkSizesMs: List<Int> = emptyList(),
    /** The configuration of the last load, and what the model runs with (device profile applied). */
    val requestedConfig: BackendConfig? = null,
    val appliedConfig: BackendConfig? = null,
    val micAvailable: Boolean = false,
    val backgroundStressSupported: Boolean = false,
    /**
     * iOS background stress mode: when `true` the automatic `CPU_ONLY` background fallback is *not* installed, so a
     * `GPU_METAL` stream runs into iOS revoking GPU access while a `CPU_ONLY` stream keeps transcribing.
     */
    val backgroundStress: Boolean = false,
    val activity: StudioActivity = StudioActivity.IDLE,
    val captureFormat: CaptureFormat? = null,
    val capturedMs: Long = 0,
    /** Recent microphone RMS levels in `[0, 1]`, oldest first. */
    val levels: List<Float> = emptyList(),
    val partial: PartialLine? = null,
    val committed: List<TranscriptLine> = emptyList(),
    val source: TranscriptSource? = null,
    /** The language the file transcript was decoded with, when the model detected it (`german (de) 87.5 %`). */
    val transcriptLanguage: String? = null,
    /** Progress of the running file transcription in percent (#409), or `null` when none runs. */
    val fileProgress: Int? = null,
    /** The most likely languages of the audio file (Detect language), most likely first. */
    val detectedLanguages: List<LanguageGuess> = emptyList(),
    val status: String? = null,
    val error: String? = null,
) {
    val isBusy: Boolean get() = activity != StudioActivity.IDLE
    val canStartLive: Boolean get() = !isBusy && micAvailable && modelPath.isNotBlank()
    val canTranscribeFile: Boolean get() = !isBusy && modelPath.isNotBlank() && filePath.isNotBlank()
    val canDetectLanguage: Boolean get() = canTranscribeFile

    /** The Silero VAD toggle is usable: idle, with the VAD model downloaded. */
    val canToggleSileroVad: Boolean get() = !isBusy && vadModelPath != null
    val canStop: Boolean get() = activity == StudioActivity.LISTENING

    /** The stream chunk size the next load uses: [streamChunkMs], or the model's default (the first size). */
    val effectiveStreamChunkMs: Int? get() = streamChunkMs ?: streamChunkSizesMs.firstOrNull()
    val canCancel: Boolean get() = isBusy
}

/** Backends offered by the runtime backend switcher, in display order. */
@OptIn(ExperimentalKggmlApi::class)
val STUDIO_BACKENDS: List<ComputeBackend> = listOf(
    ComputeBackend.AUTO,
    ComputeBackend.CPU_ONLY,
    ComputeBackend.GPU_METAL,
    ComputeBackend.GPU_VULKAN,
    ComputeBackend.GPU_OPENCL,
    ComputeBackend.NPU_COREML,
)

/** The engine configuration requested for [backend], with or without the device profile. */
fun studioBackendConfig(backend: ComputeBackend, useDeviceProfile: Boolean = true): BackendConfig = BackendConfig(
    backend = backend,
    gpuLayers = if (backend == ComputeBackend.CPU_ONLY) 0 else BackendConfig.ALL_GPU_LAYERS,
    useDeviceProfile = useDeviceProfile,
)

/**
 * State holder of the Whisper Studio. All public methods must be called from the thread of [scope] (the UI
 * thread in the app); work runs in coroutines on [scope], native model loading on [ioDispatcher]. [timeSource]
 * times file transcriptions (a monotonic clock in the app, the test scheduler's virtual clock in tests).
 */
class WhisperStudioController(
    private val scope: CoroutineScope,
    private val factory: TranscriberFactory,
    private val capture: AudioCapture?,
    private val readFile: (String) -> ByteArray,
    private val ioDispatcher: CoroutineDispatcher,
    initialModelPath: String = "",
    backgroundStressSupported: Boolean = false,
    private val maxLevels: Int = DEFAULT_MAX_LEVELS,
    initialBackend: ComputeBackend = ComputeBackend.AUTO,
    private val timeSource: TimeSource = TimeSource.Monotonic,
    private val audioGate: AudioGate = AudioGate(),
) : AutoCloseable {
    private val mutableState = MutableStateFlow(
        WhisperStudioState(
            modelPath = initialModelPath,
            selectedBackend = initialBackend,
            micAvailable = capture != null,
            backgroundStressSupported = backgroundStressSupported,
        ),
    )

    val state: StateFlow<WhisperStudioState> = mutableState.asStateFlow()

    private var transcriber: Transcriber? = null
    private var loadedConfig: BackendConfig? = null
    private var backgroundFallback: BackgroundFallback? = null
    private var job: Job? = null
    private var stopSignal: CompletableDeferred<Unit>? = null
    private var closed = false

    /**
     * Sets the model path. Another model forgets the chunk sizes of the loaded one and a chunk size chosen for it: the
     * picker shows the new model's sizes once it is loaded (#506).
     */
    fun setModelPath(path: String) = mutableState.update {
        if (it.modelPath.trim() == path.trim()) {
            it.copy(modelPath = path)
        } else {
            it.copy(modelPath = path, streamChunkMs = null, streamChunkSizesMs = emptyList())
        }
    }

    /** Sets the audio file's path. The languages detected in another file are cleared. */
    fun setFilePath(path: String) = mutableState.update {
        it.copy(filePath = path, detectedLanguages = if (it.filePath == path) it.detectedLanguages else emptyList())
    }

    /** Selects the compute backend; an already loaded idle model is reloaded on it right away. */
    fun selectBackend(backend: ComputeBackend) {
        val current = mutableState.value
        if (current.isBusy || current.selectedBackend == backend) return
        mutableState.update { it.copy(selectedBackend = backend, error = null) }
        val loaded = transcriber ?: return
        if (loaded.modelPath != current.modelPath.trim()) return
        launchWork(StudioActivity.LOADING_MODEL) { ensureTranscriber() }
    }

    /** Sets `BackendConfig.useDeviceProfile`; an already loaded idle model is opened again with it right away. */
    fun setUseDeviceProfile(enabled: Boolean) {
        val current = mutableState.value
        if (current.isBusy || current.useDeviceProfile == enabled) return
        mutableState.update { it.copy(useDeviceProfile = enabled, error = null) }
        if (transcriber?.modelPath != current.modelPath.trim()) return
        launchWork(StudioActivity.LOADING_MODEL) { ensureTranscriber() }
    }

    /**
     * Chooses the stream chunk size of a model that offers several ([WhisperStudioState.streamChunkSizesMs], #506):
     * [chunkMs] milliseconds, or `null` for the model's default. The engine takes it when it opens the model, so an
     * already loaded idle model is opened again with it right away.
     */
    fun selectStreamChunk(chunkMs: Int?) {
        val current = mutableState.value
        val offered = chunkMs == null || chunkMs in current.streamChunkSizesMs
        if (current.isBusy || current.streamChunkMs == chunkMs || !offered) return
        mutableState.update { it.copy(streamChunkMs = chunkMs, error = null) }
        if (transcriber?.modelPath != current.modelPath.trim()) return
        launchWork(StudioActivity.LOADING_MODEL) { ensureTranscriber() }
    }

    /** Chooses greedy decoding or beam search for the next file transcription. */
    fun setBeamSearch(enabled: Boolean) {
        if (mutableState.value.isBusy) return
        mutableState.update { it.copy(decoding = it.decoding.copy(beamSearch = enabled)) }
    }

    /** Sets the beam size (clamped to `1..8`) used when beam search is selected. */
    fun setBeamSize(size: Int) {
        if (mutableState.value.isBusy) return
        val clamped = size.coerceIn(1, StudioDecoding.MAX_BEAM_SIZE)
        mutableState.update { it.copy(decoding = it.decoding.copy(beamSize = clamped)) }
    }

    /** Requests word timestamps for the next file transcription or live dictation. */
    fun setWordTimestamps(enabled: Boolean) {
        if (mutableState.value.isBusy) return
        mutableState.update { it.copy(wordTimestamps = enabled) }
    }

    /** Fits live dictation's encoder window to each turn's audio (faster turns; #399). */
    fun setFitAudio(enabled: Boolean) {
        if (mutableState.value.isBusy) return
        mutableState.update { it.copy(fitAudio = enabled) }
    }

    /**
     * Sets the downloaded Silero VAD model ([path], or `null` when it is not, or no longer, downloaded); without one the
     * Silero VAD toggle turns off. A loaded model is opened again with it when Silero VAD is next used.
     */
    fun setVadModelPath(path: String?) {
        val vadPath = path?.trim()?.takeIf { it.isNotEmpty() }
        mutableState.update {
            it.copy(
                vadModelPath = vadPath,
                sileroVad = it.sileroVad && vadPath != null,
                pendingSileroVad = it.pendingSileroVad?.takeIf { pending -> !pending || vadPath != null },
            )
        }
    }

    /**
     * Uses Silero VAD for the next file transcription or live dictation (#302); needs the VAD model. While busy the
     * choice is queued ([WhisperStudioState.pendingSileroVad]) and applied when the running operation ends.
     */
    fun setSileroVad(enabled: Boolean) {
        val current = mutableState.value
        if (enabled && current.vadModelPath == null) return
        mutableState.update {
            if (it.isBusy) it.copy(pendingSileroVad = enabled) else it.copy(sileroVad = enabled, pendingSileroVad = null)
        }
    }

    fun setBackgroundStress(enabled: Boolean) {
        if (!mutableState.value.backgroundStressSupported) return
        mutableState.update { it.copy(backgroundStress = enabled) }
        updateBackgroundFallback()
    }

    /** Starts live dictation from the microphone. */
    fun startLive() {
        val audioCapture = capture
        if (closed || !mutableState.value.canStartLive || audioCapture == null) return
        audioGate.acquire(AudioGate.DICTATION)?.let { reason ->
            mutableState.update { it.copy(error = reason) }
            return
        }
        val wordTimestamps = mutableState.value.wordTimestamps
        val fitAudio = mutableState.value.fitAudio
        val sileroVad = mutableState.value.sileroVad
        resetTranscript(TranscriptSource.LIVE)
        launchWork(StudioActivity.LOADING_MODEL) {
            val loaded = ensureTranscriber()
            val format = audioCapture.prepare()
            backgroundFallback?.awaitOffGpu()
            val stop = CompletableDeferred<Unit>()
            stopSignal = stop
            mutableState.update {
                it.copy(activity = StudioActivity.LISTENING, captureFormat = format, capturedMs = 0, levels = emptyList())
            }
            loaded.stream(meteredAudio(audioCapture, format, stop), format, wordTimestamps, fitAudio, sileroVad).collect(::onEvent)
        }
        val _ = job?.invokeOnCompletion { audioGate.release(AudioGate.DICTATION) }
    }

    /** Stops the microphone; the last turn is still committed before the stream completes. */
    fun stop() {
        val stop = stopSignal ?: return
        if (mutableState.value.activity != StudioActivity.LISTENING) return
        mutableState.update { it.copy(activity = StudioActivity.STOPPING) }
        stop.complete(Unit)
    }

    /** Abandons the running stream or file transcription immediately. */
    fun cancel() {
        job?.cancel()
    }

    /** Transcribes the WAV / raw 16 kHz PCM file at [WhisperStudioState.filePath] in one pass. */
    fun transcribeFile() {
        val path = mutableState.value.filePath
        val decoding = mutableState.value.decoding
        val wordTimestamps = mutableState.value.wordTimestamps
        val sileroVad = mutableState.value.sileroVad
        if (!mutableState.value.canTranscribeFile) return
        resetTranscript(TranscriptSource.FILE)
        launchWork(StudioActivity.LOADING_MODEL) {
            val loaded = ensureTranscriber()
            mutableState.update { it.copy(activity = StudioActivity.TRANSCRIBING_FILE) }
            val audio = withContext(ioDispatcher) { parsePcmFile(readFile(path)) }
            backgroundFallback?.awaitOffGpu()
            val start = timeSource.markNow()
            mutableState.update { it.copy(fileProgress = 0) }
            val transcript = loaded.transcribe(audio, decoding, wordTimestamps, sileroVad, ::onFileEvent)
            val elapsed = start.elapsedNow()
            val segments = transcript.segments
            val vad = transcript.speechRegions?.let { " · Silero VAD: $it speech region(s)" }.orEmpty()
            mutableState.update { state ->
                state.copy(
                    committed = segments.map { it.toLine() },
                    transcriptLanguage = transcript.detectedLanguageLabel(),
                    // The engine's own timings (#413) when it reports them, else the wall clock around the call.
                    status = (transcript.timings?.let(::transcriptionTiming) ?: transcriptionTiming(audio.durationMs, elapsed)) +
                        " · ${audio.sampleRate} Hz, ${audio.channels} ch · ${decoding.label} · ${segments.size} segment(s)$vad",
                )
            }
        }
    }

    /**
     * Detects the spoken language of the file at [WhisperStudioState.filePath] (its first 30 s) and shows the
     * [DETECTED_LANGUAGES] most likely ones. Needs a multilingual model.
     */
    fun detectFileLanguage() {
        val path = mutableState.value.filePath
        if (!mutableState.value.canDetectLanguage) return
        mutableState.update { it.copy(detectedLanguages = emptyList(), status = null, error = null) }
        launchWork(StudioActivity.LOADING_MODEL) {
            val loaded = ensureTranscriber()
            mutableState.update { it.copy(activity = StudioActivity.DETECTING_LANGUAGE) }
            val audio = withContext(ioDispatcher) { parsePcmFile(readFile(path)) }
            backgroundFallback?.awaitOffGpu()
            val start = timeSource.markNow()
            val languages = loaded.detectLanguage(audio)
            val elapsed = start.elapsedNow()
            if (!loaded.detectsLanguage) {
                // The model only declares what it transcribes: no probabilities to rank.
                val names = languages.joinToString { guess -> guess.name }
                mutableState.update { it.copy(status = "This model does not detect languages; it transcribes $names") }
                return@launchWork
            }
            val status = "Language detected in ${formatDecimal(elapsed.toDouble(DurationUnit.SECONDS), 2)} s"
            mutableState.update {
                // The path stays editable while detection runs: the languages of a file it no longer names are dropped.
                if (it.filePath == path) it.copy(detectedLanguages = languages.take(DETECTED_LANGUAGES), status = status) else it
            }
        }
    }

    override fun close() {
        if (closed) return
        closed = true
        job?.cancel()
        releaseTranscriber()
    }

    // ----------------------------------------------------------------------------------------------------------

    private fun launchWork(initial: StudioActivity, block: suspend () -> Unit) {
        if (closed) return
        mutableState.update { it.copy(activity = initial, error = null) }
        val work = scope.launch {
            try {
                block()
            } catch (e: CancellationException) {
                mutableState.update { it.copy(status = "Cancelled", partial = null) }
                throw e
            } catch (t: Throwable) {
                mutableState.update { it.copy(error = t.describe(), partial = null) }
            }
        }
        job = work
        // Not a `finally`: a cancel() right after this call ends the job before its body has started.
        val _ = work.invokeOnCompletion {
            stopSignal = null
            mutableState.update {
                val silero = it.pendingSileroVad?.let { pending -> pending && it.vadModelPath != null } ?: it.sileroVad
                it.copy(activity = StudioActivity.IDLE, sileroVad = silero, pendingSileroVad = null, fileProgress = null)
            }
        }
    }

    /**
     * Microphone chunks until [stop] completes (or the capture ends), metering the waveform and captured duration
     * on the way to the engine.
     */
    private fun meteredAudio(capture: AudioCapture, format: CaptureFormat, stop: CompletableDeferred<Unit>): Flow<FloatArray> {
        var samples = 0L
        return channelFlow {
            val pump = launch { capture.frames().collect { send(it) } }
            val stopper = launch {
                stop.await()
                pump.cancel()
            }
            pump.join()
            stopper.cancel()
        }.onEach { chunk ->
            samples += chunk.size
            val level = rmsLevel(chunk)
            val capturedMs = samples / format.channels * 1000 / format.sampleRate
            mutableState.update { it.copy(capturedMs = capturedMs, levels = (it.levels + level).takeLast(maxLevels)) }
        }
    }

    private fun onEvent(event: TranscriptionEvent) {
        when (event) {
            is TranscriptionEvent.PartialHypothesis -> mutableState.update {
                val lag = (it.capturedMs - event.endMs).coerceAtLeast(0)
                it.copy(partial = PartialLine(event.text.trim(), event.startMs, event.endMs, lag))
            }

            is TranscriptionEvent.CommittedSegment -> mutableState.update {
                it.copy(committed = it.committed + event.toLine(), partial = null)
            }

            is TranscriptionEvent.Completed -> mutableState.update {
                it.copy(
                    partial = null,
                    status = "Completed: ${event.segmentCount} segment(s), " +
                        "${formatDuration(event.audioDurationMs)} of audio" + streamTiming(event),
                )
            }

            is TranscriptionEvent.Error -> mutableState.update {
                it.copy(partial = null, error = event.exception.describe())
            }

            else -> Unit // TranscriptionEvent.Progress: file transcriptions only (#409)
        }
    }

    /** Shows a file transcription's progress and each segment as soon as it is final (#409). */
    @OptIn(ExperimentalKggmlApi::class) // TranscriptionEvent.Progress
    private fun onFileEvent(event: TranscriptionEvent) {
        when (event) {
            is TranscriptionEvent.Progress -> mutableState.update { it.copy(fileProgress = event.percent) }
            is TranscriptionEvent.CommittedSegment -> mutableState.update { it.copy(committed = it.committed + event.toLine()) }
            else -> Unit // transcribe returns the result or throws: no Completed / Error, and no partials for files
        }
    }

    /**
     * Opens the model with the Silero VAD model at [vadPath]. When Silero VAD is off (not [required]) a VAD model that
     * fails to load (e.g. an unreadable download) must not block ordinary transcription: the model opens without it.
     */
    private suspend fun openWithOptionalVad(
        path: String,
        config: BackendConfig,
        vadPath: String?,
        required: Boolean,
        streamChunkMs: Int?,
    ): Transcriber = try {
        factory.open(path, config, vadPath, streamChunkMs)
    } catch (e: ModelLoadException) {
        if (required || vadPath == null) throw e
        factory.open(path, config, null, streamChunkMs)
    }

    /**
     * Loads (or reloads) the model for the current path and selected backend, with the downloaded Silero VAD model when
     * there is one. Runs on [scope].
     */
    private suspend fun ensureTranscriber(): Transcriber {
        val state = mutableState.value
        val path = state.modelPath.trim()
        val vadPath = state.vadModelPath
        val config = studioBackendConfig(state.selectedBackend, state.useDeviceProfile)
        val current = transcriber
        // reinitialize keeps the engine and takes the configuration as given; the device profile is applied when an
        // engine is opened, so turning the profile on or off opens the model again.
        val profileChanged = loadedConfig?.useDeviceProfile != config.useDeviceProfile
        // The VAD model is loaded with the engine: Silero VAD on an engine opened without it (or with another file)
        // opens the model again. An engine that has one keeps it while Silero VAD is off.
        // An engine without Silero VAD (Moonshine) ignores the toggle: never a reason to reload it.
        val vadMissing = state.sileroVad && current?.supportsSileroVad != false && current?.vadModelPath != vadPath
        // The stream chunk size is a construction option (#506): another one opens the model again.
        val reopen = profileChanged || vadMissing || current?.streamChunkMs != state.streamChunkMs
        val loaded = if (current != null && current.modelPath == path && !reopen) {
            if (loadedConfig != config) {
                mutableState.update { it.copy(activity = StudioActivity.LOADING_MODEL) }
                reload(current, config)
            }
            current
        } else {
            // The old model is going away: stop showing it before waiting, so a cancelled or failed release never
            // leaves its backend and configuration on an idle screen.
            mutableState.update {
                it.copy(
                    activity = StudioActivity.LOADING_MODEL,
                    activeBackend = null,
                    fallbackReason = null,
                    activeDevice = null,
                    requestedConfig = null,
                    appliedConfig = null,
                )
            }
            // Wait for the old model's native memory to be freed (closeAndAwait) before the next one loads.
            releaseTranscriberAndAwait()
            // If the job is cancelled after the model loaded but before withContext resumes, the result would be
            // discarded; keep a handle so it is closed instead of leaked.
            var opened: Transcriber? = null
            try {
                withContext(ioDispatcher) {
                    openWithOptionalVad(path, config, vadPath, required = state.sileroVad, state.streamChunkMs).also { opened = it }
                }
            } catch (e: CancellationException) {
                opened?.close()
                throw e
            }.also {
                if (closed) {
                    it.close()
                    throw CancellationException("Whisper Studio closed")
                }
                transcriber = it
                loadedConfig = config
            }
        }
        mutableState.update {
            it.copy(
                activeBackend = loaded.activeBackend,
                usesGpu = loaded.usesGpu,
                fallbackReason = loaded.backendFallbackReason,
                activeDevice = loaded.activeDeviceName,
                requestedConfig = config,
                appliedConfig = loaded.appliedConfig,
                // The sizes belong to the selected model: a path changed while this one loaded keeps its own (none
                // until it is loaded), so a size of this model is never offered for, and passed to, another.
                streamChunkSizesMs = if (it.modelPath.trim() == loaded.modelPath) loaded.streamChunkSizesMs else emptyList(),
            )
        }
        // Before the caller transcribes: an app that is already in the background (it may have gone there while the
        // model loaded) queues the move to the CPU here, on the main thread, ahead of the transcription (#551).
        updateBackgroundFallback()
        return loaded
    }

    /**
     * Reloads [current] with [config] and a new background fallback: the old one would restore the configuration
     * replaced here. It is installed even when the reload fails, because the engine then keeps its previous model,
     * which must still leave the GPU in the background. That model may be the CPU fallback, so the next use after a
     * failure opens the model again with the selected backend.
     */
    private suspend fun reload(current: Transcriber, config: BackendConfig) {
        closeBackgroundFallback()
        loadedConfig = null // unknown until the reload succeeds
        try {
            current.reinitialize(config)
            loadedConfig = config
        } finally {
            updateBackgroundFallback()
        }
    }

    /**
     * Installs the background fallback of the loaded model unless the stress test is on. One already installed stays:
     * it holds the configuration to restore when the app returns to the foreground.
     */
    private fun updateBackgroundFallback() {
        if (mutableState.value.backgroundStress) {
            closeBackgroundFallback()
        } else if (backgroundFallback == null) {
            backgroundFallback = transcriber?.installBackgroundFallback(scope, ::onBackgroundFallbackFailed)
        }
    }

    /**
     * Shows why a switch failed. A model that is still on the GPU could not leave it in the background: a running
     * inference (live dictation decodes again with every turn) ends instead of going on there (#554). While a model
     * loads, [awaitOffGpu] decides; after a failed return to the GPU the model keeps running on the CPU.
     */
    private fun onBackgroundFallbackFailed(failure: Throwable) {
        mutableState.update { it.copy(error = "Background fallback failed: ${failure.describe()}") }
        if (transcriber?.usesGpu == true && mutableState.value.activity != StudioActivity.LOADING_MODEL) job?.cancel()
    }

    private fun closeBackgroundFallback() {
        backgroundFallback?.close()
        backgroundFallback = null
    }

    /**
     * Closes the loaded model and waits until its native memory is free. The wait is not cancellable: the model is
     * already detached, so a cancelled wait would let the next load start while the old one is still being released.
     */
    private suspend fun releaseTranscriberAndAwait() {
        val old = transcriber ?: return
        releaseTranscriber()
        withContext(NonCancellable) { old.closeAndAwait() }
    }

    private fun releaseTranscriber() {
        closeBackgroundFallback()
        transcriber?.close()
        transcriber = null
        loadedConfig = null
    }

    private fun resetTranscript(source: TranscriptSource) = mutableState.update {
        it.copy(
            source = source,
            committed = emptyList(),
            partial = null,
            transcriptLanguage = null,
            // Detected in the file at filePath: they say nothing about live speech.
            detectedLanguages = if (source == TranscriptSource.FILE) it.detectedLanguages else emptyList(),
            status = null,
            error = null,
            capturedMs = 0,
        )
    }

    companion object {
        const val DEFAULT_MAX_LEVELS: Int = 96

        /** How many of the most likely languages Detect language shows. */
        const val DETECTED_LANGUAGES: Int = 3
    }
}

/** `german (de) 87.5 %` when the model detected the language (a probability is known), otherwise `null`. */
private fun FileTranscript.detectedLanguageLabel(): String? =
    if (language != null && languageProbability != null) "$language ${formatPercent(languageProbability)}" else null

/** Word timestamps are experimental Kggml API (#303). */
@OptIn(ExperimentalKggmlApi::class)
private fun TranscriptionEvent.CommittedSegment.toLine() = TranscriptLine(
    index = index,
    text = text.trim(),
    startMs = startMs,
    endMs = endMs,
    words = words.map { TranscriptWord(it.text, it.startMs, it.endMs, it.probability) },
)

private fun Throwable.describe(): String = "${this::class.simpleName ?: "Error"}: ${message ?: "(no message)"}"

/** `m:ss.s` for a stream position in milliseconds. */
fun formatTimestamp(ms: Long): String {
    val clamped = ms.coerceAtLeast(0)
    val minutes = clamped / 60_000
    val seconds = (clamped % 60_000) / 1000
    val tenths = (clamped % 1000) / 100
    return "$minutes:${seconds.toString().padStart(2, '0')}.$tenths"
}

/** `m:ss.cc` (minutes, seconds, centiseconds; rounded down) for a word's start time in milliseconds. */
fun formatWordTimestamp(ms: Long): String {
    val clamped = ms.coerceAtLeast(0)
    val minutes = clamped / WordTime.MS_PER_MINUTE
    val seconds = (clamped % WordTime.MS_PER_MINUTE) / WordTime.MS_PER_SECOND
    val centis = (clamped % WordTime.MS_PER_SECOND) / WordTime.MS_PER_CENTISECOND
    return "$minutes:${seconds.toString().padStart(2, '0')}.${centis.toString().padStart(2, '0')}"
}

private object WordTime {
    const val MS_PER_MINUTE = 60_000L
    const val MS_PER_SECOND = 1_000L
    const val MS_PER_CENTISECOND = 10L
}

/** `12.3 s` for a duration in milliseconds. */
fun formatDuration(ms: Long): String = "${ms / 1000}.${(ms % 1000) / 100} s"

/**
 * The status line of a file transcription from the engine's timings (#413):
 * `Transcribed 2.0 s in 0.50 s (RTF 0.25 · encode 0.10 s · decode 0.20 s)`.
 */
@OptIn(ExperimentalKggmlApi::class)
fun transcriptionTiming(timings: InferenceTimings): String {
    val parts = listOfNotNull(
        timings.realTimeFactor?.let { "RTF ${formatDecimal(it, 2)}" },
        timings.encodeMs?.let { "encode ${formatSeconds(it)}" },
        timings.decodeMs?.let { "decode ${formatSeconds(it)}" },
    )
    val details = if (parts.isEmpty()) "" else parts.joinToString(" · ", prefix = " (", postfix = ")")
    return "Transcribed ${formatDuration(timings.audioDurationMs ?: 0)} in ${formatSeconds(timings.totalMs)}$details"
}

/** The real-time factor of a finished stream (#413), ` · RTF 0.31`, or empty when the engine reported none. */
@OptIn(ExperimentalKggmlApi::class)
fun streamTiming(event: TranscriptionEvent.Completed): String =
    event.timings?.realTimeFactor?.let { " · RTF ${formatDecimal(it, 2)}" }.orEmpty()

private fun formatSeconds(ms: Double): String = "${formatDecimal(ms.milliseconds.toDouble(DurationUnit.SECONDS), 2)} s"

/**
 * `Transcribed 11.0 s in 0.62 s (RTF 0.06)`: the audio duration, the wall time of `transcribe` and the real-time
 * factor (transcribe time / audio duration; below 1 is faster than real time). Without audio the RTF is left out.
 */
fun transcriptionTiming(audioMs: Long, elapsed: Duration): String {
    val rtf = if (audioMs > 0) " (RTF ${formatDecimal(elapsed / audioMs.milliseconds, 2)})" else ""
    return "Transcribed ${formatDuration(audioMs)} in ${formatDecimal(elapsed.toDouble(DurationUnit.SECONDS), 2)} s$rtf"
}
