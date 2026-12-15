package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.AbortGate
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceEngine
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.SerialExecutor
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionWord
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import com.donfuldauer.kggml.runtime.BackendFallbackTracker
import com.donfuldauer.kggml.runtime.DeviceProfiles
import com.donfuldauer.kggml.runtime.KggmlRuntime
import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicLong
import kotlin.concurrent.atomics.AtomicReference
import kotlin.jvm.JvmName
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.InternalCoroutinesApi
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.job
import kotlinx.coroutines.withContext

/**
 * Loads a whisper.cpp ggml model and returns a ready [WhisperEngine].
 *
 * The model is loaded on the new engine's own dedicated thread. [backendConfig] is enforced at load time:
 *
 * - [ComputeBackend.CPU_ONLY] sets `whisper_context_params.use_gpu = false` *before*
 *   `whisper_init_from_file_with_params()`, so ggml never creates a GPU backend. On iOS all work then runs on
 *   Apple Accelerate / ARM NEON, which remains legal while the app is in the background.
 * - [ComputeBackend.GPU_METAL] / [ComputeBackend.GPU_VULKAN] set `use_gpu = true` on that device kind.
 * - [ComputeBackend.NPU_COREML] additionally enables the Core ML encoder (iOS builds with `WHISPER_COREML`); it
 *   uses `<model>-encoder.mlmodelc` next to the model when present and otherwise falls back to Metal/CPU.
 * - [ComputeBackend.AUTO] picks the first available of CoreML, Metal, Vulkan, CPU on Apple platforms and the JVM
 *   desktop, and always the CPU on Android, where whisper runs several times slower on OpenCL / Vulkan than on the
 *   CPU (see [WhisperAutoPolicy]). An explicit `GPU_OPENCL` or `GPU_VULKAN` request still uses that GPU.
 *   On the iOS simulator Metal (and with it CoreML) is unavailable, because the simulator's Metal device aborts the
 *   process on whisper's buffer allocations: there `AUTO` resolves to the CPU, and an explicit `GPU_METAL` or
 *   `NPU_COREML` falls back to it (or throws [com.donfuldauer.kggml.core.BackendUnavailableException] when
 *   [WhisperEngineOptions.allowBackendFallback] is `false`).
 *
 * `BackendConfig.useFlashAttention` maps to whisper's flash attention (on when `null`, matching whisper.cpp; about
 * twice as fast as without on mobile CPUs) and `cpuThreads` to the decoder thread
 * count ([BackendConfig.AUTO_THREADS] = number of performance cores). `gpuLayers` and `useMmap` do not apply to
 * Whisper models and are ignored.
 *
 * With [BackendConfig.useDeviceProfile] (the default), the settings left on automatic are first filled from Kggml's
 * measured profile for this device, when one exists; the engine's `backendConfig` shows the result.
 *
 * With [WhisperEngineOptions.alignmentHeads] (DTW token timestamps), flash attention is off: `useFlashAttention`
 * `null` (or a device profile's value) resolves to `false`.
 *
 * @throws IllegalArgumentException if [WhisperEngineOptions.alignmentHeads] is set and `useFlashAttention` is `true`.
 * @throws com.donfuldauer.kggml.core.InvalidInputException if [WhisperEngineOptions.alignmentHeads] names a preset that
 *   does not fit the model.
 * @throws com.donfuldauer.kggml.core.ModelLoadException if the file is missing or not a whisper model.
 * @throws com.donfuldauer.kggml.core.BackendUnavailableException if the backend is unavailable and
 *   [WhisperEngineOptions.allowBackendFallback] is `false`.
 * @throws com.donfuldauer.kggml.core.NativeFailureException if the native libraries cannot be loaded.
 */
public suspend fun WhisperEngine(
    modelPath: String,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    options: WhisperEngineOptions = WhisperEngineOptions(),
): WhisperEngine = WhisperEngine.open(
    modelPath = modelPath,
    backendConfig = WhisperEngine.applyDeviceProfile(WhisperEngine.checkDtw(backendConfig, options)),
    options = options,
    bridges = WhisperBridgeHolder.platform,
    availableBackends = ::platformAvailableBackends,
    dispatcherFactory = SerialDispatcherFactory.Default,
    autoPolicy = platformWhisperAutoPolicy(),
    diagnostics = BackendDiagnostics.Runtime,
)

/** Backends usable by whisper on this device: the runtime's GPU backends plus whisper's own CoreML capability. */
internal fun platformAvailableBackends(bridge: NativeWhisperBridge): Set<ComputeBackend> =
    whisperBackends(KggmlRuntime.availableBackends(), bridge.hasCoreMl())

/**
 * Whisper's backends given the runtime's [runtimeBackends]: CoreML when the encoder is compiled in ([hasCoreMl]) and
 * Metal is usable, since whisper.cpp runs the rest of a CoreML model on Metal. Without Metal (the iOS simulator, #242)
 * CoreML is unavailable too, so [ComputeBackend.AUTO] resolves to the CPU there.
 */
internal fun whisperBackends(runtimeBackends: Set<ComputeBackend>, hasCoreMl: Boolean): Set<ComputeBackend> {
    val backends = runtimeBackends.toMutableSet()
    backends -= ComputeBackend.NPU_COREML
    if (hasCoreMl && ComputeBackend.GPU_METAL in runtimeBackends) backends += ComputeBackend.NPU_COREML
    return backends
}

/**
 * Which backends [ComputeBackend.AUTO] may pick for Whisper. Explicitly requested backends are not affected.
 */
internal enum class WhisperAutoPolicy {
    /** The first available of [ComputeBackend.AUTO_PREFERENCE_ORDER] (Apple platforms, JVM desktop). */
    BEST_AVAILABLE,

    /**
     * Always [ComputeBackend.CPU_ONLY] (Android). Measured on a Snapdragon 8 Gen 1 (Galaxy S22+), whisper on ggml's
     * OpenCL backend took 3.7–12.8 s for tiny.en to small.en against 0.4–2.8 s on the CPU, plus 2–16 s to compile
     * its kernels on the first load; only large-v3-turbo was faster on the GPU, and neither ran in real time.
     */
    CPU,
    ;

    /** Why this policy keeps [ComputeBackend.AUTO] off an available accelerator (`backendFallbackReason`), if it does. */
    val autoReason: String?
        get() = when (this) {
            BEST_AVAILABLE -> null
            CPU -> "AUTO prefers the CPU for Whisper on Android (several times faster than its GPUs)"
        }

    /** The backends [ComputeBackend.AUTO] may resolve to, given the backends [available] on this device. */
    fun autoCandidates(available: Set<ComputeBackend>): Set<ComputeBackend> = when (this) {
        BEST_AVAILABLE -> available
        CPU -> setOf(ComputeBackend.CPU_ONLY)
    }
}

/** This platform's [WhisperAutoPolicy]: [WhisperAutoPolicy.CPU] on Android, otherwise [WhisperAutoPolicy.BEST_AVAILABLE]. */
internal expect fun platformWhisperAutoPolicy(): WhisperAutoPolicy

/**
 * whisper.cpp speech-to-text engine.
 *
 * Create instances with the [WhisperEngine] factory function. Engines are ordinary objects — never singletons —
 * and any number of them (with the same or different models and backends) can coexist and transcribe
 * concurrently: each owns its native whisper context and a dedicated single-threaded dispatcher
 * ([SerialExecutor]) that serializes model loading, [transcribe], [reinitialize] and the native release in
 * [close].
 *
 * Audio crosses into native code zero-copy: 16 kHz mono `FloatArray`s are read in place by whisper.cpp; other
 * rates / channel counts and `ShortArray` input are converted natively (pinned input, one output buffer).
 *
 * Cancellation is cooperative and prompt: cancelling the coroutine that called [transcribe] sets the native
 * abort flag, which whisper.cpp polls inside every ggml graph computation, so decoding stops within one graph
 * step and the call throws `CancellationException`. The engine stays usable afterwards.
 *
 * Live audio is transcribed with [transcribeStream], which turns a `Flow` of PCM chunks into a
 * `Flow<TranscriptionEvent>` without writing any audio to disk. Each collection owns its own native
 * `whisper_state`, so streams, one-shot [transcribe] calls and other streams on the same engine never disturb each
 * other's decoder state; their decodes are serialized on the engine's thread like every other native call.
 */
public class WhisperEngine internal constructor(
    /** Path of the loaded whisper ggml model (`.bin`). */
    public val modelPath: String,
    backendConfig: BackendConfig,
    /** Whisper-specific construction options. */
    public val options: WhisperEngineOptions,
    private val bridges: WhisperBridgeHolder,
    private val availableBackends: (NativeWhisperBridge) -> Set<ComputeBackend>,
    dispatcherFactory: SerialDispatcherFactory,
    private val autoPolicy: WhisperAutoPolicy,
    private val diagnostics: BackendDiagnostics,
    /** Fills a config's automatic settings from this device's profile (see [reinitialize]). */
    private val deviceProfile: (BackendConfig) -> BackendConfig,
) : InferenceEngine {

    /** Configuration and outcome of the most recent successful model load. */
    private class LoadState(
        val config: BackendConfig,
        val backend: ComputeBackend,
        val usesGpu: Boolean,
        val fallbackReason: String? = null,
        val deviceName: String? = null,
        /** `false` after [freeModel] until the next successful load. */
        val loaded: Boolean = true,
    )

    /** Languages of the loaded model (fixed per model file, so they survive [reinitialize]). */
    private class ModelLanguages(val count: Int, val multilingual: Boolean)

    /** Encoder window of the loaded model in frames (`kggml_whisper_n_audio_ctx`, fixed per model file, #399). */
    private val modelAudioContext = AtomicInt(FULL_WINDOW_FRAMES)

    private val executor = SerialExecutor("kggml-whisper-${nextInstanceId.addAndFetch(1)}", dispatcherFactory)
    private val state = AtomicReference(LoadState(backendConfig, ComputeBackend.CPU_ONLY, usesGpu = false))
    private val closed = AtomicBoolean(false)
    private val abortGate = AbortGate()
    private val languages = AtomicReference(ModelLanguages(count = 1, multilingual = false))

    /** Native context handle. Only read or written on [executor]'s thread; `0` when no model is loaded. */
    private var handle: Long = 0L

    /** Native streaming states of the [transcribeStream] collections currently running on this engine. */
    private val streamSlots = AtomicReference<Set<StreamSlot>>(emptySet())

    /**
     * Whether a model is loaded: `false` only after a [reinitialize] whose reload and restore both failed (the
     * background fallback then retries instead of taking the CPU report for an installed fallback, #387).
     */
    internal val isModelLoaded: Boolean
        get() = state.load().loaded

    /** A model is loaded and runs on the CPU, read from one snapshot of the load state (#387). */
    internal val runsLoadedCpuModel: Boolean
        get() = state.load().let { it.loaded && !it.usesGpu && it.backend == ComputeBackend.CPU_ONLY }

    /** The configuration of the currently loaded model (see [reinitialize]). */
    override val backendConfig: BackendConfig
        get() = state.load().config

    /**
     * The backend whisper.cpp actually runs on (never [ComputeBackend.AUTO]); [ComputeBackend.CPU_ONLY] while no
     * model is loaded (after a [reinitialize] whose restore also failed).
     */
    override val activeBackend: ComputeBackend
        get() = state.load().backend

    /**
     * Why [activeBackend] is not the requested backend, or `null` (see [InferenceEngine.backendFallbackReason]).
     *
     * Experimental: a free-text diagnostic that is likely to become a structured type before 1.0.
     */
    @ExperimentalKggmlApi
    override val backendFallbackReason: String?
        get() = state.load().fallbackReason

    /** The GPU whisper.cpp runs on, or `null` on the CPU (see [InferenceEngine.activeDeviceName]). */
    override val activeDeviceName: String?
        get() = state.load().deviceName

    /**
     * `whisper_context_params.use_gpu` of the loaded model: always `false` for [ComputeBackend.CPU_ONLY], and while no
     * model is loaded.
     */
    public val usesGpu: Boolean
        get() = state.load().usesGpu

    /** `true` once [close] has been called. */
    override val isClosed: Boolean
        get() = closed.load()

    /** `true` while a [transcribe] call, a [detectLanguage] call or a [transcribeStream] decode is executing native code. */
    public val isTranscribing: Boolean
        get() = abortGate.isArmed

    /**
     * `true` if the loaded model is multilingual: it can [detectLanguage] and transcribe languages other than English.
     * `false` for English-only (`.en`) models.
     *
     * Experimental (#301): language support is new in 0.4.
     */
    @ExperimentalKggmlApi
    public val isMultilingual: Boolean
        get() = languages.load().multilingual

    /**
     * Codes of the languages the loaded model supports, in whisper's language order (`"en"`, `"zh"`, `"de"`, …): 99 for
     * multilingual models before large-v3, 100 (with `"yue"`) for large-v3 and turbo, `["en"]` for English-only models.
     * Any of them (or whisper's English name of it) is a valid [TranscriptionOptions.language].
     *
     * Experimental (#301): language support is new in 0.4.
     */
    @ExperimentalKggmlApi
    public val supportedLanguages: List<String>
        get() = WhisperLanguages.CODES.take(languages.load().count)

    /**
     * Transcribes interleaved float PCM in `[-1, 1]`.
     *
     * 16 kHz mono input is passed to whisper.cpp zero-copy; any other [sampleRate] / [channels] is downmixed and
     * resampled natively first. Input shorter than 1000 ms is zero-padded to 1000 ms (empty input yields silence).
     *
     * @param samples interleaved samples; `samples.size` must be a multiple of [channels].
     * @param sampleRate input sample rate in Hz, `1000..384000`.
     * @param channels interleaved channel count, `1..8`.
     * @throws InvalidInputException for malformed audio, a language the model does not support
     *   ([TranscriptionOptions.language]), [TranscriptionOptions.translate] on an English-only model, or options the
     *   native layer rejects.
     * @throws IllegalStateException if the engine is closed.
     * @throws InferenceCancelledException if [close] or [abortActiveTranscription] interrupted the call.
     * @throws kotlinx.coroutines.CancellationException if the calling coroutine was cancelled.
     */
    public suspend fun transcribe(
        samples: FloatArray,
        sampleRate: Int = SAMPLE_RATE,
        channels: Int = 1,
        options: TranscriptionOptions = TranscriptionOptions.DEFAULT,
    ): TranscriptionResult {
        val frames = validateShape(samples.size, sampleRate, channels)
        val checked = withCheckedLanguage(options)
        return executor.execute {
            if (sampleRate == SAMPLE_RATE && channels == 1) {
                runTranscription(samples, samples.size, frames, sampleRate, checked)
            } else {
                val (pcm, count) = convert(frames, sampleRate) { bridge, out ->
                    bridge.convertF32(samples, frames, channels, sampleRate, out)
                }
                runTranscription(pcm, count, frames, sampleRate, checked)
            }
        }
    }

    /**
     * Transcribes interleaved signed 16-bit PCM (normalized as `sample / 32768`). The array is read in place by
     * the native converter; see the `FloatArray` overload for the remaining semantics.
     */
    public suspend fun transcribe(
        samples: ShortArray,
        sampleRate: Int = SAMPLE_RATE,
        channels: Int = 1,
        options: TranscriptionOptions = TranscriptionOptions.DEFAULT,
    ): TranscriptionResult {
        val frames = validateShape(samples.size, sampleRate, channels)
        val checked = withCheckedLanguage(options)
        return executor.execute {
            val (pcm, count) = convert(frames, sampleRate) { bridge, out ->
                bridge.convertS16(samples, frames, channels, sampleRate, out)
            }
            runTranscription(pcm, count, frames, sampleRate, checked)
        }
    }

    /**
     * Detects the spoken language of interleaved float PCM in `[-1, 1]`, without transcribing it: one encoder pass and
     * one decoder step, much cheaper than a transcription. Use it to pick a model, a UI locale or a translation target
     * before transcribing; a transcription with [TranscriptionOptions.language] `"auto"` reports the language it
     * detected in [TranscriptionResult.language] anyway.
     *
     * Only the first 30 s of [samples] are used (one Whisper encoder window); shorter input is zero-padded to 1 s like
     * a transcription. Audio is resampled and downmixed natively like for [transcribe]. The call runs on the engine's
     * thread, serialized with transcriptions; cancelling the caller, [abortActiveTranscription] or [close] abort it.
     *
     * Experimental (#301): language support is new in 0.4.
     *
     * @param samples interleaved samples; `samples.size` must be a non-zero multiple of [channels].
     * @param sampleRate input sample rate in Hz, `1000..384000`.
     * @param channels interleaved channel count, `1..8`.
     * @throws InvalidInputException for an English-only model ([isMultilingual] `false`), empty input or an invalid
     *   format.
     * @throws IllegalStateException if the engine is closed.
     * @throws InferenceCancelledException if [close] or [abortActiveTranscription] interrupted the call.
     * @throws kotlinx.coroutines.CancellationException if the calling coroutine was cancelled.
     */
    @ExperimentalKggmlApi
    public suspend fun detectLanguage(
        samples: FloatArray,
        sampleRate: Int = SAMPLE_RATE,
        channels: Int = 1,
    ): LanguageDetection {
        val frames = checkDetectable(samples.size, sampleRate, channels)
        return executor.execute {
            if (sampleRate == SAMPLE_RATE && channels == 1) {
                runDetection(samples, samples.size)
            } else {
                val (pcm, count) = convert(frames, sampleRate) { bridge, out ->
                    bridge.convertF32(samples, frames, channels, sampleRate, out)
                }
                runDetection(pcm, count)
            }
        }
    }

    /**
     * [detectLanguage] for interleaved signed 16-bit PCM (normalized as `sample / 32768`). See the `FloatArray`
     * overload. (On the JVM this overload is named `detectLanguagePcm16`.)
     *
     * Experimental (#301): language support is new in 0.4.
     */
    @ExperimentalKggmlApi
    @JvmName("detectLanguagePcm16")
    public suspend fun detectLanguage(
        samples: ShortArray,
        sampleRate: Int = SAMPLE_RATE,
        channels: Int = 1,
    ): LanguageDetection {
        val frames = checkDetectable(samples.size, sampleRate, channels)
        return executor.execute {
            val (pcm, count) = convert(frames, sampleRate) { bridge, out ->
                bridge.convertS16(samples, frames, channels, sampleRate, out)
            }
            runDetection(pcm, count)
        }
    }

    /**
     * Transcribes a live stream of interleaved float PCM chunks in `[-1, 1]` into a cold `Flow` of
     * [TranscriptionEvent]s. Nothing is written to disk: audio flows from [audioFlow] through the native streaming
     * resampler (skipped for 16 kHz mono) into an in-memory ring buffer, a voice-activity turn detector, and
     * `whisper_full_with_state()` on a `whisper_state` owned by this collection.
     *
     * Events, in order:
     * - [TranscriptionEvent.PartialHypothesis] — unstable text of the speech turn in progress, re-decoded every
     *   [StreamingOptions.partialStepMs] of new audio (conflated when the engine is behind).
     * - [TranscriptionEvent.CommittedSegment] — locked, timestamped segments of a finished turn (a pause of
     *   [com.donfuldauer.kggml.whisper.streaming.VadConfig.trailingSilenceMs], a 30 s window split, or the end of
     *   the input). Indices increase monotonically from 0 and timestamps are milliseconds from the start of the
     *   stream. The text tokens of committed segments are carried forward as `prompt_tokens` of later decodes
     *   ([StreamingOptions.carryPromptTokens]) across pauses and 30 s windows.
     * - [TranscriptionEvent.Completed] — after [audioFlow] completed and the last turn was committed; the last event.
     * - [TranscriptionEvent.Error] — a typed [com.donfuldauer.kggml.core.InferenceException] (native failure,
     *   malformed chunk, [abortActiveTranscription], or [close] of the engine, reported as
     *   [InferenceCancelledException]). It is terminal: no event follows it and the flow then **completes
     *   normally** rather than throwing.
     *
     * Exceptions thrown by [audioFlow] itself propagate to the collector unchanged. Cancelling the collector aborts
     * a running native decode through whisper.cpp's abort callback and frees the stream's `whisper_state` and
     * resampler on the engine thread before the collection finishes.
     *
     * The audio flow is collected on [kotlinx.coroutines.Dispatchers.Default]. If the decoder falls behind by
     * [StreamingOptions.bufferMs], collection of [audioFlow] is suspended (back-pressure) — audio is never dropped.
     *
     * @param sampleRate input sample rate in Hz, `1000..384000`.
     * @param channels interleaved channel count, `1..8`; every chunk's size must be a multiple of it.
     * @throws InvalidInputException immediately for an unsupported [sampleRate] / [channels], a language the model
     *   does not support ([TranscriptionOptions.language]) or [TranscriptionOptions.translate] on an English-only
     *   model, before any audio is collected.
     * @throws IllegalStateException immediately if the engine is closed.
     */
    public fun transcribeStream(
        audioFlow: Flow<FloatArray>,
        sampleRate: Int = SAMPLE_RATE,
        channels: Int = 1,
        options: StreamingOptions = StreamingOptions.DEFAULT,
    ): Flow<TranscriptionEvent> {
        validateFormat(sampleRate, channels)
        check(!isClosed) { "WhisperEngine is closed" }
        val checked = options.copy(transcription = withCheckedLanguage(options.transcription))
        return WhisperStream(this, bridges, sampleRate, channels, checked, StreamSource.F32(audioFlow)).flow()
    }

    /**
     * [transcribeStream] for interleaved signed 16-bit PCM chunks (normalized natively as `sample / 32768`). See the
     * `FloatArray` overload for the event contract. (On the JVM this overload is named `transcribeStreamPcm16`,
     * since both overloads erase to `Flow`.)
     */
    @JvmName("transcribeStreamPcm16")
    public fun transcribeStream(
        audioFlow: Flow<ShortArray>,
        sampleRate: Int = SAMPLE_RATE,
        channels: Int = 1,
        options: StreamingOptions = StreamingOptions.DEFAULT,
    ): Flow<TranscriptionEvent> {
        validateFormat(sampleRate, channels)
        check(!isClosed) { "WhisperEngine is closed" }
        val checked = options.copy(transcription = withCheckedLanguage(options.transcription))
        return WhisperStream(this, bridges, sampleRate, channels, checked, StreamSource.S16(audioFlow)).flow()
    }

    /**
     * Reloads the model with [backendConfig] on this engine's thread, after any transcription already queued. The
     * old native context is freed *before* the new one is created, so GPU resources are released promptly (e.g.
     * when switching to [ComputeBackend.CPU_ONLY] as an iOS app enters the background).
     *
     * Like the `WhisperEngine(modelPath, backendConfig)` factory, with [BackendConfig.useDeviceProfile] (the default)
     * the settings of [backendConfig] left on automatic are first filled from Kggml's measured profile for this
     * device, when one exists; explicit settings always win, and `useDeviceProfile = false` loads [backendConfig] as
     * given. [backendConfig][InferenceEngine.backendConfig] then reports the configuration actually loaded.
     *
     * If loading fails, the previously loaded configuration is restored and the original error is rethrown.
     *
     * @return the new [activeBackend].
     * @throws IllegalStateException if the engine is closed.
     * @throws IllegalArgumentException if [WhisperEngineOptions.alignmentHeads] is set and
     *   `backendConfig.useFlashAttention` is `true` (DTW needs flash attention off).
     */
    @IgnorableReturnValue
    public suspend fun reinitialize(backendConfig: BackendConfig): ComputeBackend = executor.execute {
        val requested = deviceProfile(checkDtw(backendConfig, options))
        val previous = state.load().config
        freeModel()
        try {
            loadModel(requested)
        } catch (failure: Throwable) {
            try {
                loadModel(previous)
            } catch (restoreFailure: Throwable) {
                failure.addSuppressed(restoreFailure)
            }
            throw failure
        }
        activeBackend
    }

    /**
     * Requests the native abort of the transcription currently executing, if any; it then fails with
     * [InferenceCancelledException] (a [transcribeStream] decode ends its stream with a terminal
     * [TranscriptionEvent.Error]). Safe from any thread. Queued calls are not affected.
     *
     * @return `true` if a running transcription was signalled.
     */
    @IgnorableReturnValue
    public fun abortActiveTranscription(): Boolean = abortGate.fire { bridges.get().requestAbort(it) }

    /**
     * Closes the engine: aborts a running transcription, rejects queued and future calls with
     * [IllegalStateException], ends running [transcribeStream] collections with a terminal
     * [TranscriptionEvent.Error] ([InferenceCancelledException]), frees their native states and then the native
     * context on the engine's thread, and stops that thread. Idempotent and safe from any thread.
     */
    override fun close() {
        if (!closed.compareAndSet(expectedValue = false, newValue = true)) return
        abortActiveTranscription()
        streamSlots.load().forEach { it.onEngineClosed() } // wake idle streams so they end promptly
        executor.close(release = ::freeModel)
    }

    /**
     * [close]s the engine and suspends until its native memory has been freed on the engine thread (after a running
     * call has been aborted and left native code). Idempotent; cancelling the caller stops the wait, not the release.
     * See [InferenceEngine.closeAndAwait].
     */
    override suspend fun closeAndAwait() {
        close()
        executor.awaitReleased()
    }

    // ------------------------------------------------------------------------------------------------------
    // Executor-thread internals
    // ------------------------------------------------------------------------------------------------------

    internal suspend fun start() {
        try {
            executor.execute { loadModel(state.load().config) }
        } catch (failure: Throwable) {
            close()
            throw failure
        }
    }

    private fun loadModel(requested: BackendConfig) {
        check(handle == 0L) { "a model is already loaded" }
        // DTW needs flash attention off (#303): a device profile's `true` gives way, the caller's was rejected before.
        val dtw = options.alignmentHeads != WhisperAlignmentHeads.NONE
        val config = if (dtw && requested.useFlashAttention == true) requested.copy(useFlashAttention = false) else requested
        val bridge = bridges.get()
        val available = availableBackends(bridge)
        val candidates = if (config.backend == ComputeBackend.AUTO) autoPolicy.autoCandidates(available) else available
        var backend = ComputeBackend.resolve(config.backend, candidates, options.allowBackendFallback)
        val fallback = BackendFallbackTracker(config.backend, diagnostics)
        fallback.resolved(backend, available, if (config.backend == ComputeBackend.AUTO) autoPolicy.autoReason else null)
        while (true) {
            val result = bridge.initFromFile(
                modelPath = modelPath,
                backendKind = WhisperBackendKind.of(backend),
                gpuDevice = options.gpuDevice,
                flashAttention = config.resolveFlashAttention(engineDefault = !dtw),
                alignmentHeads = options.alignmentHeads.ordinal,
            )
            if (result.status == WhisperStatus.OK) {
                adopt(bridge, result.handle, config, backend, fallback)
                return
            }
            val next = backend.fallback
            if (result.status != WhisperStatus.BACKEND_UNAVAILABLE || !options.allowBackendFallback || next == null) {
                throw bridge.nativeError(result.status, "kggml_whisper_init_from_file", backend)
            }
            fallback.failed(backend, bridge::lastError) // the thread-local message of the failed init
            backend = next
        }
    }

    private fun adopt(
        bridge: NativeWhisperBridge,
        newHandle: Long,
        config: BackendConfig,
        requested: ComputeBackend,
        fallback: BackendFallbackTracker,
    ) {
        try {
            val effective = bridge.effectiveBackend(newHandle)
            bridge.check(effective.status, "kggml_whisper_get_backend", requested)
            val gpu = bridge.usesGpu(newHandle)
            bridge.check(gpu.status, "kggml_whisper_uses_gpu", requested)
            val backend = WhisperBackendKind.toComputeBackend(effective.value) ?: requested
            val multilingual = bridge.isMultilingual(newHandle)
            bridge.check(multilingual.status, "kggml_whisper_is_multilingual", requested)
            val languageCount = bridge.langCount(newHandle)
            bridge.check(languageCount.status, "kggml_whisper_lang_count", requested)
            languages.store(
                ModelLanguages(languageCount.value.coerceIn(1, WhisperLanguages.CODES.size), multilingual.value != 0),
            )
            val audioContext = bridge.audioContextSize(newHandle)
            bridge.check(audioContext.status, "kggml_whisper_n_audio_ctx", requested)
            modelAudioContext.store(audioContext.value)
            if (requested == ComputeBackend.NPU_COREML && backend != requested) {
                fallback.note("the Core ML encoder (${coreMlEncoderOf(modelPath)}) could not be loaded")
            }
            handle = newHandle
            state.store(
                LoadState(
                    config = config,
                    backend = backend,
                    usesGpu = gpu.value != 0,
                    fallbackReason = fallback.finish(backend),
                    deviceName = BackendFallbackTracker.activeDeviceName(backend, options.gpuDevice, diagnostics),
                ),
            )
        } catch (failure: Throwable) {
            bridge.free(newHandle)
            throw failure
        }
    }

    private fun freeModel() {
        val current = handle
        if (current == 0L) return
        handle = 0L
        // Nothing runs on the GPU any more: a failed reload must not leave the old backend reported (#387). The
        // configuration stays, as the one a later reinitialize restores.
        state.store(LoadState(state.load().config, ComputeBackend.CPU_ONLY, usesGpu = false, loaded = false))
        val bridge = bridges.get()
        // States first (they belong to the context). A stream whose state is released here re-creates it lazily on
        // the next model (reinitialize) or ends with an error (close).
        streamSlots.load().forEach { it.release(bridge) }
        bridge.free(current)
    }

    private inline fun convert(
        frames: Int,
        sampleRate: Int,
        call: (NativeWhisperBridge, FloatArray) -> RawIntResult,
    ): Pair<FloatArray, Int> {
        val bridge = bridges.get()
        val length = bridge.resampledLength(frames, sampleRate)
        if (length < 0 || length > Int.MAX_VALUE) {
            throw InvalidInputException("Cannot resample $frames frames at $sampleRate Hz to $SAMPLE_RATE Hz")
        }
        val out = FloatArray(length.toInt())
        val result = call(bridge, out)
        bridge.check(result.status, "kggml_whisper_pcm_to_whisper")
        return out to result.value.coerceIn(0, out.size)
    }

    private suspend fun runTranscription(
        pcm: FloatArray,
        count: Int,
        inputFrames: Int,
        inputRate: Int,
        options: TranscriptionOptions,
    ): TranscriptionResult {
        val current = loadedHandle()
        val bridge = bridges.get()
        val config = state.load().config

        val params = options.toRaw(config, count, modelAudioContext.load())
        val status = abortable(bridge, current) { bridge.transcribe(current, pcm, count, params) }
        throwOnFailure(bridge, status, "kggml_whisper_transcribe")

        val countResult = bridge.segmentCount(current)
        bridge.check(countResult.status, "kggml_whisper_segment_count")
        val timestamps = options.timestamps
        val segments = (0 until countResult.value.coerceAtLeast(0)).map { index ->
            val raw = bridge.segment(current, index)
            bridge.check(raw.status, "kggml_whisper_get_segment")
            val start = raw.startMs.coerceAtLeast(0)
            val end = raw.endMs.coerceAtLeast(start)
            val timing = if (timestamps == null || (!timestamps.words && !timestamps.tokens)) {
                SegmentTiming.NONE
            } else {
                val data = bridge.segmentTokenData(current, index)
                bridge.check(data.status, "kggml_whisper_get_segment_token_data")
                SegmentTiming.of(data.textTokens(), start, end, timestamps)
            }
            WhisperSegment(
                index = index,
                text = raw.text.decodeToString(),
                startMs = start,
                endMs = end,
                noSpeechProbability = raw.noSpeechProbability,
                words = timing.words,
                tokens = timing.tokens,
            )
        }
        val language = bridge.resultLanguage(current)
        bridge.check(language.status, "kggml_whisper_result_language")
        return TranscriptionResult(
            segments = segments,
            audioDurationMs = inputFrames.toLong() * 1000L / inputRate,
            backend = activeBackend,
            language = WhisperLanguages.CODES.getOrNull(language.id),
            languageProbability = language.probability.takeIf { language.id >= 0 && it >= 0f },
        )
    }

    private suspend fun runDetection(pcm: FloatArray, count: Int): LanguageDetection {
        val current = loadedHandle()
        val bridge = bridges.get()
        val threads = state.load().config.cpuThreads.let { if (it == BackendConfig.AUTO_THREADS) 0 else it }
        val capacity = languages.load().count
        val result = abortable(bridge, current) { bridge.detectLanguage(current, pcm, count, threads, capacity) }
        throwOnFailure(bridge, result.status, "kggml_whisper_detect_language")
        return languageDetection(result.probabilities)
    }

    /**
     * [options] with its language normalized and checked against the loaded model (before anything is queued). An
     * English-only model also rejects [TranscriptionOptions.translate]: whisper.cpp only emits the translate task token
     * for multilingual models, so it would silently return an English transcript instead (#400).
     */
    private fun withCheckedLanguage(options: TranscriptionOptions): TranscriptionOptions {
        val loaded = languages.load()
        if (options.translate && !loaded.multilingual) {
            throw InvalidInputException(
                "cannot translate: the model ($modelPath) is English-only; translation needs a multilingual model",
            )
        }
        val normalized = WhisperLanguages.normalize(options.language, loaded.count)
        return if (normalized == options.language) options else options.copy(language = normalized)
    }

    private fun checkDetectable(size: Int, sampleRate: Int, channels: Int): Int {
        check(!isClosed) { "WhisperEngine is closed" }
        if (!languages.load().multilingual) {
            throw InvalidInputException("cannot detect a language: the model ($modelPath) is English-only")
        }
        val frames = validateShape(size, sampleRate, channels)
        if (frames == 0) throw InvalidInputException("no samples to detect a language from")
        return frames
    }

    private fun loadedHandle(): Long {
        val current = handle
        check(current != 0L) { "WhisperEngine has no model loaded (a previous reinitialize failed)" }
        return current
    }

    /**
     * Runs the blocking native [call] on context [current] with the native abort wired to the calling coroutine's
     * job: cancelling it (or [abortActiveTranscription] / [close]) makes whisper.cpp stop at its next abort poll.
     */
    private suspend inline fun <T> abortable(bridge: NativeWhisperBridge, current: Long, call: () -> T): T {
        val job = currentCoroutineContext().job
        bridge.clearAbort(current)
        abortGate.arm(current)
        // close() sets the flag before it fires the gate: a close() that fired while the gate was not armed yet (or
        // whose request clearAbort just erased) is seen here, so the call is cancelled rather than run (#387).
        if (isClosed) bridge.requestAbort(current)
        // onCancelling = true: the handler must run while this thread is still blocked in native code (a plain
        // completion handler would only run after the job completes, i.e. after whisper finished).
        @OptIn(InternalCoroutinesApi::class)
        val registration = job.invokeOnCompletion(onCancelling = true, invokeImmediately = true) { cause ->
            if (cause != null) abortActiveTranscription()
        }
        try {
            return call()
        } finally {
            registration.dispose()
            abortGate.disarm()
        }
    }

    /** Maps a non-OK transcription [status] to the right exception. Must run right after the native call. */
    private suspend fun throwOnFailure(bridge: NativeWhisperBridge, status: Int, operation: String) {
        if (status == WhisperStatus.OK) return
        val error = bridge.nativeError(status, operation, activeBackend)
        if (status == WhisperStatus.CANCELLED) {
            currentCoroutineContext().ensureActive() // caller cancelled -> CancellationException
            if (isClosed) throw InferenceCancelledException("WhisperEngine was closed during transcription", error)
        }
        throw error
    }

    // ------------------------------------------------------------------------------------------------------
    // Streaming support (used by WhisperStream; every native call runs on the executor)
    // ------------------------------------------------------------------------------------------------------

    /**
     * Registers a new stream and allocates its native `whisper_state`.
     *
     * @throws IllegalStateException if the engine is closed.
     */
    internal suspend fun openStream(onEngineClosed: () -> Unit): StreamSlot {
        // Set on the engine thread once the slot is registered: when the caller is cancelled while the block runs,
        // execute() completes the block and then throws, dropping the slot it returned; it is closed here (#387).
        val opened = AtomicReference<StreamSlot?>(null)
        try {
            return executor.execute {
                val current = loadedHandle()
                val bridge = bridges.get()
                val max = bridge.maxPromptTokens(current)
                bridge.check(max.status, "kggml_whisper_max_prompt_tokens")
                val slot = StreamSlot(max.value.coerceAtLeast(0), onEngineClosed)
                register(slot)
                try {
                    val _ = slot.ensureState(bridge, current) // created now so a failure surfaces at stream start
                } catch (failure: Throwable) {
                    unregister(slot)
                    slot.release(bridge)
                    throw failure
                }
                opened.store(slot)
                slot
            }
        } catch (e: CancellationException) {
            opened.load()?.let { withContext(NonCancellable) { closeStream(it) } }
            throw e
        }
    }

    /**
     * Decodes `pcm[0 until count]` on the stream's own `whisper_state`, conditioned on `prompt[0 until promptCount]`.
     * Segments are read through `new_segment_callback` as whisper.cpp finalizes them. Timestamps are relative to
     * `pcm[0]`.
     */
    internal suspend fun decodeStream(
        slot: StreamSlot,
        pcm: FloatArray,
        count: Int,
        options: TranscriptionOptions,
        prompt: IntArray,
        promptCount: Int,
    ): StreamedDecode = executor.execute {
        val current = loadedHandle()
        val bridge = bridges.get()
        val stateHandle = slot.ensureState(bridge, current)
        val params = options.toRaw(state.load().config, count, modelAudioContext.load()).copy(noContext = true)
        val segments = ArrayList<StreamedSegment>()
        var listenerFailure: Throwable? = null
        val listener = WhisperSegmentListener { first, n ->
            try {
                for (i in maxOf(first, segments.size) until first + n) {
                    segments += readStreamSegment(bridge, stateHandle, i, options.timestamps)
                }
                WhisperStatus.OK
            } catch (t: Throwable) {
                listenerFailure = t // rethrown below; never unwinds through native frames
                WhisperStatus.NATIVE_FAILURE
            }
        }
        val status = abortable(bridge, current) {
            bridge.transcribeWithState(current, stateHandle, pcm, count, params, prompt, promptCount, listener)
        }
        if (status != WhisperStatus.CANCELLED) listenerFailure?.let { throw it }
        throwOnFailure(bridge, status, "kggml_whisper_transcribe_with_state")
        // Defensive: pick up any finalized segment whisper.cpp did not announce through the callback.
        val total = bridge.stateSegmentCount(stateHandle)
        bridge.check(total.status, "kggml_whisper_state_segment_count")
        for (i in segments.size until total.value) segments += readStreamSegment(bridge, stateHandle, i, options.timestamps)
        val language = bridge.stateResultLanguage(stateHandle)
        bridge.check(language.status, "kggml_whisper_state_result_language")
        StreamedDecode(segments, WhisperLanguages.CODES.getOrNull(language.id))
    }

    /**
     * Unregisters [slot] and frees its native state on the engine thread. If the engine is already closed, its
     * pending release step frees every still-registered state instead (so this never races a running decode).
     */
    internal suspend fun closeStream(slot: StreamSlot) {
        try {
            executor.execute {
                unregister(slot)
                slot.release(bridges.get())
            }
        } catch (_: IllegalStateException) {
            // Executor closed: freeModel() (scheduled by close()) releases the state.
        }
    }

    private fun readStreamSegment(
        bridge: NativeWhisperBridge,
        stateHandle: Long,
        index: Int,
        timestamps: TimestampOptions?,
    ): StreamedSegment {
        val raw = bridge.stateSegment(stateHandle, index)
        bridge.check(raw.status, "kggml_whisper_state_get_segment")
        val tokens = bridge.stateSegmentTokens(stateHandle, index)
        bridge.check(tokens.status, "kggml_whisper_state_get_segment_tokens")
        val start = raw.startMs.coerceAtLeast(0)
        val end = raw.endMs.coerceAtLeast(start)
        val words = if (timestamps?.words == true) {
            // Streams carry words only (#303): no WhisperToken list on CommittedSegment.
            val data = bridge.stateSegmentTokenData(stateHandle, index)
            bridge.check(data.status, "kggml_whisper_state_get_segment_token_data")
            WordAssembler.assemble(data.textTokens(), start, end)
        } else {
            emptyList()
        }
        return StreamedSegment(raw.text.decodeToString(), start, end, tokens.tokens, words)
    }

    private fun register(slot: StreamSlot) {
        while (true) {
            val current = streamSlots.load()
            if (streamSlots.compareAndSet(current, current + slot)) return
        }
    }

    private fun unregister(slot: StreamSlot) {
        while (true) {
            val current = streamSlots.load()
            if (streamSlots.compareAndSet(current, current - slot)) return
        }
    }

    /** Constants and factory functions of [WhisperEngine]. */
    public companion object {
        /** The sample rate whisper.cpp consumes (Hz). */
        public const val SAMPLE_RATE: Int = 16_000

        /** Smallest accepted input sample rate (Hz). */
        public const val MIN_SAMPLE_RATE: Int = 1_000

        /** Largest accepted input sample rate (Hz). */
        public const val MAX_SAMPLE_RATE: Int = 384_000

        /** Largest accepted interleaved channel count. */
        public const val MAX_CHANNELS: Int = 8

        private val nextInstanceId = AtomicInt(0)

        /** Version and capability information of the loaded native whisper library. */
        public fun nativeInfo(): WhisperNativeInfo = nativeInfo(WhisperBridgeHolder.platform.get())

        internal fun nativeInfo(bridge: NativeWhisperBridge): WhisperNativeInfo = WhisperNativeInfo(
            moduleVersion = bridge.moduleVersion(),
            whisperCppVersion = bridge.upstreamVersion(),
            whisperCppCommit = bridge.upstreamCommit(),
            systemInfo = bridge.systemInfo(),
            hasCoreMl = bridge.hasCoreMl(),
        )

        /**
         * Rejects an explicit `useFlashAttention = true` together with DTW alignment heads (#303); returns [config].
         */
        internal fun checkDtw(config: BackendConfig, options: WhisperEngineOptions): BackendConfig {
            require(options.alignmentHeads == WhisperAlignmentHeads.NONE || config.useFlashAttention != true) {
                "WhisperEngineOptions.alignmentHeads (${options.alignmentHeads}) needs flash attention off: " +
                    "leave BackendConfig.useFlashAttention null or set it to false"
            }
            return config
        }

        /** [config] with this device's whisper profile applied ([DeviceProfiles.apply]). */
        internal fun applyDeviceProfile(config: BackendConfig): BackendConfig =
            DeviceProfiles.apply(DeviceProfiles.WHISPER, config)

        internal suspend fun open(
            modelPath: String,
            backendConfig: BackendConfig,
            options: WhisperEngineOptions,
            bridges: WhisperBridgeHolder,
            availableBackends: (NativeWhisperBridge) -> Set<ComputeBackend>,
            dispatcherFactory: SerialDispatcherFactory,
            autoPolicy: WhisperAutoPolicy = WhisperAutoPolicy.BEST_AVAILABLE,
            diagnostics: BackendDiagnostics = BackendDiagnostics.Runtime,
            deviceProfile: (BackendConfig) -> BackendConfig = ::applyDeviceProfile,
        ): WhisperEngine {
            require(modelPath.isNotEmpty()) { "modelPath must not be empty" }
            val engine = WhisperEngine(
                modelPath,
                backendConfig,
                options,
                bridges,
                availableBackends,
                dispatcherFactory,
                autoPolicy,
                diagnostics,
                deviceProfile,
            )
            engine.start()
            return engine
        }

        /** `<model>-encoder.mlmodelc`, the Core ML encoder whisper.cpp looks for next to [modelPath]. */
        internal fun coreMlEncoderOf(modelPath: String): String =
            modelPath.substringAfterLast('/').substringBeforeLast(".bin") + "-encoder.mlmodelc"

        internal fun validateFormat(sampleRate: Int, channels: Int) {
            if (channels !in 1..MAX_CHANNELS) {
                throw InvalidInputException("channels must be in 1..$MAX_CHANNELS, was $channels")
            }
            if (sampleRate !in MIN_SAMPLE_RATE..MAX_SAMPLE_RATE) {
                throw InvalidInputException("sampleRate must be in $MIN_SAMPLE_RATE..$MAX_SAMPLE_RATE, was $sampleRate")
            }
        }

        private fun validateShape(size: Int, sampleRate: Int, channels: Int): Int {
            validateFormat(sampleRate, channels)
            if (size % channels != 0) {
                throw InvalidInputException("sample count $size is not a multiple of channels ($channels)")
            }
            return size / channels
        }

        /** `kggml_whisper_transcribe_params` of a decode of [samples] 16 kHz samples on a model of [modelFrames]. */
        private fun TranscriptionOptions.toRaw(config: BackendConfig, samples: Int, modelFrames: Int) = RawTranscribeParams(
            language = language,
            initialPrompt = initialPrompt,
            threads = if (config.cpuThreads == BackendConfig.AUTO_THREADS) 0 else config.cpuThreads,
            translate = translate,
            noContext = noContext,
            singleSegment = singleSegment,
            noTimestamps = noTimestamps,
            maxTokens = maxTokens,
            temperature = temperature,
            temperatureIncrement = temperatureIncrement,
            decoding = when (decoding) {
                is WhisperDecoding.Greedy -> RawDecoding.GREEDY
                is WhisperDecoding.BeamSearch -> RawDecoding.BEAM_SEARCH
            },
            bestOf = when (val d = decoding) {
                is WhisperDecoding.Greedy -> d.bestOf
                is WhisperDecoding.BeamSearch -> d.bestOf
            },
            beamSize = (decoding as? WhisperDecoding.BeamSearch)?.beamSize ?: WhisperDecoding.DEFAULT_BEAM_SIZE,
            noSpeechThreshold = noSpeechThreshold,
            entropyThreshold = entropyThreshold,
            logProbThreshold = logProbThreshold,
            suppressBlank = suppressBlank,
            suppressNonSpeechTokens = suppressNonSpeechTokens,
            tokenTimestamps = timestamps != null,
            timestampTokenThreshold = timestamps?.timestampTokenThreshold ?: DEFAULT_TIMESTAMP_THRESHOLD,
            timestampTokenSumThreshold = timestamps?.timestampTokenSumThreshold ?: DEFAULT_TIMESTAMP_THRESHOLD,
            maxSegmentChars = timestamps?.maxSegmentChars ?: 0,
            splitOnWord = timestamps?.splitOnWord ?: true,
            audioContext = encoderWindow.audioContextFor(samples, modelFrames),
        )

        /** Encoder frames of every released Whisper model (30 s), until a model reports its own. */
        private const val FULL_WINDOW_FRAMES = 1_500

        /** `kggml_whisper_transcribe_default_params()`'s `thold_pt` / `thold_ptsum`. */
        private const val DEFAULT_TIMESTAMP_THRESHOLD = 0.01f
    }
}

/**
 * Version and capability information of the native whisper library.
 *
 * @property moduleVersion Kggml whisper module version (`VERSION_NAME` of the build without a `-SNAPSHOT` suffix: for a release,
 *   the Maven artifact version).
 * @property whisperCppVersion pinned upstream whisper.cpp release, e.g. `"1.9.6"`.
 * @property whisperCppCommit full upstream whisper.cpp commit SHA (see `NOTICE`).
 * @property systemInfo `whisper_print_system_info()` (CPU features of this build).
 * @property hasCoreMl `true` if the Core ML encoder is compiled in (iOS builds).
 */
public data class WhisperNativeInfo(
    val moduleVersion: String,
    val whisperCppVersion: String,
    val whisperCppCommit: String,
    val systemInfo: String,
    val hasCoreMl: Boolean,
)

/**
 * The native `whisper_state` of one [WhisperEngine.transcribeStream] collection.
 *
 * [ensureState] and [release] run on the engine thread only; the handle is swapped atomically so that a state is
 * freed exactly once whichever of the stream's own cleanup or the engine's [WhisperEngine.close] /
 * [WhisperEngine.reinitialize] gets to it first.
 *
 * @property maxPromptTokens the model's prompt-token budget (`kggml_whisper_max_prompt_tokens`).
 */
internal class StreamSlot(val maxPromptTokens: Int, private val engineClosed: () -> Unit) {
    private val stateHandle = AtomicLong(0L)

    /** `true` while a native state is allocated. */
    val hasState: Boolean get() = stateHandle.load() != 0L

    /** Returns the state, creating it on context [context] if there is none (first use or after reinitialize). */
    fun ensureState(bridge: NativeWhisperBridge, context: Long): Long {
        stateHandle.load().let { if (it != 0L) return it }
        val created = bridge.stateCreate(context)
        bridge.check(created.status, "kggml_whisper_state_create")
        stateHandle.store(created.handle)
        return created.handle
    }

    /** Frees the native state, if any. Idempotent. */
    fun release(bridge: NativeWhisperBridge) {
        val h = stateHandle.exchange(0L)
        if (h != 0L) bridge.stateFree(h)
    }

    fun onEngineClosed() = engineClosed()
}

/** The segments of one streaming decode and the code of the language it decoded with (`null` if unknown). */
internal class StreamedDecode(val segments: List<StreamedSegment>, val language: String?)

/**
 * A [LanguageDetection] from one probability per language id (renormalized natively over the model's languages):
 * sorted by descending probability, ties by id.
 */
internal fun languageDetection(probabilities: FloatArray): LanguageDetection {
    if (probabilities.isEmpty()) throw NativeFailureException(message = "language detection returned no probabilities")
    val sorted = probabilities.indices
        .filter { it < WhisperLanguages.CODES.size }
        .sortedWith(compareByDescending<Int> { probabilities[it] }.thenBy { it })
        .map { LanguageProbability(WhisperLanguages.CODES[it], WhisperLanguages.NAMES[it], probabilities[it].coerceIn(0f, 1f)) }
    return LanguageDetection(sorted.first().language, sorted.first().probability, sorted)
}

/**
 * One segment of a streaming decode; times (also of [words]) in ms relative to the decoded buffer. [tokens] are the
 * text token ids carried forward as prompt.
 */
internal class StreamedSegment(
    val text: String,
    val startMs: Long,
    val endMs: Long,
    val tokens: IntArray,
    val words: List<TranscriptionWord> = emptyList(),
)

/** The [WhisperSegment.words] and [WhisperSegment.tokens] of one segment (#303). */
internal class SegmentTiming(val words: List<TranscriptionWord>, val tokens: List<WhisperToken>) {
    companion object {
        val NONE = SegmentTiming(emptyList(), emptyList())

        /** Words and tokens of a segment spanning [startMs]..[endMs] from its text [tokens], as [options] asks for them. */
        fun of(tokens: List<TimedToken>, startMs: Long, endMs: Long, options: TimestampOptions): SegmentTiming {
            val words = if (options.words) WordAssembler.assemble(tokens, startMs, endMs) else emptyList()
            val text = if (options.tokens) {
                var previousEnd = startMs
                tokens.map { token ->
                    val (start, end) = WordAssembler.tokenSpan(token, startMs, endMs, previousEnd)
                    previousEnd = end
                    WhisperToken(
                        id = token.id,
                        text = token.bytes.decodeToString(),
                        startMs = start,
                        endMs = end,
                        probability = token.probability,
                        logProbability = token.logProbability,
                    )
                }
            } else {
                emptyList()
            }
            return SegmentTiming(words, text)
        }
    }
}
