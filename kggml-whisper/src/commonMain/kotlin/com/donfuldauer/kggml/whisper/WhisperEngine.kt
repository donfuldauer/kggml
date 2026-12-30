package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.AbortGate
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceEngine
import com.donfuldauer.kggml.core.InferenceTimings
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelSource
import com.donfuldauer.kggml.core.NativeFailureException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.SerialExecutor
import com.donfuldauer.kggml.core.SpeechOptions
import com.donfuldauer.kggml.core.SpeechResult
import com.donfuldauer.kggml.core.SpeechStreamOptions
import com.donfuldauer.kggml.core.SpeechToTextEngine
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
import kotlin.time.TimeMark
import kotlin.time.TimeSource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.InternalCoroutinesApi
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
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
 *   does not fit the model, or if `modelPath` contains a NUL character (U+0000), before any native code is called.
 * With [WhisperEngineOptions.vadModelPath] the Silero VAD model is loaded too, on the CPU, right after the Whisper
 * model.
 *
 * @throws com.donfuldauer.kggml.core.ModelLoadException if the file (or [WhisperEngineOptions.vadModelPath]) is missing
 *   or not a whisper (Silero VAD) model.
 * @throws com.donfuldauer.kggml.core.BackendUnavailableException if the backend is unavailable and
 *   [WhisperEngineOptions.allowBackendFallback] is `false`.
 * @throws com.donfuldauer.kggml.core.NativeFailureException if the native libraries cannot be loaded.
 */
public suspend fun WhisperEngine(
    modelPath: String,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    options: WhisperEngineOptions = WhisperEngineOptions(),
): WhisperEngine {
    val config = WhisperEngine.checkDtw(backendConfig, options)
    WhisperEngine.checkModelPath(modelPath)
    return WhisperEngine(ModelSource.Path(modelPath), config, options)
}

/**
 * [WhisperEngine] factory for a model that is not a file of its own: a part of an open file
 * ([ModelSource.FileDescriptor], e.g. an uncompressed Android asset or a document of the Storage Access Framework) or an
 * array ([ModelSource.Bytes]). Otherwise identical to the factory with a path.
 *
 * whisper.cpp reads the weights into its own memory in any case, so loading from a descriptor needs no more memory than
 * loading from a path.
 *
 * **Lifetime.** A file descriptor may be closed once this function has returned: the engine keeps a duplicate until it
 * is closed, because [WhisperEngine.reinitialize] (and with it the iOS background fallback) loads the model again. For
 * the same reason it keeps a [ModelSource.Bytes] array, which must not be modified while the engine is open.
 *
 * **Core ML.** The encoder of [ComputeBackend.NPU_COREML] is looked up next to the model's path, so with a source that
 * has none the encoder runs on Metal ([WhisperEngine.backendFallbackReason] says so).
 *
 * Experimental (#418).
 *
 * @param source where to read the whisper ggml model.
 * @param backendConfig compute backend settings.
 * @param options Whisper-specific construction options; [WhisperEngineOptions.vadModelPath] is still a path.
 * @throws IllegalArgumentException if [WhisperEngineOptions.alignmentHeads] is set and `useFlashAttention` is `true`.
 * @throws com.donfuldauer.kggml.core.InvalidInputException if [source] is a file descriptor on Windows, or
 *   [WhisperEngineOptions.alignmentHeads] names a preset that does not fit the model.
 * @throws com.donfuldauer.kggml.core.ModelLoadException if the source cannot be read, is truncated or is not a whisper
 *   model, or [WhisperEngineOptions.vadModelPath] is missing or not a Silero VAD model.
 * @throws com.donfuldauer.kggml.core.BackendUnavailableException if the backend is unavailable and
 *   [WhisperEngineOptions.allowBackendFallback] is `false`.
 * @throws com.donfuldauer.kggml.core.NativeFailureException if the native libraries cannot be loaded.
 */
@ExperimentalKggmlApi
public suspend fun WhisperEngine(
    source: ModelSource,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    options: WhisperEngineOptions = WhisperEngineOptions(),
): WhisperEngine = WhisperEngine.open(
    modelPath = (source as? ModelSource.Path)?.path.orEmpty(),
    backendConfig = WhisperEngine.applyDeviceProfile(WhisperEngine.checkDtw(backendConfig, options)),
    options = options,
    bridges = WhisperBridgeHolder.platform,
    availableBackends = ::platformAvailableBackends,
    dispatcherFactory = SerialDispatcherFactory.Default,
    autoPolicy = platformWhisperAutoPolicy(),
    diagnostics = BackendDiagnostics.Runtime,
    source = source,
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
 * rates / channel counts and `ShortArray` input are converted natively (one output buffer).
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
    /** Path of the loaded whisper ggml model (`.bin`); empty when it was loaded from another [ModelSource] than a path. */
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
    /** The clock of [loadMs] and of every call's [InferenceTimings] (#413). */
    private val timeSource: TimeSource = TimeSource.Monotonic,
    source: ModelSource,
) : InferenceEngine {

    /**
     * Where [loadModel] reads the model from, also after a [reinitialize] (#418): [adoptSource] replaces a caller's
     * descriptor with a duplicate, [freeNative] drops it. Only read or written on [executor]'s thread.
     */
    private var source: ModelSource? = source

    /** The duplicate [adoptSource] made, or `-1`. Only read or written on [executor]'s thread. */
    private var ownedFd = -1

    /** Names the model in error messages. */
    private val modelLabel: String = modelPath.ifEmpty { source.toString() }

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

    /** [loadMs]: written on the engine thread by every successful model load. */
    private val loadTime = AtomicReference(0.0)

    /** Native context handle. Only read or written on [executor]'s thread; `0` when no model is loaded. */
    private var handle: Long = 0L

    /**
     * Native Silero VAD handle of [WhisperEngineOptions.vadModelPath] (#302), for [detectSpeech] and
     * [TranscriptionOptions.vad]. Only read or written on [executor]'s thread; `0` when none is loaded.
     */
    private var vadHandle: Long = 0L

    /** How [abortActiveTranscription] aborts the handle [abortGate] is armed with: a context's or a VAD's abort. */
    private val abortAction = AtomicReference<(NativeWhisperBridge, Long) -> Unit>(CONTEXT_ABORT)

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
     * How long the last successful model load took, in milliseconds (the factory's, or the last [reinitialize]'s, with
     * any backend fallback), measured on the engine thread. Readable from any thread.
     *
     * Experimental (#413): timing statistics may change.
     */
    @ExperimentalKggmlApi
    public val loadMs: Double get() = loadTime.load()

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
     * `true` if the engine was created with [WhisperEngineOptions.vadModelPath]: [detectSpeech], [TranscriptionOptions.vad]
     * and [com.donfuldauer.kggml.whisper.streaming.VadDetector.Silero] can be used.
     *
     * Experimental: VAD options and results may change (#302).
     */
    @ExperimentalKggmlApi
    public val hasVadModel: Boolean
        get() = options.vadModelPath != null

    /**
     * Transcribes interleaved float PCM in `[-1, 1]`.
     *
     * 16 kHz mono input is passed to whisper.cpp zero-copy; any other [sampleRate] / [channels] is downmixed and
     * resampled natively first. Input shorter than 1000 ms is zero-padded to 1000 ms (empty input yields silence).
     *
     * The result arrives once the whole input is decoded. For long audio (a podcast, a meeting), the overload with an
     * `onEvent` callback and [transcribeEvents] decode the same way and also report progress and every segment as soon
     * as it is final; their segments equal this call's.
     *
     * @param samples interleaved samples; `samples.size` must be a multiple of [channels].
     * @param sampleRate input sample rate in Hz, `1000..384000`.
     * @param channels interleaved channel count, `1..8`.
     * @throws IllegalArgumentException if [TranscriptionOptions.vad] is set on an engine without
     *   [WhisperEngineOptions.vadModelPath] ([hasVadModel] `false`).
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
        return transcribeChecked(checkedInput(PcmSamples.F32(samples), sampleRate, channels, options), sink = null)
    }

    /**
     * Transcribes interleaved signed 16-bit PCM (normalized as `sample / 32768`). The array is
     * converted natively, without a copy in Kotlin; see the `FloatArray` overload for the remaining semantics.
     */
    public suspend fun transcribe(
        samples: ShortArray,
        sampleRate: Int = SAMPLE_RATE,
        channels: Int = 1,
        options: TranscriptionOptions = TranscriptionOptions.DEFAULT,
    ): TranscriptionResult {
        return transcribeChecked(checkedInput(PcmSamples.S16(samples), sampleRate, channels, options), sink = null)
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
        return executor.execute { runDetection { PcmSamples.F32(samples).toWhisperPcm(it, frames, sampleRate, channels) } }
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
        return executor.execute { runDetection { PcmSamples.S16(samples).toWhisperPcm(it, frames, sampleRate, channels) } }
    }

    /**
     * The regions of [samples] that hold speech, detected with the Silero VAD of [WhisperEngineOptions.vadModelPath],
     * without transcribing anything: for trimming, chaptering or "skip silence" playback. Audio is resampled and
     * downmixed natively like for [transcribe] (region times are ms of the input). The detection runs on the engine's
     * thread on the CPU, serialized with transcriptions; cancelling the caller, [abortActiveTranscription] or [close]
     * stop it between blocks of 30.72 s of audio.
     *
     * Experimental: VAD options and results may change (#302).
     *
     * @param samples interleaved samples; `samples.size` must be a multiple of [channels].
     * @param sampleRate input sample rate in Hz, `1000..384000`.
     * @param channels interleaved channel count, `1..8`.
     * @param options segmentation parameters ([SileroVadOptions.overlapMs] is not used here).
     * @throws IllegalArgumentException if the engine has no VAD model ([hasVadModel] `false`).
     * @throws InvalidInputException for malformed audio.
     * @throws IllegalStateException if the engine is closed.
     * @throws InferenceCancelledException if [close] or [abortActiveTranscription] interrupted the call.
     * @throws kotlinx.coroutines.CancellationException if the calling coroutine was cancelled.
     */
    @ExperimentalKggmlApi
    public suspend fun detectSpeech(
        samples: FloatArray,
        sampleRate: Int = SAMPLE_RATE,
        channels: Int = 1,
        options: SileroVadOptions = SileroVadOptions(),
    ): List<SpeechRegion> {
        val frames = checkSpeechDetectable(samples.size, sampleRate, channels)
        return executor.execute {
            runSpeechDetection(frames, sampleRate, options) {
                PcmSamples.F32(samples).toWhisperPcm(it, frames, sampleRate, channels)
            }
        }
    }

    /**
     * [detectSpeech] for interleaved signed 16-bit PCM (normalized as `sample / 32768`). See the `FloatArray` overload.
     * (On the JVM this overload is named `detectSpeechPcm16`.)
     *
     * Experimental: VAD options and results may change (#302).
     */
    @ExperimentalKggmlApi
    @JvmName("detectSpeechPcm16")
    public suspend fun detectSpeech(
        samples: ShortArray,
        sampleRate: Int = SAMPLE_RATE,
        channels: Int = 1,
        options: SileroVadOptions = SileroVadOptions(),
    ): List<SpeechRegion> {
        val frames = checkSpeechDetectable(samples.size, sampleRate, channels)
        return executor.execute {
            runSpeechDetection(frames, sampleRate, options) {
                PcmSamples.S16(samples).toWhisperPcm(it, frames, sampleRate, channels)
            }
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
     * - [TranscriptionEvent.Completed] — after [audioFlow] completed and the last turn was committed; the last event. Its
     *   experimental `timings` (#413) sum the encoder, decoder and engine time of every decode of the stream, partials
     *   included.
     * - [TranscriptionEvent.Error] — a typed [com.donfuldauer.kggml.core.InferenceException] (native failure,
     *   malformed chunk, [abortActiveTranscription], or [close] of the engine, reported as
     *   [InferenceCancelledException]). It is terminal: no event follows it and the flow then **completes
     *   normally** rather than throwing.
     *
     * An `InferenceException` thrown by [audioFlow] itself is reported the same way, as a terminal
     * [TranscriptionEvent.Error]; any other exception it throws propagates to the collector unchanged. Cancelling the
     * collector aborts a running native decode through whisper.cpp's abort callback and frees the stream's
     * `whisper_state` and resampler on the engine thread before the collection finishes.
     *
     * The audio flow is collected on [kotlinx.coroutines.Dispatchers.Default]. If the decoder falls behind by
     * [StreamingOptions.bufferMs], collection of [audioFlow] is suspended (back-pressure) — audio is never dropped.
     *
     * @param sampleRate input sample rate in Hz, `1000..384000`.
     * @param channels interleaved channel count, `1..8`; every chunk's size must be a multiple of it.
     * @throws InvalidInputException immediately for an unsupported [sampleRate] / [channels], a language the model
     *   does not support ([TranscriptionOptions.language]) or [TranscriptionOptions.translate] on an English-only
     *   model, before any audio is collected.
     * @throws IllegalArgumentException immediately if [StreamingOptions.transcription] has a [TranscriptionOptions.vad]
     *   (streams segment turns with [com.donfuldauer.kggml.whisper.streaming.VadConfig.detector]), or if the detector is
     *   [com.donfuldauer.kggml.whisper.streaming.VadDetector.Silero] and the engine has no
     *   [WhisperEngineOptions.vadModelPath].
     * @throws IllegalStateException immediately if the engine is closed.
     */
    public fun transcribeStream(
        audioFlow: Flow<FloatArray>,
        sampleRate: Int = SAMPLE_RATE,
        channels: Int = 1,
        options: StreamingOptions = StreamingOptions.DEFAULT,
    ): Flow<TranscriptionEvent> {
        validateFormat(sampleRate, channels)
        checkStreamVad(options)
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
        checkStreamVad(options)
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
        reload(backendConfig)
        activeBackend
    }

    /**
     * [reinitialize] with the configuration [next] returns, or nothing if it returns `null`. [next] runs on the engine
     * thread after every call already queued, so it sees the model those leave loaded, and no call runs in between.
     */
    internal suspend fun reinitializeWith(next: () -> BackendConfig?) {
        executor.execute {
            val config = next()
            if (config != null) reload(config)
        }
    }

    private fun reload(backendConfig: BackendConfig) {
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
    }

    /**
     * Requests the native abort of the transcription currently executing, if any; it then fails with
     * [InferenceCancelledException] (a [transcribeStream] decode ends its stream with a terminal
     * [TranscriptionEvent.Error]). Safe from any thread. Queued calls are not affected.
     *
     * @return `true` if a running transcription was signalled.
     */
    @IgnorableReturnValue
    public fun abortActiveTranscription(): Boolean = abortGate.fire { abortAction.load()(bridges.get(), it) }

    /**
     * [abortActiveTranscription] for a call that runs the Whisper model only: a Silero VAD call, which always runs on
     * the CPU ([detectSpeech], a stream's speech detection), is left running.
     */
    internal fun abortActiveModelCall() {
        // The action read while the gate fires belongs to the armed call: it is only swapped while disarmed.
        val _ = abortGate.fire { handle ->
            if (abortAction.load() === CONTEXT_ABORT) CONTEXT_ABORT(bridges.get(), handle)
        }
    }

    /**
     * This engine as an engine-neutral [SpeechToTextEngine] (#402), so code written for it runs on Whisper and on the
     * natively streaming engines alike. The view delegates to this engine: [SpeechOptions] map to
     * [TranscriptionOptions] (`language` only; every other option keeps its default), [SpeechStreamOptions] to
     * [StreamingOptions] (`partialIntervalMs` to [StreamingOptions.partialStepMs]; a `vad` to an energy
     * [com.donfuldauer.kggml.whisper.streaming.VadConfig] with its turns split at 30 s at most, `null` to the default
     * gate), and results to [SpeechResult]. Closing the view closes this engine. Use this engine's own members for
     * Whisper-only features (beam search, word timestamps, prompts, [detectLanguage], 16-bit PCM).
     *
     * Experimental: the engine-neutral speech-to-text API is new and may change.
     */
    @ExperimentalKggmlApi
    public fun asSpeechToTextEngine(): SpeechToTextEngine = WhisperSpeechToTextEngine(this)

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
        executor.close(release = ::freeNative)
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
            executor.execute {
                adoptSource()
                // The small VAD model first: if it fails, no Whisper model is left waiting for close()'s release.
                loadVad()
                loadModel(state.load().config)
            }
        } catch (failure: Throwable) {
            close()
            throw failure
        }
    }

    /** Duplicates a [ModelSource.FileDescriptor], which the caller may close once the factory has returned. */
    private fun adoptSource() {
        val given = source as? ModelSource.FileDescriptor ?: return
        val bridge = bridges.get()
        val copy = bridge.dupFd(given.fd)
        bridge.check(copy.status, "kggml_whisper_dup_fd")
        ownedFd = copy.value
        source = ModelSource.FileDescriptor(copy.value, given.offset, given.length)
    }

    /** Loads [WhisperEngineOptions.vadModelPath], if set (#302): CPU only, so it survives [reinitialize]. */
    private fun loadVad() {
        val path = options.vadModelPath ?: return
        val bridge = bridges.get()
        val result = bridge.vadInit(path, threadsOf(state.load().config))
        bridge.check(result.status, "kggml_whisper_vad_init_from_file")
        vadHandle = result.handle
    }

    /** [close]'s release on the engine thread: the model (and every stream's state and VAD), then the VAD model. */
    private fun freeNative() {
        freeModel()
        // Also when no model was loaded (a failed reload): the streams' VADs outlive the model.
        streamSlots.load().forEach { it.release(bridges.get()) }
        val vad = vadHandle
        vadHandle = 0L
        if (vad != 0L) bridges.get().vadFree(vad)
        source = null
        val fd = ownedFd
        ownedFd = -1
        if (fd >= 0) bridges.get().closeFd(fd)
    }

    private fun loadModel(requested: BackendConfig) {
        check(handle == 0L) { "a model is already loaded" }
        val started = timeSource.markNow()
        // DTW needs flash attention off (#303): a device profile's `true` gives way, the caller's was rejected before.
        val dtw = options.alignmentHeads != WhisperAlignmentHeads.NONE
        val config = if (dtw && requested.useFlashAttention == true) requested.copy(useFlashAttention = false) else requested
        val model = checkNotNull(source) { "WhisperEngine is closed" }
        val bridge = bridges.get()
        val available = availableBackends(bridge)
        val candidates = if (config.backend == ComputeBackend.AUTO) autoPolicy.autoCandidates(available) else available
        var backend = ComputeBackend.resolve(config.backend, candidates, options.allowBackendFallback)
        val fallback = BackendFallbackTracker(config.backend, diagnostics)
        fallback.resolved(backend, available, if (config.backend == ComputeBackend.AUTO) autoPolicy.autoReason else null)
        while (true) {
            val result = bridge.initModel(
                source = model,
                backendKind = WhisperBackendKind.of(backend),
                gpuDevice = options.gpuDevice,
                flashAttention = config.resolveFlashAttention(engineDefault = !dtw),
                alignmentHeads = options.alignmentHeads.ordinal,
            )
            if (result.status == WhisperStatus.OK) {
                adopt(bridge, result.handle, config, backend, fallback)
                loadTime.store(started.elapsedMs())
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
                fallback.note(
                    if (modelPath.isEmpty()) {
                        "a Core ML encoder is only looked up next to a model loaded from a path"
                    } else {
                        "the Core ML encoder (${coreMlEncoderOf(modelPath)}) could not be loaded"
                    },
                )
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
        // the next model (reinitialize) or ends with an error (close). Its Silero VAD runs on the CPU, independent of the
        // model: it stays, with its detection state, so a reload never needs the VAD model's file again (#467).
        streamSlots.load().forEach { it.releaseState(bridge) }
        bridge.free(current)
    }

    /**
     * Transcribes [input] (converted to 16 kHz mono first). With a [sink] (#409) every segment is read as whisper.cpp
     * finalizes it and passed to it with the decode's progress, on this thread.
     */
    private suspend fun runTranscription(input: CheckedInput, sink: TranscriptionSink?, started: TimeMark): TranscriptionResult {
        val audioDurationMs = input.audioDurationMs
        val options = input.options
        val current = loadedHandle()
        val bridge = bridges.get()
        val config = state.load().config

        val read = { index: Int -> readSegment(bridge, current, index, audioDurationMs, options.timestamps) }
        val announcer = sink?.let {
            SegmentAnnouncer(it, { index -> Utf8.endsIncomplete(bridge.segment(current, index).text) }, read)
        }
        // Armed from the conversion on: an abort during it stays latched, and the native call ends with it at once.
        val status = abortable(bridge, current) {
            val (pcm, count) = input.samples.toWhisperPcm(bridge, input.frames, input.sampleRate, input.channels)
            val vad = if (options.vad != null) vadHandle else 0L
            val params = options.toRaw(config, count, modelAudioContext.load(), vadHandle = vad)
            if (announcer == null) {
                bridge.transcribe(current, pcm, count, params)
            } else {
                bridge.transcribeWithCallbacks(current, pcm, count, params, announcer)
            }
        }
        if (status != WhisperStatus.CANCELLED) announcer?.failure?.let { throw it }
        throwOnFailure(bridge, status, "kggml_whisper_transcribe")
        val speechRegions = if (options.vad == null) {
            null
        } else {
            val regions = bridge.speechRegions(current)
            bridge.check(regions.status, "kggml_whisper_get_speech_region")
            regions.toSpeechRegions(audioDurationMs)
        }

        val countResult = bridge.segmentCount(current)
        bridge.check(countResult.status, "kggml_whisper_segment_count")
        val announced = announcer?.segments.orEmpty()
        // Segments whisper.cpp did not announce (it may skip the callback of a window with DTW), or a last one that ends
        // inside a character, are read and passed on now.
        val segments = (0 until countResult.value.coerceAtLeast(0)).map { index ->
            announced.getOrNull(index) ?: read(index).also { sink?.onSegment(it) }
        }
        val language = bridge.resultLanguage(current)
        bridge.check(language.status, "kggml_whisper_result_language")
        return TranscriptionResult(
            segments = segments,
            audioDurationMs = audioDurationMs,
            backend = activeBackend,
            language = WhisperLanguages.CODES.getOrNull(language.id),
            languageProbability = language.probability.takeIf { language.id >= 0 && it >= 0f },
            speechRegions = speechRegions,
            timings = speechTimings(bridge.timingsOrNull(current), started.elapsedMs(), audioDurationMs),
        )
    }

    /**
     * [samples] of [sampleRate] Hz and [channels] channels with [options], checked before anything is queued.
     *
     * @throws IllegalStateException if the engine is closed.
     */
    internal fun checkedInput(samples: PcmSamples, sampleRate: Int, channels: Int, options: TranscriptionOptions): CheckedInput {
        check(!isClosed) { "WhisperEngine is closed" }
        checkVadAvailable(options)
        val frames = validateShape(samples.size, sampleRate, channels)
        return CheckedInput(samples, sampleRate, channels, frames, withCheckedLanguage(options))
    }

    /**
     * Transcribes [input] on the engine thread (16 kHz mono float in place, anything else converted natively first),
     * reporting to [sink] when given (#409).
     */
    internal suspend fun transcribeChecked(input: CheckedInput, sink: TranscriptionSink?): TranscriptionResult = executor.execute {
        runTranscription(input, sink, started = timeSource.markNow())
    }

    /** [detectSpeech] on the 16 kHz mono samples (and their count) of [prepare], which an abort interrupts too. */
    private suspend fun runSpeechDetection(
        inputFrames: Int,
        inputRate: Int,
        options: SileroVadOptions,
        prepare: (NativeWhisperBridge) -> Pair<FloatArray, Int>,
    ): List<SpeechRegion> {
        val vad = vadHandle
        check(vad != 0L) { "WhisperEngine has no VAD model loaded" }
        val bridge = bridges.get()
        val result = abortable(bridge, vad, VAD_ABORT) {
            val (pcm, count) = prepare(bridge)
            bridge.vadDetectSpeech(vad, pcm, count, options.toRaw())
        }
        throwOnFailure(bridge, result.status, "kggml_whisper_vad_detect_speech")
        return result.toSpeechRegions(inputFrames.toLong() * MS_PER_SECOND / inputRate)
    }

    /** [detectLanguage] on the 16 kHz mono samples (and their count) of [prepare], which an abort interrupts too. */
    private suspend fun runDetection(prepare: (NativeWhisperBridge) -> Pair<FloatArray, Int>): LanguageDetection {
        val current = loadedHandle()
        val bridge = bridges.get()
        val threads = threadsOf(state.load().config)
        val capacity = languages.load().count
        val result = abortable(bridge, current) {
            val (pcm, count) = prepare(bridge)
            bridge.detectLanguage(current, pcm, count, threads, capacity)
        }
        throwOnFailure(bridge, result.status, "kggml_whisper_detect_language")
        return languageDetection(result.probabilities)
    }

    /** [options] checked against the loaded model before anything is queued ([checkedLanguage]). */
    private fun withCheckedLanguage(options: TranscriptionOptions): TranscriptionOptions =
        languages.load().let { checkedLanguage(options, it.multilingual, it.count, modelLabel) }

    private fun checkDetectable(size: Int, sampleRate: Int, channels: Int): Int {
        check(!isClosed) { "WhisperEngine is closed" }
        if (!languages.load().multilingual) {
            throw InvalidInputException("cannot detect a language: the model ($modelLabel) is English-only")
        }
        val frames = validateShape(size, sampleRate, channels)
        if (frames == 0) throw InvalidInputException("no samples to detect a language from")
        return frames
    }

    private fun loadedHandle(): Long =
        handle.also { check(it != 0L) { "WhisperEngine has no model loaded (a previous reinitialize failed)" } }

    /**
     * Runs the blocking native [call] (and the preparation of its input) on [current] with the native abort wired to the
     * calling coroutine's job: cancelling it (or [abortActiveTranscription] / [close]) makes whisper.cpp stop at its next
     * abort poll. [current] is a context handle ([CONTEXT_ABORT], the default) or a VAD handle ([VAD_ABORT], #302).
     */
    private suspend inline fun <T> abortable(
        bridge: NativeWhisperBridge,
        current: Long,
        noinline abort: (NativeWhisperBridge, Long) -> Unit = CONTEXT_ABORT,
        call: () -> T,
    ): T {
        // Safe to swap while disarmed: disarm() waited for every fire() that could still use the previous action.
        abortAction.store(abort)
        return abortGate.armedFor(bridge, current, abort, this, call)
    }

    // ------------------------------------------------------------------------------------------------------
    // Streaming support (used by WhisperStream; every native call runs on the executor)
    // ------------------------------------------------------------------------------------------------------

    /**
     * Registers a new stream and allocates its native `whisper_state`.
     *
     * @throws IllegalStateException if the engine is closed.
     */
    internal suspend fun openStream(silero: Boolean = false, onEngineClosed: () -> Unit): StreamSlot {
        // Set on the engine thread once the slot is registered: when the caller is cancelled while the block runs,
        // execute() completes the block and then throws, dropping the slot it returned; it is closed here (#387).
        val opened = AtomicReference<StreamSlot?>(null)
        try {
            return executor.execute {
                val current = loadedHandle()
                val bridge = bridges.get()
                val max = bridge.maxPromptTokens(current)
                bridge.check(max.status, "kggml_whisper_max_prompt_tokens")
                val vadPath = if (silero) checkNotNull(options.vadModelPath) { "VadDetector.Silero needs a VAD model" } else null
                val slot = StreamSlot(max.value.coerceAtLeast(0), vadPath, onEngineClosed)
                streamSlots.update { it + slot }
                try {
                    val _ = slot.ensureState(bridge, current) // created now so a failure surfaces at stream start
                    if (vadPath != null) {
                        val _ = slot.ensureVad(bridge) // likewise: the stream's own Silero state (#302)
                    }
                } catch (failure: Throwable) {
                    streamSlots.update { it - slot }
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
        val started = timeSource.markNow()
        val current = loadedHandle()
        val bridge = bridges.get()
        val stateHandle = slot.ensureState(bridge, current)
        val params = options.toRaw(state.load().config, count, modelAudioContext.load()).copy(noContext = true)
        val segments = ArrayList<StreamedSegment>()
        var listenerFailure: Throwable? = null
        val listener = WhisperSegmentListener { first, n ->
            try {
                val readable = readableSegments(first + n) { Utf8.endsIncomplete(bridge.stateSegment(stateHandle, it).text) }
                for (i in segments.size until readable) {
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
        // A last segment that ends inside a character and, defensively, any whisper.cpp did not announce.
        val total = bridge.stateSegmentCount(stateHandle)
        bridge.check(total.status, "kggml_whisper_state_segment_count")
        for (i in segments.size until total.value) segments += readStreamSegment(bridge, stateHandle, i, options.timestamps)
        val language = bridge.stateResultLanguage(stateHandle)
        bridge.check(language.status, "kggml_whisper_state_result_language")
        val timings = bridge.stateTimingsOrNull(stateHandle)?.streamTimings(started.elapsedMs())
        StreamedDecode(segments, WhisperLanguages.CODES.getOrNull(language.id), timings)
    }

    /**
     * Runs [block] on the engine thread with the stream's Silero VAD (#302): the function it receives returns the speech
     * probabilities of `frames[0 until samples]` (one per window, continuing the stream's LSTM state). Cancelling the
     * caller, [abortActiveTranscription] or [close] abort a running detection.
     */
    internal suspend fun <T> classifyStream(
        slot: StreamSlot,
        block: (probabilities: (frames: FloatArray, samples: Int) -> FloatArray) -> T,
    ): T = executor.execute {
        val _ = loadedHandle() // fails like every other call on an engine without a model
        val bridge = bridges.get()
        val vad = slot.ensureVad(bridge)
        var failed = WhisperStatus.OK
        try {
            abortable(bridge, vad, VAD_ABORT) {
                block { frames, samples ->
                    val probs = bridge.vadProbabilities(vad, frames, 0, samples)
                    if (probs.status != WhisperStatus.OK) {
                        failed = probs.status
                        throw VadCallFailed()
                    }
                    probs.values
                }
            }
        } catch (_: VadCallFailed) {
            // The native diagnostic is still the calling thread's: only Kotlin ran since the failing call.
            throwOnFailure(bridge, failed, "kggml_whisper_vad_probabilities")
            error("unreachable: status $failed is not OK")
        }
    }

    /**
     * Unregisters [slot] and frees its native state on the engine thread. If the engine is already closed, its
     * pending release step frees every still-registered state instead (so this never races a running decode).
     */
    internal suspend fun closeStream(slot: StreamSlot) {
        try {
            executor.execute {
                streamSlots.update { it - slot }
                slot.release(bridges.get())
            }
        } catch (_: IllegalStateException) {
            // Executor closed: freeModel() (scheduled by close()) releases the state.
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

        /** Rejects a [modelPath] that cannot name a file. */
        internal fun checkModelPath(modelPath: String) {
            require(modelPath.isNotEmpty()) { "modelPath must not be empty" }
            // A C string ends at the first NUL: native code would load the prefix. The JNI bridge already rejected it
            // as INVALID_ARGUMENT (InvalidInputException); this gives the same error on every platform.
            if ('\u0000' in modelPath) throw InvalidInputException("modelPath must not contain NUL characters")
        }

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
            timeSource: TimeSource = TimeSource.Monotonic,
            source: ModelSource = checkModelPath(modelPath).let { ModelSource.Path(modelPath) },
        ): WhisperEngine {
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
                timeSource,
                source,
            )
            engine.start()
            return engine
        }

        /**
         * `<model>-encoder.mlmodelc`, the Core ML encoder whisper.cpp looks for next to [modelPath]: like its
         * `whisper_get_coreml_path_encoder()`, without the extension and a `-qX_Y` quantization suffix.
         */
        internal fun coreMlEncoderOf(modelPath: String): String =
            modelPath.substringBeforeLast('.').replace(COREML_QUANTIZATION_SUFFIX, "").substringAfterLast('/') +
                "-encoder.mlmodelc"

        /** The suffix whisper.cpp drops from the model's name: `-q`, one character, `_`, one character. */
        private val COREML_QUANTIZATION_SUFFIX = Regex("-q[^-]_[^-]$")

        internal fun validateFormat(sampleRate: Int, channels: Int) {
            if (channels !in 1..MAX_CHANNELS) {
                throw InvalidInputException("channels must be in 1..$MAX_CHANNELS, was $channels")
            }
            if (sampleRate !in MIN_SAMPLE_RATE..MAX_SAMPLE_RATE) {
                throw InvalidInputException("sampleRate must be in $MIN_SAMPLE_RATE..$MAX_SAMPLE_RATE, was $sampleRate")
            }
        }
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
internal class StreamSlot(
    val maxPromptTokens: Int,
    private val vadModelPath: String?,
    private val engineClosed: () -> Unit,
) {
    /** A slot without a Silero VAD. */
    constructor(maxPromptTokens: Int, engineClosed: () -> Unit) : this(maxPromptTokens, null, engineClosed)

    private val stateHandle = AtomicLong(0L)
    private val vadHandle = AtomicLong(0L)

    /** `true` while the stream's own Silero VAD (#302) is allocated. */
    val hasVad: Boolean get() = vadHandle.load() != 0L

    /**
     * The stream's Silero VAD (#302), loaded from the engine's VAD model with one thread if there is none (stream start).
     * Its LSTM state follows the stream's audio: never reset between turns, and kept across reinitialize (#467).
     */
    fun ensureVad(bridge: NativeWhisperBridge): Long {
        vadHandle.load().let { if (it != 0L) return it }
        val path = checkNotNull(vadModelPath) { "this stream has no Silero VAD" }
        val created = bridge.vadInit(path, 1)
        bridge.check(created.status, "kggml_whisper_vad_init_from_file")
        vadHandle.store(created.handle)
        return created.handle
    }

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

    /** Frees the native state, if any, and keeps the stream's VAD (reinitialize). Idempotent. */
    fun releaseState(bridge: NativeWhisperBridge) {
        val h = stateHandle.exchange(0L)
        if (h != 0L) bridge.stateFree(h)
    }

    /** Frees the native state and the stream's VAD, if any. Idempotent. */
    fun release(bridge: NativeWhisperBridge) {
        releaseState(bridge)
        val vad = vadHandle.exchange(0L)
        if (vad != 0L) bridge.vadFree(vad)
    }

    fun onEngineClosed() = engineClosed()
}

/**
 * The body of `WhisperEngine.abortable`: runs [call] on [current] with this gate (of [engine], whose abort action is
 * [abort]) armed for it and the calling coroutine's job wired to that abort.
 */
private suspend inline fun <T> AbortGate.armedFor(
    bridge: NativeWhisperBridge,
    current: Long,
    noinline abort: (NativeWhisperBridge, Long) -> Unit,
    engine: WhisperEngine,
    call: () -> T,
): T {
    val job = currentCoroutineContext().job
    // Drop a stale request before arming: one that fires after this point stays latched through native entry.
    if (abort === CONTEXT_ABORT) bridge.clearAbort(current) else bridge.vadClearAbort(current)
    val arming = arm(current)
    // close() sets the flag before it fires the gate: a close() that fired while the gate was not armed yet (or
    // whose request clearAbort just erased) is seen here, so the call is cancelled rather than run (#387).
    if (engine.isClosed) abort(bridge, current)
    // onCancelling = true: the handler must run while this thread is still blocked in native code (a plain
    // completion handler would only run after the job completes, i.e. after whisper finished).
    // Fires at this call's arming only: a handler still running after dispose() must not abort the next call.
    @OptIn(InternalCoroutinesApi::class)
    val registration = job.invokeOnCompletion(onCancelling = true, invokeImmediately = true) { cause ->
        if (cause != null) fire(arming) { abort(bridge, it) }
    }
    try {
        return call()
    } finally {
        registration.dispose()
        disarm()
    }
}

/** The segments of one streaming decode and the code of the language it decoded with (`null` if unknown). */
internal class StreamedDecode(val segments: List<StreamedSegment>, val language: String?, val timings: StreamTimings?)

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
 * text token ids carried forward as prompt; [cut] if the character they end in moved to the next segment's [text].
 */
internal class StreamedSegment(
    val text: String,
    val startMs: Long,
    val endMs: Long,
    val tokens: IntArray,
    val words: List<TranscriptionWord> = emptyList(),
    val cut: Boolean = false,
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
