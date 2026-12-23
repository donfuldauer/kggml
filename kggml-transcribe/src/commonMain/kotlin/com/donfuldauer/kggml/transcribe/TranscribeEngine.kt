package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.core.AbortGate
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceEngine
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.SerialExecutor
import com.donfuldauer.kggml.core.SpeechOptions
import com.donfuldauer.kggml.core.SpeechResult
import com.donfuldauer.kggml.core.SpeechStreamOptions
import com.donfuldauer.kggml.core.SpeechToTextEngine
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionSegment
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import com.donfuldauer.kggml.runtime.BackendFallbackTracker
import com.donfuldauer.kggml.runtime.KggmlRuntime
import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.plusAssign
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.InternalCoroutinesApi
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.job

/**
 * Loads a transcribe.cpp speech-to-text model (GGUF) and returns a ready [TranscribeEngine]. This build compiles the
 * `moonshine_streaming` family (Moonshine streaming tiny / small / medium, MIT); NVIDIA FastConformer models (family
 * `parakeet`: Parakeet TDT v3, the cache-aware streaming Nemotron 3.5 ASR) need the `kggml-transcribe-fastconformer`
 * add-on, installed with `FastConformer.install()` first. [TranscribeEngine.nativeInfo] lists the families, and a model
 * of another family fails with [com.donfuldauer.kggml.core.ModelLoadException] (naming the add-on when one provides it).
 *
 * The model is loaded on the new engine's own dedicated thread. [backendConfig] is enforced at load time:
 *
 * - [ComputeBackend.CPU_ONLY] runs on the ggml CPU device only.
 * - [ComputeBackend.GPU_METAL] / [ComputeBackend.GPU_VULKAN] run the model on that GPU (Vulkan needs the
 *   `kggml-runtime-vulkan` add-on). transcribe.cpp has no OpenCL or Core ML path: [ComputeBackend.GPU_OPENCL] and
 *   [ComputeBackend.NPU_COREML] fall back along [ComputeBackend.fallback].
 * - [ComputeBackend.AUTO] picks the first available of Metal, Vulkan, CPU.
 * - An unavailable backend falls back (eventually to the CPU) with the reason in
 *   [TranscribeEngine.backendFallbackReason], or fails with [com.donfuldauer.kggml.core.BackendUnavailableException]
 *   when [TranscribeEngineOptions.allowBackendFallback] is `false`.
 *
 * [BackendConfig.cpuThreads] sets the CPU threads ([BackendConfig.AUTO_THREADS] = performance cores) and
 * [BackendConfig.useMmap] memory-maps the weights. [BackendConfig.gpuLayers] and [BackendConfig.useFlashAttention]
 * are ignored (transcribe.cpp runs the whole model on one backend and picks its attention kernels itself), and so is
 * [BackendConfig.useDeviceProfile]: Kggml has no measured profiles for this engine yet.
 *
 * Experimental: new in 0.6.0.
 *
 * @throws com.donfuldauer.kggml.core.ModelLoadException if the file is missing, unreadable, a legacy ggml `.bin`, or
 *   a model of a family this build did not compile and no installed add-on provides.
 * @throws com.donfuldauer.kggml.core.InvalidInputException if [TranscribeEngineOptions.streamChunkMs] is not one of the
 *   model's [TranscribeModelInfo.streamChunkSizesMs].
 * @throws com.donfuldauer.kggml.core.BackendUnavailableException if the backend is unavailable and fallback is off.
 * @throws com.donfuldauer.kggml.core.OutOfMemoryException if the weights cannot be allocated.
 * @throws com.donfuldauer.kggml.core.NativeFailureException if the native libraries cannot be loaded.
 */
@ExperimentalKggmlApi
public suspend fun TranscribeEngine(
    modelPath: String,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    options: TranscribeEngineOptions = TranscribeEngineOptions(),
): TranscribeEngine = TranscribeEngine.open(
    modelPath = modelPath,
    backendConfig = backendConfig,
    options = options,
    bridges = TranscribeBridgeHolder.platform,
    availableBackends = { platformAvailableBackends() },
    dispatcherFactory = SerialDispatcherFactory.Default,
    diagnostics = BackendDiagnostics.Runtime,
)

/** Backends transcribe.cpp can use on this device: the runtime's backends without OpenCL and Core ML. */
internal fun platformAvailableBackends(): Set<ComputeBackend> =
    KggmlRuntime.availableBackends() - ComputeBackend.NPU_COREML - ComputeBackend.GPU_OPENCL

/**
 * Speech-to-text engine over [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (#402): Moonshine
 * streaming models (MIT) transcribe live audio natively as a stream, with text that is committed as it becomes stable
 * instead of fixed 30 s windows. It implements the engine-neutral [SpeechToTextEngine], so code written for it also
 * runs on Whisper (`WhisperEngine.asSpeechToTextEngine()`).
 *
 * Create instances with the [TranscribeEngine] factory function. Engines are ordinary objects — never singletons — and
 * any number of them (and of other engines) can coexist and work concurrently: each owns its native model and session
 * and a dedicated single-threaded dispatcher ([SerialExecutor]) that serializes loading, every transcription and the
 * native release in [close]. A [transcribeStream] collection holds the engine for its whole duration: other calls
 * wait until it ends.
 *
 * Audio is 16 kHz mono float PCM; other rates and channel counts are converted with the runtime's resampler first.
 *
 * **Streaming** ([transcribeStream]): the audio is fed to one native stream as it arrives (in steps of at least
 * 100 ms). Text the model commits becomes a [TranscriptionEvent.CommittedSegment] (append-only, never revised); the
 * text after it is reported as a [TranscriptionEvent.PartialHypothesis]. Moonshine has no timestamps, so a segment
 * spans the audio fed since the previous one. With [SpeechStreamOptions.vad] set, each speech turn the energy gate
 * detects ends the native stream (its remaining text is committed) and starts a new one, which bounds the decode cost
 * that grows with the transcript; without it the stream runs until the audio ends. One native stream of a Moonshine
 * model covers at most 81.92 s (its position table): a longer turn, or a stream without the gate, continues in a new
 * native stream there. Models of other families (the FastConformer add-on) have no such limit, but the memory of a
 * decode grows with the length of its audio, so bound long turns with [SpeechStreamOptions.vad]. When the model revises
 * text it already committed (punctuation or casing), the committed text keeps its first form and the stream keeps
 * committing the words after it. A model that does not stream is transcribed turn by turn ([SpeechStreamOptions.vad],
 * or the default gate).
 *
 * **Cancellation**: cancelling the caller (or [abortActiveTranscription] / [close]) latches the native abort flag,
 * which transcribe.cpp polls between encoder chunks and after every decode step.
 *
 * Experimental: new in 0.6.0.
 */
@ExperimentalKggmlApi
@Suppress(
    "TooManyFunctions", // The SpeechToTextEngine surface plus one function per engine-thread step.
    "LongParameterList", // Every collaborator is injectable for the tests; the public factory has three.
)
public class TranscribeEngine internal constructor(
    /** The model file this engine was loaded from. */
    public val modelPath: String,
    /** The backend configuration this engine was loaded with. */
    override val backendConfig: BackendConfig,
    /** Engine-specific construction options. */
    public val options: TranscribeEngineOptions,
    private val bridges: TranscribeBridgeHolder,
    private val available: () -> Set<ComputeBackend>,
    private val diagnostics: BackendDiagnostics,
    dispatcherFactory: SerialDispatcherFactory,
) : SpeechToTextEngine {

    private class Loaded(
        val backend: ComputeBackend,
        val fallbackReason: String?,
        val deviceName: String?,
        val model: TranscribeModelInfo,
    )

    private val executor = SerialExecutor("kggml-transcribe-${nextInstanceId.addAndFetch(1)}", dispatcherFactory)
    private val loaded = AtomicReference<Loaded?>(null)
    private val closed = AtomicBoolean(false)
    private val abortGate = AbortGate()

    /** [transcribeStream] collections between entering and leaving the engine thread (see [close]). */
    private val activeStreams = AtomicInt(0)

    /** Native context handle: only touched on the executor thread. */
    private var handle: Long = 0L

    private fun loadedState(): Loaded = loaded.load() ?: error("TranscribeEngine is not loaded")

    /** Why [activeBackend] is not the requested backend, or `null` (see [InferenceEngine.backendFallbackReason]). */
    @ExperimentalKggmlApi
    override val backendFallbackReason: String?
        get() = loadedState().fallbackReason

    /** The GPU the model runs on, or `null` on the CPU (see [InferenceEngine.activeDeviceName]). */
    override val activeDeviceName: String?
        get() = loadedState().deviceName

    /** The backend the model actually runs on (never [ComputeBackend.AUTO]). */
    override val activeBackend: ComputeBackend
        get() = loadedState().backend

    /** What the loaded model is and can do. */
    public val modelInfo: TranscribeModelInfo
        get() = loadedState().model

    /** The model's declared languages ([TranscribeModelInfo.languages]); Moonshine streaming models report `["en"]`. */
    override val supportedLanguages: List<String>
        get() = loadedState().model.languages

    /** `true` when the model declares more than one language. */
    override val isMultilingual: Boolean
        get() = supportedLanguages.size > 1

    /** `true` while a transcription or a stream step is executing native code on this engine. */
    override val isTranscribing: Boolean
        get() = abortGate.isArmed

    /** `true` once [close] has been called. */
    override val isClosed: Boolean
        get() = closed.load()

    /**
     * Transcribes interleaved float PCM in one call (see [SpeechToTextEngine.transcribe]). The transcript is decoded
     * from the whole input; a decode that ran out of decoder positions or started repeating itself keeps the text
     * decoded so far. Moonshine reports no timestamps: its one segment spans the whole input. Models of other families
     * (the FastConformer add-on) take recordings of any length, but their memory use grows with it (gigabytes for a
     * 0.6B model at 20 minutes): split long recordings, or use [transcribeStream] with a VAD.
     *
     * @throws InvalidInputException for malformed audio (wrong format, a sample that is not finite), more than 81.92 s
     *   of audio with a Moonshine model (one decode; split longer recordings, or use [transcribeStream] with a VAD), or
     *   a [SpeechOptions.language] the model does not declare.
     * @throws IllegalStateException if the engine is closed.
     * @throws InferenceCancelledException if [close] or [abortActiveTranscription] interrupted the call.
     */
    override suspend fun transcribe(
        samples: FloatArray,
        sampleRate: Int,
        channels: Int,
        options: SpeechOptions,
    ): SpeechResult {
        validateFormat(sampleRate, channels)
        if (samples.size % channels != 0) {
            throw InvalidInputException("samples.size (${samples.size}) is not a multiple of channels ($channels)")
        }
        check(!isClosed) { "TranscribeEngine is closed" }
        val language = checkedLanguage(options.language)
        return serial { runOffline(samples, sampleRate, channels, language) }
    }

    /**
     * Transcribes a live stream of interleaved float PCM chunks (see [SpeechToTextEngine.transcribeStream] and the
     * class documentation for how Moonshine's committed and tentative text map to events). The collection holds the
     * engine until the stream ends.
     *
     * @throws InvalidInputException immediately for an unsupported format or a [SpeechOptions.language] the model does
     *   not declare.
     * @throws IllegalStateException immediately if the engine is closed.
     */
    override fun transcribeStream(
        audioFlow: Flow<FloatArray>,
        sampleRate: Int,
        channels: Int,
        options: SpeechStreamOptions,
    ): Flow<TranscriptionEvent> {
        validateFormat(sampleRate, channels)
        check(!isClosed) { "TranscribeEngine is closed" }
        val language = checkedLanguage(options.transcription.language)
        val streams = loadedState().model.supportsStreaming
        return channelFlow {
            // The final send() may suspend on the engine thread while the collector is slow. close() must not shut
            // that thread down underneath it, so the last stream to leave shuts the executor down instead.
            activeStreams += 1
            try {
                try {
                    serial {
                        val stream = TranscribeStream(
                            engine = this@TranscribeEngine,
                            bridge = bridges.get(),
                            sampleRate = sampleRate,
                            channels = channels,
                            language = language,
                            options = options,
                            nativeStreaming = streams,
                            out = this@channelFlow,
                        )
                        stream.run(audioFlow)
                    }
                } catch (e: CancellationException) {
                    throw e // a CancellationException is an IllegalStateException: never treat it as "closed"
                } catch (e: IllegalStateException) {
                    if (!isClosed) throw e
                    send(TranscriptionEvent.Error(closedError()))
                }
            } finally {
                if (activeStreams.addAndFetch(-1) == 0 && isClosed) shutDownExecutor()
            }
        }
    }

    /**
     * Requests the native abort of the transcription or stream step currently executing, if any (see
     * [SpeechToTextEngine.abortActiveTranscription]). Safe from any thread.
     *
     * @return `true` if a running transcription was signalled.
     */
    @IgnorableReturnValue
    override fun abortActiveTranscription(): Boolean = abortGate.fire { bridges.get().requestAbort(it) }

    /**
     * Closes the engine: aborts a running transcription, ends an active stream (with a terminal
     * [TranscriptionEvent.Error]), rejects queued and future calls with [IllegalStateException], frees the native model
     * on its thread, and stops that thread. Idempotent and safe from any thread.
     */
    override fun close() {
        if (!closed.compareAndSet(expectedValue = false, newValue = true)) return
        abortActiveTranscription()
        val _ = closedSignal.complete(Unit) // first and only completion (guarded by `closed`)
        if (activeStreams.load() == 0) shutDownExecutor()
    }

    /**
     * [close]s the engine and suspends until its native memory has been freed on its thread (after a running call has
     * been aborted and left native code). Idempotent; cancelling the caller stops the wait, not the release. See
     * [InferenceEngine.closeAndAwait].
     */
    override suspend fun closeAndAwait() {
        close()
        executor.awaitReleased()
    }

    /** Frees the native context on its thread after queued work, then stops it. Idempotent. */
    private fun shutDownExecutor() = executor.close(release = ::freeAll)

    /**
     * Runs [block] on the engine thread, serialized with every other call. Calls still queued when the engine closes
     * fail with [IllegalStateException] instead of touching native state that is about to be released.
     */
    private suspend fun <T> serial(block: suspend () -> T): T = executor.execute {
        check(!isClosed) { "TranscribeEngine is closed" }
        block()
    }

    /** The language hint for native code: `null`, or one of [supportedLanguages] (any code if it declares none). */
    private fun checkedLanguage(language: String?): String? {
        if (language == null) return null
        val languages = supportedLanguages
        if (languages.isNotEmpty() && language !in languages) {
            throw InvalidInputException(
                "language '$language' is not supported by this model (supported: ${languages.joinToString()})",
            )
        }
        return language
    }

    // ------------------------------------------------------------------------------------------------------
    // Engine-thread internals (also used by TranscribeStream, which runs inside a serial block)
    // ------------------------------------------------------------------------------------------------------

    /** Completed by [close]: an active stream waiting for audio stops waiting. */
    internal val closedSignal: CompletableDeferred<Unit> = CompletableDeferred()

    /** The native context; only valid on the engine thread inside a serial block. */
    internal val context: Long get() = handle

    internal suspend fun start() {
        try {
            executor.execute { load() }
        } catch (
            @Suppress("TooGenericExceptionCaught") failure: Throwable, // Close the half-opened engine, then rethrow.
        ) {
            close()
            throw failure
        }
    }

    private fun load() {
        val bridge = bridges.get()
        val candidates = available()
        var backend = ComputeBackend.resolve(backendConfig.backend, candidates, options.allowBackendFallback)
        val fallback = BackendFallbackTracker(backendConfig.backend, diagnostics)
        fallback.resolved(backend, candidates)
        while (true) {
            val result = bridge.init(params(backend))
            if (result.status == TranscribeStatus.OK) {
                adopt(bridge, result.handle, backend, fallback)
                return
            }
            val next = backend.fallback
            if (result.status != TranscribeStatus.BACKEND_UNAVAILABLE || !options.allowBackendFallback || next == null) {
                throw bridge.nativeError(result.status, "kggml_transcribe_init_from_file", backend)
            }
            fallback.failed(backend, bridge::lastError) // the thread-local message of the failed init
            backend = next
        }
    }

    internal fun params(backend: ComputeBackend): RawContextParams = RawContextParams(
        modelPath = modelPath,
        backend = TranscribeBackendKind.of(backend),
        threads = if (backendConfig.cpuThreads == BackendConfig.AUTO_THREADS) 0 else backendConfig.cpuThreads,
        useMmap = backendConfig.useMmap,
    )

    private fun adopt(bridge: NativeTranscribeBridge, created: Long, requested: ComputeBackend, fallback: BackendFallbackTracker) {
        handle = created
        try {
            val raw = bridge.modelInfo(created)
            bridge.check(raw.status, "kggml_transcribe_model_info", requested)
            val languages = List(raw.languageCount.coerceAtLeast(0)) { index ->
                val language = bridge.language(created, index)
                bridge.check(language.status, "kggml_transcribe_language", requested)
                decodeUtf8(language.text ?: ByteArray(0))
            }
            val backend = TranscribeBackendKind.fromName(decodeUtf8(raw.backendName)) ?: requested
            val chunkCount = bridge.streamChunkCount(created)
            bridge.check(chunkCount.status, "kggml_transcribe_stream_chunk_count", requested)
            val chunkSizes = List(chunkCount.value.coerceAtLeast(0)) { index ->
                val chunk = bridge.streamChunkMs(created, index)
                bridge.check(chunk.status, "kggml_transcribe_stream_chunk_ms", requested)
                chunk.value
            }
            val model = TranscribeModelInfo(
                family = decodeUtf8(raw.family),
                variant = decodeUtf8(raw.variant),
                languages = languages,
                detectsLanguage = raw.detectsLanguage,
                supportsStreaming = raw.supportsStreaming,
                streamChunkSizesMs = chunkSizes,
            )
            options.streamChunkMs?.let { chunk ->
                if (chunk !in chunkSizes) {
                    throw InvalidInputException(
                        if (chunkSizes.isEmpty()) {
                            "streamChunkMs = $chunk: the ${model.family} model has no stream chunk size to choose"
                        } else {
                            "streamChunkMs = $chunk is not one of the model's stream chunk sizes $chunkSizes (ms)"
                        },
                    )
                }
            }
            loaded.store(
                Loaded(
                    backend = backend,
                    fallbackReason = fallback.finish(backend),
                    deviceName = BackendFallbackTracker.activeDeviceName(backend, 0, diagnostics),
                    model = model,
                ),
            )
        } catch (
            @Suppress("TooGenericExceptionCaught") failure: Throwable, // Free the native context, then rethrow.
        ) {
            freeAll()
            throw failure
        }
    }

    private fun freeAll() {
        // No abort may reach a context once it is freed.
        abortGate.disarm()
        val bridge = runCatching { bridges.get() }.getOrNull() ?: return
        if (handle != 0L) bridge.free(handle)
        handle = 0L
    }

    private suspend fun runOffline(samples: FloatArray, sampleRate: Int, channels: Int, language: String?): SpeechResult {
        val bridge = bridges.get()
        val frames = samples.size / channels
        val (pcm, count) = padded(toModelAudio(bridge, samples, frames, channels, sampleRate))
        val durationMs = frames * MS_PER_SECOND / sampleRate
        val status = abortable(bridge) { bridge.run(handle, pcm, count, language) }
        throwOnFailure(bridge, status, "kggml_transcribe_run")
        val result = bridge.result(handle)
        bridge.check(result.status, "kggml_transcribe_text", activeBackend)
        val segments = buildList {
            for (index in 0 until result.segmentCount) {
                val raw = bridge.segment(handle, index)
                bridge.check(raw.status, "kggml_transcribe_segment", activeBackend)
                val text = decodeUtf8(raw.text)
                if (text.isBlank()) continue
                val start = raw.startMs.coerceIn(0L, durationMs)
                add(TranscriptionSegment(text, start, raw.endMs.coerceIn(start, durationMs)))
            }
        }
        val detected = decodeUtf8(result.language)
        return SpeechResult(
            text = decodeUtf8(result.text).trim(),
            segments = segments,
            language = detected.ifEmpty { language ?: supportedLanguages.singleOrNull() },
            audioDurationMs = durationMs,
        )
    }

    /** [audio] (buffer, sample count) zero-padded to [TranscribeStream.MIN_RUN_SAMPLES] unless it is empty. */
    private fun padded(audio: Pair<FloatArray, Int>): Pair<FloatArray, Int> {
        val (pcm, count) = audio
        if (count == 0 || count >= TranscribeStream.MIN_RUN_SAMPLES) return audio
        return pcm.copyInto(FloatArray(TranscribeStream.MIN_RUN_SAMPLES), 0, 0, count) to TranscribeStream.MIN_RUN_SAMPLES
    }

    /**
     * [samples] ([frames] interleaved frames of [channels] at [sampleRate]) as 16 kHz mono: the array itself when it
     * already is, otherwise converted with the runtime's one-shot resampler. Returns the buffer and its sample count.
     */
    private fun toModelAudio(
        bridge: NativeTranscribeBridge,
        samples: FloatArray,
        frames: Int,
        channels: Int,
        sampleRate: Int,
    ): Pair<FloatArray, Int> {
        val direct = sampleRate == SpeechToTextEngine.SAMPLE_RATE && channels == 1
        val length = if (direct) samples.size.toLong() else bridge.pcmResampledLength(frames.toLong(), sampleRate)
        if (length < 0 || length > Int.MAX_VALUE) {
            throw InvalidInputException("cannot resample $frames frames at $sampleRate Hz to 16 kHz")
        }
        // Checked before anything is allocated or converted: one Moonshine decode covers at most MAX_DECODE_MS.
        if (length > TranscribeStream.maxDecodeSamples(modelInfo.family)) {
            throw InvalidInputException(
                "${frames.toLong() * MS_PER_SECOND / sampleRate} ms of audio is longer than one Moonshine decode " +
                    "(${TranscribeStream.MAX_DECODE_MS} ms): split the recording, or stream it with a VAD",
            )
        }
        return when {
            direct -> samples to samples.size
            frames == 0 -> FloatArray(0) to 0 // nothing to convert (an empty output buffer is no valid argument)
            else -> {
                val out = FloatArray(length.toInt())
                val converted = bridge.pcmConvert(samples, frames, channels, sampleRate, out)
                bridge.checkPcm(converted.status, "kggml_pcm_convert")
                out to converted.value
            }
        }
    }

    /**
     * Runs [call] on the context with the native abort wired to the calling coroutine's job: cancelling it (or
     * [abortActiveTranscription] / [close]) latches the context's abort flag, which transcribe.cpp polls between
     * chunks and decode steps. The latch is cleared once on entry, so an abort aimed at an earlier call is not
     * inherited.
     */
    internal suspend fun <T> abortable(bridge: NativeTranscribeBridge, call: () -> T): T {
        val job = currentCoroutineContext().job
        job.ensureActive()
        val context = handle
        bridge.clearAbort(context)
        val arming = abortGate.arm(context)
        // close() sets the flag before it fires the gate: a close() that fired while the gate was not armed yet (or
        // whose request clearAbort just erased) is seen here, so the call is cancelled rather than run.
        if (isClosed) bridge.requestAbort(context)
        // onCancelling = true: the handler must run while this thread is still blocked in native code.
        // Fires at this call's arming only: a handler still running after dispose() must not abort the next call.
        @OptIn(InternalCoroutinesApi::class)
        val registration = job.invokeOnCompletion(onCancelling = true, invokeImmediately = true) { cause ->
            if (cause != null) abortGate.fire(arming) { bridge.requestAbort(it) }
        }
        try {
            return call()
        } finally {
            registration.dispose()
            abortGate.disarm()
        }
    }

    /** Throws the right exception for a non-OK [status]. Must run right after the native call. */
    internal suspend fun throwOnFailure(bridge: NativeTranscribeBridge, status: Int, operation: String) {
        if (status == TranscribeStatus.OK) return
        val error = bridge.nativeError(status, operation, activeBackend)
        if (status == TranscribeStatus.CANCELLED) {
            currentCoroutineContext().ensureActive() // caller cancelled -> CancellationException
            if (isClosed) throw InferenceCancelledException("TranscribeEngine was closed during a transcription", error)
        }
        throw error
    }

    internal fun closedError(): InferenceCancelledException =
        InferenceCancelledException("TranscribeEngine was closed during transcribeStream")

    /** Constants and factory functions of [TranscribeEngine]. */
    public companion object {
        /** Smallest accepted input sample rate, in Hz. */
        public const val MIN_SAMPLE_RATE: Int = 1_000

        /** Largest accepted input sample rate, in Hz. */
        public const val MAX_SAMPLE_RATE: Int = 384_000

        /** Largest accepted interleaved channel count. */
        public const val MAX_CHANNELS: Int = 8

        private const val MS_PER_SECOND = 1_000L

        private val nextInstanceId = AtomicInt(0)

        /** Version information of the loaded native transcribe library. */
        public fun nativeInfo(): TranscribeNativeInfo = nativeInfo(TranscribeBridgeHolder.platform.get())

        internal fun nativeInfo(bridge: NativeTranscribeBridge): TranscribeNativeInfo = TranscribeNativeInfo(
            moduleVersion = bridge.moduleVersion(),
            transcribeCppVersion = bridge.upstreamVersion(),
            transcribeCppCommit = bridge.upstreamCommit(),
            families = bridge.families().split(',').map(String::trim).filter(String::isNotEmpty),
        )

        /** @throws InvalidInputException unless [sampleRate] and [channels] are supported. */
        internal fun validateFormat(sampleRate: Int, channels: Int) {
            if (channels !in 1..MAX_CHANNELS) {
                throw InvalidInputException("channels must be in 1..$MAX_CHANNELS, was $channels")
            }
            if (sampleRate !in MIN_SAMPLE_RATE..MAX_SAMPLE_RATE) {
                throw InvalidInputException("sampleRate must be in $MIN_SAMPLE_RATE..$MAX_SAMPLE_RATE, was $sampleRate")
            }
        }

        @Suppress("LongParameterList") // Every collaborator is injectable for the tests; the public factory has three.
        internal suspend fun open(
            modelPath: String,
            backendConfig: BackendConfig,
            options: TranscribeEngineOptions,
            bridges: TranscribeBridgeHolder,
            availableBackends: () -> Set<ComputeBackend>,
            dispatcherFactory: SerialDispatcherFactory,
            diagnostics: BackendDiagnostics = BackendDiagnostics.Runtime,
        ): TranscribeEngine {
            val engine = TranscribeEngine(modelPath, backendConfig, options, bridges, availableBackends, diagnostics, dispatcherFactory)
            engine.start()
            return engine
        }
    }
}
