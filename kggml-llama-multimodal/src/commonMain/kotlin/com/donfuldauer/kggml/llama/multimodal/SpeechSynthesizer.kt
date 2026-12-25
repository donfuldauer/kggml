package com.donfuldauer.kggml.llama.multimodal

import com.donfuldauer.kggml.core.AbortGate
import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InferenceEngine
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.NativeErrorCode
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.core.SerialExecutor
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import com.donfuldauer.kggml.runtime.BackendFallbackTracker
import com.donfuldauer.kggml.runtime.KggmlRuntime
import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.plusAssign
import kotlinx.coroutines.InternalCoroutinesApi
import kotlinx.coroutines.channels.ProducerScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.job

/**
 * Loads a text-to-speech model (llama.cpp's libmtmd) and returns a ready [SpeechSynthesizer]. Supported models are
 * **Kokoro** and **Pocket TTS**, each as two GGUF files: the model and its projector (`mmproj`). No
 * [com.donfuldauer.kggml.llama.LlamaEngine] is needed, and [LlamaMultimodal.install] is called when it has not been.
 *
 * The files are loaded on the new synthesizer's own thread. [backendConfig]:
 *
 * - [ComputeBackend.AUTO] and [ComputeBackend.CPU_ONLY] run on the CPU: both models are small enough to speak faster than
 *   real time there, and Kggml has not measured them on GPUs yet.
 * - An explicit GPU backend runs the model and projector on that GPU ([BackendConfig.gpuLayers] of the model). When it is
 *   unavailable the load falls back along [ComputeBackend.fallback], with the reason in
 *   [SpeechSynthesizer.backendFallbackReason], unless [SpeechSynthesizerOptions.allowBackendFallback] is `false`.
 * - [BackendConfig.cpuThreads], [BackendConfig.useFlashAttention] and [BackendConfig.useMmap] apply as for a
 *   `LlamaEngine`; [BackendConfig.useDeviceProfile] is ignored (there are no measured speech profiles).
 *
 * Experimental: new in 0.7.0.
 *
 * @param modelPath path of the speech model (GGUF).
 * @param projectorPath path of its projector (GGUF).
 * @param backendConfig compute backend settings.
 * @param options construction options.
 * @throws IllegalArgumentException if a path is empty or contains a NUL character.
 * @throws com.donfuldauer.kggml.core.ModelLoadException if a file is missing or invalid, or the two are not a supported
 *   speech model.
 * @throws com.donfuldauer.kggml.core.BackendUnavailableException if the backend is unavailable and fallback is off.
 * @throws com.donfuldauer.kggml.core.OutOfMemoryException if the weights or buffers cannot be allocated.
 * @throws com.donfuldauer.kggml.core.NativeFailureException if the native libraries cannot be loaded.
 */
@ExperimentalKggmlApi
public suspend fun SpeechSynthesizer(
    modelPath: String,
    projectorPath: String,
    backendConfig: BackendConfig = BackendConfig.DEFAULT,
    options: SpeechSynthesizerOptions = SpeechSynthesizerOptions(),
): SpeechSynthesizer = SpeechSynthesizer.open(
    files = SpeechModelFiles(modelPath, projectorPath),
    backendConfig = backendConfig,
    options = options,
    runtime = SpeechRuntime(
        bridges = SpeechBridgeHolder.platform,
        availableBackends = { KggmlRuntime.availableBackends() - ComputeBackend.NPU_COREML },
        dispatcherFactory = SerialDispatcherFactory.Default,
        diagnostics = BackendDiagnostics.Runtime,
    ),
)

/** The two GGUF files of a speech model. */
internal class SpeechModelFiles(val model: String, val projector: String) {
    init {
        require(isPath(model)) { "modelPath must not be empty or contain a NUL character" }
        require(isPath(projector)) { "projectorPath must not be empty or contain a NUL character" }
    }

    private fun isPath(path: String): Boolean = path.isNotEmpty() && '\u0000' !in path
}

/** What a [SpeechSynthesizer] runs on; tests replace it. */
internal class SpeechRuntime(
    val bridges: SpeechBridgeHolder,
    val availableBackends: () -> Set<ComputeBackend>,
    val dispatcherFactory: SerialDispatcherFactory,
    val diagnostics: BackendDiagnostics,
)

/**
 * Text-to-speech with Kokoro or Pocket TTS: text in, mono PCM out ([speak]).
 *
 * Create instances with the [SpeechSynthesizer] factory function. Synthesizers are ordinary objects and any number of
 * them (and of other engines) can work concurrently: each owns its model and a dedicated thread that serializes loading,
 * speaking and the native release in [close].
 *
 * **Cancellation:** cancelling the collector of [speak] (or [abortActiveSpeech] / [close]) stops the model inside its
 * compute graphs, typically within some tens of milliseconds. The synthesizer stays usable (unless closed).
 *
 * Experimental: new in 0.7.0.
 */
@ExperimentalKggmlApi
@Suppress("TooManyFunctions") // The InferenceEngine surface plus one function per engine-thread step.
public class SpeechSynthesizer internal constructor(
    private val files: SpeechModelFiles,
    /** The backend configuration this synthesizer was loaded with. */
    override val backendConfig: BackendConfig,
    /** Construction options. */
    public val options: SpeechSynthesizerOptions,
    private val runtime: SpeechRuntime,
) : InferenceEngine {

    private class Loaded(val backend: ComputeBackend, val fallbackReason: String?, val deviceName: String?, val info: RawSpeechInfo)

    /** One item of a running speech: audio, or the failure that ends it. */
    private class Spoken(val samples: FloatArray? = null, val failure: InferenceException? = null)

    private val executor = SerialExecutor("kggml-speech-${nextInstanceId.addAndFetch(1)}", runtime.dispatcherFactory)
    private val loaded = AtomicReference<Loaded?>(null)
    private val closed = AtomicBoolean(false)
    private val abortGate = AbortGate()

    /** Whether [abortActiveSpeech] signalled the running speech: the native latch is not read after the last chunk. */
    private val abortRequested = AtomicBoolean(false)

    /** [speak] collections between entering and leaving the engine thread (see [close]). */
    private val activeSpeeches = AtomicInt(0)

    /** Native handle: only touched on the executor thread. */
    private var handle: Long = 0L

    private fun loadedState(): Loaded = loaded.load() ?: error("SpeechSynthesizer is not loaded")

    /** Path of the speech model. */
    public val modelPath: String get() = files.model

    /** Path of the model's projector. */
    public val projectorPath: String get() = files.projector

    /** Samples per second of the audio [speak] emits (24,000 for both supported models). */
    public val sampleRate: Int get() = loadedState().info.sampleRate

    /**
     * The voices of the model for [SpeechOptions.voice], the default voice first. Empty for a model that only speaks with
     * the voice of a recording ([supportsSpeakerReference]).
     */
    public val supportedVoices: List<String> get() = loadedState().info.voices

    /** Whether the model can speak with the voice of a recording ([SpeechOptions.speakerReference]). */
    public val supportsSpeakerReference: Boolean get() = loadedState().info.speakerReference

    /** The backend the model runs on (never [ComputeBackend.AUTO]). */
    override val activeBackend: ComputeBackend get() = loadedState().backend

    /** Why [activeBackend] is not the requested backend, or `null` (see [InferenceEngine.backendFallbackReason]). */
    @ExperimentalKggmlApi
    override val backendFallbackReason: String? get() = loadedState().fallbackReason

    /** The GPU the model runs on, or `null` on the CPU (see [InferenceEngine.activeDeviceName]). */
    override val activeDeviceName: String? get() = loadedState().deviceName

    /** `true` once [close] has been called. */
    override val isClosed: Boolean get() = closed.load()

    /** `true` while a [speak] flow is being generated. */
    public val isSpeaking: Boolean get() = abortGate.isArmed

    /**
     * Speaks [text] as a cold `Flow` of mono PCM chunks in `[-1, 1]` at [sampleRate]; play them back to back. Each
     * collection generates the audio anew; collections on one synthesizer run one after another.
     *
     * The text is spoken sentence by sentence (long sentences in parts). Kokoro emits one chunk per sentence, Pocket TTS
     * 0.64 s at a time. Sentences without a letter or digit are skipped, so a text of only punctuation or emoji completes
     * without audio. Write out what should be read in a particular way: markup is not interpreted.
     *
     * The flow fails, after the audio generated so far, with a typed [InferenceException]: [InvalidInputException] when
     * the model has no sounds for a sentence (e.g. a script it was not trained on) or cannot use the speaker reference,
     * and [InferenceCancelledException] after [abortActiveSpeech] or [close]. Cancelling the collector throws
     * `CancellationException` as usual. A slow collector suspends the generation once the flow's buffer is full.
     *
     * @throws IllegalStateException immediately if the synthesizer is closed.
     * @throws InvalidInputException immediately if [SpeechOptions.voice] is not one of [supportedVoices], or a
     *   [SpeechOptions.speakerReference] is set and [supportsSpeakerReference] is `false`, or neither is set and the
     *   model has no voices.
     */
    public fun speak(text: String, options: SpeechOptions = SpeechOptions()): Flow<FloatArray> {
        check(!isClosed) { "SpeechSynthesizer is closed" }
        voiceProblem(options)?.let { throw InvalidInputException(it) }
        val raw = RawSpeechOptions.of(options)
        // Failures travel through the channel: thrown inside channelFlow, they would cancel the collector in the middle of
        // a chunk and drop the audio that is still buffered.
        return channelFlow<Spoken> {
            // send() may suspend on the engine thread while the collector is slow. close() must not shut that thread
            // down underneath it, so the last speech to leave shuts the executor down instead.
            activeSpeeches += 1
            try {
                executor.execute {
                    check(!isClosed) { "SpeechSynthesizer is closed" }
                    runSpeech(segmenter.segments(text), raw, this@channelFlow)
                }
            } finally {
                if (activeSpeeches.addAndFetch(-1) == 0 && isClosed) shutDownExecutor()
            }
        }.map { it.samples ?: throw checkNotNull(it.failure) }
    }

    /** Why the model cannot speak with the voice of [options], or `null` when it can. */
    private fun voiceProblem(options: SpeechOptions): String? = when {
        options.voice != null && options.voice !in supportedVoices ->
            "the model has no voice '${options.voice}'; it has ${supportedVoices.joinToString()}"

        options.speakerReference != null && !supportsSpeakerReference ->
            "the model cannot speak with the voice of a recording; use one of supportedVoices"

        options.voice == null && options.speakerReference == null && supportedVoices.isEmpty() ->
            "the model has no voices of its own; set SpeechOptions.speakerReference"

        else -> null
    }

    /**
     * Stops the [speak] flow being generated, if any; it then fails with [InferenceCancelledException]. Safe from any
     * thread. Queued collections are not affected.
     *
     * @return `true` if a running speech was signalled.
     */
    @IgnorableReturnValue
    public fun abortActiveSpeech(): Boolean = abortGate.fire {
        abortRequested.store(true)
        runtime.bridges.get().requestAbort(it)
    }

    /**
     * Closes the synthesizer: aborts a running [speak], rejects queued and future ones with [IllegalStateException],
     * frees the model on its thread, and stops that thread. Idempotent and safe from any thread.
     */
    override fun close() {
        if (!closed.compareAndSet(expectedValue = false, newValue = true)) return
        abortActiveSpeech()
        if (activeSpeeches.load() == 0) shutDownExecutor()
    }

    /**
     * [close]s the synthesizer and suspends until its native memory is freed. See [InferenceEngine.closeAndAwait]. A
     * [speak] flow that waits for a slow collector ends once that collector goes on or is cancelled, so never call this
     * from the collector itself.
     */
    override suspend fun closeAndAwait() {
        close()
        executor.awaitReleased()
    }

    private fun shutDownExecutor() = executor.close(release = ::freeAll)

    // ------------------------------------------------------------------------------------------------------
    // Executor-thread internals
    // ------------------------------------------------------------------------------------------------------

    private suspend fun start() {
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
        val bridge = runtime.bridges.get()
        val available = runtime.availableBackends()
        val candidates = if (backendConfig.backend == ComputeBackend.AUTO) setOf(ComputeBackend.CPU_ONLY) else available
        var backend = ComputeBackend.resolve(backendConfig.backend, candidates, options.allowBackendFallback)
        val fallback = BackendFallbackTracker(backendConfig.backend, runtime.diagnostics)
        fallback.resolved(backend, available, AUTO_REASON) // the reason counts for an AUTO request only
        while (true) {
            val result = bridge.load(params(backend))
            if (result.status == NativeErrorCode.OK.code) {
                handle = result.handle
                break
            }
            val next = backend.fallback
            if (result.status != NativeErrorCode.BACKEND_UNAVAILABLE.code || !options.allowBackendFallback || next == null) {
                throw bridge.nativeError(result.status, "kggml_llama_mtmd_tts_load", backend)
            }
            fallback.failed(backend, bridge::lastError) // the thread-local message of the failed load
            backend = next
        }
        val info = bridge.info(handle)
        // A failure here is rethrown by start(), whose close() frees the handle.
        if (info.status != NativeErrorCode.OK.code) throw bridge.nativeError(info.status, "kggml_llama_mtmd_tts_get_info", backend)
        val device = BackendFallbackTracker.activeDeviceName(backend, 0, runtime.diagnostics)
        loaded.store(Loaded(backend, fallback.finish(backend), device, info))
    }

    private fun params(backend: ComputeBackend): RawSpeechParams = RawSpeechParams(
        modelPath = files.model,
        projectorPath = files.projector,
        backend = speechBackendKind(backend),
        gpuLayers = backendConfig.effectiveGpuLayers(backend),
        threads = if (backendConfig.cpuThreads == BackendConfig.AUTO_THREADS) 0 else backendConfig.cpuThreads,
        flashAttention = when (backendConfig.useFlashAttention) {
            true -> 1
            false -> 0
            null -> -1
        },
        useMmap = backendConfig.useMmap,
    )

    private fun freeAll() {
        // No abort may reach the handle once it is freed.
        abortGate.disarm()
        if (handle != 0L) runtime.bridges.get().free(handle)
        handle = 0L
    }

    private suspend fun runSpeech(segments: List<String>, options: RawSpeechOptions, out: ProducerScope<Spoken>) {
        val bridge = runtime.bridges.get()
        try {
            abortable(bridge) { tts ->
                for (segment in segments) {
                    throwOnFailure(bridge, bridge.begin(tts, segment, options), "kggml_llama_mtmd_tts_begin")
                    do {
                        val chunk = bridge.next(tts)
                        throwOnFailure(bridge, chunk.status, "kggml_llama_mtmd_tts_next")
                        if (chunk.samples.isNotEmpty()) out.send(Spoken(samples = chunk.samples))
                    } while (!chunk.done)
                }
            }
        } catch (e: InferenceException) {
            out.send(Spoken(failure = e))
        }
    }

    /**
     * Runs [block] with the native abort wired to the calling coroutine's job for the whole speech: cancelling it (or
     * [abortActiveSpeech] / [close]) latches the native abort flag, which the running graph, or the next native call when
     * the speech is waiting for its collector, observes. The latch is cleared once on entry.
     */
    private suspend inline fun abortable(bridge: NativeSpeechBridge, block: (Long) -> Unit) {
        val job = currentCoroutineContext().job
        val tts = handle
        bridge.clearAbort(tts)
        abortRequested.store(false)
        val arming = abortGate.arm(tts)
        // close() sets its flag before it fires the gate: one that fired before the gate was armed is seen here.
        if (isClosed) bridge.requestAbort(tts)
        // onCancelling = true: the handler must run while this thread is still blocked in native code.
        @OptIn(InternalCoroutinesApi::class)
        val registration = job.invokeOnCompletion(onCancelling = true, invokeImmediately = true) { cause ->
            if (cause != null) abortGate.fire(arming) { bridge.requestAbort(it) }
        }
        try {
            block(tts)
        } finally {
            registration.dispose()
            abortGate.disarm()
        }
        // An abort while the last chunk waited for its collector finds no native call left to stop. disarm() waited for
        // every abort that returned true, so none is missed here.
        if (abortRequested.load()) {
            throw InferenceCancelledException(if (isClosed) CLOSED_WHILE_SPEAKING else "The speech was aborted")
        }
    }

    /** Throws the right exception for a non-OK [status]. Must run right after the native call. */
    private suspend fun throwOnFailure(bridge: NativeSpeechBridge, status: Int, operation: String) {
        if (status == NativeErrorCode.OK.code) return
        val error = bridge.nativeError(status, operation, activeBackend)
        if (status == NativeErrorCode.CANCELLED.code) {
            currentCoroutineContext().ensureActive() // caller cancelled -> CancellationException
            if (isClosed) throw InferenceCancelledException(CLOSED_WHILE_SPEAKING, error)
        }
        throw error
    }

    internal companion object {
        /** `KGGML_LLAMA_MTMD_TTS_MAX_TEXT_BYTES`: the longest text of one native segment. */
        const val MAX_SEGMENT_BYTES: Int = 300

        const val AUTO_REASON: String = "AUTO uses the CPU for speech synthesis (no measured GPU profile, #414)"

        private const val CLOSED_WHILE_SPEAKING = "SpeechSynthesizer was closed while speaking"
        private val segmenter = SpeechText(MAX_SEGMENT_BYTES)
        private val nextInstanceId = AtomicInt(0)

        suspend fun open(
            files: SpeechModelFiles,
            backendConfig: BackendConfig,
            options: SpeechSynthesizerOptions,
            runtime: SpeechRuntime,
        ): SpeechSynthesizer = SpeechSynthesizer(files, backendConfig, options, runtime).also { it.start() }
    }
}
