package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.ModelSource
import com.donfuldauer.kggml.core.NativeFailureException
import kotlin.concurrent.atomics.AtomicReference

/**
 * Raw, 1:1 view of the `kggml_whisper.h` C ABI.
 *
 * Implemented by the JNI bridge (Android, JVM Desktop), the Kotlin/Native cinterop bridge (iOS), and by fakes in
 * tests. Methods return raw native values (status codes, 0/1 flags, opaque `Long` context handles); translation
 * into Kotlin types and typed exceptions happens once, in [WhisperEngine].
 *
 * PCM arrays are handed to native code **zero-copy**: the JNI bridge pins them with `GetPrimitiveArrayCritical`,
 * the iOS bridge with `usePinned`, and whisper.cpp reads them in place.
 *
 * Contract: [lastError] must be called on the same thread, immediately after the failing call (the native
 * diagnostic message is thread-local). Every method taking a handle except [requestAbort] and [abortRequested]
 * must be called from the owning engine's serial dispatcher.
 */
internal interface NativeWhisperBridge {
    fun hasCoreMl(): Boolean

    fun moduleVersion(): String

    fun upstreamVersion(): String

    fun upstreamCommit(): String

    fun systemInfo(): String

    /**
     * `kggml_whisper_init_from_file()`, `_from_fd()` or `_from_buffer()`, by the kind of [source], with
     * `backend` (a [WhisperBackendKind]) and [alignmentHeads] (a `kggml_whisper_alignment_heads`,
     * [WhisperAlignmentHeads.ordinal]), returning the context handle.
     */
    fun initModel(
        source: ModelSource,
        backendKind: Int,
        gpuDevice: Int,
        flashAttention: Boolean,
        alignmentHeads: Int = 0,
    ): RawHandleResult

    /** `kggml_whisper_dup_fd()`: a duplicate of [fd] for the caller to [closeFd]. */
    fun dupFd(fd: Int): RawIntResult

    /** `kggml_whisper_close_fd()`. */
    fun closeFd(fd: Int)

    fun free(handle: Long)

    /** `kggml_whisper_get_backend()`: the effective [WhisperBackendKind]. */
    fun effectiveBackend(handle: Long): RawIntResult

    /** `kggml_whisper_uses_gpu()`: `whisper_context_params.use_gpu` the context was created with (0/1). */
    fun usesGpu(handle: Long): RawIntResult

    /** Lock-free, any thread. */
    fun requestAbort(handle: Long)

    fun clearAbort(handle: Long)

    /** Lock-free, any thread. */
    fun abortRequested(handle: Long): Boolean

    /** `kggml_whisper_transcribe()` on the first [count] 16 kHz mono samples of [samples], read in place. */
    fun transcribe(handle: Long, samples: FloatArray, count: Int, params: RawTranscribeParams): Int

    /**
     * `kggml_whisper_transcribe_with_callbacks()` (#409): [transcribe] that calls [listener] synchronously on the calling
     * thread for each batch of newly finalized segments (readable through [segment] / [segmentTokenData] from inside
     * the call) and for the decoded share of the input; a non-OK status returned by it stops the decode with that status.
     */
    fun transcribeWithCallbacks(
        handle: Long,
        samples: FloatArray,
        count: Int,
        params: RawTranscribeParams,
        listener: WhisperTranscriptionListener,
    ): Int

    fun segmentCount(handle: Long): RawIntResult

    fun segment(handle: Long, index: Int): RawSegmentResult

    /** `kggml_whisper_get_segment_token_data()`: every token of segment [index], special tokens flagged (#303). */
    fun segmentTokenData(handle: Long, index: Int): RawTokenDataResult

    // ---- languages (#301) ----

    /** `kggml_whisper_is_multilingual()` (0/1). */
    fun isMultilingual(handle: Long): RawIntResult

    /** `kggml_whisper_lang_table_size()`: languages whisper.cpp knows (ids `0 until size`). */
    fun langTableSize(): Int

    /** `kggml_whisper_lang_count()`: languages the model supports (ids `0 until count`; 1 for English-only models). */
    fun langCount(handle: Long): RawIntResult

    /** `kggml_whisper_lang_code()`, or `null` for an invalid [id]. */
    fun langCode(id: Int): String?

    /** `kggml_whisper_lang_name()`, or `null` for an invalid [id]. */
    fun langName(id: Int): String?

    /**
     * `kggml_whisper_detect_language()` on the first [count] 16 kHz mono samples of [samples] into a buffer of
     * [capacity] probabilities; [threads] 0 = performance thread count.
     */
    fun detectLanguage(handle: Long, samples: FloatArray, count: Int, threads: Int, capacity: Int): RawDetectionResult

    /** `kggml_whisper_result_language()`: language of the last transcription on [handle]. */
    fun resultLanguage(handle: Long): RawLanguageResult

    /** `kggml_whisper_state_result_language()`: language of the last decode on [state]. */
    fun stateResultLanguage(state: Long): RawLanguageResult

    /** `kggml_whisper_get_timings()`: where the last transcription on [handle] spent its time (#413). */
    fun timings(handle: Long): RawTimings

    /** `kggml_whisper_state_get_timings()`: where the last decode on [state] spent its time (#413). */
    fun stateTimings(state: Long): RawTimings

    // ---- streaming states (whisper_init_state / whisper_full_with_state / whisper_free_state) ----

    /** `kggml_whisper_state_create()`: a separately allocated whisper_state on context [handle]. */
    fun stateCreate(handle: Long): RawHandleResult

    /** `kggml_whisper_state_free()`. Must run before [free] of the owning context. */
    fun stateFree(state: Long)

    /** `kggml_whisper_max_prompt_tokens()`: how many prompt tokens whisper.cpp conditions a decode on. */
    fun maxPromptTokens(handle: Long): RawIntResult

    /** `kggml_whisper_n_audio_ctx()`: the model's encoder window in frames of 20 ms (#399). */
    fun audioContextSize(handle: Long): RawIntResult

    /**
     * `kggml_whisper_transcribe_with_state()` on the first [count] samples of [samples] with the first [promptCount]
     * ids of [promptTokens]. [listener] (optional) is invoked synchronously on the calling thread for each batch of
     * newly finalized segments; returning a non-OK status stops the decode with that status.
     */
    fun transcribeWithState(
        handle: Long,
        state: Long,
        samples: FloatArray,
        count: Int,
        params: RawTranscribeParams,
        promptTokens: IntArray,
        promptCount: Int,
        listener: WhisperSegmentListener?,
    ): Int

    fun stateSegmentCount(state: Long): RawIntResult

    fun stateSegment(state: Long, index: Int): RawSegmentResult

    /** `kggml_whisper_state_get_segment_tokens()`: text token ids (no special / timestamp tokens). */
    fun stateSegmentTokens(state: Long, index: Int): RawTokensResult

    /** `kggml_whisper_state_get_segment_token_data()`: like [segmentTokenData], on a streaming state. */
    fun stateSegmentTokenData(state: Long, index: Int): RawTokenDataResult

    // ---- Silero VAD (#302) ----

    /** `kggml_whisper_vad_init_from_file()` on the CPU with [threads] threads (0 = performance thread count). */
    fun vadInit(modelPath: String, threads: Int): RawHandleResult

    /** `kggml_whisper_vad_free()`. */
    fun vadFree(vad: Long)

    /** `kggml_whisper_vad_window_samples()`: samples per probability (512 for the 16 kHz Silero models). */
    fun vadWindowSamples(vad: Long): RawIntResult

    /** `kggml_whisper_vad_reset()`: a new, unrelated audio stream. */
    fun vadReset(vad: Long): Int

    /** `kggml_whisper_vad_request_abort()`: latched until [vadClearAbort]. Lock-free, any thread. */
    fun vadRequestAbort(vad: Long)

    /** `kggml_whisper_vad_clear_abort()`: drops a latched request before a new detection is armed. */
    fun vadClearAbort(vad: Long)

    /**
     * `kggml_whisper_vad_probabilities()` on [count] samples of [samples] starting at [offset], continuing the LSTM
     * state: one probability per window, a partial last window zero-padded.
     */
    fun vadProbabilities(vad: Long, samples: FloatArray, offset: Int, count: Int): RawFloatsResult

    /** `kggml_whisper_vad_detect_speech()` on the first [count] samples of [samples] (LSTM state reset first). */
    fun vadDetectSpeech(vad: Long, samples: FloatArray, count: Int, params: RawVadParams): RawRegionsResult

    /** Speech regions of the last transcription with a VAD on context [handle] (`kggml_whisper_get_speech_region()`). */
    fun speechRegions(handle: Long): RawRegionsResult

    /** Like [speechRegions], for the last decode on streaming state [state]. */
    fun stateSpeechRegions(state: Long): RawRegionsResult

    // ---- streaming resampler (kggml_whisper_resampler_*), always to 16 kHz mono float, sinc quality ----

    /** `kggml_whisper_resampler_create(inputRate, 16000, channels, format, SINC)`; [format] is a [PcmFormat]. */
    fun resamplerCreate(inputRate: Int, channels: Int, format: Int): RawHandleResult

    fun resamplerFree(resampler: Long)

    /** Upper bound of output frames for [frames] input frames (`0` = the flush tail), or `-1` on invalid input. */
    fun resamplerMaxOutput(resampler: Long, frames: Int): Long

    /** Feeds [frames] interleaved float frames; [RawIntResult.value] = frames written to [output]. */
    fun resamplerProcessF32(resampler: Long, input: FloatArray, frames: Int, channels: Int, output: FloatArray): RawIntResult

    /** Feeds [frames] interleaved int16 frames; [RawIntResult.value] = frames written to [output]. */
    fun resamplerProcessS16(resampler: Long, input: ShortArray, frames: Int, channels: Int, output: FloatArray): RawIntResult

    /** Emits the remaining tail into [output]; [RawIntResult.value] = frames written. */
    fun resamplerFlush(resampler: Long, output: FloatArray): RawIntResult

    /** `kggml_whisper_resampled_length(frames, sampleRate, 16000)`, or `-1` for invalid arguments. */
    fun resampledLength(frames: Int, sampleRate: Int): Long

    /**
     * `kggml_whisper_pcm_to_whisper()` for interleaved float PCM: converts [frames] frames of [input] into
     * [output] (16 kHz mono). [RawIntResult.value] is the number of frames written (or required).
     */
    fun convertF32(input: FloatArray, frames: Int, channels: Int, sampleRate: Int, output: FloatArray): RawIntResult

    /** Like [convertF32] for interleaved signed 16-bit PCM. */
    fun convertS16(input: ShortArray, frames: Int, channels: Int, sampleRate: Int, output: FloatArray): RawIntResult

    fun statusName(status: Int): String

    fun lastError(): String
}

/**
 * Receives `new_segment_callback` notifications of a streaming decode: segments
 * `[firstIndex, firstIndex + count)` of the state are final and readable. Called on the thread running
 * [NativeWhisperBridge.transcribeWithState]; returns a `kggml_status` (OK to continue).
 *
 * The JNI bridge invokes [onNewSegments] by name (signature `(II)I`); keep it stable.
 */
internal fun interface WhisperSegmentListener {
    fun onNewSegments(firstIndex: Int, count: Int): Int
}

/**
 * Receives the callbacks of [NativeWhisperBridge.transcribeWithCallbacks] (#409) on the thread running it; both return a
 * `kggml_status` (OK to continue).
 *
 * The JNI bridge invokes the methods by name (signatures `(II)I` and `(I)I`); keep them stable.
 */
internal interface WhisperTranscriptionListener {
    /** Segments `[firstIndex, firstIndex + count)` of the context are final and readable. */
    fun onNewSegments(firstIndex: Int, count: Int): Int

    /** [percent] (`0..100`, strictly increasing within one call) of the input has been decoded. */
    fun onProgress(percent: Int): Int
}

/**
 * `kggml_whisper_detect_language()`: [probabilities] (one per supported language id, empty unless [status] is OK),
 * the most likely id [top], and the required [count] (also set on `BUFFER_TOO_SMALL`).
 */
internal class RawDetectionResult(
    val status: Int,
    val probabilities: FloatArray = FloatArray(0),
    val top: Int = -1,
    val count: Int = 0,
)

/** `kggml_whisper_result_language()`: language [id] (`-1` = none) and its detection [probability] (`< 0` = given). */
internal data class RawLanguageResult(val status: Int, val id: Int, val probability: Float)

/**
 * `kggml_whisper_timings` (#413): milliseconds in the log-mel spectrogram, the encoder (with language detection), the
 * decoder and sampling; encoder passes and sampled tokens. All zero unless [status] is OK.
 */
internal data class RawTimings(
    val status: Int,
    val melMs: Double = 0.0,
    val encodeMs: Double = 0.0,
    val decodeMs: Double = 0.0,
    val sampleMs: Double = 0.0,
    val encodes: Int = 0,
    val decodedTokens: Int = 0,
)

/** A status code plus token ids (empty unless [status] is OK). */
internal class RawTokensResult(val status: Int, val tokens: IntArray = IntArray(0))

/**
 * A status code plus the `kggml_whisper_token`s of a segment, as parallel arrays (empty unless [status] is OK):
 * [times] holds `t0_ms, t1_ms, dtw_t0_ms, dtw_t1_ms` and [probs] `p, plog` per token; [texts] the raw token bytes.
 */
internal class RawTokenDataResult(
    val status: Int,
    val ids: IntArray = IntArray(0),
    val flags: IntArray = IntArray(0),
    val times: LongArray = LongArray(0),
    val probs: FloatArray = FloatArray(0),
    val texts: Array<ByteArray> = emptyArray(),
) {
    /** Number of tokens. */
    val size: Int get() = ids.size

    /**
     * The text tokens (special tokens dropped) with one time per token: DTW's when it timed the token, otherwise the
     * heuristic token timestamps, otherwise `-1`.
     */
    fun textTokens(): List<TimedToken> = (0 until size).filter { flags[it] and TOKEN_SPECIAL == 0 }.map { i ->
        val dtwStart = times[i * 4 + 2]
        val dtwEnd = times[i * 4 + 3]
        val dtw = dtwStart >= 0 && dtwEnd >= 0
        TimedToken(
            id = ids[i],
            bytes = texts[i],
            startMs = if (dtw) dtwStart else times[i * 4],
            endMs = if (dtw) dtwEnd else times[i * 4 + 1],
            probability = probs[i * 2],
            logProbability = probs[i * 2 + 1],
        )
    }

    companion object {
        /** `KGGML_WHISPER_TOKEN_SPECIAL`. */
        const val TOKEN_SPECIAL: Int = 1
    }
}

/** A status code plus float values (empty unless [status] is OK). */
internal class RawFloatsResult(val status: Int, val values: FloatArray = FloatArray(0))

/** A status code plus speech regions as `start_ms, end_ms` pairs (empty unless [status] is OK). */
internal class RawRegionsResult(val status: Int, val startEndMs: LongArray = LongArray(0)) {
    /** Number of regions. */
    val size: Int get() = startEndMs.size / 2
}

/** `kggml_whisper_vad_params` (#302); the defaults are whisper.cpp's. */
internal data class RawVadParams(
    val threshold: Float = 0.5f,
    val minSpeechMs: Int = 250,
    val minSilenceMs: Int = 100,
    val maxSpeechSeconds: Int = 0,
    val speechPadMs: Int = 30,
    val overlapMs: Int = 100,
)

/** `kggml_pcm_format`. */
internal object PcmFormat {
    const val F32: Int = 0
    const val S16: Int = 1
}

/** A status code plus one `int32_t` out-parameter. */
internal data class RawIntResult(val status: Int, val value: Int)

/** A status code plus an opaque context handle (`0` unless [status] is OK). */
internal data class RawHandleResult(val status: Int, val handle: Long)

/** `kggml_whisper_transcribe_params`. */
internal data class RawTranscribeParams(
    val language: String?,
    val initialPrompt: String?,
    val threads: Int,
    val translate: Boolean,
    val noContext: Boolean,
    val singleSegment: Boolean,
    val noTimestamps: Boolean,
    val maxTokens: Int,
    val temperature: Float,
    val temperatureIncrement: Float,
    /** `kggml_whisper_decoding`: [RawDecoding.GREEDY] or [RawDecoding.BEAM_SEARCH]. */
    val decoding: Int = RawDecoding.GREEDY,
    val bestOf: Int = 5,
    val beamSize: Int = 5,
    val noSpeechThreshold: Float = 0.6f,
    val entropyThreshold: Float = 2.4f,
    val logProbThreshold: Float = -1f,
    val suppressBlank: Boolean = true,
    val suppressNonSpeechTokens: Boolean = false,
    // Token timestamps (#303).
    val tokenTimestamps: Boolean = false,
    val timestampTokenThreshold: Float = 0.01f,
    val timestampTokenSumThreshold: Float = 0.01f,
    val maxSegmentChars: Int = 0,
    val splitOnWord: Boolean = true,
    /** `audio_ctx` (#399): encoder frames of 20 ms, `0` = the model's full window. */
    val audioContext: Int = 0,
    /** `vad` (#302): a [NativeWhisperBridge.vadInit] handle, `0` = no VAD. */
    val vadHandle: Long = 0L,
    /** `vad_params`, read only with a [vadHandle]. */
    val vad: RawVadParams = RawVadParams(),
)

/** `kggml_whisper_decoding`. */
internal object RawDecoding {
    const val GREEDY: Int = 0
    const val BEAM_SEARCH: Int = 1
}

/** One raw `kggml_whisper_segment`. [text] holds the raw UTF-8 bytes. */
internal class RawSegmentResult(
    val status: Int,
    val startMs: Long = 0,
    val endMs: Long = 0,
    val noSpeechProbability: Float = 0f,
    val text: ByteArray = ByteArray(0),
)

/** `kggml_status` values used by the whisper ABI. Codes 0..6 equal `NativeErrorCode`. */
internal object WhisperStatus {
    const val OK: Int = 0
    const val MODEL_LOAD_FAILED: Int = 1
    const val INVALID_ARGUMENT: Int = 2
    const val BACKEND_UNAVAILABLE: Int = 3
    const val OUT_OF_MEMORY: Int = 4
    const val CANCELLED: Int = 5
    const val NATIVE_FAILURE: Int = 6
    const val BUFFER_TOO_SMALL: Int = 101
}

/** `kggml_backend_kind` values, as consumed by `kggml_whisper_context_params.backend`. */
internal object WhisperBackendKind {
    const val CPU: Int = 0
    const val METAL: Int = 1
    const val VULKAN: Int = 2
    const val COREML: Int = 3
    const val OPENCL: Int = 4

    fun of(backend: ComputeBackend): Int = when (backend) {
        ComputeBackend.CPU_ONLY -> CPU
        ComputeBackend.GPU_METAL -> METAL
        ComputeBackend.GPU_VULKAN -> VULKAN
        ComputeBackend.NPU_COREML -> COREML
        ComputeBackend.GPU_OPENCL -> OPENCL
        ComputeBackend.AUTO -> error("AUTO must be resolved before reaching native code")
    }

    fun toComputeBackend(kind: Int): ComputeBackend? = when (kind) {
        CPU -> ComputeBackend.CPU_ONLY
        METAL -> ComputeBackend.GPU_METAL
        VULKAN -> ComputeBackend.GPU_VULKAN
        COREML -> ComputeBackend.NPU_COREML
        OPENCL -> ComputeBackend.GPU_OPENCL
        else -> null
    }
}

/**
 * Creates the platform bridge, loading the native libraries if needed.
 *
 * @throws Throwable (typically `UnsatisfiedLinkError`) if the native library cannot be loaded.
 */
internal expect fun createPlatformWhisperBridge(): NativeWhisperBridge

/** Lazily creates the platform bridge once and translates load failures into [NativeFailureException]. */
internal class WhisperBridgeHolder(private val factory: () -> NativeWhisperBridge) {
    private val ref = AtomicReference<NativeWhisperBridge?>(null)

    fun get(): NativeWhisperBridge {
        ref.load()?.let { return it }
        val created = try {
            factory()
        } catch (e: InferenceException) {
            throw e
        } catch (t: Throwable) {
            throw NativeFailureException(
                message = "Failed to load the Kggml whisper native library: ${t.message ?: t::class.simpleName}",
                cause = t,
            )
        }
        // Racing first calls may both create a bridge; they are stateless views of the same native library.
        return if (ref.compareAndSet(null, created)) created else ref.load() ?: created
    }

    companion object {
        val platform: WhisperBridgeHolder = WhisperBridgeHolder(::createPlatformWhisperBridge)
    }
}

/** Builds the typed exception for a non-OK native [status], with status name and native diagnostic attached. */
internal fun NativeWhisperBridge.nativeError(
    status: Int,
    operation: String,
    backend: ComputeBackend? = null,
): InferenceException {
    val detail = runCatching { lastError() }.getOrDefault("")
    val name = runCatching { statusName(status) }.getOrDefault("KGGML_STATUS_$status")
    val message = buildString {
        append(operation).append(" failed: ").append(name).append(" (").append(status).append(')')
        if (detail.isNotEmpty()) append(": ").append(detail)
    }
    return InferenceException.fromNativeError(status, message, backend)
}

/** Throws [nativeError] unless [status] is OK. Must be called right after the native call. */
internal fun NativeWhisperBridge.check(status: Int, operation: String, backend: ComputeBackend? = null) {
    if (status != WhisperStatus.OK) throw nativeError(status, operation, backend)
}
