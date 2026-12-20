package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.NativeFailureException
import kotlin.concurrent.atomics.AtomicReference

/**
 * Raw, 1:1 view of the `kggml_transcribe.h` C ABI and of the runtime's PCM converter (`kggml_pcm.h`) the engine
 * resamples with.
 *
 * Implemented by the JNI bridge (Android, JVM Desktop), the Kotlin/Native cinterop bridge (iOS, macOS), and by fakes
 * in tests. Methods return raw native values (status codes, opaque `Long` handles, UTF-8 bytes); translation into
 * Kotlin types and typed exceptions happens once, in [TranscribeEngine].
 *
 * Audio passed to [run] and [streamFeed] is the caller's array: the bridge hands it to native code without a
 * Kotlin-side copy (the JNI bridge copies it natively before the call, so nothing is pinned during inference; the
 * cinterop bridge pins it for the call).
 *
 * Contract: [lastError] / [runtimeLastError] must be called on the same thread, immediately after the failing call
 * (the native diagnostic message is thread-local). Every method taking a context handle except [requestAbort] and
 * [abortRequested] must be called from the owning engine's serial dispatcher.
 */
@Suppress("TooManyFunctions") // One function per C ABI entry point.
internal interface NativeTranscribeBridge {
    fun moduleVersion(): String

    fun upstreamVersion(): String

    fun upstreamCommit(): String

    /** `kggml_transcribe_families()`: the compiled model families and those add-ons registered, comma-separated. */
    fun families(): String

    fun statusName(status: Int): String

    /** `kggml_transcribe_last_error()`. */
    fun lastError(): String

    /** `kggml_runtime_last_error()`: the PCM converter's diagnostic. */
    fun runtimeLastError(): String

    fun init(params: RawContextParams): RawHandleResult

    fun free(context: Long)

    fun modelInfo(context: Long): RawModelInfo

    /** Language [index] of the model (UTF-8 code), or `null` with the status on failure. */
    fun language(context: Long, index: Int): RawTextResult

    /** `kggml_transcribe_run()` on `samples[0 until count]` (16 kHz mono). [language] may be `null`. */
    fun run(context: Long, samples: FloatArray, count: Int, language: String?): Int

    /** The last run's transcript, detected language, truncation flag and segment count. */
    fun result(context: Long): RawRunResult

    fun segment(context: Long, index: Int): RawSegment

    /** `kggml_transcribe_stream_begin()`; [chunkMs] is one of the model's stream chunk sizes or `-1` (its default). */
    fun streamBegin(context: Long, language: String?, minDecodeIntervalMs: Int, chunkMs: Int): Int

    /** `kggml_transcribe_stream_chunk_count()`: how many stream chunk sizes the model offers (0: none to choose). */
    fun streamChunkCount(context: Long): RawIntResult

    /** `kggml_transcribe_stream_chunk_ms()`: stream chunk size [index] in milliseconds (index 0: the default). */
    fun streamChunkMs(context: Long, index: Int): RawIntResult

    /** Feeds `samples[offset until offset + count]` (16 kHz mono) to the active stream. */
    fun streamFeed(context: Long, samples: FloatArray, offset: Int, count: Int): RawFeedResult

    fun streamFinalize(context: Long): Int

    fun streamReset(context: Long): Int

    /** The stream's committed (append-only) and tentative text as UTF-8 bytes. */
    fun streamText(context: Long): RawStreamText

    /** Lock-free, any thread. */
    fun requestAbort(context: Long)

    fun clearAbort(context: Long)

    /** Lock-free, any thread. */
    fun abortRequested(context: Long): Boolean

    // ---- the runtime's PCM converter, always to 16 kHz mono float, sinc quality ----

    /** `kggml_pcm_resampled_length(frames, sampleRate, 16000)`, or `-1` for invalid arguments. */
    fun pcmResampledLength(frames: Long, sampleRate: Int): Long

    /** One-shot `kggml_pcm_convert()` of [frames] interleaved F32 frames of [input] into [output]. */
    fun pcmConvert(input: FloatArray, frames: Int, channels: Int, sampleRate: Int, output: FloatArray): RawIntResult

    /** `kggml_pcm_resampler_create(sampleRate, 16000, channels, F32, SINC)`. */
    fun resamplerCreate(sampleRate: Int, channels: Int): RawHandleResult

    fun resamplerFree(resampler: Long)

    /** Upper bound of the output of the next process call with [frames] input frames (flush: 0), or `-1`. */
    fun resamplerMaxOutput(resampler: Long, frames: Int): Long

    /** `kggml_pcm_resampler_process()`; [RawIntResult.value] is the number of 16 kHz samples written to [output]. */
    fun resamplerProcess(resampler: Long, input: FloatArray, frames: Int, channels: Int, output: FloatArray): RawIntResult

    /** `kggml_pcm_resampler_flush()`; [RawIntResult.value] is the number of samples written to [output]. */
    fun resamplerFlush(resampler: Long, output: FloatArray): RawIntResult
}

/** `kggml_transcribe_context_params` plus the model path. */
internal data class RawContextParams(val modelPath: String, val backend: Int, val threads: Int, val useMmap: Boolean)

/** A status code plus an opaque handle (`0` unless [status] is OK). */
internal data class RawHandleResult(val status: Int, val handle: Long)

/** A status code plus an integer value (`0` unless [status] is OK, except where documented). */
internal data class RawIntResult(val status: Int, val value: Int = 0)

/** A status code plus UTF-8 text (`null` unless [status] is OK). */
internal class RawTextResult(val status: Int, val text: ByteArray? = null)

/** `kggml_transcribe_model_*` / `_language_count` / `_detects_language` / `_supports_streaming` / `_backend_name`. */
@Suppress("LongParameterList") // One property per C ABI getter, read in one bridge call.
internal class RawModelInfo(
    val status: Int,
    val family: ByteArray = ByteArray(0),
    val variant: ByteArray = ByteArray(0),
    val backendName: ByteArray = ByteArray(0),
    val languageCount: Int = 0,
    val detectsLanguage: Boolean = false,
    val supportsStreaming: Boolean = false,
)

/** `kggml_transcribe_text` / `_detected_language` / `_truncated` / `_segment_count` of the last run. */
internal class RawRunResult(
    val status: Int,
    val text: ByteArray = ByteArray(0),
    val language: ByteArray = ByteArray(0),
    val truncated: Boolean = false,
    val segmentCount: Int = 0,
)

/** `kggml_transcribe_segment()`. */
internal class RawSegment(val status: Int, val text: ByteArray = ByteArray(0), val startMs: Long = 0, val endMs: Long = 0)

/** `kggml_transcribe_stream_feed()`: the status and whether the committed or tentative text changed. */
internal data class RawFeedResult(val status: Int, val changed: Boolean = false)

/** `kggml_transcribe_stream_text()`: committed (append-only) and tentative UTF-8 bytes. */
internal class RawStreamText(val status: Int, val committed: ByteArray = ByteArray(0), val tentative: ByteArray = ByteArray(0))

/** `kggml_status` values used by the transcribe ABI. Codes 0..6 equal `NativeErrorCode`. */
internal object TranscribeStatus {
    const val OK: Int = 0
    const val MODEL_LOAD_FAILED: Int = 1
    const val INVALID_ARGUMENT: Int = 2
    const val BACKEND_UNAVAILABLE: Int = 3
    const val OUT_OF_MEMORY: Int = 4
    const val CANCELLED: Int = 5
    const val NATIVE_FAILURE: Int = 6
    const val BUFFER_TOO_SMALL: Int = 101
}

/** `kggml_backend_kind` values, as consumed by `kggml_transcribe_context_params.backend`. */
internal object TranscribeBackendKind {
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

    /** The [ComputeBackend] of transcribe.cpp's backend name (`kggml_transcribe_backend_name()`), or `null`. */
    fun fromName(name: String): ComputeBackend? = when (name.lowercase()) {
        "cpu" -> ComputeBackend.CPU_ONLY
        "metal" -> ComputeBackend.GPU_METAL
        "vulkan" -> ComputeBackend.GPU_VULKAN
        else -> null
    }
}

/**
 * Creates the platform bridge, loading the native libraries if needed.
 *
 * @throws Throwable (typically `UnsatisfiedLinkError`) if the native library cannot be loaded.
 */
internal expect fun createPlatformTranscribeBridge(): NativeTranscribeBridge

/** Lazily creates the platform bridge once and translates load failures into [NativeFailureException]. */
internal class TranscribeBridgeHolder(private val factory: () -> NativeTranscribeBridge) {
    private val ref = AtomicReference<NativeTranscribeBridge?>(null)

    fun get(): NativeTranscribeBridge {
        ref.load()?.let { return it }
        val created = try {
            factory()
        } catch (e: InferenceException) {
            throw e
        } catch (
            @Suppress("TooGenericExceptionCaught") t: Throwable, // A library load failure (UnsatisfiedLinkError, ...), typed.
        ) {
            throw NativeFailureException(
                message = "Failed to load the Kggml transcribe native library: ${t.message ?: t::class.simpleName}",
                cause = t,
            )
        }
        // Racing first calls may both create a bridge; they are stateless views of the same native library.
        return if (ref.compareAndSet(null, created)) created else ref.load() ?: created
    }

    companion object {
        val platform: TranscribeBridgeHolder = TranscribeBridgeHolder(::createPlatformTranscribeBridge)
    }
}

/** Builds the typed exception for a non-OK native [status], with status name and native diagnostic attached. */
internal fun NativeTranscribeBridge.nativeError(
    status: Int,
    operation: String,
    backend: ComputeBackend? = null,
    detail: String = runCatching { lastError() }.getOrDefault(""),
): InferenceException {
    val name = runCatching { statusName(status) }.getOrDefault("KGGML_STATUS_$status")
    val message = buildString {
        append(operation).append(" failed: ").append(name).append(" (").append(status).append(')')
        if (detail.isNotEmpty()) append(": ").append(detail)
    }
    return InferenceException.fromNativeError(status, message, backend)
}

/** Throws [nativeError] unless [status] is OK. Must be called right after the native call. */
internal fun NativeTranscribeBridge.check(status: Int, operation: String, backend: ComputeBackend? = null) {
    if (status != TranscribeStatus.OK) throw nativeError(status, operation, backend)
}

/** Like [check] for a PCM converter call: the diagnostic is the runtime's last error. */
internal fun NativeTranscribeBridge.checkPcm(status: Int, operation: String) {
    if (status != TranscribeStatus.OK) {
        throw nativeError(status, operation, detail = runCatching { runtimeLastError() }.getOrDefault(""))
    }
}
