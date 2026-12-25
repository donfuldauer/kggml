package com.donfuldauer.kggml.llama.multimodal

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.NativeErrorCode
import com.donfuldauer.kggml.core.NativeFailureException
import kotlin.concurrent.atomics.AtomicReference

/**
 * Raw, 1:1 view of the `kggml_llama_mtmd_tts.h` C ABI, implemented by the JNI bridge, the Kotlin/Native cinterop bridge
 * and by fakes in tests. Translation into typed exceptions happens once, in [SpeechSynthesizer].
 *
 * Contract: [lastError] is thread-local and must be read right after the failing call. Every method taking a handle
 * except [requestAbort] is called on the owning synthesizer's serial dispatcher.
 */
internal interface NativeSpeechBridge {
    fun lastError(): String

    fun load(params: RawSpeechParams): RawSpeechHandle

    fun free(tts: Long)

    fun info(tts: Long): RawSpeechInfo

    fun begin(tts: Long, text: String, options: RawSpeechOptions): Int

    fun next(tts: Long): RawSpeechChunk

    /** Lock-free, any thread. */
    fun requestAbort(tts: Long)

    fun clearAbort(tts: Long)
}

/** `kggml_llama_mtmd_tts_params`, plus the two files. */
internal data class RawSpeechParams(
    val modelPath: String,
    val projectorPath: String,
    val backend: Int,
    val gpuLayers: Int,
    val threads: Int,
    val flashAttention: Int,
    val useMmap: Boolean,
)

/** A status code plus an opaque handle (`0` unless [status] is OK). */
internal data class RawSpeechHandle(val status: Int, val handle: Long = 0L)

/** `kggml_llama_mtmd_tts_info`, with the voice names. */
internal data class RawSpeechInfo(
    val status: Int,
    val sampleRate: Int = 0,
    val voices: List<String> = emptyList(),
    val speakerReference: Boolean = false,
)

/** `kggml_llama_mtmd_tts_options`: [speaker] is the caller's samples (pinned or copied natively for the call only). */
internal class RawSpeechOptions(
    val voice: String?,
    val speaker: FloatArray?,
    val speakerRate: Int,
    val language: String?,
    /** The `uint32_t` seed; [RANDOM_SEED] = random. */
    val seed: Int,
) {
    companion object {
        /** `UINT32_MAX`. */
        const val RANDOM_SEED: Int = -1

        fun of(options: SpeechOptions): RawSpeechOptions = RawSpeechOptions(
            voice = options.voice,
            speaker = options.speakerReference?.samples,
            speakerRate = options.speakerReference?.sampleRate ?: 0,
            language = options.language,
            seed = options.seed ?: RANDOM_SEED,
        )
    }
}

/** `kggml_llama_mtmd_tts_next()`: the new [samples] (copied, may be empty) and whether the segment is [done]. */
internal class RawSpeechChunk(val status: Int, val samples: FloatArray, val done: Boolean)

private const val BACKEND_KIND_COREML = 3
private const val BACKEND_KIND_OPENCL = 4

/** `kggml_backend_kind` of the resolved [backend]. */
internal fun speechBackendKind(backend: ComputeBackend): Int = when (backend) {
    ComputeBackend.CPU_ONLY -> 0
    ComputeBackend.GPU_METAL -> 1
    ComputeBackend.GPU_VULKAN -> 2
    ComputeBackend.NPU_COREML -> BACKEND_KIND_COREML
    ComputeBackend.GPU_OPENCL -> BACKEND_KIND_OPENCL
    ComputeBackend.AUTO -> error("AUTO must be resolved before reaching native code")
}

/** The platform's bridge; its libraries are loaded by [LlamaMultimodal.install]. */
internal expect fun platformSpeechBridge(): NativeSpeechBridge

/** Creates the bridge on first use and turns load failures into [NativeFailureException]. */
internal class SpeechBridgeHolder(private val factory: () -> NativeSpeechBridge) {
    private val ref = AtomicReference<NativeSpeechBridge?>(null)

    fun get(): NativeSpeechBridge {
        ref.load()?.let { return it }
        val created = runCatching(factory).getOrElse { failure ->
            throw failure as? InferenceException ?: NativeFailureException(
                message = "Failed to load the Kggml multimodal native library: ${failure.message ?: failure::class.simpleName}",
                cause = failure,
            )
        }
        // Racing first calls may both create a bridge; they are stateless views of the same native library.
        return if (ref.compareAndSet(null, created)) created else ref.load() ?: created
    }

    companion object {
        val platform: SpeechBridgeHolder = SpeechBridgeHolder {
            LlamaMultimodal.install()
            platformSpeechBridge()
        }
    }
}

/** Builds the typed exception for a non-OK native [status] of [operation], with the native diagnostic attached. */
internal fun NativeSpeechBridge.nativeError(status: Int, operation: String, backend: ComputeBackend? = null): InferenceException {
    val detail = runCatching { lastError() }.getOrDefault("")
    val message = "$operation failed: ${NativeErrorCode.fromCode(status)} ($status)" + if (detail.isEmpty()) "" else ": $detail"
    return InferenceException.fromNativeError(status, message, backend)
}
