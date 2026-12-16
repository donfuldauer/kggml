package com.donfuldauer.kggml.upscaler

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.NativeFailureException
import kotlin.concurrent.atomics.AtomicReference

/**
 * Raw, 1:1 view of the `kggml_upscaler.h` C ABI.
 *
 * Implemented by the JNI bridge (Android, JVM Desktop), the Kotlin/Native cinterop bridge (iOS, macOS), and by fakes
 * in tests. Methods return raw native values (status codes, opaque `Long` handles); translation into Kotlin types and
 * typed exceptions happens once, in [ImageUpscaler].
 *
 * [upscale] copies the RGB8 result into a `ByteArray` and **always** releases the native buffer with
 * `kggml_upscaler_image_free()` before returning, on every path.
 *
 * Contract: [lastError] must be called on the same thread, immediately after the failing call (the native diagnostic
 * message is thread-local). Every method taking a handle except [requestAbort] and [abortRequested] must be called from
 * the owning upscaler's serial dispatcher.
 */
@Suppress("TooManyFunctions") // One function per C ABI entry point.
internal interface NativeUpscalerBridge {
    fun moduleVersion(): String

    fun upstreamVersion(): String

    fun upstreamCommit(): String

    fun statusName(status: Int): String

    fun lastError(): String

    fun create(params: RawUpscalerParams): RawHandleResult

    fun free(upscaler: Long)

    fun info(upscaler: Long): RawUpscalerInfo

    /** Lock-free, any thread. */
    fun requestAbort(upscaler: Long)

    fun clearAbort(upscaler: Long)

    /** Lock-free, any thread. */
    fun abortRequested(upscaler: Long): Boolean

    /**
     * `kggml_upscaler_upscale()`. [input]'s pixels are the caller's array: the bridge passes it to native code without
     * a Kotlin-side copy. [listener] receives every tile on the calling thread while the call runs. Abort is driven by
     * the upscaler's latched abort flag ([requestAbort]); no abort callback is used.
     */
    fun upscale(upscaler: Long, input: RawImageInput, listener: UpscaleProgressListener?): RawImageResult
}

/**
 * Receives `kggml_upscaler_progress_callback` notifications on the thread running [NativeUpscalerBridge.upscale].
 * Implementations must not throw; a throwable is treated as an abort request by the bridges.
 *
 * The JNI bridge invokes [onProgress] by name (signature `(IIF)V`); keep it stable.
 */
internal fun interface UpscaleProgressListener {
    fun onProgress(tile: Int, totalTiles: Int, secondsPerTile: Float)
}

/** `kggml_upscaler_params`. */
internal data class RawUpscalerParams(
    val modelPath: String,
    val backend: Int,
    val gpuDevice: Int,
    val threads: Int,
    val tileSize: Int,
    val offloadParamsToCpu: Boolean,
)

/** `kggml_upscaler_info`. */
internal data class RawUpscalerInfo(
    val status: Int,
    val backend: Int = 0,
    val usesGpu: Boolean = false,
    val threads: Int = 0,
    val scale: Int = 0,
    val tileSize: Int = 0,
)

/**
 * A `kggml_upscaler_image_view`: [pixels] is the caller's [UpscalerImage.pixels] **instance**, never a copy (rule 4).
 * The JNI bridge copies it natively before the call; the Kotlin/Native bridge pins it for the call.
 */
internal class RawImageInput(val width: Int, val height: Int, val channels: Int, val pixels: ByteArray) {
    companion object {
        fun of(image: UpscalerImage): RawImageInput =
            RawImageInput(image.width, image.height, UpscalerImage.CHANNELS, image.pixels)
    }
}

/** A status code plus an opaque handle (`0` unless [status] is OK). */
internal data class RawHandleResult(val status: Int, val handle: Long)

/** A status code plus the copied RGB8 image (empty unless [status] is OK). */
internal class RawImageResult(
    val status: Int,
    val width: Int = 0,
    val height: Int = 0,
    val channels: Int = 0,
    val pixels: ByteArray = ByteArray(0),
)

/** `kggml_status` values used by the upscaler ABI. Codes 0..6 equal `NativeErrorCode`. */
internal object UpscalerStatus {
    const val OK: Int = 0
    const val MODEL_LOAD_FAILED: Int = 1
    const val INVALID_ARGUMENT: Int = 2
    const val BACKEND_UNAVAILABLE: Int = 3
    const val OUT_OF_MEMORY: Int = 4
    const val CANCELLED: Int = 5
    const val NATIVE_FAILURE: Int = 6
}

/** `kggml_backend_kind` values, as consumed by `kggml_upscaler_params.backend`. */
internal object UpscalerBackendKind {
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
internal expect fun createPlatformUpscalerBridge(): NativeUpscalerBridge

/** Lazily creates the platform bridge once and translates load failures into [NativeFailureException]. */
internal class UpscalerBridgeHolder(private val factory: () -> NativeUpscalerBridge) {
    private val ref = AtomicReference<NativeUpscalerBridge?>(null)

    fun get(): NativeUpscalerBridge {
        ref.load()?.let { return it }
        val created = try {
            factory()
        } catch (e: InferenceException) {
            throw e
        } catch (
            @Suppress("TooGenericExceptionCaught") t: Throwable, // A library load failure (UnsatisfiedLinkError, ...), typed.
        ) {
            throw NativeFailureException(
                message = "Failed to load the Kggml upscaler native library: ${t.message ?: t::class.simpleName}",
                cause = t,
            )
        }
        // Racing first calls may both create a bridge; they are stateless views of the same native library.
        return if (ref.compareAndSet(null, created)) created else ref.load() ?: created
    }

    companion object {
        val platform: UpscalerBridgeHolder = UpscalerBridgeHolder(::createPlatformUpscalerBridge)
    }
}

/** Builds the typed exception for a non-OK native [status], with status name and native diagnostic attached. */
internal fun NativeUpscalerBridge.nativeError(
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
internal fun NativeUpscalerBridge.check(status: Int, operation: String, backend: ComputeBackend? = null) {
    if (status != UpscalerStatus.OK) throw nativeError(status, operation, backend)
}
