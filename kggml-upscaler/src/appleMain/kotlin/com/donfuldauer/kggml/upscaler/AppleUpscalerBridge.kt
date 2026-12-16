package com.donfuldauer.kggml.upscaler

import cnames.structs.kggml_upscaler
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_abort_requested
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_clear_abort
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_create
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_default_params
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_free
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_get_info
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_image
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_image_free
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_image_view
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_info
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_last_error
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_params
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_request_abort
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_upscale
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_upstream_commit
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_upstream_version
import com.donfuldauer.kggml.upscaler.cinterop.kggml_upscaler_version
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.StableRef
import kotlinx.cinterop.UByteVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.asStableRef
import kotlinx.cinterop.cstr
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.staticCFunction
import kotlinx.cinterop.toCPointer
import kotlinx.cinterop.toKString
import kotlinx.cinterop.toLong
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value

/**
 * [NativeUpscalerBridge] calling the `kggml_upscaler.h` C ABI directly through Kotlin/Native cinterop.
 *
 * The input pixels are pinned (`usePinned`, which does not block the GC) for the call and read in place, never
 * copied. The upscaled RGB8 image is copied into a `ByteArray` and its native buffer is released with
 * `kggml_upscaler_image_free()` in a `finally`, so it never outlives the call. Progress reaches the
 * [UpscaleProgressListener] through a [StableRef] passed as `user_data` (disposed on every path). Every C entry point
 * catches C++ exceptions and returns a status code, so nothing can unwind into Kotlin/Native frames. The library is
 * linked statically through this module's klib (`libkggml_upscaler.a`), so there is nothing to load at runtime.
 */
@OptIn(ExperimentalForeignApi::class)
@Suppress("TooManyFunctions") // One function per C ABI entry point.
internal object AppleUpscalerBridge : NativeUpscalerBridge {
    override fun moduleVersion(): String = kggml_upscaler_version()?.toKString().orEmpty()

    override fun upstreamVersion(): String = kggml_upscaler_upstream_version()?.toKString().orEmpty()

    override fun upstreamCommit(): String = kggml_upscaler_upstream_commit()?.toKString().orEmpty()

    override fun statusName(status: Int): String = STATUS_NAMES[status] ?: "KGGML_STATUS_$status"

    override fun lastError(): String = kggml_upscaler_last_error()?.toKString().orEmpty()

    override fun create(params: RawUpscalerParams): RawHandleResult = memScoped {
        // An embedded NUL would cut the C string short and load the file its prefix names (rejected as by the JNI bridge).
        if ('\u0000' in params.modelPath) return@memScoped RawHandleResult(UpscalerStatus.INVALID_ARGUMENT, 0L)
        val p = alloc<kggml_upscaler_params>()
        val defaults = kggml_upscaler_default_params(p.ptr).toInt()
        if (defaults != UpscalerStatus.OK) return@memScoped RawHandleResult(defaults, 0L)
        p.model_path = params.modelPath.cstr.ptr
        p.backend = params.backend
        p.gpu_device = params.gpuDevice
        p.n_threads = params.threads
        p.tile_size = params.tileSize
        p.offload_params_to_cpu = if (params.offloadParamsToCpu) 1 else 0
        val out = alloc<CPointerVar<kggml_upscaler>>()
        val status = kggml_upscaler_create(p.ptr, out.ptr).toInt()
        RawHandleResult(status, if (status == UpscalerStatus.OK) out.value.toLong() else 0L)
    }

    override fun free(upscaler: Long) = kggml_upscaler_free(upscalerPtr(upscaler))

    override fun info(upscaler: Long): RawUpscalerInfo = memScoped {
        val info = alloc<kggml_upscaler_info>()
        val status = kggml_upscaler_get_info(upscalerPtr(upscaler), info.ptr).toInt()
        if (status != UpscalerStatus.OK) return@memScoped RawUpscalerInfo(status)
        RawUpscalerInfo(
            status = status,
            backend = info.backend,
            usesGpu = info.uses_gpu != 0,
            threads = info.n_threads,
            scale = info.scale,
            tileSize = info.tile_size,
        )
    }

    override fun requestAbort(upscaler: Long) = kggml_upscaler_request_abort(upscalerPtr(upscaler))

    override fun clearAbort(upscaler: Long) = kggml_upscaler_clear_abort(upscalerPtr(upscaler))

    override fun abortRequested(upscaler: Long): Boolean = kggml_upscaler_abort_requested(upscalerPtr(upscaler)) != 0

    override fun upscale(upscaler: Long, input: RawImageInput, listener: UpscaleProgressListener?): RawImageResult =
        memScoped {
            val view = alloc<kggml_upscaler_image_view>()
            val image = alloc<kggml_upscaler_image>()
            // The listener reaches the C callback as a StableRef; disposed on every path once the call returns.
            val ref = listener?.let { StableRef.create(ProgressForward(upscaler, it)) }
            try {
                val status = input.pixels.usePinned { pinned ->
                    view.data = pinned.addressOf(0).reinterpret<UByteVar>()
                    view.width = input.width.toUInt()
                    view.height = input.height.toUInt()
                    view.channels = input.channels.toUInt()
                    kggml_upscaler_upscale(
                        upscalerPtr(upscaler),
                        view.ptr,
                        if (ref != null) progressCallback else null,
                        null,
                        ref?.asCPointer(),
                        image.ptr,
                    ).toInt()
                }
                if (status != UpscalerStatus.OK) return@memScoped RawImageResult(status)
                copyImage(image)
            } finally {
                ref?.dispose()
                kggml_upscaler_image_free(image.ptr) // no-op for a zeroed (failed) image
            }
        }

    /** Copies the RGB8 pixels of [image] into a `ByteArray` (the caller frees the native buffer). */
    private fun copyImage(image: kggml_upscaler_image): RawImageResult {
        val width = image.width.toInt()
        val height = image.height.toInt()
        val channels = image.channels.toInt()
        val size = width.toLong() * height * channels
        val data = image.data
        if (data == null || size <= 0L || size > Int.MAX_VALUE) return RawImageResult(UpscalerStatus.NATIVE_FAILURE)
        val pixels = data.reinterpret<ByteVar>().readBytes(size.toInt())
        return RawImageResult(UpscalerStatus.OK, width, height, channels, pixels)
    }

    private fun upscalerPtr(handle: Long): CPointer<kggml_upscaler>? = handle.toCPointer()

    // kggml_status_name() is bound by :kggml-runtime's cinterop, not this one.
    private val STATUS_NAMES: Map<Int, String> = mapOf(
        0 to "KGGML_STATUS_OK",
        1 to "KGGML_STATUS_MODEL_LOAD_FAILED",
        2 to "KGGML_STATUS_INVALID_ARGUMENT",
        3 to "KGGML_STATUS_BACKEND_UNAVAILABLE",
        4 to "KGGML_STATUS_OUT_OF_MEMORY",
        5 to "KGGML_STATUS_CANCELLED",
        6 to "KGGML_STATUS_NATIVE_FAILURE",
        100 to "KGGML_STATUS_NOT_INITIALIZED",
        101 to "KGGML_STATUS_BUFFER_TOO_SMALL",
        102 to "KGGML_STATUS_UNKNOWN",
    )
}

/** `user_data` of [progressCallback]: the listener plus the upscaler to abort if it throws. */
private class ProgressForward(val upscaler: Long, val listener: UpscaleProgressListener)

/**
 * `kggml_upscaler_progress_callback` forwarding to the [UpscaleProgressListener] passed as a [StableRef] in
 * `user_data`. Runs on the thread inside `kggml_upscaler_upscale()`; a Kotlin exception must never unwind into C++, so
 * a throwing listener latches an abort instead (the upscale stops at its next tile boundary).
 */
@OptIn(ExperimentalForeignApi::class)
private val progressCallback = staticCFunction { tile: Int, total: Int, secondsPerTile: Float, userData: COpaquePointer? ->
    val forward = userData?.asStableRef<ProgressForward>()?.get()
    if (forward != null) {
        try {
            forward.listener.onProgress(tile, total, secondsPerTile)
        } catch (_: Throwable) {
            kggml_upscaler_request_abort(forward.upscaler.toCPointer<kggml_upscaler>())
        }
    }
}

internal actual fun createPlatformUpscalerBridge(): NativeUpscalerBridge = AppleUpscalerBridge

/** iOS and macOS (Kotlin/Native): `AUTO` keeps the Metal → CPU order. */
internal actual fun platformUpscalerAutoExcludedBackends(): Set<ComputeBackend> = emptySet()
