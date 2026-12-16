package com.donfuldauer.kggml.upscaler

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.ConcurrentSet
import com.donfuldauer.kggml.testing.FakeBackendDiagnostics
import com.donfuldauer.kggml.testing.NativeWorkGate
import com.donfuldauer.kggml.testing.update
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.plusAssign

/** Opens an [ImageUpscaler] on [bridge]: the common entry point of the upscaler tests. */
internal suspend fun openTestUpscaler(
    bridge: NativeUpscalerBridge,
    config: BackendConfig = BackendConfig.CPU,
    available: Set<ComputeBackend> = setOf(ComputeBackend.CPU_ONLY),
    options: ImageUpscalerOptions = ImageUpscalerOptions(),
    modelPath: String = "/models/RealESRGAN_x4plus_anime_6B.pth",
    dispatcherFactory: SerialDispatcherFactory = SerialDispatcherFactory.Default,
    autoExcluded: Set<ComputeBackend> = emptySet(),
    diagnostics: BackendDiagnostics = FakeBackendDiagnostics(),
): ImageUpscaler = ImageUpscaler.open(
    modelPath,
    config,
    options,
    UpscalerBridgeHolder { bridge },
    { available },
    dispatcherFactory,
    autoExcluded,
    diagnostics,
)

internal class UpscaleCall(val upscaler: Long, val input: RawImageInput, val hadListener: Boolean)

/**
 * Deterministic in-memory stand-in for the `kggml_upscaler.h` ABI.
 *
 * - [create] returns [createStatus] for the requested backend kind (default OK) and tracks the handle.
 * - [upscale] behaves like the native wrapper: a latched abort cancels before any work; then it reports `0..tiles` to
 *   the listener, calls [onTile] after each point (tests may block there, e.g. until an abort is requested) and stops
 *   with CANCELLED at the first point after an abort was latched. On success it "allocates" a native image, copies a
 *   nearest-neighbour upscale of the input out of it and "frees" it, so tests can assert that no image buffer leaks.
 * - Every handle is tracked so tests can assert that each upscaler is freed exactly once.
 */
internal class FakeUpscalerBridge(
    /** Status returned by create per requested backend kind. */
    val createStatus: (backendKind: Int) -> Int = { UpscalerStatus.OK },
    /** The [lastError] text a failed create leaves (the native layer's message). */
    val createError: (backendKind: Int) -> String = { "create failed for backend $it" },
    /** The model's factor reported by info. */
    var scale: Int = 4,
    /** Effective backend reported by info (`null` = the requested one). */
    var reportedBackend: Int? = null,
    /** Simulated tiles per upscale (`0` = one graph, no progress). */
    var tiles: Int = 4,
    /** Invoked inside upscale after each progress point (may block or request an abort). */
    var onTile: (FakeUpscalerBridge, Long, Int) -> Unit = { _, _, _ -> },
    /** Forced status of upscale after the tiles ran (e.g. NATIVE_FAILURE / OUT_OF_MEMORY). */
    var upscaleStatus: Int = UpscalerStatus.OK,
    /** Overrides the produced image dimensions (to simulate a misbehaving native layer). */
    var imageDims: ((RawImageInput) -> Triple<Int, Int, Int>)? = null,
) : NativeUpscalerBridge {
    private val nextHandle = AtomicInt(2000)
    private val liveRef = ConcurrentSet<Long>()
    private val aborts = ConcurrentSet<Long>()
    private val backendOf = AtomicReference<Map<Long, Int>>(emptyMap())

    val creates = ConcurrentLog<RawUpscalerParams>()
    val upscales = ConcurrentLog<UpscaleCall>()
    val frees = ConcurrentLog<Long>()
    val clears = AtomicInt(0)
    val imagesAllocated = AtomicInt(0)
    val imagesFreed = AtomicInt(0)
    val cancelledAtTile = ConcurrentLog<Int>()
    var lastErrorText = ""

    /** Every progress point of an upscale passes through it (call counts, blocking until aborted). */
    val gate = NativeWorkGate()

    val live: Set<Long> get() = liveRef.items

    override fun moduleVersion(): String = "1.0.0"

    override fun upstreamVersion(): String = "fake-sd"

    override fun upstreamCommit(): String = "0".repeat(40)

    override fun statusName(status: Int): String = "KGGML_STATUS_$status"

    override fun lastError(): String = lastErrorText

    override fun create(params: RawUpscalerParams): RawHandleResult {
        creates.add(params)
        val status = createStatus(params.backend)
        if (status != UpscalerStatus.OK) {
            lastErrorText = createError(params.backend)
            return RawHandleResult(status, 0L)
        }
        val handle = nextHandle.addAndFetch(1).toLong()
        backendOf.update { it + (handle to params.backend) }
        liveRef.add(handle)
        return RawHandleResult(UpscalerStatus.OK, handle)
    }

    override fun free(upscaler: Long) {
        frees.add(upscaler)
        check(upscaler in live) { "double free / unknown upscaler $upscaler" }
        liveRef.remove(upscaler)
        aborts.remove(upscaler)
    }

    override fun info(upscaler: Long): RawUpscalerInfo {
        check(upscaler in live) { "info on dead upscaler $upscaler" }
        val backend = reportedBackend ?: backendOf.load().getValue(upscaler)
        return RawUpscalerInfo(
            status = UpscalerStatus.OK,
            backend = backend,
            usesGpu = backend != UpscalerBackendKind.CPU,
            threads = 4,
            scale = scale,
            tileSize = ImageUpscalerOptions.DEFAULT_TILE_SIZE,
        )
    }

    override fun requestAbort(upscaler: Long) = aborts.add(upscaler)

    /** Invoked on the upscaler thread inside every `clearAbort`. */
    var onClearAbort: () -> Unit = {}

    override fun clearAbort(upscaler: Long) {
        clears += 1
        aborts.remove(upscaler)
        onClearAbort()
    }

    override fun abortRequested(upscaler: Long): Boolean = upscaler in aborts

    override fun upscale(upscaler: Long, input: RawImageInput, listener: UpscaleProgressListener?): RawImageResult {
        check(upscaler in live) { "upscale on dead upscaler $upscaler" }
        upscales.add(UpscaleCall(upscaler, input, listener != null))
        if (abortRequested(upscaler)) {
            lastErrorText = "an abort is latched on this upscaler"
            cancelledAtTile.add(-1)
            return RawImageResult(UpscalerStatus.CANCELLED)
        }
        return gate.run({ abortRequested(upscaler) }) { render(upscaler, input, listener) }
    }

    private fun render(upscaler: Long, input: RawImageInput, listener: UpscaleProgressListener?): RawImageResult {
        if (tiles > 0) {
            for (tile in 0..tiles) {
                listener?.onProgress(tile, tiles, 0.25f)
                onTile(this, upscaler, tile)
                if (abortRequested(upscaler)) {
                    lastErrorText = "upscale aborted at tile $tile/$tiles"
                    cancelledAtTile.add(tile)
                    return RawImageResult(UpscalerStatus.CANCELLED)
                }
            }
        }
        if (upscaleStatus != UpscalerStatus.OK) {
            lastErrorText = "forced failure"
            return RawImageResult(upscaleStatus)
        }
        val (w, h, c) = imageDims?.invoke(input) ?: Triple(input.width * scale, input.height * scale, 3)
        imagesAllocated += 1
        try {
            return RawImageResult(UpscalerStatus.OK, w, h, c, nearest(input, w, h, c))
        } finally {
            imagesFreed += 1 // kggml_upscaler_image_free()
        }
    }

    companion object {
        /** A nearest-neighbour resize of [input] to [width] x [height] x [channels] (as the native test hook). */
        fun nearest(input: RawImageInput, width: Int, height: Int, channels: Int): ByteArray {
            val out = ByteArray(maxOf(0, width * height * channels))
            if (width <= 0 || height <= 0) return out
            var i = 0
            for (y in 0 until height) {
                for (x in 0 until width) {
                    val sx = x * input.width / width
                    val sy = y * input.height / height
                    for (k in 0 until channels) {
                        out[i++] = input.pixels[(sy * input.width + sx) * input.channels + k % input.channels]
                    }
                }
            }
            return out
        }

        /** A deterministic RGB test image: pixel (x, y) = (16x, 16y, 8(x + y)) & 255. */
        fun rgb(width: Int, height: Int): UpscalerImage {
            val pixels = ByteArray(width * height * 3)
            for (y in 0 until height) {
                for (x in 0 until width) {
                    val o = (y * width + x) * 3
                    pixels[o] = (x * 16).toByte()
                    pixels[o + 1] = (y * 16).toByte()
                    pixels[o + 2] = ((x + y) * 8).toByte()
                }
            }
            return UpscalerImage(width, height, pixels)
        }
    }
}
