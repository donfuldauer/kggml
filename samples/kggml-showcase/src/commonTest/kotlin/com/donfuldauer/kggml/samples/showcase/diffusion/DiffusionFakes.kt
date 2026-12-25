package com.donfuldauer.kggml.samples.showcase.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.diffusion.DiffusionEvent
import com.donfuldauer.kggml.diffusion.DiffusionGenerationParams
import com.donfuldauer.kggml.diffusion.DiffusionImage
import com.donfuldauer.kggml.diffusion.DiffusionPhase
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/**
 * Deterministic generator: emits `Progress(0..steps)` (each step preceded by a `Preview` of [fakeImage] with the
 * step as seed when `params.preview` asks for one) then a `width x height` RGB image whose pixels derive from the
 * seed. With [stepGate] set, every step after the first waits for an element from the channel.
 */
class FakeImageGenerator(
    override val modelPath: String,
    val requested: BackendConfig,
    var stepGate: Channel<Unit>? = null,
    var failAtStep: Int? = null,
    var failure: InferenceException? = null,
    override var dimensionMultiple: Int = 64,
    override var backendFallbackReason: String? = null,
    override var activeDeviceName: String? = null,
    /** What the device profile filled in; `null` reports the requested configuration unchanged. */
    var profileConfig: BackendConfig? = null,
) : ImageGenerator {
    val requests = mutableListOf<DiffusionGenerationParams>()

    /** The init image (the same instance the studio passed) and strength of each [refine] request. */
    val refines = mutableListOf<Pair<DiffusionImage, Float>>()
    var closed = false
        private set
    var awaitedClose = false
        private set
    override val config: BackendConfig get() = profileConfig ?: requested

    override val activeBackend: ComputeBackend
        get() = if (config.backend == ComputeBackend.CPU_ONLY) ComputeBackend.CPU_ONLY else ComputeBackend.GPU_METAL
    override val usesGpu: Boolean get() = activeBackend != ComputeBackend.CPU_ONLY
    override val estimatedBytes: Long = 2000

    override fun generate(params: DiffusionGenerationParams): Flow<DiffusionEvent> {
        // Like DiffusionEngine.generate: a size the model cannot produce fails at once, before any native work.
        require(params.width % dimensionMultiple == 0 && params.height % dimensionMultiple == 0) {
            "width and height must be multiples of $dimensionMultiple for this model (DiffusionModelInfo.dimensionMultiple), " +
                "got ${params.width}x${params.height}"
        }
        return steps(params)
    }

    override fun refine(params: DiffusionGenerationParams, initImage: DiffusionImage, strength: Float): Flow<DiffusionEvent> {
        require(initImage.width == params.width && initImage.height == params.height) { "initImage size" }
        refines += initImage to strength
        return steps(params, encodeTiles = 1)
    }

    @OptIn(ExperimentalKggmlApi::class)
    private fun steps(params: DiffusionGenerationParams, encodeTiles: Int = 0): Flow<DiffusionEvent> = flow {
        requests += params
        for (tile in 0..encodeTiles) {
            if (encodeTiles > 0) emit(DiffusionEvent.Progress(DiffusionPhase.VAE_ENCODE_TILES, tile, encodeTiles, 0f))
        }
        emit(DiffusionEvent.Progress(DiffusionPhase.DENOISING, 0, params.sampleSteps, 0f))
        for (step in 1..params.sampleSteps) {
            stepGate?.receive()
            if (step == failAtStep) {
                emit(DiffusionEvent.Error(failure!!))
                return@flow
            }
            params.preview?.takeIf { step % it.everySteps == 0 }?.let {
                emit(DiffusionEvent.Preview(step, params.sampleSteps, fakeImage(params.width, params.height, step.toLong())))
            }
            emit(DiffusionEvent.Progress(DiffusionPhase.DENOISING, step, params.sampleSteps, 0.5f))
        }
        emit(DiffusionEvent.Completed(fakeImage(params.width, params.height, params.seed)))
    }

    override suspend fun closeAndAwait() {
        awaitedClose = true
        close()
    }

    override fun close() {
        closed = true
    }
}

fun fakeImage(width: Int, height: Int, seed: Long): DiffusionImage =
    DiffusionImage(width, height, 3, ByteArray(width * height * 3) { i -> ((i + seed) % 251).toByte() })

/** What [FakeImageGeneratorFactory.edgesOf] returns: every byte inverted. */
fun fakeEdges(image: DiffusionImage): DiffusionImage =
    DiffusionImage(image.width, image.height, 3, ByteArray(image.pixels.size) { (255 - image.pixels[it]).toByte() })

class FakeImageGeneratorFactory(
    var failure: Throwable? = null,
    private val configure: (FakeImageGenerator) -> Unit = {},
) : ImageGeneratorFactory {
    val opened = mutableListOf<FakeImageGenerator>()

    /** The `controlNetPath` of each [open]. */
    val controlNets = mutableListOf<String?>()

    /** Thrown by [edgesOf] when set. */
    var edgesFailure: Throwable? = null

    override fun edgesOf(image: DiffusionImage): DiffusionImage {
        edgesFailure?.let { throw it }
        return fakeEdges(image)
    }

    override suspend fun open(modelPath: String, config: BackendConfig, controlNetPath: String?): ImageGenerator {
        controlNets += controlNetPath
        failure?.let { throw it }
        return FakeImageGenerator(modelPath, config).also(configure).also { opened += it }
    }
}

/**
 * Deterministic upscaler: emits `Tile(0..tiles)` then a nearest-neighbour [scale]x copy of the input (`fakeUpscaled`).
 * With [tileGate] set, every tile after the first waits for an element from the channel; [failAtTile] reports
 * [failure] (thrown from the flow, as `EsrganResultUpscaler` does with an `UpscaleEvent.Error`) instead of that tile.
 */
class FakeResultUpscaler(
    override val modelPath: String,
    val requested: BackendConfig,
    override var scale: Int = 4,
    var tiles: Int = 4,
    var tileGate: Channel<Unit>? = null,
    var failAtTile: Int? = null,
    var failure: InferenceException? = null,
) : ResultUpscaler {
    /** Every image passed to [upscale] (the same instance the studio passed). */
    val inputs = mutableListOf<DiffusionImage>()
    var closed = false
        private set
    override val activeBackend: ComputeBackend
        get() = if (requested.backend == ComputeBackend.CPU_ONLY) ComputeBackend.CPU_ONLY else ComputeBackend.GPU_METAL
    override val estimatedBytes: Long = 300

    override fun upscale(image: DiffusionImage): Flow<UpscaleStep> = flow {
        inputs += image
        emit(UpscaleStep.Tile(0, tiles, 0f))
        for (tile in 1..tiles) {
            tileGate?.receive()
            if (tile == failAtTile) throw failure!!
            emit(UpscaleStep.Tile(tile, tiles, 0.25f))
        }
        emit(UpscaleStep.Done(fakeUpscaled(image, scale)))
    }

    override fun close() {
        closed = true
    }
}

/** [image] (RGB) enlarged [scale] times by repeating every pixel: what [FakeResultUpscaler] returns. */
fun fakeUpscaled(image: DiffusionImage, scale: Int): DiffusionImage {
    val width = image.width * scale
    val pixels = ByteArray(width * image.height * scale * 3) { i ->
        val pixel = i / 3
        val x = (pixel % width) / scale
        val y = (pixel / width) / scale
        image.pixels[(y * image.width + x) * 3 + i % 3]
    }
    return DiffusionImage(width, image.height * scale, 3, pixels)
}

class FakeResultUpscalerFactory(
    var failure: Throwable? = null,
    private val configure: (FakeResultUpscaler) -> Unit = {},
) : ResultUpscalerFactory {
    val opened = mutableListOf<FakeResultUpscaler>()

    override suspend fun open(modelPath: String, config: BackendConfig): ResultUpscaler {
        failure?.let { throw it }
        return FakeResultUpscaler(modelPath, config).also(configure).also { opened += it }
    }
}
