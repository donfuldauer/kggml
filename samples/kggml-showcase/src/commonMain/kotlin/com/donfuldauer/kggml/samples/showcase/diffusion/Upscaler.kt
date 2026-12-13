package com.donfuldauer.kggml.samples.showcase.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.diffusion.DiffusionImage
import com.donfuldauer.kggml.models.defaultModelFileSystem
import com.donfuldauer.kggml.samples.showcase.models.ReleasableEngine
import com.donfuldauer.kggml.upscaler.ImageUpscaler
import com.donfuldauer.kggml.upscaler.UpscaleEvent
import com.donfuldauer.kggml.upscaler.UpscalerImage
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.transform

/** One step of an upscale: a tile finished ([Tile]) or the upscaled image ([Done]). Failures are thrown. */
sealed interface UpscaleStep {
    /** `UpscaleEvent.Progress`: [tile] of [totalTiles] tiles done (`0` when the first one starts). */
    data class Tile(val tile: Int, val totalTiles: Int, val secondsPerTile: Float) : UpscaleStep

    /** The upscaled RGB image (`width * scale x height * scale`). */
    data class Done(val image: DiffusionImage) : UpscaleStep
}

/** A loaded ESRGAN model used by the Diffusion Image Studio's "Upscale" action ([EsrganResultUpscaler] in the app). */
interface ResultUpscaler : ReleasableEngine {
    val modelPath: String

    /** The model's upscale factor (1, 2 or 4; `ImageUpscaler.scale`). */
    val scale: Int

    /** The backend the model actually runs on (never [ComputeBackend.AUTO]). */
    val activeBackend: ComputeBackend

    /** Estimated resident bytes (the model file's size). */
    val estimatedBytes: Long

    /**
     * Upscales [image] (RGB) as tile progress followed by the upscaled image; a failure is thrown from the flow.
     *
     * @throws IllegalArgumentException at once when the output would be too large.
     */
    fun upscale(image: DiffusionImage): Flow<UpscaleStep>
}

/** Opens [ResultUpscaler]s; may block on native model loading (called on the I/O dispatcher). */
fun interface ResultUpscalerFactory {
    suspend fun open(modelPath: String, config: BackendConfig): ResultUpscaler
}

/** Production [ResultUpscalerFactory] backed by `:kggml-upscaler`. */
object EsrganResultUpscalerFactory : ResultUpscalerFactory {
    @OptIn(ExperimentalKggmlApi::class)
    override suspend fun open(modelPath: String, config: BackendConfig): ResultUpscaler {
        val upscaler = ImageUpscaler(modelPath, config)
        // The weights are converted to F16 while loading: the file size is a fair upper bound of what stays resident.
        val estimate = runCatching { defaultModelFileSystem().size(modelPath) }.getOrDefault(0L).coerceAtLeast(0)
        return EsrganResultUpscaler(upscaler, estimate)
    }
}

/** [ResultUpscaler] over an [ImageUpscaler]. */
@OptIn(ExperimentalKggmlApi::class)
class EsrganResultUpscaler(private val upscaler: ImageUpscaler, override val estimatedBytes: Long) : ResultUpscaler {
    override val modelPath: String get() = upscaler.modelPath
    override val scale: Int get() = upscaler.scale
    override val activeBackend: ComputeBackend get() = upscaler.activeBackend

    // Both image types are packed RGB8, row-major: the pixel arrays are shared, never copied.
    override fun upscale(image: DiffusionImage): Flow<UpscaleStep> {
        require(image.channels == DiffusionStudioController.RGB_CHANNELS) {
            "only RGB images can be upscaled, got ${image.channels} channels"
        }
        return upscaler.upscale(UpscalerImage(image.width, image.height, image.pixels)).transform { event ->
            when (event) {
                is UpscaleEvent.Progress -> emit(UpscaleStep.Tile(event.tile, event.totalTiles, event.secondsPerTile))
                is UpscaleEvent.Completed -> {
                    val out = event.image
                    emit(UpscaleStep.Done(DiffusionImage(out.width, out.height, DiffusionStudioController.RGB_CHANNELS, out.pixels)))
                }
                is UpscaleEvent.Error -> throw event.exception
            }
        }
    }

    override suspend fun closeAndAwait() = upscaler.closeAndAwait()

    override fun close() = upscaler.close()
}
