package com.donfuldauer.kggml.docs

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.diffusion.DiffusionImage
import com.donfuldauer.kggml.upscaler.ImageUpscaler
import com.donfuldauer.kggml.upscaler.UpscalerImage

// README.md snippets for :kggml-upscaler. Compiled by :docs-snippets; see build.gradle.kts.

internal fun upscalerUpscale(esrganPath: String) {
    // snippet:start upscaler-upscale
    // kggml-upscaler is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun upscale(image: DiffusionImage): UpscalerImage =
        // esrganPath: e.g. RealESRGAN_x4plus_anime_6B.pth; the model decides the factor (upscaler.scale).
        ImageUpscaler(esrganPath, BackendConfig.DEFAULT).use { upscaler ->
            // An RGB DiffusionImage (or any RGB8 bytes) converts without a copy.
            upscaler.upscaleImage(UpscalerImage(image.width, image.height, image.pixels)) { progress ->
                println("tile ${progress.tile}/${progress.totalTiles}")
            }
        }
    // snippet:end upscaler-upscale
    check(::upscale.name.isNotEmpty())
}
