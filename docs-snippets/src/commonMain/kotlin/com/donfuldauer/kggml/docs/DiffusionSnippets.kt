package com.donfuldauer.kggml.docs

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.diffusion.DiffusionCache
import com.donfuldauer.kggml.diffusion.DiffusionCacheMode
import com.donfuldauer.kggml.diffusion.DiffusionControl
import com.donfuldauer.kggml.diffusion.DiffusionEngine
import com.donfuldauer.kggml.diffusion.DiffusionEngineOptions
import com.donfuldauer.kggml.diffusion.DiffusionGenerationParams
import com.donfuldauer.kggml.diffusion.DiffusionImage
import com.donfuldauer.kggml.diffusion.DiffusionImageToImageParams
import com.donfuldauer.kggml.diffusion.DiffusionImages
import com.donfuldauer.kggml.diffusion.DiffusionLora
import com.donfuldauer.kggml.diffusion.DiffusionModelFiles

// README.md snippets for :kggml-diffusion. Compiled by :docs-snippets; see build.gradle.kts.

internal suspend fun diffusionGenerate(modelPath: String) {
    // snippet:start diffusion-generate
    // modelPath: e.g. an SD 1.5 q8_0 GGUF
    DiffusionEngine(modelPath, BackendConfig.DEFAULT).use { engine ->
        val image: DiffusionImage = engine.generateImage(
            DiffusionGenerationParams(
                prompt = "a lighthouse on a cliff at sunset, oil painting",
                negativePrompt = "blurry, low quality",
                width = 512,
                height = 512,
                sampleSteps = 20,
                seed = 42,
            ),
        ) { progress -> println("${progress.phase} ${progress.step}/${progress.totalSteps}") }
        // Packed RGB8, row-major: image.width * image.height * 3 bytes.
        check(image.pixels.size == image.width * image.height * image.channels)
    }
    // snippet:end diffusion-generate
}

internal fun diffusionImageToImage(modelPath: String) {
    // snippet:start diffusion-img2img
    // Image-to-image and inpainting are experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun repaint(photo: DiffusionImage, mask: DiffusionImage): DiffusionImage =
        // imageToImage = true also loads the VAE encoder the init image needs.
        DiffusionEngine(modelPath, BackendConfig.DEFAULT, DiffusionEngineOptions(imageToImage = true)).use { engine ->
            engine.generateImage(
                DiffusionGenerationParams(prompt = "a red sailboat", width = photo.width, height = photo.height, seed = 42),
                // photo: RGB, exactly width x height; mask: 1 channel, white (>= 128) = repaint, black = keep.
                DiffusionImageToImageParams(initImage = photo, mask = mask, strength = 0.75f),
            )
        }
    // snippet:end diffusion-img2img
}

internal fun diffusionLora(modelPath: String) {
    // snippet:start diffusion-lora
    // LoRA adapters are experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun stylized(loraPath: String): DiffusionImage =
        DiffusionEngine(modelPath, BackendConfig.DEFAULT).use { engine ->
            engine.generateImage(
                DiffusionGenerationParams(
                    prompt = "a lighthouse on a cliff, watercolor",
                    // A LoRA made for the model's family (SD 1.5, SDXL, ...); weight 0 leaves the model unchanged.
                    loras = listOf(DiffusionLora(loraPath, weight = 0.8f)),
                ),
            )
        }
    // snippet:end diffusion-lora
}

internal fun diffusionBatch(modelPath: String) {
    // snippet:start diffusion-batch
    // Several images per call are experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun variations(prompt: String): List<DiffusionImage> =
        DiffusionEngine(modelPath, BackendConfig.DEFAULT).use { engine ->
            // Image i uses seed + i, so any of them can be made again on its own.
            engine.generateImages(DiffusionGenerationParams(prompt = prompt, seed = 42, count = 4))
        }
    // snippet:end diffusion-batch
}

internal fun diffusionControl(modelPath: String) {
    // snippet:start diffusion-control
    // ControlNet is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun restyle(photo: DiffusionImage, cannyControlNet: String): DiffusionImage {
        // A ControlNet made for the model's family (SD 1.x, 2.x or XL), here one trained on Canny edges.
        val files = DiffusionModelFiles(modelPath = modelPath, controlNetPath = cannyControlNet)
        return DiffusionEngine(files, BackendConfig.DEFAULT).use { engine ->
            engine.generateImage(
                DiffusionGenerationParams(
                    prompt = "a watercolor painting",
                    width = photo.width,
                    height = photo.height,
                    control = DiffusionControl(DiffusionImages.cannyEdges(photo), strength = 0.9f),
                ),
            )
        }
    }
    // snippet:end diffusion-control
}

internal fun diffusionCache(modelPath: String) {
    // snippet:start diffusion-cache
    // Step caches are experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun faster(prompt: String): DiffusionImage =
        DiffusionEngine(modelPath, BackendConfig.DEFAULT).use { engine ->
            // SPECTRUM supports UNets (SD 1.x / 2.x / XL) and DiT models; engine.modelInfo.supportedCacheModes lists them all.
            val cache = DiffusionCache(DiffusionCacheMode.SPECTRUM)
            engine.generateImage(DiffusionGenerationParams(prompt = prompt, sampleSteps = 20, seed = 42, cache = cache))
        }
    // snippet:end diffusion-cache
}
