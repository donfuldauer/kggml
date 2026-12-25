# `:kggml-diffusion`

On-device text-to-image generation with [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) for
Android, iOS and JVM Desktop. stable-diffusion.cpp is linked dynamically against the shared ggml in `:kggml-runtime`;
see [`native/README.md`](native/README.md) for the native layer, its C ABI and the build scripts.

The engine embeds only the CLIP vocabulary of SD 1.x / 2.x / XL. The DiT model families need an optional tokenizer
add-on (from 0.6.0 on; #450), installed once before the engine loads such a model:

| Models | Add-on | Install |
| --- | --- | --- |
| SD3 / 3.5, FLUX.1, Chroma, Anima | `com.donfuldauer:kggml-diffusion-tokenizer-t5` | `T5Tokenizer.install()` |
| Wan 2.1 / 2.2 | `com.donfuldauer:kggml-diffusion-tokenizer-umt5` | `Umt5Tokenizer.install()` |
| Qwen-Image (+ Edit), Z-Image, Ovis-Image, FLUX.2 klein, HiDream-O1, Anima | `com.donfuldauer:kggml-diffusion-tokenizer-qwen` | `QwenTokenizer.install()` |
| FLUX.2, ERNIE-Image | `com.donfuldauer:kggml-diffusion-tokenizer-mistral` | `MistralTokenizer.install()` |

Without it, the engine throws a `ModelLoadException` naming the add-on while loading the model
([`../kggml-diffusion-tokenizer-t5/README.md`](../kggml-diffusion-tokenizer-t5/README.md)).

```kotlin
val engine = DiffusionEngine(
    modelPath = "/path/to/sd-v1-5-q8_0.gguf",
    backendConfig = BackendConfig(backend = ComputeBackend.AUTO),
)

val params = DiffusionGenerationParams(
    prompt = "a lighthouse on a cliff at sunset, oil painting",
    negativePrompt = "blurry, low quality",
    width = 512,
    height = 512,
    sampleSteps = 20,
    cfgScale = 7f,
    seed = 42,
)

engine.generate(params).collect { event ->
    when (event) {
        is DiffusionEvent.Progress -> println("${event.phase} ${event.step}/${event.totalSteps}")
        is DiffusionEvent.Completed -> show(event.image) // RGB8: width * height * 3 bytes
        is DiffusionEvent.Error -> throw event.exception
        else -> Unit // Preview and ImageReady: only when asked for (see "Live previews", "Several images per call")
    }
}

// Or, without the event stream:
val image: DiffusionImage = engine.generateImage(params) { progress -> updateBar(progress.step, progress.totalSteps) }
engine.close()
```

## API

| Type | Purpose |
| --- | --- |
| `DiffusionEngine(modelPath, backendConfig, options)` / `DiffusionEngine(DiffusionModelFiles, ...)` | Suspend factories: load the weights on the new engine's own thread. `DiffusionModelFiles` takes either a full checkpoint (`modelPath`) or a standalone diffusion model (`diffusionModelPath`) plus optional VAE / TAESD / CLIP-L / CLIP-G / T5-XXL / LLM text-encoder files. |
| `generate(params): Flow<DiffusionEvent>` | Cold flow, one generation per collection: `Progress(phase, step, totalSteps, secondsPerStep)` (`step = 0` at the start, then one per denoising step; `VAE_TILES` progress follows with `vaeTiling = true`), then `Completed(image)` or a terminal `Error(InferenceException)`. Progress is buffered, so a slow collector never stalls the sampler. |
| `generateImage(params, onProgress)` | Collects `generate` and returns the `DiffusionImage`, throwing the typed `InferenceException` of an `Error`. |
| `generate(params, DiffusionImageToImageParams)` / `generateImage(params, imageToImage, onProgress)` | Image-to-image and inpainting (experimental, [below](#image-to-image-and-inpainting)): starts from an init image instead of noise. Needs `DiffusionEngineOptions(imageToImage = true)`. With `vaeTiling = true`, `VAE_ENCODE_TILES` progress comes before the denoising steps. |
| `DiffusionGenerationParams` | `prompt` (non-blank), `negativePrompt`, `width` / `height` (positive multiples of 8, `<= 16384`; `generate()` also requires multiples of the loaded model's `modelInfo.dimensionMultiple`: 64 for SD 1.x / 2.x / XL), `sampleSteps` (`1..10000`), `cfgScale` (finite, `>= 0`; `1` disables CFG), `distilledGuidance` (Flux-style models), `seed` (`< 0` = random), `sampler` / `scheduler` (`MODEL_DEFAULT` = stable-diffusion.cpp's per-model choice), `clipSkip`, `vaeTiling`. Validated on construction (`IllegalArgumentException`) before any native call. |
| `DiffusionPreview` / `DiffusionEvent.Preview` | Live previews while denoising (experimental, [below](#live-previews)): `DiffusionGenerationParams(preview = DiffusionPreview(...))` adds `Preview(step, totalSteps, image)` events before the step's `Progress`. |
| `DiffusionEvent.ImageReady` / `generateImages(params, onProgress)` | Several images per call (experimental, [below](#several-images-per-call)): `DiffusionGenerationParams(count = n)` emits one `ImageReady(index, seed, image)` per image, and `Completed.images` / `generateImages` hold all of them. |
| `DiffusionControl` / `DiffusionImages.cannyEdges` | ControlNet (experimental, [below](#controlnet)): `DiffusionModelFiles(controlNetPath = …)` loads one, `DiffusionGenerationParams(control = DiffusionControl(image, strength))` makes a picture follow the control image. |
| `DiffusionCache` | Step cache (experimental, [below](#step-caches)): `DiffusionGenerationParams(cache = DiffusionCache(mode))` skips part of the model runs. `modelInfo.supportedCacheModes` lists the modes for the loaded model, `Completed.cachedSteps` says how many steps were skipped. |
| `DiffusionImage` | `width`, `height`, `channels` (3) and packed, row-major RGB8 `pixels` without row padding. The bytes are copied out of the native buffer, which is freed (`kggml_diffusion_image_free`) before `generate` returns — on success, failure and cancellation alike. Also the input of image-to-image: an RGB init image and a 1-channel mask. |
| `DiffusionPhase` | `DENOISING` (sampler steps), `VAE_TILES` (tiles of a tiled VAE decode, after the steps), `VAE_ENCODE_TILES` (experimental: tiles of the tiled VAE encode of an image-to-image request, before the steps). The phase comes from native code (`kggml_diffusion_progress_phase()`). |
| `abortActiveGeneration()`, `close()`, `closeAndAwait()`, `isGenerating`, `activeBackend`, `usesGpu`, `modelInfo`, `DiffusionEngine.nativeInfo()` | Control and introspection. `modelInfo.dimensionMultiple` is the size multiple the loaded model needs (64 for SD 1.x / 2.x / XL, 8 or 16 for Flux / SD3 / other DiT models); `generate()` rejects other sizes before any native work. `close()` is idempotent and safe from any thread; it schedules the native release and returns, `closeAndAwait()` also suspends until the model's memory is freed. |

Errors are the typed `InferenceException`s of `:kggml-core-api`: `ModelLoadException` (missing / unreadable / not a
diffusion model, naming the file), `BackendUnavailableException`, `OutOfMemoryException`, `InvalidInputException`,
`NativeFailureException`, and `InferenceCancelledException` for `abortActiveGeneration()` / `close()`.

## Image to image and inpainting

`DiffusionEngine` can start from an existing picture instead of pure noise (#291, `@ExperimentalKggmlApi`):

```kotlin
@OptIn(ExperimentalKggmlApi::class)
suspend fun refine(modelPath: String, photo: DiffusionImage, mask: DiffusionImage?): DiffusionImage {
    // imageToImage = true also loads the VAE encoder (about 34M parameters for SD 1.x).
    val engine = DiffusionEngine(modelPath, BackendConfig.DEFAULT, DiffusionEngineOptions(imageToImage = true))
    return engine.use {
        val params = DiffusionGenerationParams(prompt = "the same scene in winter", width = photo.width, height = photo.height)
        it.generateImage(params, DiffusionImageToImageParams(initImage = photo, mask = mask, strength = 0.6f))
    }
}
```

- **The option.** `DiffusionEngineOptions(imageToImage = true)` loads the VAE encoder next to the decoder; it costs the
  encoder's weights in memory (about 34M parameters, roughly 70 MB in f16, for SD 1.x). Without it the image-to-image
  overloads throw `IllegalStateException` before any native work, and `modelInfo.supportsImageToImage` is `false`. The
  native layer rejects an init image on a context without the encoder too (`INVALID_ARGUMENT`), where
  stable-diffusion.cpp would otherwise abort the process.
- **Exact sizes.** `initImage` must be RGB (3 channels: drop an alpha channel yourself) and exactly `width` x `height`
  of the request, which must be a multiple of `modelInfo.dimensionMultiple` as for text-to-image.
  stable-diffusion.cpp would silently resize a mismatched image, which hides caller bugs and changes results, so
  Kggml throws `IllegalArgumentException` instead.
- **Mask.** An optional 1-channel image of the same size. A byte `>= 128` (white) is repainted, `<= 127` (black) keeps
  the init image (`DiffusionImageToImageParams.MASK_THRESHOLD`; stable-diffusion.cpp rounds `v / 255`). Without a mask
  the whole image is denoised. Ordinary checkpoints blend in latent space, so the kept region is preserved in latent
  terms: visually unchanged, but not bit-identical. Dedicated inpainting checkpoints also get the masked image.
- **Strength vs. steps.** `strength` in `(0, 1]` (default `0.75`, stable-diffusion.cpp's) sets how far the init image is
  noised: low values stay close to it, `1` ignores it (except the mask's kept region). The sampler then runs only the
  last part of the schedule: `DENOISING` progress reports `floor(sampleSteps * strength) + 1` steps below 1 (16 of 20
  at 0.75) and `sampleSteps` at 1.
- **VAE tiling.** `vaeTiling = true` tiles the encode as well as the decode (stable-diffusion.cpp sets the tiling once per
  request). The encode tiles are reported as `VAE_ENCODE_TILES` before the denoising steps, once per encoded image
  (twice for dedicated inpainting checkpoints, which also encode the masked image). Tile above about 768x768 on
  phones: a non-tiled encode of a large image has a high memory peak.
- **Cancellation.** The abort is checked at every progress point, encode tiles included. A non-tiled VAE encode is one
  graph and cannot be interrupted midway, like the non-tiled decode.
- **Zero-copy.** The init / mask pixel arrays are passed to native code as they are: pinned for the call on iOS and
  macOS, copied once into native memory by the JNI layer (a pinned array must not be held across inference on ART).
  Do not modify them until the generation has finished.
- **Out of scope.** Reference images of edit models (Flux Kontext, Qwen-Image-Edit, FLUX.2),
  PhotoMaker, hires fix and encoded (PNG / JPEG) input. Decode pictures with the platform's image APIs into a
  `DiffusionImage` first.

## LoRA adapters

`DiffusionEngine` applies LoRA files (styles, characters, concepts, and speed-ups such as LCM-LoRA, Hyper-SD and
Lightning) to a generation (#411, `@ExperimentalKggmlApi`):

```kotlin
@OptIn(ExperimentalKggmlApi::class)
suspend fun stylized(engine: DiffusionEngine, loraPath: String): DiffusionImage {
    val params = DiffusionGenerationParams(
        prompt = "a lighthouse at sunset, watercolor",
        loras = listOf(DiffusionLora(loraPath, weight = 0.8f)),
    )
    return engine.generateImage(params)
}
```

- **Files.** `.safetensors`, `.ckpt` or GGUF LoRAs in the kohya, diffusers or ComfyUI layouts stable-diffusion.cpp
  converts on load, made for the loaded model's family (an SD 1.5 LoRA for SD 1.x models, an SDXL LoRA for SDXL, and
  so on). At most `DiffusionGenerationParams.MAX_LORAS` (16) per generation, each path once, each file at most
  `DiffusionLora.MAX_FILE_BYTES` (8 GiB).
- **Weight.** `DiffusionLora.weight` scales the LoRA's change to the weights: `1` is the strength it was trained at, `0`
  leaves the model unchanged, negative values push away from it. It must be finite.
- **Checked before generating.** A path that does not exist, is not a regular file, is empty or too large throws
  `InvalidInputException` naming it. Before the first generation that uses a file, Kggml also checks it against the
  loaded model: a file stable-diffusion.cpp cannot read, a LoRA whose tensors match none of the model's weights (a LoRA
  for another architecture) or one whose shapes do not fit them throws `InvalidInputException` instead of being
  silently ignored, and where stable-diffusion.cpp would otherwise abort the process. The check reads the file once
  per engine (cached by path, size and modification time).
- **Apply modes.** `DiffusionEngineOptions(loraApplyMode = ...)` chooses how LoRAs are applied, once per engine:

  | Mode | What it does | Memory | Time |
  | --- | --- | --- | --- |
  | `AUTO` (default) | stable-diffusion.cpp picks: `RUNTIME` for quantized weights, `MERGE` otherwise. | as the mode picked | as the mode picked |
  | `MERGE` | Adds the scaled LoRA into the model's weights before sampling. | The LoRA file's tensors while merging, then nothing extra. | Each change of the LoRA set (another file or weight, or none) re-merges: it first un-merges the previous set (reading those files again), then merges the new one. A generation with the same set as the last one costs nothing extra. Quantized weights are re-quantized at each change; a weight type the backend cannot quantize to (e.g. IQ3 on the CPU) is an `InvalidInputException`: use `RUNTIME`. |
  | `RUNTIME` | Keeps the LoRA's tensors next to the model and adds their product in every layer during sampling; the weights never change. | The LoRA's tensors stay resident while it is in use (about the LoRA file's size). | Extra compute in every denoising step, no re-merge when the set changes. Works with quantized weights. |

  With `MERGE`, do not change or delete a LoRA file while it is merged: un-merging reads it again. Kggml refuses a
  generation (`InvalidInputException`) when a merged file has changed since it was merged; reload the engine then. When merging
  itself fails part-way (e.g. out of GPU memory), that generation and every later one fail until the engine is reloaded.
- **Progress and cancellation.** LoRAs are loaded (and merged) before the first progress event; that step cannot be
  cancelled midway, the abort is honoured at the first denoising step.
- **Downloads.** LoRA files are ordinary files for `:kggml-model-manager`: download and SHA-256-verify them with
  `ModelDownloader.download(DownloadRequest(url, destination, sha256 = ...))` like a model.
- **Out of scope.** Wan high-noise LoRAs (`is_high_noise`) until video generation exists, and the `<lora:name:w>`
  prompt syntax.

## Live previews

A generation can show the picture forming, so a user can cancel a bad seed after a few steps instead of waiting for
the whole run (#410, `@ExperimentalKggmlApi`):

```kotlin
val params = DiffusionGenerationParams(
    prompt = "a lighthouse on a cliff at sunset",
    sampleSteps = 20,
    preview = DiffusionPreview(mode = DiffusionPreviewMode.PROJECTION, everySteps = 2),
)
engine.generate(params).collect { event ->
    when (event) {
        is DiffusionEvent.Preview -> showPreview(event.image) // width x height RGB, step event.step of event.totalSteps
        is DiffusionEvent.Progress -> updateBar(event.step, event.totalSteps)
        is DiffusionEvent.Completed -> show(event.image)
        is DiffusionEvent.Error -> throw event.exception
    }
}
```

| `DiffusionPreviewMode` | Cost per preview | Needs |
| --- | --- | --- |
| `PROJECTION` (default) | Nearly free: a fixed linear latent-to-RGB projection at latent resolution (1/8 of the size), scaled up; blurry and colour-approximate | Nothing; models without a known projection (stable-diffusion.cpp has one for SD 1.x / 2.x / XL, SD3, Flux, Wan and others) send no previews |
| `TAESD` | A decode with the tiny autoencoder: close to the final picture at a fraction of a VAE decode | `DiffusionModelFiles.taesdPath`; without it `generate()` throws `InvalidInputException` |
| `VAE` | A full VAE decode per preview, about as slow as the final decode | Nothing |

- `everySteps` (`1..10000`, default `1`): a preview every *n* denoising steps. `denoised = false` previews the noisy
  latent the sampler works on instead of its denoised estimate.
- Every preview is `width` × `height` RGB like the final image. It is emitted before the `Progress` of its step.
  Previews never slow the sampler down on the Kotlin side: when the collector is slower than the previews, older ones
  are dropped and only the newest is delivered (progress events are never dropped), so the frame received may be of a
  later step than the `Progress` events around it. Use `Preview.step` to tell which step a frame shows.
- With a `taesdPath`, stable-diffusion.cpp decodes the **final** image with TAESD too. To keep the full VAE for the
  final image and use TAESD only for previews, load with `DiffusionEngineOptions(previewTaesdOnly = true)`.
- Cancellation is unchanged: `abortActiveGeneration()` and a cancelled collector stop the generation at the next step.
  A TAESD or VAE preview decode in flight finishes first. A listener that throws inside the native preview callback
  aborts the generation at the next progress point.
- stable-diffusion.cpp's preview hook is process-wide; the native layer dispatches it per generating thread, so
  concurrent engines each receive only their own previews (`native/README.md`).

The showcase's Image Studio shows the projection preview of every step ("Live preview while denoising").

## Several images per call

`count` makes several variations of one prompt in one generation (#422, `@ExperimentalKggmlApi`): the prompt is encoded
and the LoRAs are applied once, and image `i` uses the seed `seed + i`.

```kotlin
val params = DiffusionGenerationParams(prompt = "a lighthouse on a cliff at sunset", seed = 42, count = 4)
engine.generate(params).collect { event ->
    when (event) {
        is DiffusionEvent.Progress -> updateBar(event.imageIndex, event.step, event.totalSteps)
        is DiffusionEvent.ImageReady -> addToGallery(event.index, event.seed, event.image)
        is DiffusionEvent.Completed -> done(event.images) // all four; event.image is the first
        is DiffusionEvent.Error -> throw event.exception // images received before it are complete
        else -> Unit
    }
}

// Or, without the event stream:
val images: List<DiffusionImage> = engine.generateImages(params)
```

- `count` is `1..DiffusionGenerationParams.MAX_COUNT` (16). With `seed < 0` one random seed is picked for the first
  image; `ImageReady.seed` is the seed to pass (with `count = 1`) to make that image again.
- **Order:** stable-diffusion.cpp denoises all images first and then decodes them one by one. The first `ImageReady`
  therefore comes after the denoising steps of the whole batch, and the following ones a VAE decode apart. For a first
  picture as early as possible, generate the images one at a time.
- `Progress.imageIndex` (and `Preview.imageIndex`) names the image being worked on. It counts up while denoising and
  starts again at 0 for the decodes (`VAE_TILES`, with `vaeTiling = true`).
- With the default `count = 1` there is no `ImageReady`: the image arrives with `Completed`, as before.
  `generateImage` always makes one image, whatever `count` says.
- **Memory:** the images are computed one after the other, so the native peak is that of a single image plus one small
  latent per image. The finished images stay on the Kotlin heap until `Completed` (`width * height * 3` bytes each:
  0.8 MB at 512x512, 3 MB at 1024x1024).
- **Image to image:** the init image is encoded once per batch. The VAE of SD 1.x / 2.x / XL draws a random sample for
  that from the first image's seed, so later images can differ slightly from single generations with `seed + i`.
- Cancellation stops the batch at the next step, tile or image. Images already received are complete; an abort during
  image 2 of 4 leaves the flow with an `Error` and no `Completed`.

## ControlNet

A ControlNet makes the picture follow the structure of a control image (#419, `@ExperimentalKggmlApi`):

```kotlin
val files = DiffusionModelFiles(modelPath = sd15, controlNetPath = cannyControlNet)
val engine = DiffusionEngine(files, BackendConfig.DEFAULT)
val edges = DiffusionImages.cannyEdges(photo) // on a background dispatcher
val image = engine.generateImage(
    DiffusionGenerationParams(
        prompt = "a watercolor painting",
        width = photo.width,
        height = photo.height,
        control = DiffusionControl(edges, strength = 0.9f),
    ),
)
```

- **The file.** `controlNetPath` takes one ControlNet in the original (ldm / ControlNet 1.x) layout, `.safetensors`,
  `.gguf` or `.ckpt`, made for the model's family: SD 1.x for SD 1.x, 2.x for 2.x, XL for XL. ControlNets in the
  diffusers layout (tensors named `controlnet_cond_embedding.*`, which is how most SDXL ones are published), ControlNets
  of DiT models (Flux, SD3) and distilled UNets are not supported. A file that is missing, unreadable or does not fit
  the model fails the load with a `ModelLoadException` naming it.
- **The control image** is RGB and shows what the ControlNet was trained on: white edges on black for Canny, a depth map,
  a pose skeleton, a scribble. Kggml only makes Canny edges itself. An image of another size than the request is
  **stretched** to `width` x `height` with nearest-neighbour sampling (stable-diffusion.cpp): nothing is cropped, another
  aspect ratio is distorted and thin lines can break up, so best give it at the size of the request.
- **Strength** is finite and `>= 0`, `0.9` by default. `0` gives exactly the picture without a control image.
- It combines with image-to-image, LoRAs, previews and batches. A `control` on an engine without a `controlNetPath` throws
  `InvalidInputException` before any native work.
- **Cost.** The ControlNet stays loaded with the engine (about 360M parameters for SD 1.x, roughly 700 MB in f16) and runs
  once per model evaluation, about half as much work again as the model; generations without a `control` do not run it.
  `DiffusionEngineOptions(keepControlNetOnCpu = true)` keeps it out of GPU memory, and is slower.
- **Canny edges.** `DiffusionImages.cannyEdges(image, highThreshold, lowThreshold, weak, strong, inverse)` needs no engine
  and runs on the calling thread. The thresholds are relative to the strongest gradient of the image, and its border
  counts as one (a bright picture ends abruptly there), so faint edges in a bright picture need lower thresholds. The
  outer 3 pixels never hold an edge. Kggml corrects several defects of stable-diffusion.cpp's version
  ([`native/README.md`](native/README.md#controlnet-and-canny-edges-419)), so its edges differ from `sd-cli --canny`.
- **Cancellation** takes effect between steps, as without a control image.

## Step caches

A step cache reuses or predicts the model's output on some denoising steps instead of running the model (#423,
`@ExperimentalKggmlApi`). The picture changes a little:

```kotlin
val mode = DiffusionCacheMode.SPECTRUM
check(mode in engine.modelInfo.supportedCacheModes)
engine.generate(DiffusionGenerationParams(prompt, sampleSteps = 20, seed = 42, cache = DiffusionCache(mode)))
    .collect { event -> if (event is DiffusionEvent.Completed) println("${event.cachedSteps} steps skipped") }
```

| Mode | Models | How it works | `threshold` |
| --- | --- | --- | --- |
| `SPECTRUM` | UNet and DiT | After 4 full steps the model runs only every few steps, less often as the generation goes on; the others are predicted. The number of skipped steps depends only on the step count. | none |
| `UCACHE` | UNet: SD 1.x, 2.x, XL | Reuses the last output while the estimated error stays below the threshold. | 1.0 |
| `EASYCACHE` | DiT: SD 3.5, Flux, Z-Image, Qwen-Image, ... | Reuses the last output while the change estimated from the input stays below the threshold. | 0.2 |
| `DBCACHE` | DiT | Reuses the last output while the input has changed by less than the threshold. | 0.08 |

Measured with the `step-cache` workload of [`:benchmarks`](../benchmarks/README.md) at each mode's default settings:
one 256x256 image, 20 Euler steps, `cfgScale = 5`, `CPU_ONLY` with 4 threads on a 4-core cloud VM (Intel Xeon, 2.10 GHz).
The times include the text encoders and the VAE. PSNR compares the picture with the uncached one (higher = more alike).

| Model | Mode | Steps skipped | Time | Speed-up | PSNR |
| --- | --- | --- | --- | --- | --- |
| SD 1.5 Q8_0 (2 runs) | none | 0 of 20 | 97 / 102 s | | |
| | `UCACHE` | 9 of 20 | 55 / 63 s | 1.8x / 1.6x | 19.1 dB |
| | `SPECTRUM` | 9 of 20 | 55 / 68 s | 1.8x / 1.5x | 21.8 dB |
| SD 3.5 medium Q4_0, CLIP-L + CLIP-G (1 run) | none | 0 of 20 | 296 s | | |
| | `EASYCACHE` | 9 of 20 | 180 s | 1.6x | 24.7 dB |
| | `DBCACHE` | 4 of 20 | 248 s | 1.2x | 24.0 dB |
| | `SPECTRUM` | 9 of 20 | 160 s | 1.8x | 23.1 dB |

In these pictures (one prompt and seed per model, compared by eye) `SPECTRUM`, `EASYCACHE` and `DBCACHE` kept the scene and
changed details. `UCACHE` at its default threshold left blotches and a grid in the sky; at 0.5 and 0.3 (7 of 20 steps
skipped) and at 0.2 (5 steps) faint bands remained, at about 25 dB.

Speed on GPUs and phones has not been measured ([manual check](#manual-check-step-caches-423)).

- **Recommended settings.** Start with `DiffusionCache(DiffusionCacheMode.SPECTRUM)` and 20 or more steps. When the
  picture drifts too far, raise `DiffusionCacheTuning(spectrumWarmupSteps = ...)`, or, for a DiT model, use `EASYCACHE`
  with a lower `threshold`. For `UCACHE` set `threshold = 0.5f` or less: the default (stable-diffusion.cpp's) skips too
  much. The right threshold depends on the model, sampler and step count, so check `cachedSteps`.
- **Few-step models** (SD-Turbo, SDXS, LCM, Lightning) gain nothing: the first steps always run the model.
- **Rejected requests.** A mode the model does not support, and `SPECTRUM` with the `EULER_CFG_PP` / `EULER_A_CFG_PP`
  samplers, throw `InvalidInputException` before any work; stable-diffusion.cpp would silently sample without a cache.
- **Samplers with two model runs per step** (`HEUN`, `DPM2`, `DPMPP_2S_A`, `RES_2S`): `EASYCACHE`, `UCACHE` and `DBCACHE` only
  ever skip one of the two, so they gain less.
- It combines with batches (each image has its own cache), LoRAs, image-to-image, previews, cancellation and
  `keepTextEncoderOnCpu` / `keepVaeOnCpu`. With a ControlNet use `SPECTRUM`: a step the other modes skip still runs the
  ControlNet.
- **TaylorSeer and Cache-DiT**, stable-diffusion.cpp's two other modes, are not offered: at the pinned commit they do the same
  as `DBCACHE` ([`native/README.md`](native/README.md#step-caches-423)).

## Backends

`BackendConfig` is applied when the model is loaded:

| `BackendConfig` | stable-diffusion.cpp |
| --- | --- |
| `CPU_ONLY` | Every module on the ggml CPU device; no GPU backend is ever created (safe in the iOS background). |
| `GPU_METAL` / `GPU_OPENCL` / `GPU_VULKAN` | The `DiffusionEngineOptions.gpuDevice`-th device of that kind (OpenCL and Vulkan need the `:kggml-runtime-opencl` / `:kggml-runtime-vulkan` add-ons). `BACKEND_UNAVAILABLE` from native falls back along `ComputeBackend.fallback` (to CPU) unless `allowBackendFallback = false`. |
| `NPU_COREML` | Not supported by stable-diffusion.cpp: falls back to Metal / CPU, or fails with `BackendUnavailableException`. |
| `AUTO` | Metal, then OpenCL, then Vulkan, then CPU, but never OpenCL on Android: ggml's OpenCL backend has no kernel for some ops of the diffusion graphs (SD-Turbo's Q8_0 `GET_ROWS` aborted an Adreno 730, #238), so `AUTO` resolves to Vulkan or the CPU there. An explicit `GPU_OPENCL` still uses OpenCL; a graph with an op it cannot run then fails the generation with `NativeFailureException` (logcat names the op) instead of aborting the process. |
| `gpuLayers = 0` with a GPU backend | `offload_params_to_cpu`: weights stay in host memory and stream to the GPU per graph (stable-diffusion.cpp has no per-layer offload; any other value keeps the weights on the GPU). |
| `cpuThreads`, `useFlashAttention`, `useMmap` | `n_threads` (`AUTO_THREADS` = performance cores), flash attention in every module, mmap of the weight files. |

With a GPU backend, `DiffusionEngineOptions.keepTextEncoderOnCpu` / `keepVaeOnCpu` run the text encoders / the VAE (and
the TAESD) on the CPU: less GPU memory, slower prompt encoding / image decoding. `weightType` converts the weights at
load time (`sd_type_t`).

On Metal the load also checks memory (#239): when the model files the GPU would hold plus a 1 GiB compute reserve do not
fit in the device's free working set (`recommendedMaxWorkingSetSize`), Metal is refused with `BACKEND_UNAVAILABLE`, so
`GPU_METAL` / `AUTO` load on the CPU (or throw `BackendUnavailableException` with `allowBackendFallback = false`), with
the reason in the warning log. A generation during which ggml-metal reports an unallocated (`nil`) buffer throws
`NativeFailureException` instead of returning the image, and that engine then fails every later generation the same way
(close it and load again, e.g. on `CPU_ONLY`); details in
[native/README.md](native/README.md#gpu-memory-and-nil-metal-buffers-239).

A GPU driver failure while the model loads is `BACKEND_UNAVAILABLE` too (#318): SD 2.x models (SD 2.1, SD-Turbo) run a
small UNet pass on the backend during the load, so a Vulkan pipeline the driver cannot build (Adreno 730:
`createComputePipeline: ErrorUnknown`) makes `AUTO` / `GPU_VULKAN` load on the CPU, with the driver error in
`backendFallbackReason`. Other model families compute nothing during the load: on such a device their first generation
throws `NativeFailureException` instead; reload with `CPU_ONLY`
([native/README.md](native/README.md#gpu-failures-during-the-load-318)).

## Cancellation

Cancellation is cooperative at **denoising-step granularity**. Cancelling the collecting coroutine (or calling
`abortActiveGeneration()` / `close()`) latches the native abort flag of the engine's context
(`kggml_diffusion_request_abort`); stable-diffusion.cpp checks it at every progress point, so the step that is
computing when the abort arrives finishes first and the generation stops before the next one (with `vaeTiling`, also
between VAE tiles, of the decode and of an image-to-image encode). stable-diffusion.cpp has no abort hook inside a graph
computation at the pinned commit, so a single step (and the non-tiled VAE encode or decode) is never interrupted midway; on a phone a step of a 512×512 SD 1.5 model takes
roughly 1–5 s. A collector cancellation surfaces as `CancellationException`; `abortActiveGeneration()` / `close()` end
the flow with `DiffusionEvent.Error(InferenceCancelledException)`. No image buffer is produced or leaked for an
aborted run, and the engine stays usable: the latch is cleared at the start of the next generation.

## Threading

Every engine owns one dedicated thread (`SerialExecutor`); model loading, every generation and the native release in
`close()` run on it, one at a time. Engines are ordinary objects: any number can coexist and generate concurrently
(stable-diffusion.cpp's process-wide progress hook is dispatched per generating thread by the native layer).
Progress callbacks are delivered from native code on the engine thread and forwarded into the flow without blocking.

## Platform bindings

- **Android / JVM Desktop**: `kggml_diffusion_jni` (`native/jni/kggml_diffusion_jni.cpp`). Every entry point is
  `extern "C"` behind a `try` / `catch` returning `kggml_status`; prompts and paths cross as UTF-8 `byte[]`; progress
  calls `DiffusionProgressListener.onProgress(int, int, int, float, int)` (and `onPreview` / `onImage`) by name (kept by
  `consumer-rules.pro`), and a Java exception there is cleared and turned into an abort. The JVM loader looks in `kggml.diffusion.native.path` /
  `KGGML_DIFFUSION_NATIVE_PATH`, then the runtime's `kggml.native.path`, then the jar's `/kggml/native/<os>-<arch>/`
  (`index-diffusion.txt`, #389), then `java.library.path`. With `-Pkggml.bundleNative=true` the AAR bundles
  `libkggml_diffusion(+_jni).so` and the JVM jar the release desktop libraries.
  The jar, `kggml_diffusion_jni` and `kggml_diffusion` are one matched set of the same Kggml version: the JNI arrays
  and the C parameter structs grow with new options (e.g. #410's previews, #411's LoRAs) under the same entry points,
  so a native override path must hold the libraries built from the same version as the jar. An older pair ignores the
  new options (a generation with `preview` then sends no previews), and an older caller of a newer
  `kggml_diffusion` passes structs too small for it.
- **iOS**: cinterop (`src/nativeInterop/cinterop/kggmlDiffusion.def`); the klib embeds the static
  `libkggml_diffusion.a`, which the Kotlin/Native final link resolves against the runtime's ggml. The
  progress listener reaches the C callback through a `StableRef`, and the image is copied and freed in a `finally`.

## Tests

- `commonTest`: engine lifecycle and backend mapping / fallback, parameter forwarding (prompt, negative prompt, size,
  steps, CFG, guidance, seed, sampler, scheduler, clip skip, VAE tiling), progress / cancellation state machines
  (collector cancellation, `abortActiveGeneration`, close during and queued behind a generation, stale abort latches,
  native image buffers always released), error mapping and validation, against a deterministic fake of the C ABI.
- `jvmTest` / `iosSimulatorArm64Test`: `NativeDiffusionEngineContract` against the real library: pinned native
  version, missing / garbage / empty / directory model files → `ModelLoadException`, Core ML without fallback. No
  diffusion model small enough to commit exists, so real image generation is a manual check (below).
- `jvmTest` additionally drives a full `DiffusionEngine` through the real JNI bridge with the native test hooks of the
  host build (a model-less stub context + the wrapper's simulated sampler, which runs the real progress dispatch,
  latched abort, image hand-over and `kggml_diffusion_image_free` path): progress and RGB8 pixels across JNI,
  mid-generation cancellation and `abortActiveGeneration` at the native step, close during a generation, concurrent
  engines, a throwing progress listener, batches (`count`, #422: also through stable-diffusion.cpp's real
  `generate_image()` on a fake model, image `i` compared with a single generation of `seed + i`), a ControlNet (#419: a tiny generated one, its real network
  next to the fake model: strength 0 equals no control), step caches (#423: fewer model runs, and the same bits as before
  without one), invalid JNI arguments, and the native live-context count returning to its
  baseline. It needs the host build (`native/scripts/build-host.sh`); `-Pkggml.requireNative=true` turns a missing
  library into a failure instead of a skip.
- `androidHostTest`: the Android binding degrades into a typed `NativeFailureException` on the host JVM, and the Kotlin
  JNI declarations, the C++ entry points and the progress callback signature cannot drift apart.

## Manual verification (real model, physical devices)

Automated tests cannot generate a real image, so this is checked by hand during the final acceptance pass
(`docs/MANUAL_VERIFICATION.md`):

1. Download a small SD 1.5-class checkpoint (e.g. a q8_0 SD 1.5 GGUF, ~1.6 GB) to the desktop and to a physical
   Android device and iPhone (app sandbox).
2. Create `DiffusionEngine(modelPath, BackendConfig.DEFAULT)` and `DiffusionEngine(modelPath, BackendConfig.CPU)`;
   check `activeBackend` / `usesGpu` (Metal on iPhone / Apple Silicon, Vulkan on a supported Android GPU (`AUTO` never
   picks OpenCL for diffusion on Android, #238) or on desktop Linux with the matching add-on, CPU otherwise).
3. `generate(DiffusionGenerationParams(prompt = "a lighthouse on a cliff at sunset", sampleSteps = 20, seed = 42))`:
   `Progress` steps `0..20` arrive in order, then a 512×512 `Completed` image that shows the prompt (convert the RGB8
   pixels to a platform bitmap or write a PPM: `P6 512 512 255\n` + `pixels`).
4. Repeat with the same seed: the image is identical. Change `negativePrompt`, `cfgScale` and `seed`: the image changes
   accordingly.
5. Cancel the collecting coroutine after ~5 steps: no further `Progress` arrives after the step in flight (within one
   step's time), no image is produced, and a following generation on the same engine succeeds. Repeat with
   `abortActiveGeneration()` (flow ends with `InferenceCancelledException`) and with `close()` mid-generation.
6. On iPhone, with `BackendConfig.CPU`, background the app during a generation: it completes without a Metal
   `accessRevoked` abort.
7. Run 10 generations in a row and watch the process memory (Android Studio profiler / Xcode memory gauge / `top`): it
   returns to the same level after each image (no leaked native image buffers), and drops after `close()`.
8. Native memory after closing (#240): on a Galaxy S22+ (and an iPhone), with SD-Turbo Q8_0 and `BackendConfig.CPU`,
   log `Debug.getNativeHeapAllocatedSize()` (Android) or the Xcode memory gauge before loading, after each of three
   generations, and right after `engine.closeAndAwait()` returns: the value after closing is back within ~150 MB of
   the one before loading (it stays near 586 MB only if it is read after a plain `close()`, which does not wait for
   the release). The same check runs automatically in `AndroidDiffusionMemoryTest` when the model is on the device:
   `adb push sd_turbo-f16-q8_0.gguf /data/local/tmp/`, then
   `./gradlew :kggml-diffusion:connectedAndroidDeviceTest -Pkggml.bundleNative=true
   -Pandroid.testInstrumentationRunnerArguments.kggml.diffusionModel=/data/local/tmp/sd_turbo-f16-q8_0.gguf`.
9. Size multiple (#304): with the SD 1.5 model loaded, `modelInfo.dimensionMultiple` is `64`.
   `generate(DiffusionGenerationParams(prompt = "a lighthouse", width = 520, height = 520, sampleSteps = 20))` throws
   `IllegalArgumentException` naming `64` at once (no `Progress`, no CPU / GPU load), while 512×512 and 576×576 return
   images of exactly that size.

### Manual check: image to image and inpainting (#291)

With SD-Turbo (`sd_turbo-f16-q8_0.gguf`), once per platform and backend: the desktop with `BackendConfig.CPU`, an
Android phone with `BackendConfig(ComputeBackend.GPU_VULKAN)` and an iPhone with `BackendConfig(ComputeBackend.GPU_METAL)`:

1. Load with `DiffusionEngineOptions(imageToImage = true, allowBackendFallback = false)` and check that
   `activeBackend` is the requested backend (`CPU_ONLY`, `GPU_VULKAN`, `GPU_METAL`) and `modelInfo.supportsImageToImage`
   is `true`. A load that fails with `BackendUnavailableException` (e.g. SD-Turbo on an Adreno 730 whose Vulkan driver
   cannot build a pipeline, #318) does not count as that backend's check: record it as a fallback in the acceptance
   notes and run the steps below with `BackendConfig.CPU` instead.
2. Generate a 512×512 text-to-image picture (`"a lighthouse on a cliff at sunset"`, `sampleSteps = 4`, `cfgScale = 1`,
   `seed = 42`) and keep it as the init image.
3. `generateImage(params.copy(prompt = "the same lighthouse in a snow storm"), DiffusionImageToImageParams(init,
   strength = 0.5f))`: the result keeps the composition of the init image and shows the new prompt; `DENOISING`
   progress reports `3` steps (`floor(4 * 0.5) + 1`). Run it again with the same inputs: the image is identical.
4. Inpainting: a 1-channel 512×512 mask, white (255) in the centre 256×256 square and black (0) elsewhere, at
   `strength = 0.5f`: only the centre square changes visibly; the border stays visually unchanged (latent blending,
   not bit-identical).
5. With `vaeTiling = true`: `VAE_ENCODE_TILES` progress arrives before `DENOISING`, then `VAE_TILES`.
6. Load without `imageToImage`: the image-to-image overload throws `IllegalStateException` at once.
7. In the showcase's Diffusion Studio, "Refine this image" at strength 0.5 produces a variation of the shown image.

### Manual check: LoRA adapters (#411)

With an SD 1.5 model (e.g. `v1-5-pruned-emaonly.safetensors`) and an SD 1.5 LoRA (e.g. an LCM-LoRA or a style LoRA in
`.safetensors`), on the desktop with `BackendConfig.CPU` and once on an Android phone and an iPhone with their GPU:

1. Generate 512×512 (`seed = 42`, 20 steps) without LoRA, then with `DiffusionLora(path, weight = 0f)`: the two images
   are identical byte for byte.
2. The same with `weight = 1f`: the image visibly shows the LoRA's style. Repeat with the same inputs: identical.
3. Once with `DiffusionEngineOptions(loraApplyMode = DiffusionLoraApplyMode.MERGE)` and once with `RUNTIME`: both show
   the style; with `MERGE`, a following generation without LoRA matches step 1's image again (the merge was undone).
4. An SDXL LoRA on the SD 1.5 model: `generate` fails with `InvalidInputException` naming the file, and the next
   generation without it succeeds.
5. In the showcase's Diffusion Studio, enter the LoRA path and move the strength slider: the next image follows it.

### Manual check: live previews (#410)

With SD-Turbo (`sd_turbo-f16-q8_0.gguf`) and an SD 1.5 checkpoint, on the desktop, an Android phone and an iPhone:

1. `generate(DiffusionGenerationParams(prompt = "a lighthouse on a cliff at sunset", sampleSteps = 20, seed = 42,
   preview = DiffusionPreview()))` with a collector that only stores each frame (writing files in the collector
   makes it lag, and lagging previews are dropped): `Preview` events arrive from step 1 on with increasing `step`
   numbers, at most one per step and normally one for every step, each 512×512; written out afterwards as PPMs (`P6 512 512 255\n` + `pixels`), the frames show the composition sharpening towards the
   final image (blurry, approximate colours) and the last one resembles it.
2. With the same seed and no `preview`, the final image is identical to the one with previews.
3. Load with `DiffusionModelFiles(modelPath = ..., taesdPath = "taesd.safetensors")` and
   `DiffusionEngineOptions(previewTaesdOnly = true)`, generate with `DiffusionPreview(DiffusionPreviewMode.TAESD,
   everySteps = 5)`: previews only at steps 5, 10, 15 and 20 (fewer if the collector lags), close to the final picture,
   and the final image is the full-VAE one (identical to step 2's). `VAE` mode previews the same steps with the full
   VAE (visibly sharper than TAESD's), each about as slow as the final decode.
4. Cancel after the third preview: no further preview or progress arrives after the step in flight.
5. In the showcase's Diffusion Studio, "Live preview while denoising" shows the forming picture below the progress bar
   and the result replaces it when the generation finishes.

### Manual check: several images per call (#422)

With an SD 1.5 checkpoint, on the desktop, an Android phone and an iPhone:

1. `generate(DiffusionGenerationParams(prompt = "a lighthouse on a cliff at sunset", sampleSteps = 20, seed = 42,
   count = 3))`: three `ImageReady` events (seeds 42, 43, 44) with three different pictures, the first after all 60
   denoising steps, then `Completed` with the same three.
2. `generateImage` with `seed = 43` gives the picture of image 1.
3. Cancel during the decodes, after the first `ImageReady`: the generation ends within one VAE decode, the received
   picture is intact, and the next generation works.

### Manual check: ControlNet (#419)

With an SD 1.5 checkpoint and `control_v11p_sd15_canny` (original layout), on the desktop, an Android phone and an iPhone:

1. Take a 512x512 photo with a clear subject, `DiffusionImages.cannyEdges(photo)` shows its outlines in white on black.
2. Generate with `control = DiffusionControl(edges)` and a prompt for another style: the new picture follows the outlines.
   With `strength = 0f` it is the same picture as without `control`.
3. On a GPU backend, once more with `keepControlNetOnCpu = true`: a similar picture, less GPU memory, slower steps.
4. In the showcase's Diffusion Image Studio, set the ControlNet file, draw a sketch with a finger and generate (a scribble
   ControlNet follows it best); then **Use the result's edges** and generate with another prompt.

### Manual check: step caches (#423)

With an SD 1.5 checkpoint on a desktop GPU, an Android phone and an iPhone, 512x512, 20 steps, one seed:

1. Generate without a cache, then with `DiffusionCache(DiffusionCacheMode.SPECTRUM)` and with `UCACHE`. Compare the time of
   the denoising steps and `Completed.cachedSteps`: the time falls about in proportion to the skipped steps.
2. The `SPECTRUM` picture shows the same scene with small differences: no noise, blotches or washed-out colours. `UCACHE`
   may show some at its default threshold and at most faint bands with `threshold = 0.5f`.
3. Cancel a cached generation halfway: it stops at the next step.
4. Repeat 1 and 2 with a DiT model (SD 3.5 or Flux) and `EASYCACHE`, `DBCACHE` and `SPECTRUM` where memory allows.

### Manual check: text encoder and VAE on the CPU (#549)

On a real GPU (a Mac or iPhone with Metal, an Android phone or a desktop with the Vulkan add-on), with SD-Turbo or SD 1.5
and the same prompt and seed throughout. For each of the four configurations below: load the engine with an explicit
`BackendConfig(ComputeBackend.GPU_METAL)` or `GPU_VULKAN` and `allowBackendFallback = false`, check that `activeBackend`
is that GPU, generate, read the GPU memory of the process **while the engine is still loaded** (Activity Monitor / Xcode's
memory report, `nvidia-smi`, `adb shell dumpsys gpu`) and note the time per phase, then `closeAndAwait()` before the next
load. A load that throws `BackendUnavailableException` is not a measurement; record it separately.

1. Neither option: the reference.
2. `keepTextEncoderOnCpu = true`: less GPU memory (about the text encoder's weights, 250 MB in f16 for SD 1.x), a similar
   picture.
3. `keepVaeOnCpu = true`: less GPU memory, above all during the final decode, which is slower; a similar picture.
4. Both: the least GPU memory, and denoising as fast as in configuration 1.

### Manual check: OpenCL on an Adreno phone

ggml's OpenCL backend has no kernel for some ops of the diffusion graphs, and an Adreno 730 aborted the whole app on
SD-Turbo's Q8_0 `GET_ROWS` (#238). On a Snapdragon phone (Galaxy S22+) with `kggml-runtime-opencl` in the showcase and
`Green-Sky/SD-Turbo-GGUF` `sd_turbo-f16-q8_0.gguf` (512×512, `sampleSteps = 4`, `cfgScale = 1f`, `seed = 42`):

1. `DiffusionEngine(model, BackendConfig.DEFAULT)` reports `activeBackend` `CPU_ONLY` (or `GPU_VULKAN` with the Vulkan
   add-on) and generates the image.
2. `DiffusionEngine(model, BackendConfig(ComputeBackend.GPU_OPENCL))` loads on `GPU_OPENCL`; `generateImage` either
   returns the image or throws `NativeFailureException`, and the process keeps running (a CPU engine generates
   afterwards). `adb logcat | grep ggml_opencl` names the op the backend could not run, e.g.
   `ggml_opencl: op not supported, graph not computed: op GET_ROWS, node '...', src0 q8_0, src1 i32, dst f32`.
3. Model load (#317): the same `GPU_OPENCL` engine construction no longer kills the process during model load
   (`GGML_ASSERT(0)` at the `clCreateSubBuffer` of ggml-opencl's `transpose_2d()`, from stable-diffusion.cpp's
   multi-threaded weight upload racing the backend's weight repack). It either loads on `GPU_OPENCL`, falls back to
   the CPU with `backendFallbackReason` naming the failed upload, or throws a typed `InferenceException` (e.g.
   `OutOfMemoryException` when the CPU retry cannot allocate the weights either), and the process keeps running.
   Watch `adb logcat -s kggml ggml`: a fallback is logged under tag `kggml` as `GPU_OPENCL requested, using
   CPU_ONLY: ... failed to upload the model weights to the GPU: ggml_opencl: <call> error <code> at ...` (the showcase
   Image screen shows only the active backend), the failed OpenCL call itself as `ggml_opencl: ... error ...` under tag
   `ggml` at ERROR priority, and if anything in ggml still aborts, its `GGML_ASSERT` message under tag `ggml` at FATAL
   priority before the crash dump.

### Manual check: Vulkan pipeline failure during the load on an Adreno phone

On the Adreno 730, ggml-vulkan cannot build the quantized matmul pipelines, and SD-Turbo's load-time UNet pass failed
the load with `ModelLoadException` (#318). On a Galaxy S22+ (or another Adreno 730 phone) with `kggml-runtime-vulkan`
in the showcase and `Green-Sky/SD-Turbo-GGUF` `sd_turbo-f16-q8_0.gguf` (`gpuLayers = ALL_GPU_LAYERS`, 512×512,
`sampleSteps = 4`, `cfgScale = 1f`, `seed = 42`):

1. `DiffusionEngine(model, BackendConfig.DEFAULT)` and `DiffusionEngine(model, BackendConfig(ComputeBackend.GPU_VULKAN))`
   each load (no `ModelLoadException`), report `activeBackend == CPU_ONLY` and a `backendFallbackReason` starting
   `Vulkan backend failed while loading the model:` and naming the driver error
   (`vk::Device::createComputePipeline: ErrorUnknown`), and generate the image.
2. `DiffusionEngine(model, BackendConfig(ComputeBackend.GPU_VULKAN), DiffusionEngineOptions(allowBackendFallback = false))`
   throws `BackendUnavailableException` with the same driver error.

### Manual check: Metal on an iPhone with little GPU memory

SD-Turbo Q8_0 on an iPhone 13 (A15, 2.86 GB Metal working set) returned a solid-gray image on Metal and aborted on the
next generation (#239). On that phone (or another iPhone with at most 4 GB of RAM), with the showcase and
`Green-Sky/SD-Turbo-GGUF` `sd_turbo-f16-q8_0.gguf` (512×512, `sampleSteps = 4`, `cfgScale = 1f`, `seed = 42`):

1. `DiffusionEngine(model, BackendConfig(ComputeBackend.GPU_METAL))` and `BackendConfig.DEFAULT` (`AUTO`) either load on
   `GPU_METAL` and generate a correct (not uniform gray) image, or report `activeBackend == CPU_ONLY` with the Xcode
   console showing `kggml_diffusion: Metal backend skipped: the model needs about ... MiB of GPU memory` and generate on
   the CPU.
2. If an engine loaded on Metal and a generation throws `NativeFailureException` (`unallocated (nil) GPU buffer`), a
   second `generateImage` on it throws again without the app terminating, and a new `CPU_ONLY` engine generates.
