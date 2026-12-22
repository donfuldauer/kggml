# kggml-upscaler

ESRGAN / Real-ESRGAN image upscaling (2x or 4x) on device with stable-diffusion.cpp's upscaler (#292). It works on any
RGB image (a generated `DiffusionImage`, a camera photo) and needs **no** diffusion model: the module does not depend
on `kggml-diffusion`, and its native library holds only the ESRGAN network, the model loader and the tiling code
(about 1 MB per Android ABI instead of the 22.8 MB diffusion library).

The API is experimental (`@ExperimentalKggmlApi`, see the root README, "Versioning and API stability").

```kotlin
dependencies {
    implementation(platform("com.donfuldauer:kggml-bom:<version>"))
    implementation("com.donfuldauer:kggml-upscaler") // from 0.6.0 on
}
```

## Usage

```kotlin
@OptIn(ExperimentalKggmlApi::class)
suspend fun upscale(photo: UpscalerImage): UpscalerImage =
    ImageUpscaler("/models/RealESRGAN_x4plus_anime_6B.pth").use { upscaler ->
        println("x${upscaler.scale} on ${upscaler.activeBackend}")
        upscaler.upscaleImage(photo) { println("tile ${it.tile}/${it.totalTiles}") }
    }
```

- `ImageUpscaler(modelPath, backendConfig, options)` loads the model on the upscaler's own thread. Every upscaler is an
  ordinary `AutoCloseable` object with its own single-threaded dispatcher; several upscalers (and other engines) run
  concurrently.
- `upscale(image)` returns a cold `Flow<UpscaleEvent>`: `Progress` per tile (tiled upscales only), then `Completed`
  with the RGB result, or a terminal `Error` with a typed `InferenceException`. `upscaleImage(image)` collects it.
- `UpscalerImage(width, height, pixels)` is packed RGB8 (3 bytes per pixel, row-major, no padding). A
  `DiffusionImage` with 3 channels converts without a copy: `UpscalerImage(image.width, image.height, image.pixels)`.
  Images with an alpha channel are rejected: drop it first (alpha upscaling is not supported).
- The **model decides the factor**: `upscaler.scale` (1, 2 or 4) is detected from its tensors, and the output is always
  `width * scale x height * scale`. stable-diffusion.cpp has no way to pick another factor.
- An output larger than `ImageUpscaler.MAX_OUTPUT_DIMENSION` (16384) pixels per side throws `IllegalArgumentException`
  before any native work.

## Models

The pinned stable-diffusion.cpp loads ESRGAN networks (RRDBNet with 64 features) in either tensor layout:

- the original ESRGAN layout (`model.0.*`, `model.1.sub.N.RDB*`, ...), e.g. the classic `RRDB_ESRGAN_x4.pth`;
- the Real-ESRGAN / BasicSR layout (`conv_first`, `body.N.rdb*`, `conv_up1`, `conv_up2`, `conv_hr`, `conv_last`), e.g.
  `RealESRGAN_x4plus.pth` (23 blocks, 64 MB) and `RealESRGAN_x4plus_anime_6B.pth` (6 blocks, 17.9 MB, BSD-3-Clause,
  [download](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth),
  SHA-256 `f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da`);

as PyTorch `.pth`, `.safetensors` or a converted `.gguf`. The weights are converted to F16 while loading. A file that is
missing, empty, a directory or not an ESRGAN model fails with `ModelLoadException`.

## Backends

| `BackendConfig` | Effect |
| --- | --- |
| `CPU_ONLY` | The ggml CPU device only; no GPU backend is created. |
| `GPU_METAL` / `GPU_VULKAN` / `GPU_OPENCL` | The `ImageUpscalerOptions.gpuDevice`-th device of that kind. A Metal device whose working set cannot hold the weights plus a 256 MiB compute reserve is treated as unavailable. |
| `NPU_COREML` | Not supported by stable-diffusion.cpp: falls back (Metal, then CPU). |
| `AUTO` | The first available of Metal, OpenCL, Vulkan, CPU; never OpenCL on Android (as for diffusion, ggml's OpenCL backend lacks kernels some stable-diffusion.cpp graphs need; an explicit `GPU_OPENCL` still uses it). |
| `gpuLayers = 0` (with a GPU) | The weights stay in host memory and are streamed to the GPU per graph. |
| `cpuThreads` | CPU threads; `AUTO_THREADS` = the performance cores. |
| `useFlashAttention`, `useMmap`, `useDeviceProfile` | Ignored: ESRGAN has no attention, the loader converts the weights in memory, and there are no measured upscaler profiles yet. |

An unavailable backend falls back along `ComputeBackend.fallback` with the reason in `backendFallbackReason`, or fails
with `BackendUnavailableException` when `ImageUpscalerOptions(allowBackendFallback = false)`.

## Tiling, cancellation and memory

`ImageUpscalerOptions.tileSize` (default 128 input pixels) splits an image larger than one tile into overlapping tiles
(a quarter overlap, blended). Tiling bounds the compute buffer, reports `UpscaleEvent.Progress` per tile and lets an
abort take effect at the next tile boundary. `ImageUpscalerOptions.NO_TILING` runs the whole image as one graph: no
progress, no abort midway, and a compute buffer that grows with the image. An image that fits one tile is always one
graph.

Cancelling the collector, `abortActiveUpscale()` or `close()` stops a tiled upscale after the tile that is computing
(`CancellationException` for the collector, a terminal `Error(InferenceCancelledException)` otherwise). The upscaler stays
usable after an abort; no native image buffer outlives a call.

stable-diffusion.cpp holds the input and the output as F32 tensors while it runs: about
`(input pixels + output pixels) * 3 * 4` bytes, plus one tile's compute buffer, plus the output `ByteArray`. A
1024 x 1024 input at x4 needs about 213 MB of tensors and a 48 MB result.

A compute buffer the backend refuses mid-upscale fails the call (`OutOfMemoryException`, or
`BackendUnavailableException` on a GPU) and retires the upscaler: later calls fail with `NativeFailureException`; close
it and load the model again, e.g. on the CPU.

## Native layer

[`native/README.md`](native/README.md): the C ABI (`kggml_upscaler.h`), what is compiled from stable-diffusion.cpp, the
export rules that let `libkggml_upscaler` and `libkggml_diffusion` share a process (and, on Apple, one final link) and
the build scripts.

## Manual verification

Real Real-ESRGAN output quality and the GPU backends on real devices are checked by hand before a release
([`docs/MANUAL_VERIFICATION.md`](../docs/MANUAL_VERIFICATION.md)); the automated tests use a tiny synthetic ESRGAN
model.

1. Download `RealESRGAN_x4plus_anime_6B.pth` (link and SHA-256 above), or install it from the showcase's model catalog
   ("Upscaler (ESRGAN)").
2. In the showcase's Diffusion Studio, generate a 512 x 512 image (or use any 512 x 512 RGB image with the snippet
   above) and press **Upscale x4**:
   - desktop (CPU): the result is 2048 x 2048, visibly sharper than a plain resize, without tile seams; the PNG export
     saves 2048 x 2048;
   - Android (Vulkan) and iPhone (Metal): the same, with `activeBackend` showing the GPU;
   - start an upscale and press **Cancel** after a few tiles: it stops at the next tile, and a new upscale then works.
