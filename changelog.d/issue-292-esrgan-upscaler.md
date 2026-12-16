### New APIs

- **`kggml-upscaler`: ESRGAN image upscaling** (#292, experimental): a new optional module, `com.donfuldauer:kggml-upscaler`, upscales any RGB image 2x or 4x on device with an ESRGAN / Real-ESRGAN model (`.pth`, `.safetensors` or a converted `.gguf`, e.g. `RealESRGAN_x4plus_anime_6B.pth`) using stable-diffusion.cpp's upscaler. `ImageUpscaler(modelPath, backendConfig, options)` loads the model; `upscale(image)` streams `UpscaleEvent.Progress` per tile and ends with `Completed` or a typed `Error`, and `upscaleImage(image)` returns the result. The model decides the factor (`ImageUpscaler.scale`); `ImageUpscalerOptions.tileSize` bounds the compute buffer, and cancellation takes effect between tiles. It needs no diffusion model and does not depend on `kggml-diffusion`: its native library is about 0.8 MB per Android ABI. `UpscalerImage` is packed RGB8; an RGB `DiffusionImage` converts without a copy.

### Platforms & distribution

- `kggml-upscaler` ships like the engines (#292): `libkggml_upscaler(_jni).so` in the AAR (`arm64-v8a`, `x86_64`), the desktop libraries for every JVM platform in the `-jvm` jar, and a prelinked `libkggml_upscaler.a` in the Apple klibs. It exports only its own C ABI, so it shares a process (and an iOS / macOS final link) with `kggml-diffusion`, which is built from the same stable-diffusion.cpp sources. It is in `kggml-bom`.

### Internal

- The showcase installs `RealESRGAN_x4plus_anime_6B` from its model catalog ("Upscaler (ESRGAN)") and its Diffusion Studio gets an "Upscale ×N" action on the current result, with tile progress and cancellation (#292).
