# `:kggml-diffusion` native layer

`libkggml_diffusion` (a static `libkggml_diffusion.a` on iOS) is one library that contains:

- `stable-diffusion.cpp` at **`3b4d26f3d92c8db0199d7326f66260f4c18f4b41`** (2026-05-17, no release tag; `git describe`
  = `master-612-d7ecbe1-2-g3b4d26f`; git submodule `third_party/stable-diffusion.cpp`, recorded in `NOTICE`). It is
  the newest commit whose own `ggml` submodule is still **upstream** ggml (`404fcb9d`); later commits switch to
  leejet's ggml fork (`ggml-ext.h` / custom ops) that the shared runtime does not have. A generated build-time header
  shim (`sd_ggml_compat.h`) maps the removed `ggml_*_set_prec` helpers to `ggml_prec_set_acc` so it links cleanly
  against `:kggml-runtime` ggml v1.1.1 (`bb877c0c`). Every translation unit of upstream's `stable-diffusion` library target is compiled
  (`src/*.cpp`, `src/model_io/*.cpp`, `src/tokenizers/*.cpp`, the same GLOB as its `CMakeLists.txt`) except
  `src/tokenizers/vocab/vocab.cpp`, which Kggml replaces (see [Tokenizer vocabularies](#tokenizer-vocabularies-450)),
  plus `thirdparty/zip.c` (kuba--/zip + miniz, for `.ckpt` files); `json.hpp` and `darts.h` are
  header-only. `sd_version()` / `sd_commit()` are baked from the pin, not from the checkout.
- The Kggml C ABI in [`include/kggml_diffusion.h`](include/kggml_diffusion.h): context lifecycle, backend selection,
  txt2img generation with a per-step progress callback and a mid-generation abort, RGB8 output, and FFI error
  mapping.

stable-diffusion.cpp's own `CMakeLists.txt`, its nested submodules (its `ggml` copy, `libwebp`, `libwebm`, the web
UI) and its examples / server are never initialised or built (`git submodule update --init` of this submodule only;
CI checks out first-level submodules). ggml is **not** built here: the library uses the single ggml of
`:kggml-runtime` through the runtime's CMake package (`find_package(kggml-runtime CONFIG)` → `kggml::runtime`,
`kggml::ggml`): linked dynamically everywhere except on Apple, where both are static and ggml is resolved in the app's
final link:

| Platform | Links | Output |
| --- | --- | --- |
| Linux | `NEEDED libggml.so, libggml-base.so, libggml-cpu.so, libkggml_runtime.so` | `libkggml_diffusion.so` |
| Android | `NEEDED libggml.so, libggml-base.so, libkggml_runtime.so` (the CPU backend is a runtime-loaded module; stable-diffusion.cpp's direct `ggml-cpu.h` calls go through the backend registry via the generated `sd_ggml_cpu_dl.h`) | `libkggml_diffusion.so` (unversioned) |
| macOS | `LC_LOAD_DYLIB libggml*.dylib, libkggml_runtime.dylib` | `libkggml_diffusion.dylib` |
| Windows | `ggml.dll, ggml-base.dll, ggml-cpu.dll, kggml_runtime.dll` imports | `kggml_diffusion.dll` (x86_64 with MSVC; arm64 with LLVM clang) |
| iOS | nothing: ggml left unresolved, resolved against the runtime's `libkggml_runtime.a` by the Kotlin/Native final link | `libkggml_diffusion.a` per slice in `build/native-apple/{ios-arm64,ios-arm64-simulator}/`: stable-diffusion.cpp + the C ABI, prelinked into one object (internal helpers made local), embedded in the `:kggml-diffusion` iOS klibs |

`scripts/ci/audit-diffusion-linkage.sh` checks that none of the `ggml_*` / `gguf_*` symbols exported by the runtime
is *defined* in `libkggml_diffusion`, at any binding (so a hidden static copy is caught too), that no `whisper_*` /
`llama_*` / `mtmd_*` symbol is defined, that the vendored zip / miniz symbols stay hidden, and that the
stable-diffusion.cpp and Kggml entry points are exported (Android: unversioned soname, no test hooks). The Apple
build script runs the same checks against `libkggml_runtime.a` (ggml referenced, none of its symbols defined, no
`whisper_*` / `llama_*` / `mtmd_*` symbol). `:kggml-diffusion`, `:kggml-llama` and `:kggml-whisper`
are independent libraries: an app that only depends on `:kggml-whisper` ships no stable-diffusion.cpp code.

### ggml internals: `ggml-impl.h`

`src/ggml_graph_cut.cpp` includes `"../ggml/src/ggml-impl.h"` (its vendored ggml) for `struct ggml_cgraph`'s
internals. Those must be the internals of the ggml actually linked, so `CMakeLists.txt` generates a one-line shim
(`<build>/sd-ggml-shim/ggml/src/ggml-impl.h`) that includes `:kggml-runtime`'s `third_party/ggml/src/ggml-impl.h`, and
fails to configure if that checkout is not the commit the linked runtime was built from
(`KGGML_GGML_PINNED_COMMIT`). Override the location with `-DKGGML_DIFFUSION_GGML_SOURCE_DIR=<ggml source>`.

### ggml ABI: `GGML_MAX_NAME=128`

stable-diffusion.cpp requires `GGML_MAX_NAME >= 128` (`static_assert` in `src/ggml_extend.hpp`; its tensor names are
longer than ggml's default 64). The value changes `struct ggml_tensor`'s layout, so it cannot be set here alone:
`:kggml-runtime` builds ggml with `GGML_MAX_NAME=128` and exports it as a PUBLIC compile definition of
`kggml::runtime` / `kggml::ggml`, so this library, whisper, llama, every JNI bridge and every test compile with the
same value (see [`../../kggml-runtime/native/README.md`](../../kggml-runtime/native/README.md), "ggml ABI"). This
CMake project refuses to configure against a runtime package whose `KGGML_GGML_MAX_NAME` is below 128 (an old build
tree: rebuild the runtime with `--clean`). The test `DiffusionContext.HundredCharTensorNamesParseThroughTheSharedGgml`
proves the agreement end to end (a 100-character tensor name written and parsed by the shared `libggml-base` reaches
stable-diffusion.cpp's model detection).

### Compiler warnings

Kggml's own sources (`src/`, `jni/`, `tests/`) build with `KGGML_WARNING_FLAGS` from `kggml-runtime/native/cmake/kggml-common.cmake`
(`-Wall -Wextra -Wpedantic` plus `-Wshadow`, `-Wcast-qual`, `-Wformat=2`, `-Wnull-dereference` (Clang), `-Wimplicit-fallthrough`,
`-Wnon-virtual-dtor`, and `-Wconversion -Wsign-conversion` outside `tests/`; `/W4` on MSVC) and no warnings; CI and `scripts/ci-local.sh` make them errors (`KGGML_WERROR=1`, #204). The pinned
stable-diffusion.cpp is compiled warning-free too, through these scoped measures in `CMakeLists.txt` (#197), each
applied to upstream files only:

| Upstream source | Diagnostic | Handling |
| --- | --- | --- |
| `src/*.cpp` (overrides in `ggml_extend.hpp`, `vae.hpp`, `tae.hpp`, `wan.hpp`, `auto_encoder_kl.hpp`, `conditioner.hpp`, `diffusion_model.hpp`) | clang `-Winconsistent-missing-override` | Suppressed with `-Wno-inconsistent-missing-override` on the upstream sources (clang only; GCC and MSVC do not report it) |
| `src/util.cpp` (`std::wstring_convert` / `std::codecvt_utf8<char32_t>`) | `-Wdeprecated-declarations` (C++17 deprecation) | Suppressed on that file only; MSVC already uses `_SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING` |
| `thirdparty/miniz.h` via `zip.c` (large-file I/O fallback) | `#pragma message` (clang `-W#pragma-messages`) | Linux: `_LARGEFILE64_SOURCE=1` selects miniz's `fopen64` path, no message. Android: bionic has no `__USE_LARGEFILE64`, so miniz always falls back to `fopen` / `ftello`, which is 64-bit on every shipped (LP64) ABI; `-Wno-#pragma-messages` on `zip.c` only |

The pin cannot simply move to a fixed upstream: every newer stable-diffusion.cpp commit targets leejet's ggml fork
rather than upstream ggml (see the pin comment in `CMakeLists.txt`). The overrides are spread over seven headers that
the sources include relative to themselves, so a build-time patch would have to shadow most of `src/`. Revisit these
suppressions whenever the pin changes.

## Tokenizer vocabularies (#450)

Upstream's `src/tokenizers/vocab/vocab.cpp` embeds six tokenizer vocabularies (~20 MB). Kggml compiles
[`src/vocab_registry.cpp`](src/vocab_registry.cpp) in its place: it implements the same `vocab.h` functions, embeds
only the CLIP merges (every SD 1.x / 2.x / XL model; the data in the data-only
[`src/vocab_clip_data.cpp`](src/vocab_clip_data.cpp)) and serves T5, UMT5, Qwen2 and Mistral from a registry. Their data
is built here too, as four data-only libraries `libkggml_diffusion_vocab_{t5,umt5,qwen,mistral}`
([`src/vocab_addon/`](src/vocab_addon)), each upstream's generated header plus one accessor
([`include/kggml_diffusion_vocab_addons.h`](include/kggml_diffusion_vocab_addons.h)), linking nothing, and a
`libkggml_diffusion_vocab_<name>_jni` returning the data's address to the Kotlin add-on
(`:kggml-diffusion-tokenizer-<name>`), which registers it with `kggml_diffusion_register_vocab()`
([`include/kggml_diffusion_vocab.h`](include/kggml_diffusion_vocab.h)). `scripts/ci/clang-tidy.sh` leaves the data-only
files out (#484): they hold no logic, and parsing their 10-56 MB byte arrays took minutes per file.

A model whose conditioner needs a vocabulary that is not registered throws `VocabularyMissing` from the tokenizer
constructor inside `new_sd_ctx()`; `kggml_diffusion_context_create()` returns `KGGML_STATUS_MODEL_LOAD_FAILED` with a
message naming the add-on (no GPU fallback). CTest: `tests/test_vocab.cpp`. `scripts/ci/audit-diffusion-linkage.sh`
checks that the data libraries export only their accessor and link no Kggml or ggml library.

## Build

```bash
# Host (Linux / macOS): builds :kggml-runtime into build/native first if needed, then build/native-diffusion + CTest.
kggml-diffusion/native/scripts/build-host.sh
ctest --test-dir build/native-diffusion --output-on-failure
./scripts/ci/verify-diffusion-pin.sh
./scripts/ci/audit-diffusion-linkage.sh host

# Android arm64-v8a + x86_64 (needs ANDROID_NDK_HOME). Stages libkggml_diffusion.so + libkggml_diffusion_jni.so in
# build/native-android-diffusion-jniLibs/<abi>.
kggml-diffusion/native/scripts/build-android.sh
./scripts/ci/audit-diffusion-linkage.sh android

# iOS (macOS + Xcode): build/native-apple/<slice>/libkggml_diffusion.a (device + simulator), ggml unresolved. Builds
# the runtime's Apple slices first when they are missing.
kggml-diffusion/native/scripts/build-apple-static.sh

# Windows (MSVC developer prompt, after building the runtime with its windows-x64 preset):
cmake -S kggml-diffusion/native --preset windows-x64 -B build/native-diffusion
cmake --build build/native-diffusion --config Release
ctest --test-dir build/native-diffusion --build-config Release --output-on-failure

# Windows on ARM (cmd, from the repository root; cross-compiles with LLVM clang for the MSVC ABI on an x64 or
# arm64 host, no tests). Builds build\native-diffusion-windows-arm64 against the runtime's windows-arm64 build:
kggml-runtime\native\scripts\build-windows-arm64.cmd build\native-install\windows-arm64
kggml-diffusion\native\scripts\build-windows-arm64.cmd build\native-install\windows-arm64
python scripts/ci/audit_pe_linkage.py diffusion build/native-diffusion-windows-arm64/bin build/native-windows-arm64/bin
```

With an installed runtime, point CMake at its package: `-Dkggml-runtime_DIR=<prefix>/lib/cmake/kggml-runtime`.
The installed `kggml-diffusion` package exports `kggml::diffusion` (headers `kggml_diffusion.h`,
`stable-diffusion.h`).

The build also produces `kggml_diffusion_jni` (`jni/kggml_diffusion_jni.cpp`, option `KGGML_DIFFUSION_BUILD_JNI`, on
by default for Android and for desktop hosts with JNI headers): the JNI bridge of the Kotlin `DiffusionEngine` on
Android / JVM Desktop. It links `kggml_diffusion` dynamically, exports only `Java_*` entry points (ELF version script
`jni/kggml_diffusion_jni.map`) and is audited by `scripts/ci/audit-diffusion-linkage.sh`. iOS calls the C ABI directly
through Kotlin/Native cinterop. See [`../README.md`](../README.md) for the Kotlin API.

## Backend selection

`kggml_diffusion_context_params` maps `BackendConfig` before `new_sd_ctx()` runs:

| Field | stable-diffusion.cpp | Notes |
| --- | --- | --- |
| `backend = KGGML_BACKEND_CPU` (default) | `sd_ctx_params_t.backend = "CPU"` (the ggml CPU device, for every module) | No GPU backend is ever created; safe for iOS background work. |
| `backend = METAL` / `VULKAN` / `OPENCL`, `gpu_device` | `backend = <name of the gpu_device-th device of that kind>` (e.g. `MTL0`, `Vulkan0`) | `BACKEND_UNAVAILABLE` if the runtime has no such device. |
| `backend = COREML` | — | `BACKEND_UNAVAILABLE` (stable-diffusion.cpp has no CoreML backend). |
| `n_threads` (`cpuThreads`) | `n_threads` | `<= 0` = performance cores (`kggml_runtime_performance_thread_count`). |
| `use_mmap` (`useMmap`) | `enable_mmap` | |
| `flash_attn` (`useFlashAttention`) | `flash_attn` + `diffusion_flash_attn` | |
| `offload_params_to_cpu` | `offload_params_to_cpu` (GPU backends only) | Closest equivalent of `gpuLayers = 0`; stable-diffusion.cpp has no per-layer offload. |
| `keep_clip_on_cpu`, `keep_vae_on_cpu`, `keep_control_net_on_cpu` | `,te=cpu`, `,vae=cpu`, `,controlnet=cpu` appended to `backend` (GPU backends only) | Not upstream's flags of the same names: `SDBackendManager::init()` ignores those once `backend` is set, which Kggml always does (#549). |

Weights stay resident between generations (`free_params_immediately = false`).

### GPU failures during the load (#318)

Whisper (#219) and llama (#223, every GPU model except encoder-decoder ones) run a short warm-up on a GPU context
before the load returns, so a compute pipeline the GPU driver cannot build (ggml-vulkan builds pipelines lazily, on first
use; `createComputePipeline: ErrorUnknown` on the Adreno 730) fails the load with `BACKEND_UNAVAILABLE`; with backend
fallback allowed (the default) and a next backend in `ComputeBackend.fallback`, the engine then loads on the CPU,
otherwise the load throws `BackendUnavailableException`.

The diffusion context adds no warm-up of its own, but `new_sd_ctx()` already computes on the backend for **SD 2.x
models** (SD 2.1, SD-Turbo): without a prediction type, stable-diffusion.cpp runs one small UNet pass to detect
v-prediction. An exception thrown from `new_sd_ctx()` after every model file was found is therefore classified:

| Exception from `new_sd_ctx()` | Status | Message |
| --- | --- | --- |
| A JSON parse error (`nlohmann::json::exception`: a malformed safetensors / tokenizer header) | `MODEL_LOAD_FAILED` on every backend | `stable-diffusion.cpp could not parse the model: ...` |
| A refused weight buffer (#276) | `BACKEND_UNAVAILABLE` for a GPU buffer, `OUT_OF_MEMORY` for a CPU one (also that of a module kept on the CPU of a GPU context) | `stable-diffusion.cpp could not allocate the model weights: ...` |
| Anything else on a GPU context, e.g. ggml-vulkan's `vk::SystemError` | `BACKEND_UNAVAILABLE` | `<Backend> backend failed while loading the model: <error>` |
| Anything else on the CPU | `MODEL_LOAD_FAILED` | `stable-diffusion.cpp failed while loading the model: ...` |

So with `AUTO` or `GPU_VULKAN` an SD 2.x model whose pipelines the driver cannot build loads on the CPU, with the error
in `backendFallbackReason` (a model that is really broken fails again on the CPU, with `ModelLoadException`, at the
cost of one more parse). A `new_sd_ctx()` that returns `NULL` (unknown model type, missing tensors) stays
`MODEL_LOAD_FAILED`: upstream reports load problems that way, not backend ones.

Other model families (SD 1.x, SDXL, SD3, Flux, ...) compute nothing during the load, and no warm-up is added for them
(#223): stable-diffusion.cpp has no cheaper entry point than a whole generation, and reaching the pipelines that matter
means a text-encoder pass, at least one UNet / DiT step and a VAE decode at the requested resolution, several seconds to
minutes on a phone GPU and as much memory as a real generation, at every load. A smaller warm-up image would build
different pipeline variants (matmul tile sizes depend on the shapes) and so prove little. For those models a pipeline the
driver cannot build (on the Adreno 730, ggml's quantized matmul shaders fail to link at every tile size, #231,
[kggml-runtime-vulkan/README.md](../../kggml-runtime-vulkan/README.md)) surfaces as a `NativeFailureException` from the
first generation (as it can for a llama encoder-decoder model, which skips the warm-up); the caller can reload with
`ComputeBackend.CPU_ONLY`. This is a known limitation ([docs/KNOWN_LIMITATIONS.md](../../docs/KNOWN_LIMITATIONS.md)).

### GPU memory and nil Metal buffers (#239)

ggml-metal does not fail a graph that reads a tensor lying outside every Metal buffer: `ggml_metal_buffer_get_id()` logs
`tensor '<name>' buffer is nil` and encodes the kernel anyway, so the generation "succeeds" with garbage (a solid-gray
image from SD-Turbo Q8_0 on an iPhone 13, whose ~2 GB of weights leave too little of its 2.86 GB Metal working set),
and the context is left in a state that broke the next generation. Two guards:

- **Load-time budget (Metal only):** `kggml_diffusion_context_create()` compares the weights the GPU will hold (the
  size of every model file whose module runs on the GPU: the whole `model_path` checkpoint, the separate text encoders
  unless `keep_clip_on_cpu`, the VAE / TAESD unless `keep_vae_on_cpu`; nothing with `offload_params_to_cpu`) plus a
  1 GiB compute reserve (SD 1.x / 2.x at 512x512 peak around that in the VAE decode) with the free memory the Metal
  device reports (`recommendedMaxWorkingSetSize` minus what is already allocated). When it does not fit, the create
  logs a warning through ggml's logger and returns `KGGML_STATUS_BACKEND_UNAVAILABLE` with the numbers, so
  `DiffusionEngine` (backend fallback on, the default) loads on the CPU instead; with fallback off it throws
  `BackendUnavailableException`. Devices that report no memory figures are never refused.
- **Nil-buffer detection during a generation:** every generation puts a tap in front of ggml's process-wide logger
  (re-installed each time, since whisper.cpp, llama.cpp and stable-diffusion.cpp reset that logger when they create a
  backend; it forwards every line to the logger it replaced) and counts `buffer is nil` lines. If any appear while the
  generation runs, the image is discarded and the call returns `KGGML_STATUS_NATIVE_FAILURE`
  (`NativeFailureException`), even when stable-diffusion.cpp reported success, and the context is retired: every later
  generation on it fails at once with `NATIVE_FAILURE` ("can no longer generate ... load the model again"), never an
  abort; a generation cancelled after a nil buffer was reported retires it too. Other failures (an allocation
  stable-diffusion.cpp reports, a failed compute, #238, an ordinary cancellation) leave the context usable. On a Metal
  context the tap must also have been ggml's logger for the whole generation: when something replaced it meanwhile
  (another model loading: whisper.cpp's backend init, or `new_sd_ctx()` of a second diffusion context), a nil-buffer
  line may have gone uncounted, so that generation fails with `NATIVE_FAILURE` ("ggml's logger was replaced") without
  retiring the context; generating again works.
  Metal encodes graphs on GCD worker threads, so the count is process-wide: a nil buffer seen while two contexts
  generate at the same time fails both (spuriously for one, never a garbage image).

## Image to image, inpainting and progress phases (#291)

- `kggml_diffusion_generate_params.init_image` (a borrowed `kggml_diffusion_image_view`: `data`, `width`, `height`,
  `channels`; `data == NULL` = txt2img) turns a request into image-to-image, `mask_image` into inpainting (1 channel,
  byte `>= 128` = repaint, `<= 127` = keep, as stable-diffusion.cpp's `round(v / 255)`), and `strength` in `(0, 1]`
  (default `0.75`) sets how far the init image is noised: the sampler runs `floor(sample_steps * strength) + 1` steps
  below 1. The wrapper hands the views to `sd_img_gen_params_t` without a copy (upstream only reads them); the caller
  keeps the memory alive and unchanged for the call. These fields were appended to the struct: always initialise it
  with `kggml_diffusion_generate_default_params()` and rebuild against the header.
- The VAE encoder is only loaded with `kggml_diffusion_context_params.vae_decode_only = 0`
  (`kggml_diffusion_context_info.vae_encoder` = 1). On a decode-only context stable-diffusion.cpp would
  `GGML_ASSERT(!decode_only)` inside the encode and abort the process, so `kggml_diffusion_generate()` checks every
  image-to-image rule before any stable-diffusion.cpp call and returns `KGGML_STATUS_INVALID_ARGUMENT`: an init image
  on a decode-only context, an init image that is not 3 channels or not exactly `width` x `height` (upstream would
  resize it silently), a mask without an init image, a mask that is not 1 channel or not the init image's size, and a
  strength outside `(0, 1]` (NaN included).
- Progress phases: stable-diffusion.cpp reports denoising steps and VAE tiles through the same hook. The patched copy
  of `src/stable-diffusion.cpp` ([`cmake/kggml-sd-patch.cmake`](cmake/kggml-sd-patch.cmake)) opens a
  `kggml_sd_phase_scope` ([`src/sd_phase.hpp`](src/sd_phase.hpp): sets a `thread_local` phase, restores it on scope
  exit, also during an abort unwind) as the first statement of `encode_to_vae_latents()` and `decode_first_stage()`.
  Inside a progress callback `kggml_diffusion_progress_phase()` returns `KGGML_DIFFUSION_PHASE_VAE_ENCODE`,
  `_DENOISING` or `_VAE_DECODE`; outside one it returns `KGGML_DIFFUSION_PHASE_NONE`. A query function is used instead
  of a new callback parameter because changing the callback typedef would break C callers silently, with no symbol
  change for `scripts/ci/check-c-abi.sh` to catch. The JNI bridge forwards it as the first argument of
  `DiffusionProgressListener.onProgress(phase, step, total, secondsPerStep)` (`(IIIF)V`).
- JNI: the init / mask bytes are copied into native buffers with `GetByteArrayRegion` before the call, because a
  critical region must never be held across inference (#218, `scripts/ci/check-jni-critical.sh`); the Kotlin/Native
  bridge pins the caller's arrays for the call instead.

## Live previews (#410)

- `kggml_diffusion_generate_params.preview_mode` (`KGGML_DIFFUSION_PREVIEW_NONE` (default), `_PROJ`, `_TAE`, `_VAE`),
  `preview_interval` (`1..10000`: every *n* denoising steps), `preview_noisy` (`0`: the denoised estimate, `1`: the
  noisy latent) and `preview_cb` (`kggml_diffusion_preview_callback(step, total_steps, frame, is_noisy, user_data)`,
  the same `user_data` as the progress callback) ask for previews. A bad mode or interval, or `_TAE` on a context
  without `taesd_path`, is `KGGML_STATUS_INVALID_ARGUMENT` before any stable-diffusion.cpp call. The fields were
  appended to the struct: initialise it with `kggml_diffusion_generate_default_params()`.
- `frame` is a borrowed RGB view, valid only during the callback, always `width` x `height` of the request:
  stable-diffusion.cpp's projection frame (latent resolution) is scaled up nearest-neighbour into a per-thread buffer
  first. A callback must not throw; a C++ exception from it is caught, and it aborts the generation at the next
  progress point (`KGGML_STATUS_CANCELLED`).
- stable-diffusion.cpp's preview hook (`sd_set_preview_callback`) and its mode, interval and denoised / noisy flags
  are process-wide globals, so the wrapper never sets them. The patched `src/stable-diffusion.cpp`
  ([`cmake/kggml-sd-patch.cmake`](cmake/kggml-sd-patch.cmake), [`src/sd_preview.hpp`](src/sd_preview.hpp)) reads the
  callback and mode of the generating thread's request instead (`kggml_sd_preview_callback()`,
  `kggml_sd_preview_mode()`), and decides per step whether a preview is due (`kggml_sd_preview_due(step, noisy)`: the
  interval, never step 0, the second evaluation of a second-order step once), so concurrent engines get only their
  own previews at their own settings. A `kggml_sd_preview_scope` in `preview_image()` marks the decode: progress
  reported from inside it (a tiled TAE / VAE preview decode) only checks the abort flag and is not forwarded.
- `kggml_diffusion_context_params.tae_preview_only = 1` (with `taesd_path`) loads TAESD for previews only and keeps
  the full VAE for the final decode. The patch also fixes upstream's loading of that mode, which registered the
  wrong tensors (`get_param_tensors_p(first_stage_model, ...)` instead of the preview VAE's) and failed with
  "tensor ... not in model file". With both decoders loaded, upstream also decoded `_VAE` previews with the TAESD; the patched
  `preview_image()` uses the full VAE for them and the TAESD only for `_TAE`.
- JNI: `DiffusionProgressListener.onPreview(step, totalSteps, width, height, pixels, imageIndex)` (`(IIII[BI)V`), the
  frame copied once into a new `byte[]`; the Kotlin/Native bridge copies it with `readBytes`.

## Several images per call (#422)

- `kggml_diffusion_generate_params.batch_count` (`1..KGGML_DIFFUSION_MAX_BATCH`) and `image_cb`
  (`kggml_diffusion_image_callback(index, seed, image, user_data)`, the same `user_data` as the progress callback).
  With an `image_cb` every image goes to it and `*out_image` stays zeroed; `batch_count > 1` needs one. A bad count, or
  a seed for which `seed + batch_count - 1` overflows, is `KGGML_STATUS_INVALID_ARGUMENT`. The fields were appended to
  the struct: initialise it with `kggml_diffusion_generate_default_params()`.
- Upstream's `generate_image()` samples every latent, decodes them all and only then returns the images. The patch
  ([`cmake/kggml-sd-patch.cmake`](cmake/kggml-sd-patch.cmake), [`src/sd_batch.hpp`](src/sd_batch.hpp)) hands each image
  over right after its decode (`kggml_sd_image_ready()`, which owns the pixels from then on) and tells the wrapper which
  image is being sampled or decoded (`kggml_sd_image_begin()`), which `kggml_diffusion_progress_image_index()` reports
  inside a callback (`-1` outside a generation).
- The image view is borrowed and valid only during the callback. A callback that throws, or an abort requested in it,
  stops the batch before the next image (`KGGML_STATUS_CANCELLED`); images delivered before stay valid.
- JNI: `DiffusionProgressListener.onImage(index, seed, width, height, pixels)` (`(IJII[B)V`), the pixels copied once
  into a new `byte[]`; a failed allocation ends the generation with `KGGML_STATUS_OUT_OF_MEMORY`.

## ControlNet and Canny edges (#419)

- `kggml_diffusion_context_params.control_net_path` / `keep_control_net_on_cpu` and
  `kggml_diffusion_generate_params.control_image` / `control_strength` (all appended: initialise the structs with their
  `*_default_params()`), and `kggml_diffusion_canny_edges()`, which needs no context. A control image without a loaded
  ControlNet is `KGGML_STATUS_INVALID_ARGUMENT`, a ControlNet that does not fit the model `KGGML_STATUS_MODEL_LOAD_FAILED`.
  Strength 0 is passed to stable-diffusion.cpp as "no control image".
- The patch ([`cmake/kggml-sd-patch.cmake`](cmake/kggml-sd-patch.cmake), [`src/sd_control.inl`](src/sd_control.inl))
  creates the ControlNet from its own file's tensors. Upstream describes it with the main model's, which hold none of the
  ControlNet's, so SD 2.x ControlNets (linear projections) could never load. It also refuses models without the full
  UNet and the diffusers layout with a message, fails the generation when the ControlNet's graph fails (upstream logs
  that and samples on without it), and does not VAE-encode the control image for models that do not take it as latent.
- `kggml_patch_sd_preprocessing()` corrects upstream's Canny (`src/preprocessing.hpp`): non-maxima were suppressed along
  the edge instead of across it, vertical edges from bright to dark were dropped, the faintest gradients stayed in the
  result, rounding errors made edges in a flat image, a black image was all edges, a line was left 3 px from the
  right and bottom borders, and weak edges were dropped unless a strong pixel was next to them (they now stay when a run
  of weak pixels links them to one).

## Step caches (#423)

- `kggml_diffusion_generate_params.cache` (appended: initialise the struct with its `*_default_params()`),
  `kggml_diffusion_context_info.cache_modes` and `kggml_diffusion_cached_steps()`. The defaults are those of
  stable-diffusion.cpp's `sd_cache_params_init()`; `threshold` and `end_fraction` below 0 stand for the mode's own.
- stable-diffusion.cpp logs a warning and samples **without** a cache when the mode does not fit the model, when a range is
  empty, and for SPECTRUM with the CFG++ samplers. The wrapper rejects all of them with `KGGML_STATUS_INVALID_ARGUMENT`.
- **TaylorSeer and Cache-DiT are left out** (mode values 4 and 5 are rejected). At the pinned commit
  `CacheDitConditionState` never calls `TaylorSeerState::approximate()`, so both reuse the last output exactly like
  DBCACHE. In the same code the warm-up, the limits on cached steps and the step mask have no effect, because `begin_step()`
  marks the step active before it checks them, so the C ABI has no fields for them. Check this again when the pin moves.
- SPECTRUM reads an end that rounds down to step 0 as "no end"; the wrapper then samples without a cache.
- The patch ([`cmake/kggml-sd-patch.cmake`](cmake/kggml-sd-patch.cmake), [`src/sd_cache.hpp`](src/sd_cache.hpp)) appends
  `kggml_sd_cache_modes()`, reports the number of replaced model evaluations, which upstream only logs, and sends the noisy
  previews of the steps SPECTRUM predicts, which upstream skips.

## Error handling, threading and cancellation

- Every `kggml_status`-returning entry point runs behind `kggml::diffusion::guarded()` (`src/guard.hpp`):
  `std::bad_alloc` → `KGGML_STATUS_OUT_OF_MEMORY`, other `std::exception` → `KGGML_STATUS_NATIVE_FAILURE`, anything
  else → `KGGML_STATUS_UNKNOWN`, with a thread-local message in `kggml_diffusion_last_error()`. No C++ exception
  crosses the FFI boundary. User callbacks are wrapped too (a throwing callback aborts the generation).
- Model loading: every given path is opened first (`MODEL_LOAD_FAILED` naming the missing / empty file);
  `new_sd_ctx()` returning NULL, or throwing a `std::exception` while parsing, is `MODEL_LOAD_FAILED` with the first
  stable-diffusion.cpp `ERROR` log line appended (e.g. `get sd version from file failed`).
- stable-diffusion.cpp's log and progress hooks are **process-wide** and it has **no abort hook** at the pinned
  commit. The wrapper installs one dispatcher for each, once per process (`std::call_once`; never re-registered, so
  contexts cannot clobber each other), and routes every call to the generation running on the **calling thread**
  (a `thread_local` pointer set for the duration of `kggml_diffusion_generate()`). The sampler reports progress on
  the thread that called `generate_image()`, so concurrent generations on different contexts never see each other's
  callbacks. Progress reported while no generation is active (weight loading inside `new_sd_ctx()`) is ignored.
- Abort: `kggml_diffusion_request_abort()` latches an atomic flag (any thread); the per-call `abort_cb` is polled
  too. Both are checked before generation starts and at every progress point (each denoising step, each VAE tile
  with `vae_tiling`). On abort the dispatcher throws a private `AbortSignal` (not a `std::exception`, so upstream
  `catch (const std::exception &)` blocks never swallow it). It unwinds stable-diffusion.cpp's sampler — RAII-only
  C++ frames at the pinned commit — back into `kggml_diffusion_generate()`, which returns `KGGML_STATUS_CANCELLED`.
  **Limitation:** the granularity is one denoising step (the step being computed finishes first); a graph compute
  itself is not interrupted, because stable-diffusion.cpp does not expose its ggml backends for
  `ggml_backend_cpu_set_abort_callback()`. Transient compute buffers of an aborted run stay allocated in the context
  until the next generation reuses them or the context is freed. The flag stays latched until
  `kggml_diffusion_clear_abort()`. On MSVC the library is compiled with `/EHs /EHc-` because the unwind passes
  `generate_image()`, which is declared `extern "C"`.
- A graph compute that fails (e.g. ggml's OpenCL backend rejecting an op it has no kernel for, which the patched
  backend reports as `GGML_STATUS_FAILED` instead of aborting, #238) makes stable-diffusion.cpp's runner return an
  empty tensor. The denoising loop and the VAE decode return failure on that, but the pinned commit
  `GGML_ASSERT(!result.empty())`s after every text-encoder pass (`src/conditioner.hpp`) and at three sites in
  `src/stable-diffusion.cpp`, which would kill the process. The build compiles a patched copy instead
  ([`cmake/kggml-sd-patch.cmake`](cmake/kggml-sd-patch.cmake): `conditioner.hpp` and `stable-diffusion.cpp` patched,
  `diffusion_model.hpp` and `hidream_o1.hpp` copied verbatim so their quoted includes resolve to the patched
  conditioner; the submodule stays untouched) where each of those asserts throws `std::runtime_error`, so
  `kggml_diffusion_generate()` returns `KGGML_STATUS_NATIVE_FAILURE` and the context stays usable. Configuring fails if
  a stable-diffusion.cpp bump changes the number of those asserts, and `scripts/ci/verify-diffusion-pin.sh` checks that
  the patch still applies.
- A tensor buffer the backend refuses (#276): stable-diffusion.cpp does not always check
  `ggml_backend_alloc_ctx_tensors()`. `StableDiffusionGGML::init()` ignores a failed weight buffer for the text
  encoders and the diffusion model(s) and then loads weights into unallocated tensors (`GGML_ASSERT(buffer)`), the
  runners' cache buffer is `GGML_ASSERT`ed and the ControlNet buffer is not checked. The generated `sd_ggml_compat.h`,
  force-included into every stable-diffusion.cpp source, maps that call onto
  [`src/tensor_alloc.cpp`](src/tensor_alloc.cpp), which throws `AllocationError` instead of returning NULL for a
  context with tensors to allocate, and the patched `new_sd_ctx()` frees the half-built context before rethrowing.
  `kggml_diffusion_context_create()` returns `KGGML_STATUS_BACKEND_UNAVAILABLE` for a GPU buffer (`DiffusionEngine`
  falls back along `ComputeBackend.fallback` when `allowBackendFallback` is on) and `KGGML_STATUS_OUT_OF_MEMORY` for the
  CPU; a generation that hits one returns the same statuses and retires the context ("load the model again"). The test
  hook `kggml_diffusion_test_fail_tensor_allocs(n)` forces the failure.
- Logging: stable-diffusion.cpp is silent by default (`KGGML_DIFFUSION_LOG=1` or `=debug` echoes it to stderr).
  `new_sd_ctx()` resets the process-wide ggml logger to ggml's stderr default; `kggml_diffusion_context_create()`
  saves and restores the previous ggml logger around it (context creation is serialized by a mutex for that).
  Upstream formats log lines in a static buffer, so concurrent contexts may interleave diagnostic text (never
  status codes).
- Contexts are not thread-safe; the Kotlin engine serializes every call on one dedicated single-threaded dispatcher.
  Generation output is the RGB8 buffer allocated by stable-diffusion.cpp, handed over without a copy; free it with
  `kggml_diffusion_image_free()`.

## Tests

`tests/` is a GoogleTest suite registered with CTest (50 cases, labelled `kggml-diffusion`). It needs no model:
real inference with a synthetic diffusion model is not part of #16. It covers:

- **Init error handling** through the real stable-diffusion.cpp loader: missing / empty files, junk bytes with
  `.gguf` / `.safetensors` / `.ckpt` / `.bin` extensions, a safetensors header with an absurd length, a truncated
  GGUF, a well-formed GGUF that is not a diffusion model (all `MODEL_LOAD_FAILED` with a message), out-of-range
  parameters (`INVALID_ARGUMENT`), CoreML / missing GPU devices (`BACKEND_UNAVAILABLE`), concurrent failing creates
  with per-thread messages, and no leaked runtime reference or context after any failure. GGUF fixtures are written
  at test time through the shared runtime's `gguf_*` API (see `NOTICE`).
- **`extern "C"` exception safety** with test-only hooks (`src/kggml_diffusion_testing.h`, compiled in only with
  `KGGML_DIFFUSION_TEST_HOOKS`, never in release builds): faults injected at the guard entry and thrown mid-generation
  through upstream frames (`std::bad_alloc` → `OUT_OF_MEMORY`, `std::runtime_error` / `std::out_of_range` →
  `NATIVE_FAILURE`, `throw 42` → `UNKNOWN`), throwing user callbacks, thread-local errors and faults.
- **Progress / abort plumbing**: `kggml_diffusion_test_simulate_generate()` runs the real generation machinery with
  the sampler replaced by a loop over upstream's own `pretty_progress()`, so callbacks travel through the
  process-wide hook exactly as in a real run: steps `0..N` in order with the right totals and `user_data` on the
  calling thread, abort callback at step k → `CANCELLED` with no later progress, latched `request_abort()` (before
  start and from another thread mid-run), re-entrant generation rejected, six concurrent contexts with different
  step counts / abort points without cross-talk, the context reusable after an abort or fault, and the zero-copy RGB8
  hand-over / `kggml_diffusion_image_free()`.
- **Image to image** (`test_img2img.cpp`, #291): every native image-to-image validation rule on stub contexts (with and
  without `kggml_diffusion_test_set_vae_encoder()`), the defaults, `vae_encoder` in the context info, and the phases
  `kggml_diffusion_progress_phase()` reports through the real dispatch (`kggml_diffusion_test_simulate_generate_phases()`:
  encode tiles, then steps, then decode tiles; `NONE` outside a callback; an abort during the encode). The
  `DiffusionSdPatch` test checks that the patched copy contains both phase scopes and that patching fails without the
  functions they go into.
- **ControlNet and Canny** (`test_control.cpp`, #419): a generated ControlNet with upstream's real network at a tenth of
  its width (`kggml_diffusion_test_write_control_net()`), run by the real sampler next to a fake model: strength 0 equals
  no control, other-sized control images, batches, no stale hint after an abort, a failing graph, and the load errors
  (SD 1.x / 2.x mix-ups, a missing tensor, the diffusers layout, models without the full UNet). Canny against a golden
  picture, flat and tiny images, `inverse`, in-place use and bad arguments.
- **Step caches** (`test_cache.cpp`, #423): stable-diffusion.cpp's real sampler and caches around a fake UNet and a fake DiT
  model that count their runs: every mode replaces runs and reports them, no cache is bit-identical before and after one,
  threshold 0, ranges, CFG, batches, a ControlNet, aborts, and every rejected mode, sampler and value.
- **ABI**: `GGML_MAX_NAME == 128` in this module's translation units and the 100-character tensor-name check above.

## Manual verification

Deferred to the owner's acceptance pass (`docs/MANUAL_VERIFICATION.md`): generate one image with a real model through
the C ABI on desktop (CPU, and Metal on macOS / Vulkan where available) and check the output and abort latency.

1. Download a small SD 1.5-class checkpoint in GGUF / safetensors form (for example a q8_0 SD 1.5 GGUF) to
   `$MODEL`. Build the host library: `kggml-diffusion/native/scripts/build-host.sh --no-tests`.
2. Save as `/tmp/sd-smoke.c` and build it against `build/native-diffusion` (`cc /tmp/sd-smoke.c
   -Ikggml-diffusion/native/include -Ikggml-runtime/native/include -Lbuild/native-diffusion/lib -lkggml_diffusion
   -Wl,-rpath,$PWD/build/native-diffusion/lib -Wl,-rpath,$PWD/build/native/lib -o /tmp/sd-smoke`):

   ```c
   #include "kggml_diffusion.h"
   #include <stdio.h>
   #include <stdlib.h>
   static void on_progress(int32_t s, int32_t n, float t, void * u) { (void) u; printf("step %d/%d %.2fs\n", s, n, t); }
   static int32_t stop_at(void * u) { (void) u; return 0; }
   int main(int argc, char ** argv) {
       kggml_diffusion_context_params cp; kggml_diffusion_context_default_params(&cp);
       cp.model_path = argv[1]; cp.backend = argc > 2 ? atoi(argv[2]) : KGGML_BACKEND_CPU;
       kggml_diffusion_context * c = NULL;
       if (kggml_diffusion_context_create(&cp, &c)) { printf("%s\n", kggml_diffusion_last_error()); return 1; }
       kggml_diffusion_generate_params gp; kggml_diffusion_generate_default_params(&gp);
       gp.prompt = "a lighthouse on a cliff at sunset"; gp.width = gp.height = 512; gp.sample_steps = 20; gp.seed = 42;
       kggml_diffusion_image img;
       int s = kggml_diffusion_generate(c, &gp, on_progress, stop_at, NULL, &img);
       printf("status %d %ux%ux%u %s\n", s, img.width, img.height, img.channels, kggml_diffusion_last_error());
       FILE * f = fopen("/tmp/sd-smoke.ppm", "wb");
       fprintf(f, "P6 %u %u 255\n", img.width, img.height); fwrite(img.data, 1, img.width * img.height * 3, f); fclose(f);
       kggml_diffusion_image_free(&img); kggml_diffusion_context_free(c); return s;
   }
   ```
3. Run `/tmp/sd-smoke "$MODEL"` (CPU) and, on macOS, `/tmp/sd-smoke "$MODEL" 1` (Metal) / elsewhere `... 2` (Vulkan;
   needs a runtime built with `kggml-runtime/native/scripts/build-host.sh --vulkan`, since this C program does not load
   the `:kggml-runtime-vulkan` add-on):
   steps 0..20 are printed in order, status is 0, and `/tmp/sd-smoke.ppm` shows the prompt.
4. Change `stop_at` to `return 1;` after a few steps (e.g. count calls in a static) and rerun: status is 5
   (`KGGML_STATUS_CANCELLED`) within one step's time of the abort, nothing is written past that step, and a second
   `generate` on the same context (after removing the abort) still succeeds.
