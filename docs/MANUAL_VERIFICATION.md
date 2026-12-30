# Deferred manual and physical verification

Checks that need a person or a physical device. Agent sessions never wait for these: each one is
documented and listed here by the PR that introduces it, and the PR merges on its automated gates
(AGENTS.md Section 3, "Deferred Manual & Physical Verification"). The owner works through the open
items before a release is published. The headings group the items by the pre-release phase that added them.

Format: `- [ ] [#<issue>] <check> — <procedure link>`. Tick an item (with the date and result)
when it has been run; a failed check becomes a new issue.

## Phase 2

- [ ] [#9] On a physical iPhone, `ComputeBackend.CPU_ONLY` completes Whisper transcription while
  the app is backgrounded, with no Metal `accessRevoked` abort — procedure in
  `samples/whisper-only-minimal/README.md` ("Physical iOS background `CPU_ONLY` verification").

## Phase 3

- [ ] [#12] Live dictation in `:samples:kggml-showcase` shows partial hypotheses with < 400 ms lag and commits
  punctuated, timestamped segments across >= 3 minutes of continuous speech, writing no WAV files — procedure in
  `samples/kggml-showcase/README.md` ("Live dictation latency and multi-minute continuity").
- [ ] [#12] On a physical iPhone, the Whisper Studio background stress toggle shows `CPU_ONLY` transcribing in the
  background while Metal is cut off, and the default `CPU_ONLY` fallback keeps the app alive — procedure in
  `samples/kggml-showcase/README.md` ("iOS background stress: `CPU_ONLY` vs. Metal").
- [ ] [#12] CI re-run on macOS/Windows once Actions minutes reset (compiles the showcase iOS AVAudioEngine capture and
  runs iOS simulator tests) — https://github.com/donfuldauer/kggml/pull/42

## Phase 4

- [ ] [#13] CI re-run on macOS/Windows once Actions minutes reset (macOS arm64 + `KggmlLlama.xcframework` iOS device /
  simulator build and Mach-O audit, Windows MSVC `kggml-llama` build + CTest) — https://github.com/donfuldauer/kggml/pull/44
- [ ] [#14] `LlamaEngine` with a real instruct / embedding GGUF on a physical iPhone and Android device and on desktop
  (Metal / Vulkan / CPU offload, coherent streaming, prompt cancellation latency, JSON-schema output, session
  restore, embedding similarity) — procedure in `kggml-llama/README.md` ("Manual verification").
- [ ] [#15] VLM image prompts with a real vision GGUF + `mmproj` on a physical iPhone and Android device and on desktop
  (camera JPEG and `Rgb` bitmap described correctly, GPU / CPU projector, abort mid-stream, no files in cache / temp
  directories) — procedure in `kggml-llama/README.md` ("Manual verification", step 7).
- [ ] [#14] CI re-run on Windows (billing / spending-limit refusal: MSVC build of the new `kggml_llama_jni` bridge +
  `:kggml-llama:jvmTest`) — https://github.com/donfuldauer/kggml/pull/46
- [ ] [#16] `libkggml_diffusion` txt2img with a real SD 1.5-class GGUF through the C ABI on desktop (CPU, plus Metal on
  macOS / Vulkan where available): steps reported in order, a coherent image, abort within one step and the context
  reusable afterwards — procedure in `kggml-diffusion/native/README.md` ("Manual verification").
- [ ] [#16] CI re-run on Windows (billing / spending-limit refusal, job failed with no logs: MSVC `kggml-diffusion` build
  incl. `/EHs /EHc-`, `GGML_MAX_NAME=128` runtime/whisper/llama rebuild + CTest) — https://github.com/donfuldauer/kggml/pull/49
- [ ] [#17] `DiffusionEngine` with a real SD 1.5-class model on a physical iPhone and Android device and on desktop
  (Metal / Vulkan / CPU, progress `0..N` in order, a coherent 512x512 image, same seed = same image, cancellation within
  one step and the engine reusable afterwards, `CPU_ONLY` in the iOS background, stable memory across 10 generations) —
  procedure in `kggml-diffusion/README.md` ("Manual verification").
- [ ] [#17] CI re-run on Windows (billing / spending-limit refusal, job failed with no logs: MSVC `kggml_diffusion_jni`
  build + `:kggml-diffusion:jvmTest` against the native libs) — https://github.com/donfuldauer/kggml/pull/51
- [ ] [#18] Model manager on physical Android/iOS devices (real GGUF download resumed after airplane mode and app
  kill, SHA-256 mismatch leaves no `.part`, `send-trim-memory` / iOS memory warning closes idle resident engines,
  peak-RAM estimate within ~±30% of measured RSS) — procedure in `kggml-model-manager/README.md` ("Manual verification").
- [ ] [#19] Showcase Model Manager real downloads on a physical Android phone and iPhone (progress, pause / resume, resume
  after airplane mode and app kill, SHA-256 shown and matching Hugging Face, metadata + peak-RAM estimate, "Use in
  Chat") — procedure in `samples/kggml-showcase/README.md` ("Model Manager: real downloads on devices").
- [ ] [#19] Showcase OS low-memory eviction on devices (`adb shell am send-trim-memory … RUNNING_CRITICAL` /
  `RUNNING_MODERATE`, iOS Simulate Memory Warning and device memory pressure: idle engines closed and RSS released,
  leased engine survives, reload on next use) — procedure in `samples/kggml-showcase/README.md` ("Model Manager: OS
  low-memory eviction on devices").
- [ ] [#19] Showcase LLM Chat / structured output / embeddings / VLM with real GGUF models on desktop, Android and iPhone
  (streaming, cancel, thread / GPU-layer reload, KV snapshot restore, JSON-schema output, camera + library images with
  no temp files) — procedure in `samples/kggml-showcase/README.md` ("LLM Chat, structured output and vision on
  hardware").
- [ ] [#19] Showcase Diffusion Image Studio with a real SD 1.5 model on desktop, Android and iPhone (progress, same seed =
  same image, cancel within one step, PNG export opens in an image viewer) — procedure in
  `samples/kggml-showcase/README.md` ("Diffusion Image Studio on hardware").
- [ ] [#20] Whisper live dictation and LLM Chat streaming at the same time in `:samples:kggml-showcase` on a physical
  Android phone, an iPhone and desktop (both keep producing output, no crash or OOM, one mapping per `libggml*` library
  on Android) — procedure in `integration-tests/README.md` ("Whisper and Llama together on devices").
- [ ] [#22] External links in the Markdown docs (CI has no network rule for them, and GitHub links only resolve for
  unauthenticated readers once the repository is public): `./scripts/ci/verify-docs.sh --online --only links`
  reports no failures — procedure in `CONTRIBUTING.md` ("Documentation").
- [ ] [#22] README quickstart on real hardware: the `README.md` Whisper, Llama, Diffusion and model-manager snippets
  (compiled by `:docs-snippets`) produce sensible output with real models on desktop, a physical Android phone and an
  iPhone, and the iOS background guidance (`BackendConfig.CPU` / `observeAppLifecycle`) keeps transcription running
  in the background — the same procedures as the module READMEs' "Manual verification" sections.

## Phase OSS

- [ ] Android instrumented suites on an emulator or phone before each release (CI runs no Android emulator):
  `./scripts/ci-local.sh --only instrumented` (or `./scripts/ci/run-android-instrumented.sh`) with an arm64 or x86_64 AVD passes, with the real native libraries
  bundled and required.
- [ ] [#154] The shared `EngineLifecycleContract` suites (`WhisperEngineLifecycleTest`, `LlamaEngineLifecycleTest`,
  `DiffusionEngineLifecycleTest`, `commonTest` via `:kggml-test-support`) pass on an Android device / emulator in the
  same instrumented run above (`connectedAndroidDeviceTest` of the three engines).
- [ ] Owner, right after the repository is made public: private vulnerability reporting enabled (Settings → Advanced
  Security → "Private vulnerability reporting"), so the `SECURITY.md` and issue-template report links open the
  advisory form; Security → "Report a vulnerability" opens it.
- [x] [#23] Owner: Central Portal namespace `com.donfuldauer` verified, release secrets added, public signing key on a
  keyserver, then a `release.yml` dry-run dispatch from `main` is green and its bundle validates in the portal —
  procedure in `docs/RELEASING.md` ("Before the first release" and "Dry run").
  Verified on 2026-11-28: dry-run `#46182545730` passed (43 components / 9 root coordinates signed & audited), manual
  Central Portal upload validated 70/70 components, and tag `v0.1.0` release `#46192098367` uploaded and reached
  `VALIDATED` (deployment `34877c3b-07c8-4b7c-874c-426f9ec8869a`) with the draft GitHub release created.
- [ ] [#83] Android GPU add-on on a physical phone with a Vulkan 1.1+ GPU (owner's Pixel; ideally also one Adreno and
  one Mali device): the showcase Backends screen lists Vulkan as available; whisper, llama (SmolVLM / Qwen) and
  diffusion (SD-Turbo, 4 steps, 512x512) produce correct output on `GPU_VULKAN` and `AUTO`, and diffusion is faster than
  on `CPU_ONLY`; on a device without a usable driver the logcat warning appears and everything runs on the CPU.
- [x] PowerVR exclusion on the owner's Pixel 11 Pro (Tensor, Imagination PowerVR GPU): with the showcase from this change,
  the Backends screen shows Vulkan registered with 0 devices, `AUTO` and `GPU_VULKAN` load and run whisper, llama and
  diffusion on the CPU without hanging (before: model loads hung or the app stopped responding on Vulkan).
  Verified by the owner on 2026-11-27 on a Pixel 11 Pro with a build containing #102 and #103: passed, Vulkan falls
  back to the CPU.
- [ ] Android OpenCL add-on on a Qualcomm Adreno phone (Snapdragon): the showcase Backends screen lists OpenCL as
  available (whisper's and llama's `AUTO` is `CPU_ONLY` on Android since #160 / #245, diffusion's never
  picks OpenCL there since #238);
  whisper and llama produce correct output on `GPU_OPENCL` (diffusion on `GPU_OPENCL` may instead fail the generation
  with `NativeFailureException`: see the #238 item). On a phone without OpenCL (Pixel) the logcat
  warning appears and Vulkan / the CPU are used.
- [ ] [#156] OpenCL model load on an Adreno phone (same device as the item above; #156 was seen on an Adreno 730): with
  `kggml-runtime-opencl` in the showcase, `WhisperEngine(model, BackendConfig(GPU_OPENCL))` loads and transcribes the
  sample without the `SIGSEGV` in `libggml-opencl.so` (`ggml_backend_buft_alloc_buffer_n`), and
  `engine.activeBackend == GPU_OPENCL` (whisper's `AUTO` reports `CPU_ONLY` since #160); llama and diffusion models also load on `GPU_OPENCL`. Procedure:
  `kggml-runtime-opencl/README.md` ("How it is built"), then the showcase Transcribe / Chat / Image screens with the
  OpenCL backend selected.
- [ ] [#157] Vulkan model load on an Adreno phone (#157 was seen on an Adreno 730): with `kggml-runtime-vulkan` in the
  showcase and the OpenCL add-on removed (or `BackendConfig(GPU_VULKAN)` selected), `WhisperEngine(model,
  BackendConfig(GPU_VULKAN))` loads and transcribes the sample without the `SIGSEGV` at address 0 in
  `libggml-vulkan.so` (`ggml_backend_buft_alloc_buffer_n`), and `engine.activeBackend == GPU_VULKAN`; llama and
  diffusion models also load on `GPU_VULKAN`. If the driver lacks `vkGetBufferDeviceAddress`, logcat shows the
  `disabling buffer device addresses` warning and inference still runs. Procedure: `kggml-runtime-vulkan/README.md`
  ("How it is built"), then the showcase Transcribe / Chat / Image screens with the Vulkan backend selected.
- [ ] [#156] CI re-run on macOS (hosted macOS arm64 runner never acquired, job cancelled before any step: host
  build + CTest with the patched ggml pin check, `macosArm64Test`, `iosSimulatorArm64Test`, iOS framework links) —
  https://github.com/donfuldauer/kggml/pull/164
- [ ] [#91] JVM desktop on arm64 hardware, with the released (or `-Pkggml.bundleNative=true`) jar: on a Windows on ARM
  laptop (Snapdragon X) and on an arm64 Linux machine (Raspberry Pi 5, Graviton, Jetson), the whisper-only-minimal
  desktop app transcribes the sample, and `./gradlew jvmTest -Pkggml.requireNative=true` passes. CI only cross-compiles
  these: linux-aarch64 CTest runs under qemu, windows-aarch64 is checked for the ARM64 machine type only.
- [ ] [#92] JVM desktop Vulkan add-on on a Linux x86_64 machine with a real GPU driver (Mesa radv/anv or NVIDIA): with
  `kggml-runtime-vulkan` on the classpath, the showcase desktop Backends screen lists Vulkan as available and `AUTO`
  resolves to it; whisper and llama produce the same output as on `CPU_ONLY`, faster. CI only checks registration on
  Mesa's software lavapipe device.
- [ ] [#92] JVM desktop Vulkan add-on on a Windows x64 PC with a GPU driver (NVIDIA, AMD or Intel; `vulkan-1.dll` in
  `System32`): with the released (or `-Pkggml.bundleNative=true`) `kggml-runtime-vulkan` jar on the classpath, the
  showcase desktop Backends screen lists Vulkan as available, `AUTO` resolves to it, and whisper and llama produce the
  same output as on `CPU_ONLY`, faster. CI (no GPU or Vulkan driver on the runner) only checks that the module is built,
  found and tried, and that `AUTO` falls back to the CPU — procedure:
  [kggml-runtime-vulkan/README.md, "How it is built"](../kggml-runtime-vulkan/README.md#how-it-is-built)
- [ ] [#159] Android CPU backend variant choice on real phones: a phone with i8mm (Galaxy S22+) logs `using ggml CPU
  backend libggml-cpu-android_armv8.6_1.so` and an ARMv8.0 device (Cortex-A53, no dot product) logs
  `libggml-cpu-android_armv8.0_1.so` and transcribes without `SIGILL` — [kggml-runtime/native/README.md, "CPU backend
  variants (Android)"](../kggml-runtime/native/README.md#cpu-backend-variants-android)
- [ ] [#160] Whisper `AUTO` and the OpenCL kernel cache on an Adreno phone (Galaxy S22+) with both GPU add-ons: the
  showcase Whisper screen on `Auto` reports `CPU_ONLY`; on `OpenCL` it reports `GPU_OPENCL`, logs `ggml_opencl: kernel
  cache enabled at '<cache dir>/kggml-opencl'`, and the second launch loads markedly faster than the first. Re-measure
  the CPU / OpenCL table with Kggml's pinned ggml and update it — [README.md, "Whisper and llama on
  Android GPUs"](../README.md#whisper-and-llama-on-android-gpus)
- [ ] [#161] iOS CPU variants on real devices: an A9/A10 iPad logs `kggml: using ggml CPU backend armv8.0` and
  transcribes on `CPU_ONLY` without `SIGILL`; A11+ / A13+ / A15+ devices log `apple_a11` / `apple_a13` / `apple_a15`;
  `CPU_ONLY` whisper time and llama tokens/s with and without `KGGML_CPU_VARIANT=armv8.0` recorded in the issue —
  [kggml-runtime/native/README.md, "CPU variants (iOS)"](../kggml-runtime/native/README.md#cpu-variants-ios)
- [ ] [#138] Native sanitizer CTest builds on a macOS arm64 host (Apple clang, no LeakSanitizer): `./scripts/ci-local.sh
  --only sanitizers` passes, i.e. ASan+UBSan and TSan builds of the runtime and the three engines — [CI_WORKFLOWS.md,
  "Step-Level Gating"](CI_WORKFLOWS.md#3-step-level-gating--prebuilt-native-caching-ciyml)
- [ ] [#155] Engines on Windows on ARM hardware (Snapdragon X laptop): build the runtime and the three engines with
  their `build-windows-arm64.cmd` scripts, then run the desktop showcase with `-Dkggml.native.path`,
  `-Dkggml.whisper.native.path`, `-Dkggml.llama.native.path` and `-Dkggml.diffusion.native.path` pointing at the
  `bin` directories; Transcribe, Chat and Image all produce output on `CPU_ONLY`. CI only cross-compiles the engines
  and audits the ARM64 PE imports/exports — [kggml-whisper/native/README.md, "Build"](../kggml-whisper/native/README.md#build)
- [ ] [#153] First real release: GitHub Pages is enabled (Source: GitHub Actions), the `api-docs` job of `release.yml`
  deploys the Dokka site, and <https://donfuldauer.github.io/kggml/> lists every published module with working source
  links — [RELEASING.md, "Before the first release"](RELEASING.md#before-the-first-release)
- [ ] Versioned API reference: run `api-docs.yml` for `v0.2.0` (Actions → API reference → Run workflow, tag `v0.2.0`);
  <https://donfuldauer.github.io/kggml/> then shows `0.2.0` next to the name and the release has the asset
  `kggml-api-docs-0.2.0.zip`. After the `0.3.0` release the site shows `0.3.0` selected in a version dropdown that
  also lists `0.2.0`, and picking it opens the same page under `older/0.2.0/` — [RELEASING.md, "API
  reference"](RELEASING.md#api-reference)
- [ ] [#153] CI re-run on macOS (the macOS job of `ci.yml` first never got a runner, then hung in runner setup) —
  [PR #190](https://github.com/donfuldauer/kggml/pull/190)
- [x] [#218] No ART "JNI critical lock held" warning while transcribing and generating: on an Android device run the
  showcase's Transcribe (an 11 s clip, `small` model) and Chat (a long prompt) screens with allocation pressure in the
  app, then `adb logcat | grep -i "critical"` shows no `kggml-whisper-*` / `kggml-llama-*` thread holding a JNI
  critical section — [kggml-whisper/native/README.md, "Kotlin bindings"](../kggml-whisper/native/README.md#kotlin-bindings-whisperengine)
  Verified on 2026-12-04 on a Galaxy S22+ (SM-S906U1, Adreno 730, Android 16) in a consumer app (not the showcase)
  against `0.2.0-20261204.151432-2`: passed. Whisper: 11 runs, no warning (the previous snapshot logged a 161 ms hold).
  Llama: `qwen2.5-0.5b-instruct-q4_k_m`, 1,180-token prompt, 128 max tokens, a background thread allocating 256 KB
  arrays; `CPU_ONLY`, `GPU_VULKAN`, `GPU_OPENCL` and `AUTO` each in a fresh process, 750 to 8,407 GC lines per run and
  no `JNI critical lock held` line.
- [ ] [#218] CI re-run on macOS (the macOS job of `ci.yml` was never acquired by a hosted runner: "capacity
  constraints") — [PR #221](https://github.com/donfuldauer/kggml/pull/221)
- [x] [#230] CI re-run on macOS (the macOS job of `ci.yml` never got a hosted runner and was cancelled after 16 min,
  before any step) — [PR #230](https://github.com/donfuldauer/kggml/pull/230)
  Verified on 2026-12-04: the macOS job got a runner and passed on the PR's next head (`3a21614`,
  [run 47370472404](https://github.com/donfuldauer/kggml/actions/runs/47370472404/job/145171952572)).
- [x] [#220] ggml's log and native stderr reach logcat: on an Android device with Vulkan, run a showcase screen with
  `GPU_VULKAN`; `adb logcat -s ggml` shows ggml-vulkan's device lines (`D/ggml`, ggml logger), and loading a model on
  the Chat screen shows llama.cpp's `llama_model_loader: ...` lines (`W/ggml`, forwarded stderr) —
  [kggml-runtime/native/README.md, "Native logs on Android"](../kggml-runtime/native/README.md#native-logs-on-android)
  Verified on 2026-12-04 on the same Galaxy S22+ and snapshot, with no stderr redirect in the app: passed. ggml and
  kggml lines appear under tags `ggml` / `kggml`, including ggml-vulkan's pipeline-failure lines, and llama.cpp's
  `llama_model_loader: ...` lines arrive as `W/ggml`.
- [x] [#219] Vulkan Whisper on an Adreno 730 phone (Galaxy S22+): with `kggml-runtime-vulkan` in the showcase,
  `WhisperEngine(model, BackendConfig(GPU_VULKAN))` with a quantized (`q8_0`) model either transcribes the sample on
  the GPU (`engine.activeBackend == GPU_VULKAN`, no `createComputePipeline: ErrorUnknown`) or falls back to the CPU at
  load (`activeBackend == CPU_ONLY`, logcat shows `kggml_whisper: Vulkan backend failed the load-time warm-up`). If
  logcat shows `disabling buffer device addresses`, record the Vulkan / driver version and extension state it prints in
  #219; a second load on Vulkan does not hang —
  [kggml-whisper/native/README.md, "Manual check: Vulkan on an Adreno phone"](../kggml-whisper/native/README.md#manual-check-vulkan-on-an-adreno-phone)
  Verified on 2026-12-04 on the same Galaxy S22+ (driver 0615.98) and snapshot: passed via the CPU fallback. Vulkan
  still fails to link quantized shaders (`matmul_quant_f32_f16acc_aligned_0`, also `matmul_quant_f32_aligned_0` with
  `GGML_VK_DISABLE_F16=1`), so the small tile did not help (#231 removes it); the warm-up fails at load and the
  engine reloads on `CPU_ONLY` with a correct transcript. Three Vulkan loads in one process: no hang (load 509 / 273 /
  264 ms, transcription 395 / 391 / 401 ms). Buffer device addresses: `device Vulkan 1.1.128, driver version
  0x80267062, VK_KHR_buffer_device_address offered, not enabled`. Llama on Vulkan also fails
  (`mul_mat_vec_q8_0_f32_f32`) and falls back to the CPU at load (#223).
- [ ] [#238] SD-Turbo (`sd_turbo-f16-q8_0.gguf`, 512x512, 4 steps) on a Galaxy S22+ (Adreno 730) with the OpenCL add-on:
  on `Auto` the engine reports `CPU_ONLY` (or `GPU_VULKAN`) and generates the image; on `OpenCL` it either generates the
  image or fails the generation with `NativeFailureException` without killing the process, and logcat names the
  unsupported op (`ggml_opencl: op not supported, graph not computed: op ...`) —
  [kggml-diffusion/README.md, "Manual check: OpenCL on an Adreno phone"](../kggml-diffusion/README.md#manual-check-opencl-on-an-adreno-phone)
- [ ] [#317] SD-Turbo (`sd_turbo-f16-q8_0.gguf`) with an explicit `GPU_OPENCL` on a Galaxy S22+ (Adreno 730): the
  `DiffusionEngine` constructor either loads on OpenCL, falls back to the CPU with `backendFallbackReason` set (logged
  under tag `kggml`), or throws a typed `InferenceException`, without killing the process; a failed OpenCL call reaches
  `adb logcat -s ggml` at ERROR priority —
  [kggml-diffusion/README.md, "Manual check: OpenCL on an Adreno phone"](../kggml-diffusion/README.md#manual-check-opencl-on-an-adreno-phone), step 3
- [ ] [#317] CI re-run on macOS (the `macOS` job of PR #340 passed CTest and the iOS simulator tests but was still linking the iOS
  frameworks at the 60-minute deadline and was cancelled) — [PR #340](https://github.com/donfuldauer/kggml/pull/340)
- [ ] [#239] SD-Turbo (`sd_turbo-f16-q8_0.gguf`, 512x512, 4 steps) on an iPhone 13 with `GPU_METAL` and `AUTO`: either a
  correct image on Metal, or the load falls back to `CPU_ONLY` with the `Metal backend skipped` warning; a generation that
  hits a nil Metal buffer throws `NativeFailureException` and a second one throws again without aborting the app —
  [kggml-diffusion/README.md, "Manual check: Metal on an iPhone with little GPU memory"](../kggml-diffusion/README.md#manual-check-metal-on-an-iphone-with-little-gpu-memory)
- [ ] [#318] SD-Turbo (`sd_turbo-f16-q8_0.gguf`, 512x512, 4 steps) on a Galaxy S22+ (Adreno 730) with the Vulkan
  add-on: `AUTO` and `GPU_VULKAN` load on `CPU_ONLY` with `backendFallbackReason` naming the Vulkan pipeline failure
  (`createComputePipeline: ErrorUnknown`) and generate; with `allowBackendFallback = false` the load throws
  `BackendUnavailableException` —
  [kggml-diffusion/README.md, "Manual check: Vulkan pipeline failure during the load on an Adreno phone"](../kggml-diffusion/README.md#manual-check-vulkan-pipeline-failure-during-the-load-on-an-adreno-phone)
- [ ] [#241] `AUTO_THREADS` on three-tier phones: on a Pixel 11 Pro (Tensor G6) Whisper `tiny.en-q8_0` on `CPU_ONLY`
  with Auto threads (4) is within about 20% of the best fixed thread count, and a Galaxy S22+ is no slower than before
  #241 — [kggml-runtime/native/README.md, "Default thread count
  (`AUTO_THREADS`)"](../kggml-runtime/native/README.md#default-thread-count-auto_threads)
- [ ] [#242] Metal on the iOS simulator and on an iPhone: in the simulator `Auto` and `Metal` load Whisper and llama on
  `CPU_ONLY` (no crash, readable llama output, one `Metal device ... is not offered` warning); on a physical iPhone Metal stays
  available and `Auto` still picks Core ML / Metal —
  [samples/kggml-showcase/README.md, "Metal on the iOS simulator and on an iPhone"](../samples/kggml-showcase/README.md#metal-on-the-ios-simulator-and-on-an-iphone)
- [ ] [#242] CI re-run on macOS: the `macOS` job of PR #275 passed every step through `iosSimulatorArm64Test` (all
  new simulator tests green) but was cancelled at the 60-minute deadline while linking the iOS frameworks —
  [PR #275](https://github.com/donfuldauer/kggml/pull/275)
- [ ] [#240] Diffusion native memory is released after `closeAndAwait()` on a Galaxy S22+ (SD-Turbo Q8_0, CPU) —
  [kggml-diffusion/README.md, "Manual verification" step 8](../kggml-diffusion/README.md#manual-verification-real-model-physical-devices)
- [ ] [#274] A refused GPU weight buffer on a host with a GPU backend (Metal or Vulkan): the CTest and JVM GPU cases run
  (not skipped) and pass; with fallback on the engine loads on `CPU_ONLY`, with fallback off it throws
  `BackendUnavailableException` —
  [kggml-whisper/native/README.md, "Manual check: refused GPU weight buffer on a GPU host"](../kggml-whisper/native/README.md#manual-check-refused-gpu-weight-buffer-on-a-gpu-host)
- [ ] [#243] First Metal load after an install on an iPhone: a fresh install's first `CPU_ONLY` load compiles no
  Metal code and the first Metal load uses the precompiled library, each well under a second —
  [kggml-runtime/native/README.md, "Manual check: first Metal load after an install"](../kggml-runtime/native/README.md#manual-check-first-metal-load-after-an-install)
- [ ] [#245] llama `AUTO` on an Adreno phone (Galaxy S22+) with both GPU add-ons: the showcase LLM screen on `Auto`
  reports `CPU_ONLY` and on `OpenCL` reports `GPU_OPENCL`. Measure CPU vs OpenCL with the same 1,180-token prompt,
  prompt and generation tokens/s separately, for Qwen2.5-0.5B-Instruct in Q4_0 and Q4_K_M and one 1–3B model in Q4_0,
  record the numbers in #245, and confirm `AUTO` is at least as fast as the faster backend (if OpenCL wins for some
  weight type, open an issue to choose by the GGUF's dominant weight type) — [README.md, "Whisper and llama on Android
  GPUs"](../README.md#whisper-and-llama-on-android-gpus)
- [ ] [#244] GPU fallback reasons on a Pixel 11 Pro (`GPU_VULKAN` shows the PowerVR exclusion) and a Galaxy S22+ (the
  Vulkan warm-up reason), in logcat (`kggml`), and in the showcase (Backend Inspector, Whisper studio `Fallback:` line, #280) —
  [samples/kggml-showcase/README.md, "GPU fallback reasons on Android phones"](../samples/kggml-showcase/README.md#gpu-fallback-reasons-on-android-phones)
- [ ] [#315] Device benchmarks on Sauce Labs real devices once an account with real-device access is available:
  `.sauce/espresso.yml` suite `real-devices-standard` and `.sauce/xcuitest.yml` suite `iphones-standard`, reports
  committed and profiles regenerated —
  [kggml-benchmark/RUNBOOK.md, "Sauce Labs"](../kggml-benchmark/RUNBOOK.md#6-sauce-labs)
- [ ] [#311] Qwen2.5 on the CPU of an SM8450 phone (Galaxy S22+) with the flash-attention-on reference:
  `scripts/bench/run-android-apks.sh --suite full --timeout-minutes 150 --models qwen2.5-0.5b-q4_0,qwen2.5-0.5b-q4_k_m --out build/bench/s22-full-311`
  (collected with the other `build/bench/*/` runs) reports `ok` for every flash-attention-on CPU configuration (flash
  attention off may report `mismatch` at the near-tie token #311 describes: compare the report's `text`); then the
  reports are committed and the profiles regenerated (the S22+ and iPhone 13 profiles' `useFlashAttention = false`
  came from the old flash-attention-off reference) —
  [kggml-benchmark/RUNBOOK.md, "Android phones"](../kggml-benchmark/RUNBOOK.md#3-android-phones)
- [ ] [#288] Benchmark suite on Android phones: `python3 -I scripts/ci/benchmark.py android --serial "$ANDROID_SERIAL"
  --backends cpu,vulkan,opencl` on an Adreno, a Mali and a Tensor phone, every scenario `ok`, reports attached to #288 —
  [benchmarks/README.md, "Android (device or emulator)"](../benchmarks/README.md#android-device-or-emulator)
- [ ] [#288] Benchmark suite procedure verified once on an x86_64 emulator: `python3 -I scripts/ci/benchmark.py android
  --serial "$ANDROID_SERIAL"` (the emulator's serial) completes with every scenario in the report, recorded in the PR —
  [benchmarks/README.md, "Android (device or emulator)"](../benchmarks/README.md#android-device-or-emulator)
- [ ] [#288] iPhone timings through the showcase (Whisper Studio and LLM Chat status lines, 5 runs each, medians
  recorded) — [benchmarks/README.md, "iOS (showcase, manual)"](../benchmarks/README.md#ios-showcase-manual)
- [ ] [#288] Metal on an Apple-silicon Mac: `python3 -I scripts/ci/benchmark.py run --backends cpu,metal`, every
  scenario `ok`, the `CPU_ONLY`-requested ones (and `noop`) with `backend.active` `CPU_ONLY` and every engine scenario
  requested on `GPU_METAL` with `backend.active` `GPU_METAL` —
  [benchmarks/README.md, "Linux and macOS (JVM)"](../benchmarks/README.md#linux-and-macos-jvm)
- [ ] [#288] Desktop Vulkan on Linux or Windows with a real GPU: `python3 -I scripts/ci/benchmark.py run --backends
  cpu,vulkan`, every scenario `ok`, the `CPU_ONLY`-requested ones (and `noop`) with `backend.active` `CPU_ONLY` and every
  engine scenario requested on `GPU_VULKAN` with `backend.active` `GPU_VULKAN` —
  [benchmarks/README.md, "Linux and macOS (JVM)"](../benchmarks/README.md#linux-and-macos-jvm)
- [ ] [#304] `DiffusionEngine` with a real SD 1.5 model: `modelInfo.dimensionMultiple` is 64, 520×520 fails at once
  with `IllegalArgumentException` (no progress, no generation), 512×512 and 576×576 generate images of exactly that
  size — procedure in [kggml-diffusion/README.md, "Manual verification", step 9](../kggml-diffusion/README.md#manual-verification-real-model-physical-devices)
- [ ] [#285] An iOS app built from a shared module that depends only on the Maven Central coordinates (`kggml-bom` +
  `kggml-whisper`, no Kggml download, Swift package or embedded framework) runs Whisper on a real iPhone on Metal,
  Core ML and `CPU_ONLY` — [samples/whisper-only-minimal/README.md, "Manual check: a Maven-only iOS app on an
  iPhone"](../samples/whisper-only-minimal/README.md#manual-check-a-maven-only-ios-app-on-an-iphone)
- [ ] [#93] Metal and Core ML Whisper on a real Apple-silicon Mac (Kotlin/Native `macosArm64`): an executable that
  depends only on the Maven coordinates transcribes `jfk.wav` on `GPU_METAL`, `NPU_COREML` and `CPU_ONLY`, with one
  ggml linked — [README.md, "Manual check: Whisper on a Mac (Kotlin/Native)"](../README.md#manual-check-whisper-on-a-mac-kotlinnative)
- [ ] [#289] Multi-turn chat with real instruct GGUFs (Qwen2.5-0.5B, Gemma 3 1B, Llama 3.2 1B, SmolVLM with an image)
  on Android, iPhone and desktop: replies stop at the end of the turn; in text conversations the second turn's first
  token arrives visibly faster, and an image chat's follow-up is coherent and stops at the end of the turn (no speed-up:
  image chats re-encode the conversation every turn) — [kggml-llama/README.md, "Manual verification", step 3](../kggml-llama/README.md#manual-verification-real-models-physical-devices)
- [ ] [#290] Long chat past the context (the showcase's 4096-token context, or 1024 for a quicker check; Qwen2.5-0.5B and
  Gemma 3 1B) with context shifting in the showcase on Android, iPhone and desktop: replies stay coherent after "earlier messages dropped" —
  [kggml-llama/README.md, "Manual verification", step 8](../kggml-llama/README.md#manual-verification-real-models-physical-devices)
- [ ] [#295] Q8_0 and Q4_0 KV cache with a real GGUF (Llama 3.2 1B, 8k context) on Android OpenCL (Adreno), Android
  Vulkan, iPhone Metal and desktop GPU (each with that backend requested explicitly: loads on it without a fallback)
  and desktop CPU (`BackendConfig.CPU`: runs on the CPU): answers sensibly, and the resident memory drop matches the
  estimate — [kggml-llama/README.md, "Manual verification", step 9](../kggml-llama/README.md#manual-verification-real-models-physical-devices)
- [ ] [#312] [#339] llama on OpenCL on an SM8450 phone (Galaxy S22+, Adreno 730), with a Kggml build (its OpenCL
  patches and its run-time CPU variant, which the upstream builds of #339's findings lacked):
  `scripts/bench/run-android-apks.sh --suite full --models qwen2.5-0.5b-q4_0,qwen2.5-0.5b-q4_k_m`. Delete the
  "llama on Android OpenCL is not yet verified" line of `docs/KNOWN_LIMITATIONS.md` only if the `AUTO` check below
  passes too and the report has a measured `GPU_OPENCL` run with verdict `ok` against
  the CPU reference for both models: a teacher-forced mean KL divergence of 0.02 or less and a perplexity within 5 % of
  the reference's (`teacherForcedMeanKlDivergence`, `teacherForcedPerplexityChange`, #347; a split from the
  reference's free-running greedy text at a near-tie is expected and does not fail it). Keep it if
  either run is missing, failed or not measured. Attach the OpenCL `text`, `teacherForcedDisagreements` and
  `teacherForcedKlDivergences` of each
  `mismatch` or `drift` run to #339 —
  [kggml-benchmark/RUNBOOK.md, "3. Android phones"](../kggml-benchmark/RUNBOOK.md#3-android-phones)
- [ ] [#312] llama `AUTO` on the same phone, with the OpenCL add-on installed (the benchmark sweep never runs
  `AUTO`). Load a Qwen2.5 model in an app twice. With `BackendConfig.DEFAULT`, `engine.backendConfig.backend` is
  `CPU_ONLY` (the SM8450 device profile). With `BackendConfig(backend = ComputeBackend.AUTO, useDeviceProfile =
  false)`, `activeBackend` is `CPU_ONLY`, and both `backendFallbackReason` and the `kggml` logcat line name #245 and
  #343. Record that logcat line in #339 —
  [README.md, "Whisper and llama on Android GPUs"](../README.md#whisper-and-llama-on-android-gpus)
- [ ] [#343] `test-backend-ops -o MUL_MAT` on an Adreno phone (Galaxy S22+, Adreno 730) with the patched OpenCL add-on:
  no `k=128, n=1, nr=4/8` failures, and the same cases fail with `GGML_OPENCL_MM_KQ_GQA_IMG=1
  GGML_OPENCL_MM_KQ_GQA_R4_IMG=1` —
  [kggml-runtime-opencl/README.md, "Manual check: the KQ GQA kernels on an Adreno phone"](../kggml-runtime-opencl/README.md#manual-check-the-kq-gqa-kernels-on-an-adreno-phone)

- [ ] [#335] CI re-run on Ubuntu (the glibc baseline image step, `scripts/ci/build-linux-baseline.sh`, failed in its
  `apt-get install` before any build: every other step and job passed) —
  [PR #342](https://github.com/donfuldauer/kggml/pull/342)

## Releases

- [ ] [#260] The next release's GitHub release notes equal its `CHANGELOG.md` section rendered by
  `release_notes.py render` on the tag, fixed vulnerabilities under "Security" —
  [docs/RELEASING.md, "Manual check: published release notes"](RELEASING.md#manual-check-published-release-notes)
- [ ] [#262] The next release's `release.yml` drafts the GitHub release, and its `api-docs` job attaches
  `kggml-api-docs-<version>.zip`, both with the release App token (each workflow's `GITHUB_TOKEN` is read-only) — [docs/RELEASING.md, "Before the first release" (Release GitHub App)](RELEASING.md#before-the-first-release)
- [ ] [#262] After the next `scorecard.yml` run on `main` (or a manual dispatch), code scanning shows no open
  Dangerous-Workflow, Token-Permissions or Pinned-Dependencies alert; any left is dismissed with its reason in code
  scanning (agents cannot read code scanning alerts) — https://github.com/donfuldauer/kggml/security/code-scanning
- [ ] [#265] After the next `scorecard.yml` run on `main`, the SAST alert (12) is closed: Scorecard scores SAST 10/10
  once its 30 commits all come from pull requests with a CodeQL check run (`codeql.yml` `sast-coverage` lists them)
  — [docs/CI_WORKFLOWS.md, "Security scanning"](CI_WORKFLOWS.md#security-scanning-codeql-dependency-review-osv-scorecard)
- [ ] [#354] After the next `codeql.yml` run on `main` (weekly, or a manual dispatch), code scanning shows no open
  `cpp/short-global-name`, `cpp/local-variable-hides-global-variable` or `cpp/unused-static-variable` alert (the
  filtered queries no longer report, so their alerts close; dismiss any left as "false positive", agents cannot read
  code scanning alerts) — [docs/CI_WORKFLOWS.md, "Security scanning"](CI_WORKFLOWS.md#security-scanning-codeql-dependency-review-osv-scorecard)
- [ ] [#305] After the merge, dispatch `samples-at-tag.yml` with `tag: v0.2.0` and link the run in #305 (a runtime-load
  failure there is #329); on a Mac, `./scripts/ci-local.sh --only samples-at-tag` for the first release tag with #285
  (iOS frameworks linked, `iosSimulatorArm64Test` run and both Xcode apps built from Maven Central) and for `v0.2.0`
  (macOS checks nothing: its samples predate the static Apple klibs) —
  [docs/RELEASING.md, "The samples' Kggml version"](RELEASING.md#the-samples-kggml-version)
- [ ] [#344] CI re-run on macOS (the `macOS` job of `ci.yml` on PR #346 never got a hosted runner and was cancelled after
  15 min with no steps; the Apple-silicon `iOS simulator + macOS JVM` check passed) —
  [PR #346](https://github.com/donfuldauer/kggml/pull/346)
- [ ] [#339] CI re-run on macOS (the `macOS` job of `ci.yml` on PR #349 never got a hosted runner and was cancelled after
  15 min with no steps, run 48392972539; every other check passed) —
  [PR #349](https://github.com/donfuldauer/kggml/pull/349)
- [ ] [#381] CI re-run on macOS (the `macOS` job of `ci.yml` on PR #385 never got a hosted runner and was cancelled
  with no steps, run 48803771804; every other check passed) —
  [PR #385](https://github.com/donfuldauer/kggml/pull/385)
- [ ] [#371] The showcase's chat-template controls, rendered prompt and token scoring on desktop, Android and iPhone
  with a reasoning model — step 4 of
  [samples/kggml-showcase/README.md, "LLM Chat, structured output and vision on hardware"](../samples/kggml-showcase/README.md#llm-chat-structured-output-and-vision-on-hardware)
- [ ] [#371] The showcase's diffusion sizes, device-profile switch and load-time GPU fallback line on a Galaxy S22+ —
  step 5 of
  [samples/kggml-showcase/README.md, "Diffusion Image Studio on hardware"](../samples/kggml-showcase/README.md#diffusion-image-studio-on-hardware)
- [ ] [#294] Live Hugging Face resolution: one public model, one gated model with and without an accepted token, and
  offline start with cached sidecars —
  [`kggml-model-manager/README.md` ("Manual verification")](../kggml-model-manager/README.md#manual-verification)
- [ ] [#303] Word timestamps of a released model (`ggml-base.en.bin`, heuristic and DTW `AUTO`) line up with the spoken
  words of `jfk.wav` within ~200 ms —
  [README.md, "Manual check: word timestamps"](../README.md#manual-check-word-timestamps)
- [ ] [#301] `detectLanguage` with a released multilingual model (`ggml-base.bin`) names the right language on short
  real clips in English, German, Japanese and Spanish —
  [README, "Language detection"](../README.md#language-detection)
- [ ] [#400] `translate = true` with a released multilingual model (`ggml-base.bin`) turns a real German or Spanish
  clip into English text, and throws `InvalidInputException` on `ggml-base.en.bin` —
  [README, "Choosing a Whisper model"](../README.md#choosing-a-whisper-model)
- [ ] [#389] Whisper, llama and diffusion each load from the published `-jvm` jars alone (no native path) on macOS
  arm64 and Windows x86_64 —
  [whisper-only-minimal README, "Manual check: desktop natives from the published jars"](../samples/whisper-only-minimal/README.md#manual-check-desktop-natives-from-the-published-jars)
- [ ] [#399] Live dictation on a mid-range Android phone with base.en (and small.en): turns commit sooner with
  **Fit encoder window** and the transcript stays correct —
  [samples/kggml-showcase/README.md, "Live dictation with a fitted encoder window"](../samples/kggml-showcase/README.md#live-dictation-with-a-fitted-encoder-window)
- [ ] [#287] `kggml-audio` captures from the physical microphone on an Android phone, an iPhone and macOS / Windows /
  Linux desktops (live dictation transcribes speech, stopping releases the microphone) —
  [`kggml-audio/README.md` ("Manual verification")](../kggml-audio/README.md#manual-verification)
- [ ] [#287] On a physical iPhone, a phone call interruption ends the flow with `INTERRUPTED` and re-collection
  resumes; switching to AirPods mid-capture continues without error; capture continues in the background with the
  `audio` background mode — [`kggml-audio/README.md` ("Manual verification")](../kggml-audio/README.md#manual-verification)
- [ ] [#287] `kggml-audio`'s instrumented test (`AndroidMicrophoneDeviceTest`: real `AudioRecord`, capture, release and
  re-open) passes on an emulator, which CI does not run — `./scripts/ci/run-android-instrumented.sh`
  ([`kggml-audio/README.md` ("Manual verification")](../kggml-audio/README.md#manual-verification))
- [ ] [#291] img2img + inpainting with SD-Turbo on desktop CPU, Android (Vulkan) and iPhone (Metal) —
  [`kggml-diffusion/README.md` ("Manual check: image to image and inpainting")](../kggml-diffusion/README.md#manual-check-image-to-image-and-inpainting-291)
- [ ] [#411] LoRA adapters with a real SD 1.5 model and LoRA (weight 0 identical to no LoRA, weight 1 shows the style,
  MERGE / RUNTIME, an SDXL LoRA fails typed, the showcase's LoRA field) on desktop, Android and iPhone —
  [`kggml-diffusion/README.md` ("Manual check: LoRA adapters")](../kggml-diffusion/README.md#manual-check-lora-adapters-411)
- [ ] [#292] ESRGAN x4 upscale of a 512 x 512 image with RealESRGAN_x4plus_anime_6B on desktop CPU, Android (Vulkan)
  and iPhone (Metal), incl. cancel mid-tiles —
  [`kggml-upscaler/README.md` ("Manual verification")](../kggml-upscaler/README.md#manual-verification)
- [ ] [#292] CI re-run on macOS (the `macOS` job of the merge head never got a runner and was cancelled after 45 min; it
  passed on the PR's previous head) — [PR #456](https://github.com/donfuldauer/kggml/pull/456)
- [ ] [#296] A real PEFT LoRA adapter on a real base model changes its replies as llama.cpp's `--lora` does, scale 0
  restores the base model, and the adapter's memory matches `estimateLoraAdapterRam`, on desktop, iPhone and Android —
  [`kggml-llama/README.md` ("Manual verification", step 10)](../kggml-llama/README.md#manual-verification-real-models-physical-devices)
- [ ] [#299] Speculative decoding speedup and acceptance on Android / iOS / desktop with a real model pair (greedy
  output equal to plain decoding, tokens/s with and without the draft, `acceptanceRate`) —
  [`kggml-llama/README.md` ("Manual verification", step 11)](../kggml-llama/README.md#manual-verification-real-models-physical-devices)
- [ ] [#302] Silero VAD with the released `ggml-silero-v6.2.0.bin` model removes silence and hallucinations on a real
  recording with long pauses, and Silero turn detection closes turns in background noise where the energy gate does
  not — [`README.md` ("Manual check: Silero VAD")](../README.md#manual-check-silero-vad)
- [ ] [#302] CI re-run on macOS (the `macOS` job of `ci.yml` on PR #460's head `b30445df` never got a hosted runner and
  was cancelled after 37 min with no steps; the same job passed on the earlier head `f9379633`, and only one Apple bridge
  line changed since: `kggml_whisper_vad_clear_abort`) — [PR #460](https://github.com/donfuldauer/kggml/pull/460)
- [ ] [#297] Audio prompt with a real audio-language model (Ultravox / Qwen2-Audio mmproj) on Android, iOS and desktop:
  PCM, WAV and MP3 clips answered correctly, the showcase's "Attach audio", cancellation within one 30 s chunk, no
  temporary files — [`kggml-llama/README.md` ("Manual verification", step 12)](../kggml-llama/README.md#manual-verification-real-models-physical-devices)
- [ ] [#407] Reasoning separation and prefill with real reasoning models (Qwen3, DeepSeek-R1 distill, gpt-oss) on
  desktop, iPhone and Android, and the showcase's collapsible reasoning block —
  [`kggml-llama/README.md` ("Manual verification", step 13)](../kggml-llama/README.md#manual-verification-real-models-physical-devices)
- [ ] [#408] Tool calling with real models (Qwen3, Llama 3.2, Mistral Nemo, gpt-oss) on desktop, iPhone and Android, and
  the showcase's tools demo —
  [`kggml-llama/README.md` ("Manual verification", step 14)](../kggml-llama/README.md#manual-verification-real-models-physical-devices)
- [ ] [#468] CI re-run on macOS (the `macOS` job of `ci.yml` on PR #468's head `5011965f` never got a hosted runner and
  was cancelled after 15 min with no steps; the bug sweep touches Kotlin common code, the llama / mtmd, diffusion and
  upscaler native bridges incl. `AppleUpscalerBridge`, and the model-manager / audio Apple sources) —
  [PR #468](https://github.com/donfuldauer/kggml/pull/468)
- [ ] [#518] CI re-run on macOS for the diffusion and llama cinterop target comments. GitHub could not allocate
  a hosted arm64 runner for [the macOS job](https://github.com/donfuldauer/kggml/actions/runs/50874391281/job/157029472493)
  on [PR #518](https://github.com/donfuldauer/kggml/pull/518).
- [ ] [#412] KleidiAI kernels on vs off on an Android SM8450-class device (`run-android-apks.sh --suite standard`,
  decoded `reports/*.json`, matching `CPU_ONLY` configurations) and a macOS arm64 host (`benchmark.py`): llama Q4_0
  and Q4_K_M (prompt and decode tokens/s) and Whisper (`transcribeMs`), no regression above 3 % (else turn
  `KGGML_CPU_KLEIDIAI` off for that target), numbers recorded in issue #412 —
  [`kggml-runtime/native/README.md` ("KleidiAI kernels (arm64)")](../kggml-runtime/native/README.md#kleidiai-kernels-arm64)
- [ ] [#412] CI re-run on Ubuntu (clang-tidy step timed out on kggml-diffusion's vocabulary data, #484; run locally
  clean for runtime, whisper and llama) — [PR #476](https://github.com/donfuldauer/kggml/pull/476)
- [ ] [#410] Live previews with a real model (SD-Turbo, SD 1.5) on desktop, Android and iPhone: projection previews
  show the picture forming, TAESD previews with `previewTaesdOnly` keep the full-VAE final image, cancellation after a
  preview, and the showcase's live preview —
  [`kggml-diffusion/README.md` ("Manual check: live previews")](../kggml-diffusion/README.md#manual-check-live-previews-410)
- [ ] [#422] Several images per call with a real model (SD 1.5) on desktop, Android and iPhone: three different pictures,
  image 1 equal to a single generation with `seed + 1`, cancellation between the decodes —
  [`kggml-diffusion/README.md` ("Manual check: several images per call")](../kggml-diffusion/README.md#manual-check-several-images-per-call-422)
- [ ] [#419] ControlNet with a real model (SD 1.5 and `control_v11p_sd15_canny`) on desktop, Android and iPhone: the
  picture follows the edges of a photo, `keepControlNetOnCpu` on a GPU, and the showcase's sketch pad and edges —
  [`kggml-diffusion/README.md` ("Manual check: ControlNet")](../kggml-diffusion/README.md#manual-check-controlnet-419)
- [ ] [#423] Step caches with a real model (SD 1.5, and a DiT model where memory allows) on a real GPU, an Android phone and
  an iPhone: time saved in proportion to `cachedSteps`, no visible artifacts, cancellation —
  [`kggml-diffusion/README.md` ("Manual check: step caches")](../kggml-diffusion/README.md#manual-check-step-caches-423)
- [ ] [#549] GPU memory and speed of a diffusion model with and without `keepTextEncoderOnCpu` / `keepVaeOnCpu` on a real
  GPU (Metal, Vulkan; no CPU fallback, one engine loaded at a time): less GPU memory, a similar picture, denoising as fast —
  [`kggml-diffusion/README.md` ("Manual check: text encoder and VAE on the CPU")](../kggml-diffusion/README.md#manual-check-text-encoder-and-vae-on-the-cpu-549)
- [ ] [#409] Showcase file transcription of a 5 to 10 minute recording on Android and iPhone: progress advances per
  30 s window, segments appear live, Cancel stops promptly and keeps them —
  [`samples/kggml-showcase/README.md` ("File transcription progress on a long recording")](../samples/kggml-showcase/README.md#file-transcription-progress-on-a-long-recording)
- [ ] [#402] Showcase live dictation with Moonshine streaming tiny on Android and iPhone: committed text grows while
  speaking, partial text follows the voice, a pause commits the sentence and Stop ends the stream —
  [`samples/kggml-showcase/README.md` ("Live dictation with Moonshine streaming")](../samples/kggml-showcase/README.md#live-dictation-with-moonshine-streaming)
- [ ] [#403] FastConformer models (Nemotron 3.5 ASR streaming, Parakeet TDT v3) on the desktop host: the real-model
  test transcribes and streams `jfk.wav` at every chunk size, and the host benchmark (word error rate of the streaming
  scenarios) against Whisper and Moonshine; on Android and iPhone through the showcase (#506, step 4) —
  [`kggml-transcribe-fastconformer/README.md` ("Manual verification")](../kggml-transcribe-fastconformer/README.md#manual-verification)
- [ ] [#506] Showcase with the FastConformer models on Android, iPhone and desktop: Nemotron 3.5 ASR and Parakeet TDT
  v3 download and transcribe `jfk.wav`, live dictation with Nemotron 3.5 at every stream chunk size, Parakeet's CC BY
  4.0 attribution shown —
  [`samples/kggml-showcase/README.md` ("FastConformer models")](../samples/kggml-showcase/README.md#fastconformer-models-nemotron-35-asr-and-parakeet-tdt-v3)
- [ ] [#508] CI re-run on macOS for the Apple build scripts. GitHub could not allocate a hosted arm64 runner for
  [the macOS job](https://github.com/donfuldauer/kggml/actions/runs/50843007457/job/156920019437) on
  [PR #508](https://github.com/donfuldauer/kggml/pull/508).
- [ ] [#414] Text-to-speech on a mid-range Android phone, an iPhone and the desktop: Kokoro's speech is understandable
  and free of clicks, Stop is immediate; note the first-audio time and peak memory, and measure the real-time factor on
  the CPU and on GPU backends with the benchmark suite (Android, desktop) —
  [`kggml-llama-multimodal/README.md` ("Text-to-speech on devices")](../kggml-llama-multimodal/README.md#text-to-speech-on-devices)
- [ ] [#414] Showcase voice conversation (microphone, Whisper, chat, speech) on Android, iPhone and desktop —
  [`samples/kggml-showcase/README.md` ("Speak and voice conversation on devices")](../samples/kggml-showcase/README.md#speak-and-voice-conversation-on-devices)
- [ ] [#417] Speed-up of batched embeddings on a GPU (Metal on a Mac, Vulkan / OpenCL on Android): run the scenario
  `llama-qwen05-q4km-embeddings` and add `batchedSpeedup` to the module README —
  [`benchmarks/README.md`](../benchmarks/README.md) ("Embeddings workload")
- [ ] [#416] Real rerankers (bge-reranker-v2-m3, Qwen3-Reranker-0.6B) on Android, an iPhone and the desktop order the
  documents as `llama-server --rerank` does, on the CPU and the GPU (step 16) —
  [`kggml-llama/README.md`](../kggml-llama/README.md)
- [ ] [#420] Video input with Qwen3-VL 2B and Qwen2.5-VL 3B on desktop, an iPhone and Android: the events of a short
  clip are described in the right order, and cancelling stops within one pair of frames —
  [`kggml-llama/README.md` ("Manual verification", step 15)](../kggml-llama/README.md#manual-verification-real-models-physical-devices)
- [ ] [#421] Speed-up of parallel sequences on a GPU (Metal on a Mac, Vulkan / OpenCL on Android): run the scenario
  `llama-qwen05-q4km-parallel` and add `batchedSpeedup` to the module README —
  [`benchmarks/README.md`](../benchmarks/README.md) ("Parallel workload")
- [ ] [#551] On a physical iPhone, a Whisper Studio transcription on Metal whose app goes to the background while the
  model is still loading completes on the CPU, and the engine is back on Metal in the foreground (step 5) —
  [`samples/kggml-showcase/README.md` ("iOS background stress")](../samples/kggml-showcase/README.md#ios-background-stress-cpu_only-vs-metal)
- [ ] [#568] On real GPUs that report `KHR_coopmat` (AMD, Intel, and NVIDIA with `GGML_VK_DISABLE_COOPMAT2=1`), ggml's
  `MUL_MAT`, `MUL_MAT_ID` and `FLASH_ATTN_EXT` match the CPU with and without cooperative matrices —
  [`kggml-runtime-vulkan/README.md` ("Cooperative matrices")](../kggml-runtime-vulkan/README.md#cooperative-matrices)
- [ ] [#415] Two engines of one `LlamaModel` generate at the same time on Metal, Vulkan and OpenCL devices with the
  output of each alone, taking turns on OpenCL —
  [`kggml-llama/README.md` ("Manual verification", step 17)](../kggml-llama/README.md#manual-verification-real-models-physical-devices)
- [ ] [#418] `AndroidAssetModelTest` of `kggml-llama` and `kggml-whisper` (a model loaded from an uncompressed asset and
  from a `ParcelFileDescriptor`) passes on a device or emulator, with `./scripts/ci/run-android-instrumented.sh` —
  [`kggml-llama/README.md` ("Tests")](../kggml-llama/README.md#tests)
- [ ] [#564] On an Adreno phone, a `WhisperEngine` and a `LlamaEngine` on OpenCL load, compute and close at the same time
  with the output of each alone —
  [`kggml-runtime-opencl/README.md` ("Manual check")](../kggml-runtime-opencl/README.md#manual-check-engines-of-different-modules-on-opencl)
- [ ] [#529] On a physical iPhone, live dictation survives switching a Bluetooth headset off and on repeatedly and
  Settings → Developer → Reset Media Services (step 2) —
  [`kggml-audio/README.md` ("Manual verification")](../kggml-audio/README.md#manual-verification)
