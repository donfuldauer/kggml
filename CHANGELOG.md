# Changelog

Every release of Kggml (`com.donfuldauer`), newest first. Changes that are merged but not released yet are the
fragments in [`changelog.d/`](changelog.d/README.md); the release pull request folds them into a new section here,
and its GitHub release notes are rendered from that section ([`docs/RELEASING.md`](docs/RELEASING.md#release-notes)).
Issue and pull request numbers (#123) refer to this repository.

## 0.2.0 — 2026-12-05

`0.2.0` is about **running on real devices reliably**: GPU problems now fall back to the CPU at load time instead of
aborting, every engine tells you *why* it is not on the GPU, Android and iOS pick the fastest CPU code for the device
at run time, first loads on iPhone no longer compile Metal shaders, and Windows x64 desktop gets Vulkan. It also adds a
Swift package for the xcframeworks, a published API reference, and API/ABI compatibility checks ahead of `1.0.0`.

### New APIs

- **Why an engine is not on the GPU** (#244): every `InferenceEngine` now reports `backendFallbackReason` (`null` when it runs on the backend you asked for, otherwise e.g. `PowerVR excluded (set KGGML_VULKAN_ALLOW_POWERVR=1 to allow): ...`) and `activeDeviceName` (e.g. `Adreno (TM) 730`). `KggmlRuntime.unavailableReason(backend)` and `KggmlRuntime.deviceNames(backend)` expose the same per backend, and each fallback is logged once as a `kggml` line.
- **`closeAndAwait()`** (#240): a suspending close that returns only once the engine's native memory has been released. `close()` still schedules the release on the engine thread and returns immediately.
- **Per-engine flash-attention default** (#158): `BackendConfig.useFlashAttention` is now `Boolean?`; `null` (the default) uses each engine's default: **on for Whisper** (about 2× faster on mobile CPUs, identical text), auto for Llama, off for Diffusion.
- **Native logs on logcat** (#220): on Android, ggml / engine logs and native `stderr` are forwarded to logcat.

### Fixes

- **Load-time GPU warm-up** (#219, #223): Llama, Diffusion and Whisper GPU contexts prove at load that the backend can build its compute pipelines; a driver that cannot (e.g. Vulkan `createComputePipeline: ErrorUnknown` on Adreno 730) makes the engine fall back to the CPU at load instead of failing mid-inference.
- **Allocation failures are errors, not crashes** (#274, #276): a weight / GPU buffer that cannot be allocated now fails the model load with a typed `InferenceException` in Whisper, Llama (incl. the `libmtmd` projector) and Diffusion instead of a `GGML_ASSERT` abort.
- **Diffusion on Metal** (#239): nil Metal buffers fail cleanly, and the Metal memory budget is checked at load.
- **Diffusion on OpenCL** (#238): OpenCL is kept out of `AUTO` on Android, and an op the OpenCL backend cannot run fails the call instead of aborting.
- **iOS simulator** (#242): Metal is reported unavailable in the simulator (its device reports a zero working set, which crashed Whisper and corrupted Llama output), so `AUTO` uses the CPU there.
- **Vulkan / OpenCL**: Vulkan-Hpp dispatcher initialised with the logical device (#157); lazy OpenCL backend context in ggml's buffer-type callbacks (#156); Adreno quantized-matmul tile fix (#219, #231).
- **JNI**: no JNI critical region is held across Whisper / Llama inference any more, so inference no longer blocks the process's garbage collector on Android (#218).

### Performance

- **Android arm64 CPU variants** (#159): every ggml CPU variant ships as a `GGML_BACKEND_DL` module and the best one is loaded at run time: i8mm / SVE2 / SME kernels on newer phones (5–8 % faster on a Galaxy S22+), and no more `SIGILL` on ARMv8.0/8.1 cores (Cortex-A53/A57/A72/A73).
- **iOS CPU variants** (#161): FP16, dot-product and int8-matmul kernels on A11/A13/A15+ chosen at run time over an ARMv8.0 baseline, so A9/A10 iPads stay supported.
- **Precompiled, lazily loaded Metal libraries** (#243): the first engine load on a fresh iPhone install no longer spends ~13 s compiling shader source on the device (even with `CPU_ONLY`); Metal kernels are precompiled at build time and loaded only when Metal is used.
- **Android `AUTO` policies** (#160, #245): Whisper and Llama `AUTO` resolve to the CPU on Android (measured faster than OpenCL on Adreno, without the first-load kernel compile). Explicit `GPU_OPENCL` / `GPU_VULKAN` requests still use the GPU. OpenCL kernels are cached in the app's cache directory.
- **`AUTO_THREADS`** (#241): counts only physical cores within 75 % of the top capacity tier, capped at 4 (e.g. Tensor G6 now uses 4 cores instead of 7).
- **`PlatformLock`** (#149): replaces the spin lock and hints the abort-gate spin.

### Platforms & distribution

- **Windows x64 desktop Vulkan** (#92): `kggml-runtime-vulkan` now ships `ggml-vulkan.dll`; `GPU_VULKAN` works and `AUTO` picks it when a Vulkan driver is present.
- **Swift Package Manager** (#162): the root `Package.swift` exposes `GgmlRuntime`, `KggmlWhisper`, `KggmlLlama` and `KggmlDiffusion` binary targets for the latest release; each release is pinned by the branch `swiftpm/v<version>`. The README also has a Gradle helper that downloads, verifies and links the xcframeworks for Kotlin/Native test executables.
- **API reference** (#153): Dokka KDoc for every module, published to GitHub Pages at <https://donfuldauer.github.io/kggml/>, plus HTML javadoc jars on Maven Central.
- **Nightly snapshots** (#199, #235): `-SNAPSHOT` builds of `main` are published to the Central Portal snapshot repository, with their iOS xcframeworks on the rolling `snapshot-<version>` pre-release.
- **SBOMs**: a CycloneDX SBOM per module is attached to each release (`*.cdx.json`).
- **Minimum consumer Kotlin version** (#246): stated per platform in the README (2.4.0 for Android / JVM, 2.5.0 for iOS / macOS).
- **Sample apps** (#134, #280): the showcase and `whisper-only-minimal` are standalone projects built against the published BOM; the showcase displays fallback reasons and active GPU names.
- **whisper.cpp** bumped to `v1.9.6-184-g19788774` (#163).

### Upgrading

All other changes are additive. From this release on, `kggml-*/api/` holds the Kotlin ABI dumps and `kggml-*/native/abi/` the exported C symbols, checked on every pull request (#150).

- `BackendConfig.useFlashAttention` is `Boolean?` instead of `Boolean` (#158). Code that reads it as `Boolean` must handle `null`; leaving it unset now enables flash attention for Whisper.
- Accidental public API removed (#187): the Whisper streaming building blocks (`OverflowPolicy`, `PcmRingBuffer`, `VadState`, `TurnEndReason`, `SpeechTurn`, `VadTurnDetector`, `WindowFloor`) are now `internal` (`VadConfig` stays public); `SerialDispatcherFactory` and `SerialExecutor` in `kggml-core-api` are now `@InternalKggmlApi` (#144, opt-in required).
- `kggml-model-manager`'s JVM/Android file facade class is renamed from `Platform_jvmCommonKt` to `ModelPlatform` (only matters to Java callers; Kotlin call sites are unchanged).
- `WhisperEngine` and `LlamaEngine` with `ComputeBackend.AUTO` now run on the CPU on Android; request `GPU_OPENCL` / `GPU_VULKAN` explicitly to keep the previous behaviour.

### Internal

- Kotlin warnings as errors and the unused-return-value checker in full mode for library code (#140, #195).
- ktlint, Detekt, Android Lint, Konsist architecture rules and dependency analysis (#141, #204).
- First-party native warnings as errors, clang-tidy, clang-format and gersemi (#139, #142, #204).
- Hardened binaries (stack protector, FORTIFY, RELRO, CET / PAC+BTI, `/guard:cf`) with audits (#204).
- ASan/UBSan and TSan builds of the native suites, and libFuzzer targets for Whisper PCM and Llama grammars, KV-cache state restore and images (#138, #151, #204).
- CheckJNI on every native `jvmTest` (#204); Kover coverage with ratcheting floors (#148).
- CodeQL, OSV, OpenSSF Scorecard and a Best Practices badge; automated, tag-driven releases (#200).

### Known limitations

- **PowerVR Vulkan exclusion:** Imagination PowerVR GPUs (e.g., Pixel 10/11 Tensor) are excluded from Vulkan by default and fall back to CPU (`KGGML_VULKAN_ALLOW_POWERVR=1` overrides); `backendFallbackReason` says so.
- **Desktop Vulkan:** `kggml-runtime-vulkan` ships desktop modules for `linux-x86_64` and `windows-x86_64` only (no `linux-aarch64` / `windows-aarch64`; Apple platforms use Metal).
- **Kotlin/Native macOS:** `macosArm64` is published for `kggml-core-api` and `kggml-runtime`; the engines and the model manager follow in #93.
- **Android GPU `AUTO` policies** (#245) are based on Galaxy S22+ measurements; per-quantization device benchmarks are still pending.

## 0.1.0 — 2026-11-28

Initial **pre-1.0** release: a modular on-device AI SDK for Kotlin Multiplatform wrapping `ggml` (`whisper.cpp`,
`llama.cpp` + `libmtmd`, and `stable-diffusion.cpp`) across Android, iOS, macOS and JVM Desktop.

### New APIs

- `kggml-core-api`: `InferenceEngine` (`AutoCloseable`), `ComputeBackend`, `BackendConfig`, `TranscriptionEvent`, `TokenEvent`, the `InferenceException` hierarchy and `MemoryPressureObserver`.
- `WhisperEngine`: one-shot and live streaming transcription with a native resampler and VAD, the iOS Core ML encoder and CPU-only background safety.
- `LlamaEngine`: streaming generation, GBNF / JSON Schema grammars, KV-cache sessions, embeddings and in-memory VLM prompts through `libmtmd`.
- `DiffusionEngine`: SD 1.x / 2.x / XL / Flux / SD 3.5 image generation with step progress and cancellation.
- `kggml-model-manager`: resumable HTTP Range downloads, SHA-256 verification, a GGUF/Whisper header RAM estimator and memory-pressure cache eviction.

### Platforms & distribution

- Every coordinate on Maven Central, aligned by `com.donfuldauer:kggml-bom`.
- Shared `ggml` runtime: CPU everywhere, Metal on Apple; Android AAR (`arm64-v8a`, `x86_64`), JVM jar (`linux-x86_64`, `linux-aarch64`, `windows-x86_64`, `windows-aarch64`, `macos-aarch64`), iOS and `macosArm64`.
- Optional GPU add-ons: Vulkan (Android API 28+, desktop Linux x86_64) and OpenCL (Android, Adreno, API 28+).
- Prebuilt dynamic XCFrameworks (`GgmlRuntime`, `KggmlWhisper`, `KggmlLlama`, `KggmlDiffusion`) attached to the GitHub release with `SHA256SUMS`.

### Known limitations

- **PowerVR Vulkan exclusion:** Imagination PowerVR GPUs (e.g., Pixel 10/11 Tensor) are excluded from Vulkan by default and fall back to CPU (`KGGML_VULKAN_ALLOW_POWERVR=1` overrides).
- **Desktop Vulkan:** `kggml-runtime-vulkan` ships a desktop module for `linux-x86_64` only; Windows desktop Vulkan is tracked in #92.
- **Kotlin/Native macOS:** `macosArm64` is published for `kggml-core-api` and `kggml-runtime`; engine targets follow in #93.
