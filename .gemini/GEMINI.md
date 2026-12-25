# Kggml Engineering & Agent Guidelines

This is the canonical repository instruction file for **Kggml** (`com.donfuldauer.kggml`), a modular on-device AI SDK for Kotlin Multiplatform wrapping `ggml` (`whisper.cpp`, `llama.cpp`, `libmtmd`, and `stable-diffusion.cpp`) across **Android**, **iOS**, **macOS** (Kotlin/Native `macosArm64`, every module), and **JVM Desktop**.

> **Multi-Harness Sync:** `AGENTS.md`, `.agents/agents/`, and `.agents/skills/` are the canonical sources of truth. After editing any of them, run `./scripts/sync-agent-mirrors.sh` and verify parity with `./scripts/verify-agent-parity.sh`. CI enforces strict parity across `CLAUDE.md`, `GEMINI.md`, `.gemini/`, `.claude/`, `.antigravity/`, and `.codex/`.

---

## 1. Module Topology & Package Rules

Maven Group: `com.donfuldauer` | BOM Coordinate: `com.donfuldauer:kggml-bom:<LATEST_RELEASE>` (`gradle.properties` declares each version once: `VERSION_NAME` is what the commit builds, on `main` the next release as a `-SNAPSHOT`, and build scripts, CMake (`kggml-version.cmake`) and release tooling read it from there; `LATEST_RELEASE` is the newest release, the version docs and samples name: `docs/RELEASING.md`)

| Module | Root Package | Kind | Responsibility |
| --- | --- | --- | --- |
| `:kggml-bom` | — | `java-platform` | Version constraints across all KMP root coordinates |
| `:kggml-core-api` | `com.donfuldauer.kggml.core` | Pure Kotlin | `InferenceEngine` (`AutoCloseable`), `ComputeBackend`, `BackendConfig`, `TranscriptionEvent`, `TokenEvent`, `InferenceException` hierarchy, `MemoryPressureObserver`. **Zero native code.** |
| `:kggml-runtime` | `com.donfuldauer.kggml.runtime` | KMP Native | Shared dynamic `ggml` runtime (`ggml-base`, `ggml-cpu` (on Android a `GGML_BACKEND_DL` module per CPU variant, best one loaded at run time: `kggml_runtime_load_cpu_backend`; on iOS an ARMv8.0 baseline plus linked A11/A13/A15 variants, best one registered at run time: `KGGML_CPU_STATIC_VARIANTS`), `ggml-metal` w/ embedded `.metallib`, `ggml-vulkan` on desktop with `KGGML_ENABLE_VULKAN`). Ships the prelinked static `libkggml_runtime.a` (ggml + C ABI, one object) inside its Apple klibs (iOS + `macosArm64` Kotlin/Native; `scripts/ios/build-apple-static.sh`), `libggml.so` (Android), and JVM desktop native libs (`macos-aarch64`, `linux-x86_64`, `linux-aarch64`, `windows-x86_64`, `windows-aarch64`). Registers the GPU add-ons found in the app (Android `.so`, desktop add-on jar; `kggml_runtime_load_backend`). |
| `:kggml-runtime-vulkan` | `com.donfuldauer.kggml.runtime.vulkan` | KMP (Android + JVM desktop native) | Optional GPU add-on: ggml's Vulkan backend as a `GGML_BACKEND_DL` module linking `:kggml-runtime`'s `libggml-base`: `libggml-vulkan.so` on Android (API 28+) and, in the `-jvm` jar, desktop Linux and Windows x86_64 (#92; Windows built with the pinned Vulkan SDK, `scripts/ci/setup/windows.ps1 -Vulkan`); pinned Khronos `Vulkan-Headers` and `SPIRV-Headers`. No-op on macOS and iOS. Never a dependency of `whisper-only-minimal` (its audit forbids it). |
| `:kggml-runtime-opencl` | `com.donfuldauer.kggml.runtime.opencl` | KMP (Android native) | Optional Android OpenCL add-on (`ComputeBackend.GPU_OPENCL`, preferred by `AUTO` over Vulkan): ggml's OpenCL backend (Adreno kernels) as a `GGML_BACKEND_DL` module (`libggml-opencl.so`, API 28+) linking `:kggml-runtime`'s `libggml-base.so` and the vendor's `libOpenCL.so` (`uses-native-library`, optional); pinned Khronos `OpenCL-Headers`, link-only `OpenCL-ICD-Loader`. Forbidden in `whisper-only-minimal`. |
| `:kggml-whisper` | `com.donfuldauer.kggml.whisper` | KMP Native | `whisper.cpp` dynamically linked against `:kggml-runtime`, native PCM resampler/downmixer, ring-buffer VAD gate, `Flow<TranscriptionEvent>` streaming. |
| `:kggml-llama` | `com.donfuldauer.kggml.llama` | KMP Native | `llama.cpp` dynamically linked against `:kggml-runtime` (`libmtmd` in the `:kggml-llama-multimodal` add-on), `Flow<TokenEvent>`, KV-cache snapshots, GBNF/JSON constraints, embeddings. |
| `:kggml-llama-multimodal` | `com.donfuldauer.kggml.llama.multimodal` | KMP Native (optional add-on) | `libmtmd` (VLM image, audio and video-frame input) split out of `:kggml-llama` (#450), and text-to-speech with `SpeechSynthesizer` (#414: Kokoro, Pocket TTS; an `InferenceEngine` of its own that calls `install()` itself): `libkggml_llama_mtmd` links the engine's library through its internal add-on interface (`kggml_llama_addon.h`), own C ABI `kggml_llama_mtmd.h` and last error; built by `kggml-llama/native`. Plugin `kggml.kmp.engine-addon`; registered with `LlamaMultimodal.install()` (SPI `LlamaMultimodalBridge`, `@InternalKggmlApi`); without it a projector fails with `InvalidInputException` naming the coordinate. Forbidden in `whisper-only-minimal`. |
| `:kggml-llama-agent` | `com.donfuldauer.kggml.llama.agent` | KMP Native (optional add-on) | llama.cpp's chat layer (`common/chat*.cpp`, PEG parser; compiled, not ported) for `LlamaEngine.chatEvents` reasoning/content separation (#407): `libkggml_llama_agent` links the engine's library through `kggml_llama_addon.h`, own C ABI `kggml_llama_agent.h` and last error, a private (hidden) budget-metered Jinja copy; built by `kggml-llama/native`. Plugin `kggml.kmp.engine-addon`; registered with `LlamaAgent.install()` (SPI `LlamaAgentBridge`, `@InternalKggmlApi`); without it `ChatReasoning.PARSE`/`HIDE` fail with `InvalidInputException` naming the coordinate. Forbidden in `whisper-only-minimal`. |
| `:kggml-diffusion` | `com.donfuldauer.kggml.diffusion` | KMP Native | `stable-diffusion.cpp` dynamically linked against `:kggml-runtime`; embeds only the CLIP vocabulary (stable-diffusion.cpp's `vocab.h` is `src/vocab_registry.cpp`, #450). |
| `:kggml-diffusion-tokenizer-{t5,umt5,qwen,mistral}` | `com.donfuldauer.kggml.diffusion.tokenizer.<name>` | KMP Native (optional add-ons) | The T5 / UMT5 / Qwen2 / Mistral tokenizer vocabularies split out of `:kggml-diffusion` (#450): data-only `libkggml_diffusion_vocab_<name>` (one accessor, `kggml_diffusion_vocab_addons.h`, linking nothing) + `_jni`, built by `kggml-diffusion/native`. Plugin `kggml.kmp.engine-addon`; `<Name>Tokenizer.install()` passes the data's address to `DiffusionAddons.registerVocabulary` (`@InternalKggmlApi`, `kggml_diffusion_register_vocab`); a model needing a missing one fails to load with `ModelLoadException` naming the coordinate. Forbidden in `whisper-only-minimal`. |
| `:kggml-upscaler` | `com.donfuldauer.kggml.upscaler` | KMP Native (Optional) | `ImageUpscaler`: ESRGAN image upscaling with the ESRGAN subset of `:kggml-diffusion`'s `stable-diffusion.cpp` submodule (no diffusion model, no dependency on `:kggml-diffusion`), dynamically linked against `:kggml-runtime`; exports only `kggml_upscaler_*` so it shares a process / Apple link with `:kggml-diffusion` (#292). Forbidden in `whisper-only-minimal`. |
| `:kggml-transcribe` | `com.donfuldauer.kggml.transcribe` | KMP Native (Optional) | `TranscribeEngine` (`SpeechToTextEngine`): `transcribe.cpp` speech-to-text with the Moonshine streaming family only (MIT models), dynamically linked against `:kggml-runtime` on Android and desktop, statically through the Apple klibs (`libkggml_transcribe.a`, ggml resolved against the runtime's archive at the final link; `transcribe.cpp`'s vendored ggml is never compiled); exports only `kggml_transcribe_*` plus the shared core its add-ons link (`transcribe::log_msg`, `transcribe_ext_check`, `transcribe_status_string`); voice activity from `:kggml-core-api`'s `SpeechTurnDetector` (#402); stream chunk sizes (`TranscribeEngineOptions.streamChunkMs`, #403). Forbidden in `whisper-only-minimal`. |
| `:kggml-transcribe-fastconformer` | `com.donfuldauer.kggml.transcribe.fastconformer` | KMP Native (optional add-on) | transcribe.cpp's FastConformer family (`parakeet`: NVIDIA Nemotron 3.5 ASR streaming, Parakeet TDT v3) split out of `:kggml-transcribe` (#403): `libkggml_transcribe_fastconformer` links the engine's library and registers the family at run time through its add-on interface (`kggml_transcribe_addon.h`), with a private (hidden) copy of the transcribe.cpp helpers it uses; own C ABI `kggml_transcribe_fastconformer.h`; built by `kggml-transcribe/native`. Plugin `kggml.kmp.engine-addon`; registered with `FastConformer.install()` (`TranscribeAddons`, `@InternalKggmlApi`); without it a model of the family fails to load with `ModelLoadException` naming the coordinate. Forbidden in `whisper-only-minimal`. |
| `:kggml-model-manager` | `com.donfuldauer.kggml.models` | Pure Kotlin (Optional) | Resumable chunked downloads, SHA-256 verification, GGUF/Whisper header RAM estimator, OS low-memory cache eviction hooks. |
| `:kggml-audio` | `com.donfuldauer.kggml.audio` | Pure Kotlin (Optional) | Microphone capture as `Flow<FloatArray>` for `WhisperEngine.transcribeStream` (`MicrophoneCapture`: Android `AudioRecord`, `AVAudioEngine` on iOS / macOS, `javax.sound.sampled` on the JVM; experimental). Never a dependency of an engine or of `whisper-only-minimal`. |
| `:samples:kggml-showcase` | `com.donfuldauer.kggml.samples.showcase` | Compose Multiplatform | Full multi-engine showcase (Android, iOS, JVM Desktop) consuming SDK via `kggml-bom`. |
| `:samples:whisper-only-minimal` | `com.donfuldauer.kggml.samples.whisper` | Android + iOS + JVM desktop | Minimal sample depending **only** on `kggml-bom` + `kggml-whisper` for CI binary symbol leakage audits (APK, the linked `WhisperOnlyMinimal.framework` for iOS, desktop jars + Linux / macOS host libraries). Platform UI toolkits only: `android.widget`, UIKit, Swing. |
| `:kggml-test-support` | `com.donfuldauer.kggml.testing` | KMP tests (unpublished) | Test code shared by the engines' `commonTest` (added by `kggml.kmp.engine`): `EngineLifecycleContract` (rule 3 lifecycle suite each `*EngineLifecycleTest` subclasses), `NativeWorkGate`, `ConcurrentLog`, `awaitCondition`, `RecordingDispatcherFactory`. Plugin `kggml.kmp.test-support`: no publishing, not in `kggml-bom`, the release staging or any sample. |
| `:kggml-benchmark` | `com.donfuldauer.kggml.benchmark` | KMP tests (unpublished) | On-device benchmark harness for per-device backend profiles: sweeps `BackendConfig` candidates per engine on pinned, SHA-256-verified models, checks GPU output against a CPU reference and prints `KGGML_BENCH` report lines (`scripts/bench/collect_results.py`). Runs only when asked: JVM / iOS simulator with `-Pkggml.benchmark=true`, Android via `:kggml-benchmark-app` (`scripts/bench/run-android-apks.sh`, the Sauce Labs Espresso path), Sauce Labs real devices. Plugin `kggml.kmp.test-support`. |
| `:kggml-benchmark-app` | `com.donfuldauer.kggml.benchmark.app` | Android app (unpublished) | Host app for `:kggml-benchmark` on Android: its instrumentation test runs the benchmark (Sauce Labs Espresso needs an application APK plus a test APK; `.sauce/espresso.yml`). |
| `:benchmarks` | `com.donfuldauer.kggml.benchmarks` | JVM + Android (unpublished) | Benchmark harness over the public engine APIs (#288; performance regression suite, complementary to `:kggml-benchmark`'s backend sweep); driven by `scripts/ci/benchmark.py`: pinned models of `benchmarks/models.json`, one process per scenario, nightly history on the `benchmark-data` branch (`benchmarks.yml`), `benchmarks/README.md`. |
| `:integration-tests` | `com.donfuldauer.kggml.integration` | JVM tests (unpublished) | Cross-engine integration tests: whisper + llama (+ diffusion) loaded into one process on the single shared `:kggml-runtime`, inferring concurrently. |
| `:architecture-tests` | `com.donfuldauer.kggml.architecture` | JVM tests (unpublished) | Konsist rules over the repository's Kotlin sources (#204): each module's code under its root package (this table), no `external` functions in `:kggml-core-api`, engines are `InferenceEngine` (`AutoCloseable`) classes and never `object`s (rule 3), every `InferenceException` subclass in `core`, no `GlobalScope`. A new Kotlin module must be added to its root-package table. |
| `:docs-snippets` | `com.donfuldauer.kggml.docs` | JVM (unpublished) | Every Kotlin/Gradle block of the root `README.md`, as `// snippet:start/end <name>` regions written with the published `com.donfuldauer` coordinates at `LATEST_RELEASE` (through the BOM) and compiled against this build's projects by dependency substitution, so a wrong artifact id still fails. |

---

## 2. Non-Negotiable Architecture & Safety Rules

1. **Strict Binary Modularity & Single-Symbol `ggml` Linkage:**
   - All core `ggml-*` targets live exclusively in `:kggml-runtime`; the only exceptions are the optional GPU backend modules (`ggml-vulkan`, `ggml-opencl`) built as `GGML_BACKEND_DL` add-ons in `:kggml-runtime-vulkan` / `:kggml-runtime-opencl`, which link `:kggml-runtime`'s `libggml-base` and ship no ggml copy of their own.
   - Engine modules (`:kggml-whisper`, `:kggml-llama`, `:kggml-diffusion`) never embed duplicate `ggml` symbols. On Android and desktop they link `:kggml-runtime`'s ggml **dynamically**. On Apple targets they link it **statically through the klibs** (#285): `:kggml-runtime`'s klibs carry the single ggml as one prelinked `libkggml_runtime.a`, each engine klib only its own prelinked archive with ggml left unresolved, and the Kotlin/Native final link resolves it, so every app holds exactly one ggml (`scripts/ci/audit-apple-single-ggml.sh`; a second, dynamic ggml in the process is warned about once at runtime init).
   - `:samples:whisper-only-minimal` artifacts must contain **zero** `llama` or `stable-diffusion` symbols.
   - **Opt-in add-ons (#450, `docs/MODULES.md`):** a feature gets its own published module when it brings >= ~250 KB stripped native code/data per ABI (or >= 5 % of its host library), a third-party native dependency, a platform permission/capability, or is a product used without its host engine; pure Kotlin over native code the engine already links stays in the engine. An engine builds, links and runs with none of its add-ons, a feature used without its add-on throws a typed `InferenceException` naming the coordinate to add, add-ons register explicitly (`install()`, no `ServiceLoader`/reflection; SPI `@InternalKggmlApi`), every add-on is in `kggml-bom` and forbidden in `whisper-only-minimal`. Every shipped native library has a stripped-size budget in `scripts/ci/native-size-budget.txt` (`scripts/ci/native-size-report.sh`, run by `build-android-natives.sh`; > 5 % growth or an unbudgeted library fails): a deliberate increase updates the budget (`--update`) in the same PR and says why.
2. **Explicit Runtime Compute Backend Control:**
   - Every engine accepts `BackendConfig(backend, gpuLayers, cpuThreads, useFlashAttention, useMmap, useDeviceProfile)` at construction time. With `useDeviceProfile` (default `true`) the engine factories fill only the settings left on automatic from `:kggml-runtime`'s measured per-device profiles (`DeviceProfiles`, generated by `scripts/bench/aggregate_profiles.py` from `kggml-benchmark/results`); explicit settings always win.
   - On iOS for Whisper, `ComputeBackend.CPU_ONLY` must set `whisper_context_params.use_gpu = false` before `whisper_init_from_file_with_params()` so execution routes strictly through Apple Accelerate / ARM NEON (preventing background Metal `MTLCommandBufferErrorDomain` `accessRevoked` aborts).
   - Build iOS `whisper.cpp` with `WHISPER_COREML=1` behind a capability flag with automatic Metal/CPU fallback.
3. **No Global Singletons & Serialized Native Dispatch:**
   - `WhisperEngine`, `LlamaEngine`, and `DiffusionEngine` are instantiable `AutoCloseable` classes supporting multiple concurrent instances.
   - Because `ggml` contexts are not thread-safe for concurrent mutation, each engine instance owns a dedicated single-threaded `CoroutineDispatcher` serializing `init`, `infer`, and `close`.
   - Every inference call registers a native abort callback (`abort_callback`, `llama_set_abort_callback`, etc.) tied to the active `CoroutineContext.job`.
4. **Zero-Copy Streaming & FFI Boundary Safety:**
   - Zero temporary WAV files in Whisper streaming and zero temporary image files in VLM (`libmtmd`) inference.
   - "Zero-copy" means no temporary files and no extra Kotlin-side copies. Use `FloatArray.usePinned { it.addressOf(0) }` on Kotlin/Native (it does not block a GC). On JNI a critical region (`GetPrimitiveArrayCritical`, only through the RAII `kggml::jni::PinnedArray`, released on all paths) blocks the whole process's GC on ART, so it may only cover short, bounded work (resampling, a copy out) and is never held across native inference: inference reads a native copy of its input (`Get<Type>ArrayRegion`) or a direct `ByteBuffer` (#218). `scripts/ci/check-jni-critical.sh` rejects raw critical calls outside `PinnedArray` and a `PinnedArray` in scope at a direct call to a listed inference entry point; inference reached through a helper, and other JNI calls under a pin, are for review to catch.
   - Wrap all C++ FFI entry points in `extern "C"` `try/catch` returning structured error codes mapped to typed Kotlin `InferenceException` subclasses—never let C++ exceptions cross JNI or Kotlin/Native boundaries.
   - Never drop a result. The published modules' main source sets compile with Kotlin's unused return value checker in `full` mode (`kggml.kmp.library`; tests: disabled), so an ignored non-`Unit` result is a warning and fails `-Pkggml.werror=true`, and every public declaration is must-use for SDK consumers too (warned when their checker is enabled, Kotlin's default). Check native status codes, use the value, or discard it explicitly with `val _ = …` and a comment saying why; mark a declaration `@IgnorableReturnValue` only when its result is purely informational (e.g. `abortActiveGeneration()`'s "was signalled", `Sha256.update`'s `this`). No suppressions.
   - Enforce a >= 1,000 ms floor in the Whisper ring buffer by zero-padding final flush slices below 1,000 ms before calling `whisper_full_with_state`.
5. **Secret & Attribution Hygiene:**
   - Never commit secrets, signing keys, local machine paths, or large/unlicensed model binaries.
   - Record every pinned upstream C/C++ commit hash and every bundled CC0/MIT test fixture in `NOTICE`. `scripts/ci/verify-licenses.sh` (every PR, `repo-hygiene.yml`) fails on an unrecorded or stale pin, a tracked binary/model/audio/image file missing from `NOTICE`, or a fixture that is not MIT/CC0.
   - `scripts/ci/audit-history.sh` (every PR, `repo-hygiene.yml` `secret-scan`; `ci-local.sh` step `gitleaks`) audits the full history of every branch (every PR head on a manual dispatch): gitleaks, blobs over 1 MiB, credential/key/`local.properties` files, private-key blocks and developer-machine paths (files and commit messages), and binaries missing from `NOTICE`. A finding can only be removed by an owner-run `git filter-repo` rewrite (`docs/HISTORY_AUDIT.md`); report it instead of rewriting history.
6. **Verified Public Documentation:**
   - Every public declaration in a library module's main source sets has KDoc (its own `/** */` or an `@property`/`@param` line in its class KDoc).
   - Every Kotlin/Gradle block in the root `README.md` is preceded by `<!-- snippet: <name> -->` and is identical to that region in `docs-snippets/`; change both together. `scripts/ci/verify-docs.sh` (every PR, `repo-hygiene.yml`) enforces this plus Markdown links/anchors, published Maven coordinates and their version (`LATEST_RELEASE`), and no local paths, session links or TODOs in user-facing docs.
   - Every change users of the SDK can notice adds a changelog fragment, `changelog.d/<branch-or-issue>.md` (`### New APIs` / `### Fixes` / `### Security` / `### Performance` / `### Platforms & distribution` / `### Upgrading` / `### Internal`, bullets written for SDK users with the issue number: `changelog.d/README.md`), and an `### Upgrading` entry for every removed or changed public API or default. A limitation added or removed edits `docs/KNOWN_LIMITATIONS.md`. The release pull request folds the fragments into `CHANGELOG.md`, from which the GitHub release notes are rendered (`docs/RELEASING.md`, "Release notes"). `scripts/ci/release_notes.py check` (every PR, `repo-hygiene.yml` job `changelog`; `ci-local.sh`) fails a change to a published module's main sources, native code or API dumps without a fragment, and a removed API dump line without an `### Upgrading` entry; a change users cannot notice (CI, tests, docs, internal refactors) takes the `no-changelog` label or a `Changelog: none` commit trailer instead.
7. **API stability (`@ExperimentalKggmlApi`, #293):**
   - Public API added from now on (1.0 planning) is `@ExperimentalKggmlApi` unless the PR description says why it is stable. New options on a released options class follow the pattern in the marker's KDoc and `CONTRIBUTING.md` ("Experimental API"): `@property:ExperimentalKggmlApi` constructor properties, or an option class whose constructors and properties (never the class) are annotated; never `@OptIn` in library main code (library modules opt in module-wide, `kggml.kmp.library`).
   - Experimental API may change or be removed in any minor release, with a changelog entry and no deprecation cycle. Stable API changes only through a deprecation cycle after 1.0 (before 1.0: in a minor release, with an `### Upgrading` changelog entry). `@InternalKggmlApi` is not public API.
   - `:architecture-tests` (`ExperimentalApiTest`) checks that only the two markers exist, overrides and signatures naming an experimental class stay marked, and option objects are complete. Experimental declarations stay in the ABI dumps; samples and `:docs-snippets` opt in at the narrowest scope and treat a missing opt-in as an error (`-Xwarning-level=OPT_IN_USAGE:error`).

---

## 3. Build, Test & Verification Commands

**Run `./scripts/ci-local.sh` before a PR is marked ready and before every push to a ready PR.** Draft PRs run no CI, so pushes to a draft need no local run (it is still the only feedback a draft gets), and every push to a ready PR starts the full PR CI and a CodeRabbit review, whose quota is limited. It runs the same checks as the Linux PR CI jobs (agent parity, Kotlin lint (ktlint via Spotless + Detekt), license/NOTICE/fixture and docs audits, clang-format, ShellCheck + shfmt, Ruff + mypy, gitleaks + full-history audit, ggml/whisper/llama/diffusion pins, host native builds + CTest, dynamic-linkage audits, engine + `:integration-tests` `jvmTest`, Android cross-compile incl. the GPU add-ons + audits, `whisper-only-minimal` check + symbol audit, `:docs-snippets` compile, release dry-run). It picks its steps with the CI classifier (`scripts/ci/classify_changes.py`) applied to everything that differs from `origin/main` (commits plus uncommitted and untracked files), so it runs what the PR's Linux CI would (`--plan` lists the steps; `--full` runs them all); unlike CI it ignores a `ci.yml` edit (it never runs `ci.yml`), scopes its pin, native and jvm steps to the changed native modules, uses ccache when installed, and times each step in its summary; tools it cannot find (gitleaks, Android NDK, the pinned shell / Python linters) are reported as `SKIPPED`: a `SKIPPED` step was not checked, CI covers it. A small follow-up push to a ready PR (a review fix, a one-file change) may run only the steps that change touches (`--only <steps>`; `--plan` shows which they are) instead of the whole plan. Paste the summary block of the last full run into the PR's Verification section. Fix every `FAIL` locally before pushing rather than using CI to find failures. The local run covers the Linux checks only; macOS, iOS and Windows are checked by CI alone.

Also run whichever of these apply to the modules your change touches:

```bash
# Agent & harness parity check (always run if .agents/ or AGENTS.md changed)
./scripts/verify-agent-parity.sh

# Kotlin formatting + static analysis (ktlint via Spotless, rules in .editorconfig; Detekt on every source set incl. tests,
# config/detekt/detekt.yml and each module's detekt-baseline.xml, plus type-resolved detektMainJvm with
# detekt-baseline-main.xml; the sample builds run the same in their own `check`, kggml-showcase with the Compose rules). Both are part of `check`; ci-local step `lint` runs them whenever the Linux CI job would.
# Format before committing; never add new findings to a baseline. After editing .editorconfig run `./gradlew --stop`.
./gradlew spotlessApply
./scripts/ci/lint.sh   # also ./gradlew buildHealth (dependency hygiene of the published modules, #204)

# Android Lint on every library module and both samples (#204; warnings are errors; `check` runs it too).
# ci-local step: android.
./scripts/ci/android-lint.sh

# Known OSV advisories for the pinned native submodule commits (report-only; nightly osv-scanner.yml; ci-local step pin).
# CodeQL (codeql.yml), dependency review (dependency-review.yml) and OpenSSF Scorecard (scorecard.yml) run in CI only.
./scripts/ci/osv-scan.sh

# Docs audit + README snippet compile (always run if README.md, docs-snippets/ or public API changed)
./scripts/ci/verify-docs.sh
./scripts/ci/verify-docs.sh --fix   # first rewrite the README versions that follow gradle/libs.versions.toml (Kotlin/API badges, minimum Kotlin)
./gradlew :docs-snippets:build

# Pure Kotlin & JVM/Android tests (-Pkggml.werror=true: Kotlin warnings are errors, as in CI and ci-local.sh)
./gradlew check -Pkggml.werror=true
./gradlew :kggml-core-api:allTests
./gradlew jvmTest testAndroidHostTest

# iOS simulator tests (macOS runners / hosts)
./gradlew iosSimulatorArm64Test

# Native-backed jvmTest tasks (runtime, engines, :integration-tests) run with CheckJNI (-Xcheck:jni, build-logic
# CheckJni.kt): JNI misuse aborts the JVM, and a CheckJNI warning in a test's output fails the task (#204). Android
# instrumented runs rely on ART's CheckJNI for debuggable apps (scripts/ci/run-android-instrumented.sh).

# Native C++ CTest suites (after a host build, e.g. ./kggml-runtime/native/scripts/build-host.sh; engines use
# build/native-whisper, build/native-llama, build/native-diffusion)
ctest --test-dir build/native --output-on-failure

# First-party native warnings are errors in CI and ci-local.sh (KGGML_WERROR=1, read by kggml-common.cmake at every
# configure; -Werror / /WX on KGGML_WARNING_FLAGS: -Wall -Wextra -Wpedantic -Wshadow -Wcast-qual -Wformat=2
# -Wnull-dereference (Clang) -Wimplicit-fallthrough -Wnon-virtual-dtor, + -Wconversion -Wsign-conversion outside tests;
# /W4 on MSVC). Never third_party/: upstream include directories are SYSTEM. Build with it before pushing native
# changes; fix warnings, never add -Wno-* for own code. The host build scripts then also configure with CMake's
# developer warnings as errors and uninitialized variables reported (scripts/ci/cmake-dev-checks.sh: -Werror=author
# -Wuninitialized on CMake >= 4.5, --warn-uninitialized -Werror=dev before; non-target-directive stays a warning).
KGGML_WERROR=1 ./kggml-runtime/native/scripts/build-host.sh

# Shipped binaries are hardened (KGGML_HARDENING, kggml-common.cmake: stack protector, FORTIFY, full RELRO,
# noexecstack, CET / PAC+BTI; MSVC /guard:cf + /CETCOMPAT) and audited by scripts/ci/audit-hardening.sh (ELF/Mach-O,
# from the linkage audits) and scripts/ci/audit_pe_linkage.py hardening (Windows).
./scripts/ci/audit-hardening.sh --cet build/native/lib

# clang-tidy on first-party C++ (root .clang-tidy: bugprone, cert, clang-analyzer, concurrency, cppcoreguidelines,
# performance + selected misc/modernize/readability, each by-design opt-out documented there; warnings as errors; uses the host builds' compile_commands.json,
# never third_party/) and the JNI critical-region guard (raw Get/Release*Critical only inside kggml::jni::PinnedArray, and no PinnedArray in scope at an inference call).
# ci-local step: native. Fix findings; `// NOLINT(<check>): <reason>` only for true false positives.
./scripts/ci/clang-tidy.sh
./scripts/ci/check-jni-critical.sh

# ShellCheck + shfmt on every first-party shell script (tracked *.sh and .githooks/*, never third_party/; root
# .shellcheckrc; versions pinned in scripts/ci/requirements-shell-lint.txt, installed by scripts/ci/setup/linux.sh
# --shell-lint). ci-local step: parity. Fix findings; `# shellcheck disable=SCxxxx # <why>` only for false positives.
./scripts/ci/lint-shell.sh
./scripts/ci/lint-shell.sh --fix   # reformat with shfmt

# actionlint on .github/workflows/ (syntax, expressions, ShellCheck on every bash/sh `run:` block; not cmd/pwsh steps)
# + zizmor on .github/workflows/ and .github/dependabot.yml (offline security audit: template injection, persisted
# credentials, actions not pinned by commit SHA, token permissions, Dependabot cooldown). Configs .github/actionlint.yaml,
# .github/zizmor.yml; pinned in scripts/ci/requirements-workflow-lint.txt, installed by scripts/ci/setup/linux.sh
# --workflow-lint (actionlint + zizmor in ~/.cache/kggml/workflow-lint, ShellCheck in ~/.cache/kggml/shell-lint). ci-local step: parity. Fix findings; reasoned inline
# `# shellcheck disable=SCxxxx # <why>` / `# zizmor: ignore[<audit>] <why>` only when a finding cannot apply.
./scripts/ci/lint-workflows.sh

# Ruff (lint + format; root ruff.toml) + mypy (non-strict, root mypy.ini) on every first-party Python script (tracked
# *.py, never third_party/; pinned in scripts/ci/requirements-python-lint.txt, installed by scripts/ci/setup/linux.sh
# --python-lint). ci-local step: parity. Fix findings; `# noqa: <code>  # <why>` / `# type: ignore[<code>]  # <why>`
# only when a finding cannot apply.
./scripts/ci/lint-python.sh
./scripts/ci/lint-python.sh --fix   # Ruff's safe fixes + reformat

# gersemi on every first-party CMake file (CMakeLists.txt, *.cmake, *.cmake.in; never third_party/; root .gersemirc;
# pinned in scripts/ci/requirements-cmake-format.txt, installed by scripts/ci/setup/linux.sh --cmake-format).
# ci-local step: parity (cmake-fmt). Format before committing.
./scripts/ci/check-cmake-format.sh
./scripts/ci/check-cmake-format.sh --fix   # reformat

# Android instrumented tests on a connected device / emulator (every library + both samples, real native libraries
# bundled and required; KGGML_AVD=<avd> boots a headless emulator first). ci-local step: --only instrumented.
# Not run in CI (needs an emulator); run it by hand when a change touches Android device behaviour.
./scripts/ci/run-android-instrumented.sh

# ASan+UBSan and TSan builds of the runtime + engine CTest suites (Linux x86_64 / macOS arm64; build/native*-asan,
# build/native*-tsan; full-matrix CI job `sanitizers`: nightly, ci:full, release PRs; ci-local step: --only sanitizers), then the libFuzzer
# targets (whisper PCM; llama GBNF grammars, KV-cache state restore, libmtmd images; KGGML_FUZZ_SECONDS each)
./scripts/ci/native-sanitizers.sh all

# Benchmark suite over the public engine APIs (benchmarks/README.md; nightly benchmarks.yml, PR label ci:bench; ci-local
# step: --only bench). Needs the host native builds; downloads the CI models (~1.7 GB) into ~/.cache/kggml/bench-models.
# A/B a change: run on main and on the branch (--out), then benchmark.py compare --baseline <main report> --current <branch report>
python3 -I scripts/ci/benchmark.py run --set ci

# Public API compatibility (docs/RELEASING.md, "API compatibility"): Kotlin ABI dumps in kggml-<module>/api/ (checked by
# `check`; complete klib check on macOS) and exported C/JNI symbols in kggml-<module>/native/abi/*.symbols (ci-local
# step: native). An API change regenerates them in the same PR, and removals/changes are noted in the PR description.
./scripts/ci/check-kotlin-abi.sh --update
./scripts/ci/check-c-abi.sh            # compare
./scripts/ci/check-c-abi.sh --update   # rewrite the .symbols files

# Merged Kover coverage of every JVM / Robolectric test -> build/reports/kover/html (ci-local step: --only coverage;
# CI: Linux job, every run). Fails below the line/branch floors in scripts/ci/coverage-floor.env: never lower a floor,
# raise it (measured - 1, rounded down) when coverage goes up by >= 1 point (docs/CI_WORKFLOWS.md)
./scripts/ci/coverage.sh -Pkggml.requireNative=true

# llvm-cov line / branch coverage of the first-party C/C++ by the CTest suites (Linux, Clang; KGGML_COVERAGE=ON builds in
# build/native*-coverage) -> build/reports/native-coverage/{index.html,summary.txt}. Report-only, no floor (ci-local:
# --only coverage, sub-step n-cov; CI: `sanitizers` job, artifact native-coverage)
./scripts/ci/native-coverage.sh

# Apple static libraries the Apple klibs embed (macOS; build/native-apple, #285), needed before any Apple compile, test
# or publish from this checkout; then the iOS apps of both samples (samples/*/iosApp/iosApp.xcodeproj): open the
# project in Xcode, or build both apps unsigned for the simulator and devices (ci-local step: --only ios-apps; CI:
# macOS job)
./scripts/ios/build-apple-static.sh
./scripts/ios/build-sample-apps.sh all
```

### Mandatory Testing & Coverage Policy
- **Pure Kotlin Logic (`:kggml-core-api`, ring buffer, VAD, GGUF/Whisper header parser, `BackendConfig`):** Thorough `commonTest` unit tests with deterministic fakes and high statement/branch coverage.
- **Native C++ & Bridge Layers (`:kggml-runtime`, `:kggml-whisper`, `:kggml-llama`, `:kggml-diffusion`):** CTest/GoogleTest suites (resampling, short-buffer padding, abort callbacks, exception handling) + platform integration tests (`androidHostTest`, `iosSimulatorArm64Test`, `jvmTest`) using tiny CC0/MIT synthetic fixtures and PCM arrays.
- **Modularity & UI:** CI binary symbol audit on `:samples:whisper-only-minimal` (`nm`/`otool` on iOS, `apkanalyzer`/`readelf` on Android) and Compose UI tests on `:samples:kggml-showcase`.
- **Every platform:** put tests in `commonTest` unless they need a platform API. Library `commonTest` and the shared native contracts (`Native*EngineContract`) run on the JVM, the iOS simulator, Kotlin/Native macOS (`macosArm64Test`) and Android devices (`androidDeviceTest` subclasses); the showcase's Compose UI tests (`UiTestBase`) run on desktop, the iOS simulator, Robolectric and Android devices. Real-engine tests skip without native libraries and fail with `-Pkggml.requireNative=true`.

### Deferred Manual & Physical Verification
Agent sessions never wait on a person to test anything by hand. Manual and physical-device checks (real iPhone/Android hardware, backgrounding on a device, thermal/battery behaviour, listening to audio, eyeballing UI on a real screen) are reserved for an owner acceptance pass **before a release is published**.
- Automate everything that can be automated (simulator/emulator tests, `jvmTest`, CTest, binary audits, scripted sample runs) and gate the PR on those.
- For whatever still needs a person, write the exact procedure (in the module or sample `README.md`) and add one line to `docs/MANUAL_VERIFICATION.md` (`- [ ] [#<issue>] <check> — <procedure link>`) in the same PR.
- A pending manual check is **never** a merge blocker, a reason to leave a PR open, or a reason to escalate to the user. Mark the PR's manual-verification checkbox as deferred, merge when the automated gates pass, and continue to the next issue.
- Issue acceptance criteria that call for physical or manual verification are satisfied for merge by the automated evidence plus the `docs/MANUAL_VERIFICATION.md` entry.

### CI on pull requests
Every job runs on GitHub-hosted runners (`ubuntu-latest`, `macos-latest`, `windows-latest`), and workflows run only what the diff requires via `scripts/ci/classify_changes.py` (see `docs/CI_WORKFLOWS.md` for the full file-extension and path regex classification):
- **Every ready PR:** `repo-hygiene.yml` runs `secret-scan` (gitleaks + full-history audit) `changelog` (changelog fragment check, `scripts/ci/release_notes.py check`) and `wrapper-validation` (reusable `gradle-wrapper-validation.yml`: `gradle/actions/wrapper-validation` + `scripts/ci/verify-gradle-wrappers.sh`, the three Gradle wrappers' jar and pinned `distributionSha256Sum` checksums) in parallel with `classify`, which gates `agent-parity`, `workflow-audit` (hosted-runner audit, actionlint + zizmor), `license-audit`, `docs-audit`, `format-audit` (first-party C/C++ `clang-format`), `shell-lint` (ShellCheck + shfmt on first-party shell scripts), `python-lint` (Ruff + mypy on first-party Python scripts), and individual `script-tests` so only relevant checks run. `ci.yml` uses an `on.pull_request.paths` trigger so pure docs, workflow-doc, agent-mirror, repo-metadata, and non-CI script PRs skip `ci.yml` completely (0 runners); when triggered, its `classify` job gates Ubuntu, macOS, and Windows **and** heavy step groups (`ci_native`, `ci_macos_jvm`, `ci_release_dry_run`, `ci_samples_packaging`, `ci_vulkan_desktop`, `ci_apple_device`) independently: Apple/iOS-only -> macOS; Android/Vulkan/OpenCL/docs-snippets -> Ubuntu (Vulkan add-on native also Windows); Windows scripts/toolchains -> Windows; pure `commonMain`/`commonTest` Kotlin -> Ubuntu + macOS (Windows deferred to nightly/native/JNI/Gradle); JVM/JNI/Desktop, native C++/CMake, Gradle/build-logic -> all three. When `ci_native == false`, runners restore prebuilt native libraries / Apple static libraries via `actions/cache@v6` (keyed on `native_cache_key`, with automatic minimal-build fallback on cache miss) and skip CTest, the Android NDK + Vulkan/OpenCL build, and redundant macOS host/JVM steps so `macos` focuses on `macosArm64Test` and `iosSimulatorArm64Test`. Within a job, tests and native builds are scoped to the changed modules and their dependents (`apple_test_modules`, `macos_test_modules`, `native_modules`; `macosArm64Test` only for macOS-specific sources and native code; `docs/CI_WORKFLOWS.md`, "Module scoping"); the full matrix runs every module. Draft PRs run nothing, and a new push cancels the previous run.
- **CI tiers (`docs/CI_WORKFLOWS.md`, "CI tiers"):** pull requests run the fast tier; the full matrix (`ci_full`) runs what they skip. Cross-compiles (`linux-aarch64` under QEMU, `windows-arm64`), the iOS device slice (`iosArm64`) of the Apple static libraries (PRs build the simulator + macOS slices, `KGGML_APPLE_PRESETS`), the glibc-baseline build and the `sanitizers` job run only in the full matrix. `scripts/ci/stage-release.sh --dry-run` (Ubuntu: `--skip-targets ios,macos`; macOS: every target incl. iOS/macOS) runs on a PR only when release tooling changes (`ci_release_dry_run`: the publishing plugin, `kggml-bom/`, release/SBOM/Dokka scripts and pages, glibc-baseline scripts); sample checks, APKs, `whisper-only-minimal` binary symbol audits, sample iOS tests and both Xcode sample apps only when samples, manifests or `build-sample-apps.sh` change (`ci_samples_packaging`); the desktop Vulkan add-on only when its native code changes (`ci_vulkan_desktop`). A PR whose change only the full matrix exercises (a cross-compile toolchain, the iOS device build) gets the `ci:full` label before it merges. A failed nightly opens (or comments on) a `nightly-failure` issue (`infra:ci`, `priority:high`; `ci.yml` job `nightly-report`, `scripts/ci/report-nightly-failure.sh`) naming the failed jobs and the PRs merged since the last green nightly; fix it before the next release. `release.yml` itself runs only on a `v<VERSION_NAME>` tag or a manual dispatch (see `docs/RELEASING.md`). The tag is normally pushed by `tag-release.yml` when a release pull request from `prepare-release.yml` (branch `prepare-release/v<version>`) merges, and `post-release.yml` then opens the pull request that updates `main`. Merging a release pull request publishes to Maven Central, permanently: agents never push release tags, never run `prepare-release.yml`, and never merge `prepare-release/v*` pull requests, whatever a `"work on issue"` request says; the owner does. `snapshot.yml` publishes the nightly `-SNAPSHOT` to the Central Portal snapshot repository after each successful nightly `ci.yml` run on `main` (`scripts/ci/publish-snapshot.sh`; `docs/RELEASING.md`, "Nightly snapshots").
- **Full matrix (`--all`) & `main`:** pushes to `main` (i.e. merges) run no test workflow, only `native-cache.yml` when they change the native cache key's paths (it rebuilds and saves the prebuilt native libraries and ccache contents pull requests restore; `docs/CI_WORKFLOWS.md`, "Native caches") and the one-minute `gradle-wrapper-validation.yml` (OpenSSF Scorecard's Binary-Artifacts check accepts the wrapper jars only with a successful run of it on `main`'s latest commit, #355); PRs merge with a merge commit after their head passed. A nightly `schedule` (`17 7 * * *` UTC on `main`), manual `workflow_dispatch`, the `ci:full` PR label, or a release pull request (`prepare-release/v*`, which therefore cannot merge without the full matrix passing) forces `--all` across all three OSes and refreshes `main`'s prebuilt native caches.
- **Android instrumented suites** need an emulator and are not run in CI; run `./scripts/ci/run-android-instrumented.sh` by hand when a change needs them.
- New CI jobs must put shared logic in `scripts/ci/` and call it from both the workflow and `./scripts/ci-local.sh`, so every Linux CI check can be reproduced locally. Any new macOS/iOS step goes in the macOS job of `ci.yml`.
- Reproduce the Linux checks with `./scripts/ci-local.sh` (`--full` for every check regardless of what changed) before marking a PR ready and before each push to a ready PR (Section 3), and batch fixes into one push where possible. Open PRs as drafts while iterating and mark them ready once `./scripts/ci-local.sh` passes.

**Runner setup:** every job that builds starts with `scripts/ci/setup/linux.sh` / `macos.sh` / `windows.ps1`, which install what the job needs only when missing (Linux: apt via passwordless `sudo`; macOS: Homebrew as the current user, Xcode only checked; Windows: Visual Studio components through the Visual Studio Installer, which needs administrator rights). They work the same on contributors' own machines. A new build dependency goes into these scripts, never into a one-off `apt-get` / `brew` / `choco` line in a workflow, so hosted runners and local machines stay reproducible.

**Maven Central mirrors (cloud agent sessions and CI):** Maven Central answers the shared egress IPs of Claude Code cloud sessions and GitHub-hosted runners with HTTP `429 Too Many Requests`. In cloud sessions the `SessionStart` hook, and on GitHub Actions `scripts/ci/setup/linux.sh` / `macos.sh` / `windows.ps1` (and a step of `codeql.yml`, which runs no setup script), run `scripts/install-gradle-mirror.sh`, which installs `scripts/gradle/maven-central-mirror.init.gradle.kts` into `~/.gradle/init.d/`: Gradle then reads Maven Central (and what the Plugin Portal redirects to it) through Google's public mirror, with Maven Central last as a fallback. When `KGGML_GRADLE_MIRROR_URL` is set (the project's cloud environment sets it to a self-hosted Reposilite proxy of Maven Central, Google Maven and the Plugin Portal), every build first probes that mirror and, if it answers, resolves through it ahead of Google's; when it is down or rejects the credentials the build warns and skips it. In cloud sessions the environment's egress proxy adds the mirror's credentials; elsewhere set `KGGML_GRADLE_MIRROR_USER` / `KGGML_GRADLE_MIRROR_PASSWORD`. CI sets no `KGGML_GRADLE_MIRROR_URL`, so its builds use Google's mirror. It does nothing on contributors' machines (`CLAUDE_CODE_REMOTE` and `GITHUB_ACTIONS` unset; `KGGML_GRADLE_MIRROR=1`/`0` forces it on/off). A new workflow job that runs Gradle without a setup script runs `scripts/install-gradle-mirror.sh` first. A cloud environment's setup-script warm-up should pass the same file with `--init-script`, since it runs before the hook.

**Checkout sync in cloud agent sessions:** a cloud environment's setup script runs when the container is prepared, possibly hours before the session moves the repository to the current branch tip, so submodule checkouts can be left on an older commit's pins and the clone is shallow. On every new session (`SessionStart` matcher `startup`) the hook runs `scripts/sync-session-checkout.sh`, which checks out every submodule at the commit `HEAD` pins (skipping, and reporting, any submodule with local changes) and unshallows the clone so the history audit can run. It never fails the session start and does nothing outside cloud sessions (`KGGML_SESSION_SYNC=1`/`0` forces it on/off); `scripts/tests/test-sync-session-checkout.sh` tests it.

**Gradle configuration cache:** the root build and both sample builds set `org.gradle.configuration-cache=true` (#147), so a rerun prints `Reusing configuration cache.` and skips configuration; a changed `-P` property, environment variable or build script re-configures. Task actions (`doFirst`/`doLast`, `onlyIf`) must capture only task-local values, never script-level `val`s, script functions or `project`. When a build fails with configuration-cache problems, rerun it with `--configuration-cache-problems=warn` and open the HTML report under `build/reports/configuration-cache/`; `--no-configuration-cache` turns it off for one run (details: `docs/CI_WORKFLOWS.md`).

**Gradle deprecations fail CI:** every CI / `ci-local.sh` Gradle call runs through `scripts/ci/gradle-strict.sh` (#152), which fails on a Gradle deprecation warning (including deprecated-API compiler warnings in `*.gradle.kts` and `build-logic/`) unless `scripts/ci/gradle-deprecations-allowlist.txt` lists it. Fix our own call sites; allowlist only third-party plugin deprecations, naming the release that fixes them. Local `./gradlew` stays lenient (details: `docs/CI_WORKFLOWS.md`).

`scripts/ci/verify-hosted-runners.sh` (every PR) fails if any workflow job could run on a non-hosted (self-hosted) runner: in a public repository a fork PR could run code on it.

#### Waiting for CI
PR activity subscriptions (Claude Code `subscribe_pr_activity`, and equivalents) wake the agent only for **failed** checks, comments, reviews and the merge/close. A check that finishes green sends **no** event, so silence never means "still running". Timers that live only in the session (Claude Code `CronCreate` / `send_later`) can disappear before they fire. Neither is a wake-up you can rely on for a green result, so:
- **Never end a turn while a check on the PR head is pending.** Right after every push, start `scripts/ci/wait-pr-checks.sh <PR>`. It polls every 60 s and exits as soon as anything is decided: `0` all green, `1` a check failed or was cancelled (fail-fast), or the PR has a merge conflict so GitHub starts no run, `2` the queued 20 min / running 60 min deadline was hit (infrastructure failure), `3` checks cannot be queried, `5` the PR head did not become the commit just pushed within the queued deadline (no check was read: not a runner failure and no local-gate case; check what the branch holds and push again). Green needs a run of every workflow the push starts (worked out from the workflows' `on.pull_request` triggers by `scripts/ci/pr_workflows.py`), so a fast run that finishes before the others are created is never taken for all green; it also needs every Actions run on the head to be completed (`ci.yml` creates its OS jobs only once `classify` finishes) and, run from a checkout on the PR's branch, the PR head to be the commit just pushed (GitHub moves the head a few seconds after a push; `--head <sha>` names it from anywhere: pass `--head "$(git rev-parse HEAD)"` after a force-push or a rewind). It reads every Actions run on the PR head, so a re-run next to the push's run is waited on too (a skipped copy of a job never hides a running one, and a cancelled duplicate of a job that passed elsewhere does not fail); never cancel a run by hand to remove a "duplicate". In Claude Code run it with `run_in_background: true`: the harness re-invokes the agent when the command exits, which is a tracked, guaranteed wake-up. In other harnesses run it in the foreground or with their tracked-background equivalent.
- **Act on the exit code at once:**
  - `0`: go to the merge step.
  - `1`: fix the failure (code failure), or apply "When a runner fails or hangs" (no logs = infrastructure failure). Start the waiter again for the remaining checks if any are still pending.
  - `2`: apply "When a runner fails or hangs".
  - `3` (no `gh`, or it can read the PR neither over GraphQL nor over its REST fallback, which covers cloud sessions where GraphQL is refused): poll the head's check runs another way, e.g. GitHub MCP `pull_request_read` method `get_check_runs`, every 1–2 minutes. Pace the polls with a tracked background timer (Claude Code: Bash `sleep 90` with `run_in_background: true`; foreground `sleep` is blocked), applying the same deadlines.
- **Subscriptions are an extra, never the wait mechanism.** Still subscribe to every PR you open, so review comments and failures arrive early, and handle those events when they come. But keep the waiter or poll timer running until every check is terminal.
- **No long or unverified backstops.** Do not schedule 30-minute "safety-net" check-ins. If a turn must end with checks still pending (e.g. the user interrupts), schedule one check-in at most 10 minutes out. Then confirm it exists (Claude Code: `CronList` shows the job ID) and say when it fires; an unconfirmed timer counts as no timer. Prefer a tracked background command over any scheduled check-in.

#### Responding to CodeRabbit review feedback
CodeRabbit's automatic PR approval requires every CodeRabbit review thread to be resolved and the latest commit to have a completed review. Whenever an agent responds to CodeRabbit (`coderabbitai`) review comments on a PR:
- Evaluate every unresolved `coderabbitai` review thread: either apply the fix (batched on the PR branch after `./scripts/ci-local.sh`, `--only` the steps the fix touches) or decline it with a brief technical rationale.
- Reply on each addressed `coderabbitai` thread (citing the fix commit SHA or why it was declined) **and resolve the thread**—whether the feedback was applied or declined—so CodeRabbit can approve the PR once the review is addressed. Leave **human** reviewer threads for the human reviewer to resolve.
- **Re-request a review after `CHANGES_REQUESTED`:** each time CodeRabbit feedback results in a `CHANGES_REQUESTED` review, after pushing any fixes and resolving all addressed `coderabbitai` threads, request another review by commenting `@coderabbitai review` (`gh pr comment <PR> --body "@coderabbitai review"`). Repeat if a subsequent round again requests changes, until CodeRabbit approves the latest commit, unless CodeRabbit becomes unavailable (next section). `@coderabbitai approve` is only for the final step of the next section, once every `coderabbitai` thread is resolved and every other gate passes; never to skip feedback that is still open.
- List unresolved threads, resolve each addressed `coderabbitai` thread, and request a re-review via `gh`:
  ```bash
  # List unresolved review threads (filter for author.login == "coderabbitai")
  gh api graphql -f owner=donfuldauer -f name=kggml -F pr=<PR> -f query='
    query($owner: String!, $name: String!, $pr: Int!) {
      repository(owner: $owner, name: $name) {
        pullRequest(number: $pr) {
          reviewThreads(first: 100) {
            nodes { id isResolved path comments(first: 1) { nodes { author { login } body } } }
          }
        }
      }
    }'

  # Reply on a thread and resolve it (applied or declined)
  gh api graphql -f threadId='<THREAD_ID>' -f body='<fix commit or rationale>' -f query='
    mutation($threadId: ID!, $body: String!) {
      addPullRequestReviewThreadReply(input: { pullRequestReviewThreadId: $threadId, body: $body }) { comment { id } }
      resolveReviewThread(input: { threadId: $threadId }) { thread { id isResolved } }
    }'

  # After pushing fixes and resolving threads for a CHANGES_REQUESTED review, request another review
  gh pr comment <PR> --body "@coderabbitai review"
  ```

#### When CodeRabbit is rate-limited or unavailable
The `main` ruleset requires approving reviews, and CodeRabbit supplies one. On the owner's pull requests (opened from a branch of this repository, which includes agent PRs made with the owner's credentials) the release GitHub App supplies another by itself once every check on the head commit is green (`.github/workflows/auto-approve.yml`, `scripts/ci/auto-approve-pr.sh`); it never replaces CodeRabbit's approval, and agents never ask for or wait on it separately: it arrives with green CI. The agent never bypasses that gate (no `gh pr merge --admin`): when CodeRabbit cannot review, the agent asks it to approve with `@coderabbitai approve` and merges only once that approval is on the PR. If another approving review (e.g. a maintainer's) already satisfies the ruleset for the head commit together with the others present, no `@coderabbitai approve` is needed; every `coderabbitai` thread must still be resolved before merging. CodeRabbit's hourly/daily review quota, PR review limits, plan limits, outages or skipped reviews must still never stall a PR on a review that will not come. Treat CodeRabbit as **unavailable** for the PR head when any of these holds:
- a `coderabbitai` comment or review on the PR says it hit a rate limit / review limit / usage or plan limit, or that the review was skipped, paused, failed or not completed (e.g. "Rate limit exceeded", "review limit", "Review skipped", "Reviews paused", "Review failed"), and it has not since reviewed the head commit;
- every required CI check is terminal and green (or the local gate of "When a runner fails or hangs" applies), and CodeRabbit has posted no review of the head commit within **15 minutes** of the last push (or of the one re-request below);
- CodeRabbit has reviewed the head commit, every `coderabbitai` thread is resolved, and it has not approved within **15 minutes** of the last thread being resolved.

Then, without waiting for the quota to reset:
- Send **at most one** `@coderabbitai review` per head commit, and none at all after a rate-limit notice (it only consumes more quota). Never poll, loop or schedule check-ins waiting for a CodeRabbit *review*.
- Address every unresolved `coderabbitai` thread that already exists (apply or decline, reply, resolve) as above.
- Once every other gate passes (green CI or the local gate, no conflicts, every `coderabbitai` thread resolved, no unresolved **human** requested changes or human review threads,), ask CodeRabbit for its approval, **once per head commit**: `gh pr comment <PR> --body "@coderabbitai approve"`. The command approves without running a review, so it also works while the review quota is used up.
- Wait for the approval with a tracked background poll of at most 15 minutes (Claude Code: Bash with `run_in_background: true`). It checks at minutes 0 to 15, the last one at the deadline, and fails closed: a reviews request that fails or returns no number counts as not approved. Then merge exactly the approved commit, without any bypass: `gh pr merge <PR> --merge --match-head-commit <approved-sha>`. If a push moved the head during the wait, that merge fails; start this sequence again for the new head.
  ```bash
  # Prints the head commit and exits 0 once coderabbitai[bot] has approved it; exits 1 when it has not approved
  # that commit by minute 15 or the PR cannot be read. Merge only the printed commit (--match-head-commit).
  head=$(gh api repos/donfuldauer/kggml/pulls/<PR> --jq .head.sha) || exit 1
  for minute in $(seq 0 15); do
    if ((minute > 0)); then sleep 60; fi
    if approved=$(gh api "repos/donfuldauer/kggml/pulls/<PR>/reviews?per_page=100" --jq \
        "[.[] | select(.user.login == \"coderabbitai[bot]\" and .state == \"APPROVED\" and .commit_id == \"${head}\")] | length") \
        && [[ "${approved}" =~ ^[1-9][0-9]*$ ]]; then
      echo "${head}"
      exit 0
    fi
  done
  exit 1
  ```
- If the approval is not on the head commit after 15 minutes, or CodeRabbit answers that it cannot approve, leave the PR open (do not send another `@coderabbitai approve` for the same head) and escalate to the user as an approval gate, not a code failure. A push of a new head (e.g. a fix) starts the sequence again for that head.
- Note it in the PR's Verification section: `CodeRabbit review unavailable (<rate limit | review limit | no review after 15 min | no approval after review>): approved with @coderabbitai approve once every thread was resolved`. No `docs/MANUAL_VERIFICATION.md` entry is needed.
- If CodeRabbit reviews the merged PR later, handle any real defect it reports in a follow-up issue/PR; do not reopen or revert for style findings.

#### When a runner fails or hangs
CI is a gate the agent checks, never something it waits on open-endedly. Every `ci.yml` job and slow step has a `timeout-minutes`, and iOS simulator test tasks are capped in Gradle (`-Pkggml.iosTestTimeoutMinutes`), so every check ends. On top of that:
- **Bounded waiting.** Wait for CI as described in "Waiting for CI" above, never open-endedly. A check still queued 20 minutes after the push, or running 60 minutes after it started, counts as an infrastructure failure: cancel the run and continue as below.
- **Infrastructure failure** = the job never started, lost its runner, was cancelled by anything other than the agent's own push, or timed out / failed in a setup step (checkout, toolchain setup, simulator boot) before any build or test output. Do not re-run, re-push or wait. Run `./scripts/ci-local.sh --full`, paste its summary into the PR's Verification section under `CI unavailable (<runner> failed: <reason>): local gate`, add `- [ ] [#<issue>] CI re-run on <macOS|Windows> — <PR link>` to `docs/MANUAL_VERIFICATION.md`, and merge on the local gate. This is not a reason to escalate.
- **Code failure** = a compile error, a failing or timed-out test, or a failed audit, with the log showing which. Fix it like any other failure. If it occurs only on a platform the agent cannot run locally (macOS/iOS or Windows) and is still failing after two fix pushes, stop iterating: open a follow-up issue (`bug`, the module label; leave it in Backlog for the owner to schedule) with the log excerpt and the failing test/step name, link it from the PR body and from `docs/MANUAL_VERIFICATION.md`, and merge on the remaining green gates.

---

## 4. GitHub Workflow, Labels & Multi-Agent Roles

### Issue Labels
- **Phase (historical):** `phase-1`, `phase-2`, `phase-3`, `phase-4`, `phase-oss` mark the issues of the pre-release roadmap. The project no longer has phases: these labels gate nothing and new issues do not get one.
- **Priority:** `priority:high`, `priority:medium`, `priority:low` (no label counts as `priority:medium`). `"work on next issue"` takes the first unblocked Todo issue without `human-action` in this order: first by release milestone (`v0.2.0` before `v0.3.0`, by version; issues with no release milestone come last and are taken only when no issue in a release milestone is eligible), then by priority group within a milestone, then lowest number.
- **Owner action:** `human-action` marks an issue whose remaining work only the owner can do (repository settings, accounts and credentials, decisions, external forms). Agents never pick one up, for `"work on next issue"` or `"work on issue #X"`, whatever its status; an issue that also has agent work (docs, scripts) stays unlabelled or is split.
- **Module:** `mod:bom`, `mod:core-api`, `mod:runtime`, `mod:whisper`, `mod:llama`, `mod:diffusion`, `mod:transcribe`, `mod:model-manager`, `mod:audio`, `mod:samples`, `infra:ci`
- **Status:** the issue's GitHub status field, not a label: **Backlog** (planned, not scheduled; agents never pick it up), **Todo** (eligible for `"work on next issue"`), **In progress**, **In review**, **Done**, **Not planned**, **Duplicate**. Only the owner moves issues between Backlog and Todo. Never assign anyone to a Backlog issue: GitHub moves an assigned Backlog issue to Todo by itself. `scripts/issue-status.sh` reads, sets and lists it (`list Todo`) over the REST API, so it works in every harness, including those without GraphQL. Setting In progress is the claim that keeps concurrent sessions off an issue. Blockers are GitHub issue dependencies ("Blocked by" / "Blocking" relations, REST `issues/<N>/dependencies/blocked_by`), never `Blocked by #<N>` lines in the issue body; open blockers are checked at selection time. The old `status:*` labels are no longer used.
- **Milestone:** each release has a milestone named `v<MAJOR.MINOR.PATCH>` holding the issues it ships; the owner creates them, and `post-release.yml` closes one when its GitHub release is published (`scripts/issue-milestone.sh close`). A PR gets its issue's milestone when it is opened (`scripts/issue-milestone.sh copy <N> <PR>`). When a merged PR completes an issue, the agent files the issue and the PR under the next release milestone (the open `v*` milestone with the lowest version above `LATEST_RELEASE` that has no published release, e.g. `v0.2.0` while `0.1.0` is the latest release) with `scripts/issue-milestone.sh assign <N> <PR>`, unless they are already there. It does nothing when no such milestone exists; agents never create, close or delete milestones.

### Branch & PR Conventions
- Branch name: `feat/issue-<N>-<slug>` cut from `main`.
- **Commit attribution (all harnesses):** Agent-made commits must credit the human contributor the agent works for, as well as the agent. Run `./scripts/install-git-hooks.sh` once per clone (Claude Code does this automatically via the `SessionStart` hook in `.claude/settings.json`; `./scripts/ci-local.sh` also runs it). It enables `.githooks/commit-msg` and records the contributor in `git config kggml.coauthor` (from `$KGGML_COAUTHOR`, an existing `kggml.coauthor`, a non-agent `user.name`/`user.email`, or the GitHub account `gh` is signed in to, via its no-reply address). The hook then appends `Co-authored-by: <contributor>` to every commit authored by an agent identity (e.g. `noreply@anthropic.com`, `[bot]` accounts). Keep the agent's own identity as author (or its `Co-authored-by:` trailer); never rewrite authorship to hide the agent, and do not bypass the hook with `--no-verify`.
- PR body must include `Closes #<N>`, summary of changes, verification output, and checklist completion. The PR carries its issue's milestone (see **Milestone** above).
- Merge strategy: merge to `main` with a **merge commit** (`gh pr merge <PR> --merge`; squash merges are disabled on the repository, and merge commits preserve each PR's individual commits) after CI passes. The repository deletes head branches automatically on merge, so never delete the branch yourself (no `--delete-branch`, no `git push origin --delete`).
- **Autonomous merge:** A `"work on next issue"` / `"work on issue #X"` request authorizes the agent (in any harness) to perform that merge itself without asking for confirmation. Escalate to the user only when a gate fails and cannot be fixed within the issue's scope (red CI that is not a runner failure / platform-only failure handled by "When a runner fails or hangs", unresolvable conflict, or unresolved human requested changes). A missing CodeRabbit approval is resolved with `@coderabbitai approve` once its threads are addressed and every other gate passes, never with an admin bypass; merge after the approval arrives, and escalate only if it does not ("When CodeRabbit is rate-limited or unavailable"). Never wait on or escalate for manual/physical testing: defer it to `docs/MANUAL_VERIFICATION.md` (Section 3, "Deferred Manual & Physical Verification").

### Specialized Agents (`.agents/agents/`)
1. **`issue-triager`** — Verifies that blocking issues (GitHub issue dependencies) are closed, inspects codebase state, identifies edge cases, and produces a technical blueprint.
2. **`orchestrator`** — Claims issues, manages branch/labels, delegates to `implementer` and `tester`, enforces quality gates, handles PR creation/merge, the issue's release milestone, and downstream unblocking.
3. **`implementer`** — Writes KMP, C++/CMake, JNI, `cinterop`, and Compose Multiplatform production code.
4. **`tester`** — Writes unit, CTest, memory-safety, binary-audit, integration, and Compose UI tests; validates coverage.

### Autonomous Skills
- Use `.agents/skills/work-on-issue/SKILL.md` for `"work on next issue"` or `"work on issue #X"` workflows using standard `gh`, `git`, `./gradlew`, and `ctest` commands.
- Use `.agents/skills/update-dependencies/SKILL.md` for `"update all dependencies"` workflows (Gradle catalog, Gradle wrapper, CMake `FetchContent` pins, GitHub Actions, pinned CI tools, and compatible native submodules) across Antigravity and Claude Code.
