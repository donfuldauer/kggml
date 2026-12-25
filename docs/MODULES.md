# Modules and binary size

Kggml's promise is that an app pays in binary size only for the engines and features it uses. R8 and Kotlin/Native
dead-code elimination remove unused Kotlin, but they cannot remove unused **native** code or data: every byte of a
`.so` an AAR packages, or of a static archive a klib embeds, ships in the app. So Kggml splits native functionality
that most apps do not need into separate, opt-in modules, and measures every native library in CI
([Binary size](#binary-size)).

This page holds the rule for when a feature gets its own module, the current and planned module map, and which
modules an app needs. The tracking issue is [#450](https://github.com/donfuldauer/kggml/issues/450).

## Which modules do I need?

Import `kggml-bom` once, then add only these (every engine brings `kggml-core-api` and `kggml-runtime` with it):

| Your app does | Modules |
| --- | --- |
| Speech-to-text from files or PCM | `kggml-whisper` |
| Live dictation from the microphone | `kggml-whisper`, `kggml-audio` |
| Text generation, structured output, embeddings, reranking | `kggml-llama` |
| Image understanding (vision-language models) | `kggml-llama`, `kggml-llama-multimodal` (call `LlamaMultimodal.install()` once) |
| Text-to-speech, also without text generation | `kggml-llama`, `kggml-llama-multimodal` (`SpeechSynthesizer`; no `install()` needed) |
| Reasoning models: the chain of thought separated from the answer | `kggml-llama`, `kggml-llama-agent` (call `LlamaAgent.install()` once) |
| Text-to-image with SD 1.x / 2.x / XL | `kggml-diffusion` |
| Text-to-image with SD3 / 3.5, FLUX.1, Chroma | `kggml-diffusion`, `kggml-diffusion-tokenizer-t5` |
| Text-to-image with FLUX.2 | `kggml-diffusion`, `kggml-diffusion-tokenizer-mistral` |
| Text-to-image with Qwen-Image, Z-Image, Ovis-Image, FLUX.2 klein, HiDream-O1 | `kggml-diffusion`, `kggml-diffusion-tokenizer-qwen` |
| Image generation with Wan 2.1 / 2.2 models | `kggml-diffusion`, `kggml-diffusion-tokenizer-umt5` |
| Image upscaling (ESRGAN), with or without diffusion | `kggml-upscaler` |
| Streaming speech-to-text with Moonshine (MIT models), alongside or instead of Whisper | `kggml-transcribe` |
| NVIDIA FastConformer speech-to-text: Nemotron 3.5 ASR streaming, Parakeet TDT v3 | `kggml-transcribe`, `kggml-transcribe-fastconformer` (call `FastConformer.install()` once) |
| Model downloads, verification, RAM estimates | `kggml-model-manager` |
| Vulkan GPU (Android, desktop Linux and Windows x86_64) | `kggml-runtime-vulkan` |
| OpenCL GPU (Android, Qualcomm Adreno) | `kggml-runtime-opencl` |

On Android an app can also drop ggml CPU variants it does not want (about 0.9 MB each per ABI): see
[Dropping CPU variants from an app](../kggml-runtime/native/README.md#dropping-cpu-variants-from-an-app).

## The modularity rule

- A feature gets its **own published module** when it brings any of:
  - native code or data of roughly **250 KB or more stripped per ABI**, or **5 % or more of its host library**;
  - a third-party native dependency;
  - a platform permission or capability (the microphone, an NPU SDK);
  - a different product that is used without the host engine (for example image upscaling without diffusion).
- A pure Kotlin API over native code the engine already links stays in the engine module: R8 and Kotlin/Native
  dead-code elimination remove it when it is unused.
- An engine builds, links and runs with **none** of its add-ons. A feature used without its add-on fails with a typed
  `InferenceException` whose message names the Maven coordinate to add, never with a crash or an unresolved symbol.
- `samples/whisper-only-minimal` forbids every add-on (its binary audit fails if one is linked), and every add-on is
  in `kggml-bom`.

### The add-on pattern

Every engine add-on follows the same pattern, so an app adds one dependency and, where a feature needs it, one
`install()` call:

- **Android and JVM desktop:** the add-on ships its own shared library (plus its JNI glue) that links the engine's
  shared library for the upstream symbols it needs. Desktop jars carry the same five platform directories as the
  engines and load through the shared JVM loader.
- **Apple (iOS, `macosArm64`):** the add-on's klib embeds its own prelinked static archive with the engine's symbols
  left unresolved; the Kotlin/Native final link resolves them against the engine's klib, the way engines resolve
  ggml. No upstream symbol exists twice (the single-copy audits cover the add-ons).
- **Registration is explicit and the same on every platform:** the add-on exposes an object whose `install()`
  registers its native function table with the engine; engine options may take that object directly. There is no
  `ServiceLoader` or reflection (Kotlin/Native has neither), and nothing works on Android but not on iOS.
  Registration is idempotent and thread-safe; the interface between engine and add-on is `@InternalKggmlApi`.
- The GPU add-ons (`kggml-runtime-vulkan`, `kggml-runtime-opencl`) predate the pattern: they are ggml backend modules
  the runtime finds and registers at load, with no code in the app.

## Module map

| Module | Contents | Status |
| --- | --- | --- |
| `kggml-runtime-vulkan`, `kggml-runtime-opencl` | GPU backend add-ons | shipped |
| `kggml-model-manager` | Downloads, SHA-256 verification, RAM estimates | shipped |
| `kggml-audio` | Microphone capture as `Flow<FloatArray>` | shipped (0.5.0, [#287](https://github.com/donfuldauer/kggml/issues/287)) |
| `kggml-llama-multimodal` | libmtmd: image input, audio input ([#297](https://github.com/donfuldauer/kggml/issues/297)), text-to-speech ([#414](https://github.com/donfuldauer/kggml/issues/414), 0.7.0); later video input, realtime audio | shipped (0.5.0, [#450](https://github.com/donfuldauer/kggml/issues/450)) |
| `kggml-llama-agent` | llama.cpp's chat layer: reasoning separated from the answer ([#407](https://github.com/donfuldauer/kggml/issues/407)); later tool calls | shipped (0.6.0, [#407](https://github.com/donfuldauer/kggml/issues/407)) |
| `kggml-diffusion-tokenizer-t5` | T5 vocabulary: SD3 / 3.5, FLUX.1, Chroma, Anima | shipped (0.5.0, [#450](https://github.com/donfuldauer/kggml/issues/450)) |
| `kggml-diffusion-tokenizer-qwen` | Qwen2 vocabulary: Qwen-Image (+ Edit), Z-Image, Ovis-Image, FLUX.2 klein, HiDream-O1, Anima | shipped (0.5.0, [#450](https://github.com/donfuldauer/kggml/issues/450)) |
| `kggml-diffusion-tokenizer-mistral` | Mistral vocabulary: FLUX.2, ERNIE-Image | shipped (0.5.0, [#450](https://github.com/donfuldauer/kggml/issues/450)) |
| `kggml-diffusion-tokenizer-umt5` | UMT5 vocabulary: Wan 2.1 / 2.2 | shipped (0.5.0, [#450](https://github.com/donfuldauer/kggml/issues/450)) |
| `kggml-upscaler` | ESRGAN upscaling without a diffusion model | shipped (0.5.0, [#292](https://github.com/donfuldauer/kggml/issues/292)) |
| `kggml-transcribe` | transcribe.cpp speech-to-text: Moonshine streaming (MIT models) | shipped (0.6.0, [#402](https://github.com/donfuldauer/kggml/issues/402)) |
| `kggml-transcribe-fastconformer` | transcribe.cpp's FastConformer family: Nemotron 3.5 ASR streaming, Parakeet TDT v3 | shipped (0.6.0, [#403](https://github.com/donfuldauer/kggml/issues/403)) |
| More `kggml-transcribe` model-family add-ons | Further transcribe.cpp families, one add-on each | planned |
| `kggml-llama-agent` | llama.cpp's chat parser: reasoning separation, tool calling | planned |
| `kggml-runtime-cuda`, `kggml-runtime-hexagon` | GPU / NPU backend add-ons | planned |

The model families each tokenizer module serves were verified against the conditioners of the pinned
stable-diffusion.cpp (`src/conditioner.hpp`, `src/stable-diffusion.cpp`) and are listed in the modules' READMEs and in
the error message of a model loaded without its vocabulary (`kggml-diffusion/native/src/vocab_registry.cpp`). Anima
needs both T5 and Qwen2.

## Binary size

Stripped sizes of the shipped native libraries (`llvm-strip --strip-unneeded`, what an app build does) per Android
ABI, in MB, from `./scripts/ci/native-size-report.sh --markdown` on this checkout, built with the NDK CI and releases
use (30.0; the published 0.4.0 AARs measure within a few percent of these). Every engine needs the runtime; an add-on adds only its own library.

| Module | Libraries | `arm64-v8a` | `x86_64` | Optional part every app of the module pays for today |
| --- | --- | ---: | ---: | --- |
| `kggml-runtime` | `libggml-base` 0.81, CPU backend (seven variants of 0.90 to 0.93 on `arm64-v8a`, one of 1.11 on `x86_64`), `libc++_shared` 1.42, `libggml`, `libkggml_runtime(_jni)` 0.21 | 8.91 | 3.55 | the seven `arm64-v8a` CPU variants (6.46 MB), see [Dropping CPU variants](../kggml-runtime/native/README.md#dropping-cpu-variants-from-an-app) |
| `kggml-whisper` | `libkggml_whisper` 0.56, JNI 0.07 | 0.63 | 0.67 | none worth splitting |
| `kggml-llama` | `libkggml_llama` 4.89 (llama.cpp), JNI 0.08 | 4.97 | 5.38 | none worth splitting (libmtmd moved to `kggml-llama-multimodal` in 0.5.0; 7.18 MB before) |
| `kggml-llama-multimodal` | `libkggml_llama_mtmd` 2.45 (libmtmd, speech synthesis and their C ABI), JNI 0.05 | 2.50 | 2.79 | (an add-on) |
| `kggml-llama-agent` | `libkggml_llama_agent` 2.30 (llama.cpp's chat parser, PEG parser and a private Jinja), JNI 0.04 | 2.34 | 2.50 | (an add-on) |
| `kggml-diffusion` | `libkggml_diffusion` 3.65 (stable-diffusion.cpp + the CLIP vocabulary), JNI 0.04 | 3.70 | 4.08 | none worth splitting (the T5, UMT5, Qwen2 and Mistral vocabularies moved to the tokenizer add-ons in 0.5.0; 22.79 MB before) |
| `kggml-diffusion-tokenizer-t5` | `libkggml_diffusion_vocab_t5` 2.43 (data), JNI 0.01 | 2.43 | 2.43 | (an add-on) |
| `kggml-diffusion-tokenizer-umt5` | `libkggml_diffusion_vocab_umt5` 9.15 (data), JNI 0.01 | 9.16 | 9.16 | (an add-on) |
| `kggml-diffusion-tokenizer-qwen` | `libkggml_diffusion_vocab_qwen` 1.68 (data), JNI 0.01 | 1.68 | 1.68 | (an add-on) |
| `kggml-diffusion-tokenizer-mistral` | `libkggml_diffusion_vocab_mistral` 5.87 (data), JNI 0.01 | 5.87 | 5.87 | (an add-on) |
| `kggml-upscaler` | `libkggml_upscaler` 0.79 (stable-diffusion.cpp's ESRGAN upscaler only, measured with NDK 27.2), JNI 0.04 | 0.83 | 0.91 | none (an add-on already, #292) |
| `kggml-transcribe` | `libkggml_transcribe` 0.31 (transcribe.cpp with the Moonshine streaming family only, measured with NDK 27.2), JNI 0.05 | 0.36 | 0.37 | none (other families are add-ons, #402, #403) |
| `kggml-transcribe-fastconformer` | `libkggml_transcribe_fastconformer` 0.46 (transcribe.cpp's FastConformer family with a private copy of the helpers it uses, measured with NDK 27.2), JNI 0.01 | 0.47 | 0.53 | (an add-on) |
| `kggml-runtime-vulkan` | `libggml-vulkan` (precompiled shaders) | 21.62 | 21.77 | (an add-on already) |
| `kggml-runtime-opencl` | `libggml-opencl` (Adreno kernels) | 5.02 | 5.18 | (an add-on already) |

On `arm64-v8a`, an SD 1.x / SDXL app went from 22.79 MB to 3.70 MB of diffusion native code with the tokenizer add-ons
(a FLUX.1 app pays 3.70 + 2.43 MB), and a text-only LLM app from 7.18 MB to 4.86 MB with `kggml-llama-multimodal` (a
vision app pays 7.32 MB for both: the add-on repeats a few helpers the engine library also contains). The attribution
of the optional parts (libmtmd, the tokenizer vocabularies) came from the DWARF line tables of the unstripped
libraries.

The split is audited, not only measured: `scripts/ci/audit-llama-linkage.sh` fails when `libkggml_llama` defines a
libmtmd symbol, and `scripts/ci/audit-diffusion-linkage.sh` (with
[`scripts/ci/check_vocab_placement.py`](../scripts/ci/check_vocab_placement.py), which samples the pinned upstream
vocabulary data) fails when `libkggml_diffusion` holds any vocabulary but CLIP or an add-on lacks its own, on the host,
Android and Apple builds.

### The size report and its budgets

[`scripts/ci/native-size-report.sh`](../scripts/ci/native-size-report.sh) strips and measures every native library the
checkout has built (Android jniLibs per ABI, the JVM desktop release libraries, the Apple prelinked archives), prints
a table, and fails when a library is more than 5 % over its budget in
[`scripts/ci/native-size-budget.txt`](../scripts/ci/native-size-budget.txt), or when a shipped library has no budget.
It runs after every Android native build in CI and in `./scripts/ci-local.sh` (step `android`).

```bash
# After an Android build (scripts/ci/build-android-natives.sh runs it too):
./scripts/ci/native-size-report.sh --platform android-arm64-v8a --platform android-x86_64
# A deliberate increase (or a new library): update the budgets in the same pull request and say why in its description
./scripts/ci/native-size-report.sh --update
# The Markdown table of the measured sizes
./scripts/ci/native-size-report.sh --markdown
```

Details: [`docs/CI_WORKFLOWS.md`](CI_WORKFLOWS.md#native-size-report).

## Adding a published module

Besides the module itself, a new published module touches these lists (the [`kggml-audio`
pull request](https://github.com/donfuldauer/kggml/pull/449) is a complete example):

- `settings.gradle.kts`, `kggml-bom`, the project lists in the root `build.gradle.kts`, `docs-snippets`;
- the root-package table of `:architecture-tests` and of `AGENTS.md` (then `./scripts/sync-agent-mirrors.sh`);
- `scripts/ci/sbom.py`, `scripts/ci/verify-api-docs.sh`, `scripts/ci/verify_release.py`,
  `scripts/ci/run-android-instrumented.sh`, `scripts/ci/classify_changes.py` (`APPLE_PROJECT_DEPENDENTS`,
  `NATIVE_MODULE_OF_PROJECT` for native code), `.github/labeler.yml`, `docs/RELEASING.md`;
- `forbiddenKggmlModules` of `samples/whisper-only-minimal` (every add-on is forbidden there);
- the showcase (it depends on every module and installs every add-on), `:kggml-benchmark`, `:benchmarks` and
  `:integration-tests` where they exercise the feature;
- for native code: a budget line per platform in `scripts/ci/native-size-budget.txt`, and this page's module map and
  README tables;
- for an engine add-on (plugin `kggml.kmp.engine-addon`, its entry in `KggmlAddonNames`; `kggml-llama-multimodal` is
  the example): the engine's native project builds it, so also the engine's linkage audits (`audit-<engine>-linkage.sh`,
  `scripts/ci/audit_pe_linkage.py`, `scripts/ci/build-linux-baseline.sh`), `scripts/ci/check-c-abi.sh`, the Apple
  static-library lists (`scripts/ios/build-apple-static.sh`, `ci.yml`, the showcase) and the JVM staging lists of
  `desktop-natives.yml` and `release.yml`.
