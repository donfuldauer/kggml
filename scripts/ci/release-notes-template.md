<!--
  The GitHub release notes of a Kggml release, rendered by scripts/ci/release_notes.py render (docs/RELEASING.md,
  "Release notes"). A placeholder (two braces around a name) is a value the renderer fills in; the text between an
  if:NAME and an end:NAME comment marker stays only when that condition holds. Other comments, like this one, are
  dropped. The coordinates table must name every artifact the BOM publishes (the renderer fails otherwise); the rest
  comes from the release's CHANGELOG.md section, NOTICE and README.md.
-->
**Kggml {{version}}** (`com.donfuldauer`): a modular on-device AI SDK for Kotlin Multiplatform wrapping `ggml` (`whisper.cpp`, `llama.cpp` + `libmtmd`, and `stable-diffusion.cpp`) across **Android**, **iOS**, **macOS**, and **JVM Desktop**.

<!-- if:summary -->
{{summary}}
<!-- end:summary -->

<!-- if:pre1 -->
> **Status: pre-1.0.** Public APIs may still change between `0.x` minor releases<!-- if:upgrading -->; this release's changes are listed under **{{upgrading_title}}** below<!-- end:upgrading -->. Stability criteria for `1.0.0` are tracked in #104.
<!-- end:pre1 -->

## Maven Central (`com.donfuldauer:kggml-bom:{{version}}`)

Import the BOM once and add only the modules your app uses; unused engines add no native code:

```kotlin
dependencies {
    implementation(platform("com.donfuldauer:kggml-bom:{{version}}"))

    implementation("com.donfuldauer:kggml-whisper")        // speech-to-text (whisper.cpp)
    implementation("com.donfuldauer:kggml-llama")          // text generation, embeddings (llama.cpp)
    implementation("com.donfuldauer:kggml-llama-multimodal") // optional: image input for vision models (libmtmd)
    implementation("com.donfuldauer:kggml-llama-agent") // optional: reasoning separated from the answer
    implementation("com.donfuldauer:kggml-diffusion")      // text-to-image (stable-diffusion.cpp)
    implementation("com.donfuldauer:kggml-diffusion-tokenizer-t5") // optional: T5 vocabulary (SD3, FLUX.1, Chroma)
    implementation("com.donfuldauer:kggml-upscaler")       // optional: ESRGAN image upscaling, no diffusion model needed
    implementation("com.donfuldauer:kggml-transcribe")     // optional: Moonshine streaming speech-to-text (transcribe.cpp)
    implementation("com.donfuldauer:kggml-transcribe-fastconformer") // optional: NVIDIA Nemotron / Parakeet models
    implementation("com.donfuldauer:kggml-model-manager")  // optional: resumable SHA-256 downloads, RAM estimator, cache
    implementation("com.donfuldauer:kggml-audio")          // optional: microphone capture for Whisper streaming
    implementation("com.donfuldauer:kggml-runtime-vulkan") // optional: GPU via Vulkan (Android API 28+, desktop Linux & Windows x86_64)
    implementation("com.donfuldauer:kggml-runtime-opencl") // optional: Android GPU via OpenCL (Adreno, API 28+)
}
```

**Minimum consumer Kotlin version:** {{minimum_kotlin}}. See [Minimum Kotlin version](https://github.com/{{repo}}/blob/v{{version}}/README.md#minimum-kotlin-version).

### Published coordinates

| Coordinate | Targets / Native artifacts |
| --- | --- |
| `com.donfuldauer:kggml-bom` | BOM (`pom`) aligning every library coordinate below |
| `com.donfuldauer:kggml-core-api` | Pure Kotlin: Android, JVM, `iosArm64`, `iosSimulatorArm64`, `macosArm64` |
| `com.donfuldauer:kggml-runtime` | Shared `ggml` runtime (CPU everywhere, Metal on Apple). Android AAR (`arm64-v8a` with run-time selected CPU variants, `x86_64`), JVM jar (`linux-x86_64`, `linux-aarch64`, `windows-x86_64`, `windows-aarch64`, `macos-aarch64`), iOS & `macosArm64` klibs with the static libraries |
| `com.donfuldauer:kggml-runtime-vulkan` | Optional Vulkan GPU add-on: Android AAR (`arm64-v8a`, `x86_64`), JVM jar (`linux-x86_64`, `windows-x86_64`); no-op on other platforms |
| `com.donfuldauer:kggml-runtime-opencl` | Optional OpenCL GPU add-on: Android AAR (`arm64-v8a`, `x86_64`); no-op on other platforms |
| `com.donfuldauer:kggml-whisper` | `WhisperEngine` (one-shot + live streaming with native resampler & VAD, Core ML encoder on iOS and macOS Kotlin/Native, iOS CPU-only background safety) |
| `com.donfuldauer:kggml-llama` | `LlamaEngine` (streaming generation, GBNF / JSON Schema grammars, KV-cache sessions, embeddings) |
| `com.donfuldauer:kggml-llama-multimodal` | Optional, experimental add-on: `libmtmd` for in-memory image input to vision-language models (`LlamaMultimodal.install()`) |
| `com.donfuldauer:kggml-llama-agent` | Optional, experimental add-on: llama.cpp's chat parser, separating a reasoning model's chain of thought from its answer (`LlamaAgent.install()`) |
| `com.donfuldauer:kggml-diffusion` | `DiffusionEngine` (SD 1.x / 2.x / XL / Flux / SD 3.5 image generation with step progress and cancellation) |
| `com.donfuldauer:kggml-diffusion-tokenizer-t5` | Optional, experimental: the T5 tokenizer vocabulary of SD3 / 3.5, FLUX.1, Chroma and Anima (`T5Tokenizer.install()`; SD 1.x / 2.x / XL need no tokenizer add-on) |
| `com.donfuldauer:kggml-diffusion-tokenizer-umt5` | Optional, experimental: the UMT5 tokenizer vocabulary of Wan 2.1 / 2.2 (`Umt5Tokenizer.install()`) |
| `com.donfuldauer:kggml-diffusion-tokenizer-qwen` | Optional, experimental: the Qwen2 tokenizer vocabulary of Qwen-Image, Z-Image, Ovis-Image, FLUX.2 klein, HiDream-O1 and Anima (`QwenTokenizer.install()`) |
| `com.donfuldauer:kggml-diffusion-tokenizer-mistral` | Optional, experimental: the Mistral tokenizer vocabulary of FLUX.2 and ERNIE-Image (`MistralTokenizer.install()`) |
| `com.donfuldauer:kggml-upscaler` | Experimental: `ImageUpscaler` (ESRGAN / Real-ESRGAN 2x / 4x upscaling with stable-diffusion.cpp's upscaler, tile progress and cancellation) |
| `com.donfuldauer:kggml-transcribe` | Experimental: `TranscribeEngine` (transcribe.cpp Moonshine streaming speech-to-text: committed and partial text as audio arrives, per-turn streams with the energy VAD; a `SpeechToTextEngine`) |
| `com.donfuldauer:kggml-transcribe-fastconformer` | Optional, experimental add-on: transcribe.cpp's FastConformer family for `TranscribeEngine`, running NVIDIA's Nemotron 3.5 ASR streaming and Parakeet TDT v3 models (`FastConformer.install()`) |
| `com.donfuldauer:kggml-model-manager` | Pure Kotlin: resumable HTTP Range downloads, SHA-256 verification, GGUF/Whisper header RAM estimator, memory-pressure cache eviction |
| `com.donfuldauer:kggml-audio` | Pure Kotlin, experimental: microphone capture (`AudioRecord`, `AVAudioEngine`, `javax.sound.sampled`) as a `Flow<FloatArray>` for `WhisperEngine.transcribeStream` |

<!-- if:highlights -->
## Highlights

{{highlights}}
<!-- end:highlights -->

<!-- if:security -->
## Security

Vulnerabilities fixed in this release:

{{security}}
<!-- end:security -->

<!-- if:upgrading -->
## {{upgrading_title}}

{{upgrading}}
<!-- end:upgrading -->

## iOS & macOS

Nothing to download: the iOS (`iosArm64`, `iosSimulatorArm64`) and `macosArm64` klibs on Maven Central carry their static native libraries, so the Kotlin/Native link of your shared module's framework or test executable pulls them in. Your app's binary must hold no other copy of ggml, `whisper.cpp`, `llama.cpp` or `stable-diffusion.cpp`; see the [README](https://github.com/{{repo}}/blob/v{{version}}/README.md).

A CycloneDX SBOM of every module is attached to this release (`*.cdx.json`).

## Pinned upstream libraries

{{pins}}

Kggml patches copies of a few upstream files at configure time; the submodules themselves are unmodified. See [`NOTICE`](https://github.com/{{repo}}/blob/v{{version}}/NOTICE) for every patch, the complete attribution and the licenses.

<!-- if:internal -->
## Quality & tooling

{{internal}}
<!-- end:internal -->

<!-- if:known_limitations -->
## Known limitations in `{{version}}`

{{known_limitations}}
<!-- end:known_limitations -->

**Changelog:** [`CHANGELOG.md`](https://github.com/{{repo}}/blob/v{{version}}/CHANGELOG.md)<!-- if:previous --> · **All commits:** https://github.com/{{repo}}/compare/v{{previous}}...v{{version}}<!-- end:previous -->
