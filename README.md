<h1>
  <a name="kggml"></a>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/kggml-logo-dark.svg">
    <img alt="Kggml" src="docs/assets/logo/kggml-logo-light.svg" width="300">
  </picture>
</h1>

[![Maven Central](https://img.shields.io/maven-central/v/com.donfuldauer/kggml-bom)](https://central.sonatype.com/artifact/com.donfuldauer/kggml-bom)
[![CI](https://github.com/donfuldauer/kggml/actions/workflows/ci.yml/badge.svg?branch=main&event=schedule)](https://github.com/donfuldauer/kggml/actions/workflows/ci.yml?query=event%3Aschedule+branch%3Amain)
[![License: MIT](https://img.shields.io/github/license/donfuldauer/kggml)](LICENSE)
[![Kotlin](https://img.shields.io/badge/Kotlin-2.5.0-7F52FF?logo=kotlin&logoColor=white)](https://kotlinlang.org/docs/multiplatform.html)
![Platforms](https://img.shields.io/badge/platforms-Android%20%7C%20iOS%20%7C%20JVM%20desktop%20%7C%20macOS-blue)
![Android API](https://img.shields.io/badge/API-26%2B-brightgreen?logo=android)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/donfuldauer/kggml/badge)](https://scorecard.dev/viewer/?uri=github.com/donfuldauer/kggml)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/17485/badge)](https://www.bestpractices.dev/projects/17485)

Kggml is a Kotlin Multiplatform SDK for running AI models locally on **Android**, **iOS**, **macOS** and **JVM
desktop** (Linux, Windows, macOS). It wraps three C/C++ inference libraries from the
[ggml](https://github.com/ggml-org/ggml) ecosystem behind one Kotlin API:

| Task | Upstream library | Kggml module |
| --- | --- | --- |
| Speech-to-text, one-shot and live streaming | [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | `kggml-whisper` |
| Text generation, structured output, embeddings, image, audio and video understanding | [llama.cpp](https://github.com/ggml-org/llama.cpp) (with `libmtmd` for images, audio and video) | `kggml-llama` (+ `kggml-llama-multimodal` for images, audio and video) |
| Text-to-speech | [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `libmtmd` (Kokoro, Pocket TTS) | `kggml-llama` + `kggml-llama-multimodal` |
| Text-to-image generation | [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) | `kggml-diffusion` (+ a `kggml-diffusion-tokenizer-*` add-on for DiT models) |
| Image upscaling (ESRGAN) | [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s upscaler | `kggml-upscaler` |
| Streaming speech-to-text with Moonshine | [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) | `kggml-transcribe` |
| Speech-to-text with NVIDIA Nemotron 3.5 ASR streaming and Parakeet TDT v3 | [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)'s FastConformer family | `kggml-transcribe` + `kggml-transcribe-fastconformer` |

Models run on the device's CPU or GPU (Metal, Vulkan, OpenCL) and, for Whisper on iOS, the Neural Engine through
Core ML. Model files are not bundled: your app downloads them (the optional `kggml-model-manager` module does
this) or ships them itself.

The API reference (KDoc of every module, rendered with Dokka) is published with each release at
<https://donfuldauer.github.io/kggml/>, with a version dropdown for earlier releases; build it locally with
`./gradlew dokkaGenerate` (`build/dokka/html`). What changed in each release, and what to change when upgrading, is in
[`CHANGELOG.md`](CHANGELOG.md); current known limitations are listed in
[`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md).

> **Status: pre-1.0.** The API may still change between minor versions, as described in
> [Versioning and API stability](#versioning-and-api-stability). What has to happen before a stable 1.0.0 is tracked
> in issue #104.

## Contents

- [Project structure](#project-structure)
- [Platform support](#platform-support)
- [Installation](#installation)
- [Versioning and API stability](#versioning-and-api-stability)
- [Usage](#usage): [Whisper](#speech-to-text-kggml-whisper), [Llama](#text-generation-kggml-llama),
  [Diffusion](#image-generation-kggml-diffusion), [Upscaler](#image-upscaling-kggml-upscaler), [Model manager](#downloads-and-memory-kggml-model-manager),
  [Android assets / SAF](#loading-models-from-android-assets--saf),
  [Microphone](#microphone-capture-kggml-audio), [Moonshine](#streaming-speech-to-text-kggml-transcribe)
- [Compute backends](#compute-backends)
- [Native libraries](#native-libraries)
- [macOS (Kotlin/Native)](#macos-kotlinnative)
- [iOS background audio](#ios-background-audio)
- [Memory and quantization](#memory-and-quantization)
- [Threading, cancellation and errors](#threading-cancellation-and-errors)
- [Samples](#samples)
- [Building from source](#building-from-source)
- [Contributing, security and license](#contributing-security-and-license)

## Project structure

Kggml is split into small Gradle modules so an app includes only the native code it uses.

```mermaid
flowchart TD
    app["your app"] --> W & T & L & LM & LA & D & DT & UP & MM & AU

    W["kggml-whisper<br/>whisper.cpp"]
    T["kggml-transcribe<br/>transcribe.cpp: Moonshine streaming<br/>optional"]
    L["kggml-llama<br/>llama.cpp"]
    LM["kggml-llama-multimodal<br/>libmtmd: image, audio and video input, speech<br/>optional add-on"]
    LA["kggml-llama-agent<br/>chat parser: reasoning, tool calls<br/>optional add-on"]
    D["kggml-diffusion<br/>stable-diffusion.cpp"]
    DT["kggml-diffusion-tokenizer-*<br/>T5 / UMT5 / Qwen2 / Mistral<br/>optional add-ons"]
    UP["kggml-upscaler<br/>ESRGAN, optional"]
    MM["kggml-model-manager<br/>pure Kotlin, optional"]
    AU["kggml-audio<br/>microphone capture<br/>pure Kotlin, optional"]

    R["kggml-runtime<br/>the one shared copy of ggml<br/>CPU everywhere, Metal on Apple platforms"]
    VK["kggml-runtime-vulkan"]
    CL["kggml-runtime-opencl"]
    API["kggml-core-api<br/>pure Kotlin API types"]

    W & T & L & D & UP --> R
    LM -.->|"LlamaMultimodal.install()"| L
    LA -.->|"LlamaAgent.install()"| L
    DT -.->|"T5Tokenizer.install() ..."| D
    VK & CL -.->|"optional GPU add-ons,<br/>registered at load"| R
    R --> API
    MM & AU --> API
```

| Module | What it contains |
| --- | --- |
| `kggml-core-api` | The types every module shares: `InferenceEngine`, `BackendConfig`, `ComputeBackend`, event types, the `InferenceException` hierarchy and memory-pressure observers. Pure Kotlin. |
| `kggml-runtime` | The shared ggml native runtime (CPU backends, plus Metal on iOS and macOS), its loaders for each platform, and `KggmlRuntime` for querying versions, available backends and CPU threads. |
| `kggml-runtime-vulkan` | Optional GPU add-on: ggml's Vulkan backend for Android and desktop Linux and Windows x86_64. The runtime finds and registers it at load; no code is needed. |
| `kggml-runtime-opencl` | Optional Android GPU add-on: ggml's OpenCL backend (kernels tuned for Qualcomm Adreno), used through the device vendor's `libOpenCL.so`. |
| `kggml-whisper` | `WhisperEngine`: whisper.cpp transcription, live streaming with voice activity detection, Core ML encoder support. |
| `kggml-llama` | `LlamaEngine`: llama.cpp generation, sampling controls, grammars and JSON Schema output, KV-cache sessions, embeddings, reranking, vision- and audio-language models (with `kggml-llama-multimodal`). |
| `kggml-llama-multimodal` | Optional, experimental add-on: libmtmd, the image, video and audio input of vision- and audio-language models, and text-to-speech (`SpeechSynthesizer`, from 0.7.0 on). Add it and call `LlamaMultimodal.install()` once (from 0.6.0 on; earlier releases had it in `kggml-llama`). |
| `kggml-llama-agent` | Optional, experimental add-on: llama.cpp's chat parser, which separates a reasoning model's chain of thought from its answer and parses tool calls (`LlamaEngine.chatEvents`). Add it and call `LlamaAgent.install()` once (from 0.6.0 on). |
| `kggml-diffusion` | `DiffusionEngine`: stable-diffusion.cpp image generation with progress and cancellation. Built-in: the CLIP vocabulary of SD 1.x / 2.x / XL. |
| `kggml-diffusion-tokenizer-t5`, `-umt5`, `-qwen`, `-mistral` | Optional, experimental add-ons: the tokenizer vocabularies of the DiT model families (T5: SD3 / 3.5, FLUX.1, Chroma; UMT5: Wan; Qwen2: Qwen-Image, Z-Image, FLUX.2 klein; Mistral: FLUX.2). Add the ones your models need and call their `install()` once (from 0.6.0 on; earlier releases had them in `kggml-diffusion`). |
| `kggml-transcribe` | Optional, experimental. `TranscribeEngine`: transcribe.cpp streaming speech-to-text with Moonshine models (MIT, English), committed and partial text as the audio arrives, the same `SpeechToTextEngine` API as `WhisperEngine` (from 0.6.0 on). |
| `kggml-transcribe-fastconformer` | Optional, experimental add-on: transcribe.cpp's FastConformer family for `TranscribeEngine`, which runs NVIDIA's Nemotron 3.5 ASR streaming (OpenMDW-1.1, cache-aware streaming with a choice of chunk sizes) and Parakeet TDT v3 (CC-BY-4.0: apps must credit it) models. Add it and call `FastConformer.install()` once (from 0.6.0 on); [models and licenses](kggml-transcribe-fastconformer/README.md#models). |
| `kggml-upscaler` | Optional, experimental. `ImageUpscaler`: ESRGAN / Real-ESRGAN 2x / 4x image upscaling with stable-diffusion.cpp's upscaler, tile progress and cancellation; no diffusion model needed. |
| `kggml-model-manager` | Optional. Resumable, SHA-256-checked downloads, model header inspection, peak-RAM estimates, disk and memory caches. Pure Kotlin. |
| `kggml-audio` | Optional, experimental. `MicrophoneCapture`: the platform microphone (`AudioRecord`, `AVAudioEngine`, `javax.sound.sampled`) as a `Flow<FloatArray>` for `WhisperEngine.transcribeStream`. Pure Kotlin. |
| `kggml-bom` | Bill of materials that aligns the versions of all the modules above. |

How the pieces fit together:

- **One copy of ggml.** Each engine module contains only its upstream library and a thin C wrapper, linked
  dynamically against `kggml-runtime`. An app that uses only `kggml-whisper` contains no llama.cpp or
  stable-diffusion.cpp code, and an app that uses all three engines loads ggml once. CI checks the linkage with
  `readelf` / `nm` / `otool`.
- **Native bridges.** Android and the JVM call native code through JNI; iOS and macOS use Kotlin/Native cinterop.
  Every native entry point catches C++ exceptions and returns an error code that Kotlin turns into an
  `InferenceException`.
- **Pinned upstreams.** ggml, whisper.cpp, llama.cpp, stable-diffusion.cpp and transcribe.cpp are git submodules
  under each module's `native/third_party/`, pinned to the commits listed in [`NOTICE`](NOTICE). CI checks that each
  submodule matches its pin.

The rest of the repository:

| Path | Contents |
| --- | --- |
| `kggml-*/native/` | CMake projects, presets and build scripts for each module's native code, with CTest suites |
| `samples/` | The [showcase app](samples/kggml-showcase/README.md) and the [Whisper-only sample](samples/whisper-only-minimal/README.md) |
| `integration-tests/` | Tests that load several engines into one process against the single shared runtime (not published) |
| `docs-snippets/` | Compiles every Kotlin snippet in this README through the BOM, the way an app would (not published) |
| `build-logic/` | Gradle convention plugins (Kotlin Multiplatform setup, publishing, signing) |
| `scripts/` | Local and CI scripts: builds, linkage and license audits, release staging |
| `docs/` | [Releasing](docs/RELEASING.md), [manual verification](docs/MANUAL_VERIFICATION.md) and design notes |

## Platform support

| Platform | Kotlin targets | Native ABIs | Compute backends |
| --- | --- | --- | --- |
| Android 8.0+ (API 26) | `androidTarget` | `arm64-v8a`, `x86_64` | CPU (ARM NEON). GPU on Android 9+ with the optional add-ons: Vulkan (`kggml-runtime-vulkan`, any Vulkan 1.1 driver) and OpenCL (`kggml-runtime-opencl`, devices whose vendor ships OpenCL, e.g. Adreno). |
| iOS | `iosArm64`, `iosSimulatorArm64` | device and Apple-silicon simulator | CPU (Accelerate / NEON), Metal, Core ML (Whisper encoder) |
| macOS 13.3+ (Kotlin/Native) | `macosArm64` (every module from 0.6.0 on) | Apple silicon | CPU (Accelerate / NEON), Metal, Core ML (Whisper encoder). See [macOS (Kotlin/Native)](#macos-kotlinnative). |
| JVM desktop (JDK 17+) | `jvm` | macOS arm64, Linux x86_64 and arm64 (glibc 2.35+ with GCC 12's libstdc++ or newer: Ubuntu 22.04, Debian 12, Fedora 36 or later), Windows x86_64 and arm64 | CPU everywhere (arm64 builds need ARMv8.2 with dotprod: Raspberry Pi 5, Graviton 2+, Snapdragon X; not Raspberry Pi 4). Metal on macOS. Vulkan on Linux and Windows x86_64 with the optional `kggml-runtime-vulkan` add-on. |

What each engine can use:

| Engine | CPU | Metal | Vulkan | OpenCL | Core ML |
| --- | --- | --- | --- | --- | --- |
| `kggml-whisper` | yes | yes | yes | yes | Encoder only, with a `<model>-encoder.mlmodelc` next to the model |
| `kggml-llama` | yes | yes | yes | yes | No (falls back to Metal, then CPU) |
| `kggml-diffusion` | yes | yes | yes | yes | No (falls back to Metal, then CPU) |
| `kggml-upscaler` | yes | yes | yes | yes | No (falls back to Metal, then CPU) |

## Installation

Kggml is published under the `com.donfuldauer` group. Import the BOM once, then add only the modules you need,
without versions. In a Kotlin Multiplatform module:

<!-- snippet: gradle-dependencies -->
```kotlin
sourceSets {
    commonMain.dependencies {
        // One version for every Kggml module.
        implementation(project.dependencies.platform("com.donfuldauer:kggml-bom:0.6.0"))

        // Pick only the engines you ship; unused engines add no native code to your app.
        implementation("com.donfuldauer:kggml-whisper") // speech-to-text
        implementation("com.donfuldauer:kggml-transcribe") // optional: Moonshine streaming speech-to-text (from 0.6.0 on)
        implementation("com.donfuldauer:kggml-llama") // text generation, embeddings
        implementation("com.donfuldauer:kggml-llama-multimodal") // optional: image, audio, video input (from 0.6.0 on)
        implementation("com.donfuldauer:kggml-llama-agent") // optional: reasoning separated from the answer, tool calls (from 0.6.0 on)
        implementation("com.donfuldauer:kggml-diffusion") // text-to-image
        implementation("com.donfuldauer:kggml-diffusion-tokenizer-t5") // optional: SD3 / FLUX.1 vocabulary (from 0.6.0 on)
        implementation("com.donfuldauer:kggml-upscaler") // optional: ESRGAN image upscaling (from 0.6.0 on)
        implementation("com.donfuldauer:kggml-model-manager") // optional: downloads, RAM estimates
        implementation("com.donfuldauer:kggml-audio") // optional: microphone capture (from 0.6.0 on)
        implementation("com.donfuldauer:kggml-runtime-vulkan") // optional: GPU via Vulkan (Android, desktop Linux)
        implementation("com.donfuldauer:kggml-runtime-opencl") // optional: Android GPU (OpenCL, Adreno)
    }
}
```

The same coordinates work in an Android-only or JVM-only module (`dependencies { implementation(platform(...)) }`);
Gradle picks the right platform variant. Every engine depends on `kggml-core-api` and `kggml-runtime`, so you never
declare those yourself. On iOS and macOS the klibs carry the native code too (from 0.6.0 on), so there is nothing else
to set up; see [Native libraries](#native-libraries).

### Minimum Kotlin version

Kggml is built with Kotlin 2.5.0 (the Kotlin badge above). The Kotlin version of the project that consumes it must
be at least:

| Your targets | Minimum Kotlin | Why |
| --- | --- | --- |
| Android, JVM | 2.4.0 | The Kotlin/JVM compiler reads class metadata up to one minor version newer than its own. |
| iOS, macOS (Kotlin/Native) | 2.5.0 | Kotlin/Native reads only klibs whose ABI version is not newer than its own; older compilers fail with `KLIB loader: Incompatible ABI version 2.5.0`. |

A Kotlin Multiplatform project with iOS or macOS targets therefore needs the Kotlin/Native minimum. Kotlin 2.5 can
write klibs in the previous (2.4) ABI only through an experimental compiler mode it marks unsafe for production
([KT-76131](https://youtrack.jetbrains.com/issue/KT-76131)), which a published library does not use. Both minimums
follow the Kotlin version Kggml is built with: a build with Kotlin 2.4.x needed one minor version less on each row.

## Versioning and API stability

Kggml follows [semantic versioning](https://semver.org/), with these rules for its API:

- **Before 1.0**, a minor release (`0.x.0`) may contain breaking changes. Each one is listed in the
  [CHANGELOG](CHANGELOG.md) with upgrade steps. A patch release (`0.x.y`) never breaks source or binary
  compatibility.
- **Experimental API** is marked `@ExperimentalKggmlApi`: using it is a compiler warning until you opt in with
  `@OptIn(ExperimentalKggmlApi::class)`. It may change or disappear in any minor release, before and after 1.0, with a
  CHANGELOG entry but no deprecation cycle; never in a patch release. Today that covers the GPU add-ons
  (`ComputeBackend.GPU_VULKAN`, `GPU_OPENCL`, `KggmlRuntimeVulkan`, `KggmlRuntimeOpenCL`), vision input
  (`LlamaImage` and what uses it), `LlamaEngine.saveSession()` / `restoreSession()`, `DiffusionModelFiles`, the
  Hugging Face resolver (`HuggingFaceResolver` and its types), and the diagnostics `backendFallbackReason` and
  `KggmlRuntime.unavailableReason`. The compiler checks reads of an experimental constructor property, not the argument:
  `LlamaEngineOptions(projectorPath = path)` uses experimental API without a warning, so the warnings do not flag every
  experimental use.
- **Internal API** is marked `@InternalKggmlApi` (a compiler error) and is not public, whatever its visibility.
- **Upstream updates** (ggml, whisper.cpp, llama.cpp, stable-diffusion.cpp) that change the supported model formats,
  the outputs or the performance ship only in minor releases and are listed in the CHANGELOG. Patch releases take
  upstream fixes only.
- **Diagnostic strings** (exception messages, `backendFallbackReason`, `unavailableReason`, log lines) are not API:
  do not parse them.
- **Java callers** are not checked for opt-in: `javac` ignores the markers, which only Kotlin sees.

## Usage

Engines are created by suspend factory functions that load the model on the engine's own thread. Always `close()`
an engine (or use `use { }`) to free its native memory. `close()` frees it on the engine's thread and returns without
waiting; call the suspending `closeAndAwait()` instead when the memory must be free when the call returns (before
loading another large model, or measuring memory).

### Speech-to-text (`kggml-whisper`)

Use whisper.cpp `ggml` models (`ggml-base.en.bin`, `ggml-small-q5_1.bin`, ...). One-shot transcription:

<!-- snippet: whisper-transcribe -->
```kotlin
// `pcm`: mono float samples in [-1, 1]. Any rate / channel count works; 16 kHz mono is passed zero-copy.
WhisperEngine(modelPath, BackendConfig.DEFAULT).use { engine ->
    val result = engine.transcribe(pcm, sampleRate = 16_000, options = TranscriptionOptions(language = "en"))
    println("${result.text} (${result.audioDurationMs} ms on ${result.backend})")
    result.segments.forEach { println("[${it.startMs}–${it.endMs} ms] ${it.text}") }
}
```

Live transcription from a microphone. Kggml downmixes and resamples to 16 kHz in native code. An energy-based voice
activity detector splits the audio into speech turns, so silence is never decoded. While a turn is in progress you
get `PartialHypothesis` events that may still change; when it ends you get `CommittedSegment`s that will not. If the
decoder falls behind, the input flow is suspended rather than dropping audio.

<!-- snippet: whisper-stream -->
```kotlin
// `microphone`: 16-bit PCM chunks straight from the platform recorder (AudioRecord, AVAudioEngine, javax.sound).
engine.transcribeStream(microphone, sampleRate = 48_000, channels = 1, options = StreamingOptions.DEFAULT)
    .collect { event ->
        when (event) {
            is TranscriptionEvent.PartialHypothesis -> showDraft(event.text) // may still change
            is TranscriptionEvent.CommittedSegment -> appendLine(event.text) // final
            is TranscriptionEvent.Completed -> println("${event.segmentCount} segments")
            is TranscriptionEvent.Error -> throw event.exception
            else -> Unit // TranscriptionEvent.Progress: offline transcriptions only
        }
    }
```

`TranscriptionOptions` sets the language (`"auto"` to detect), translation to English (multilingual models only, see
[Choosing a Whisper model](#choosing-a-whisper-model)), an initial prompt and the sampling temperature. `StreamingOptions` tunes the voice activity detector (`VadConfig`), the partial-result interval
and the buffer size.

**Progress for long audio (experimental).** `transcribe` returns once the whole input is decoded, which can take
minutes for a podcast or a meeting on a phone. `transcribeEvents` decodes the same way and emits `Progress` (the share
decoded so far) and each `CommittedSegment` as soon as whisper.cpp finalizes it; its segments equal `transcribe`'s.
Cancelling the collection stops the native decode within one graph computation and keeps the segments already emitted.
`transcribe` with an `onEvent` callback reports the same events and still returns the full `TranscriptionResult`. Both are
extension functions in `com.donfuldauer.kggml.whisper` (import `transcribeEvents` / `transcribe`).

<!-- snippet: whisper-transcribe-events -->
```kotlin
// Progress reporting is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun transcribeLongFile(engine: WhisperEngine, podcast: FloatArray) {
    engine.transcribeEvents(podcast).collect { event ->
        when (event) {
            is TranscriptionEvent.Progress -> showProgress(event.percent) // 0..100, once per 30 s window
            is TranscriptionEvent.CommittedSegment -> appendLine(event.text) // final, as soon as it is decoded
            is TranscriptionEvent.Completed -> println("${event.segmentCount} segments")
            is TranscriptionEvent.Error -> throw event.exception
            is TranscriptionEvent.PartialHypothesis -> Unit // live streams only
        }
    }
    // Or keep the whole result (language, speech regions) and get the same events on the way:
    val result = engine.transcribe(podcast) { event ->
        if (event is TranscriptionEvent.Progress) showProgress(event.percent)
    }
    println("[${result.language}] ${result.text}")
}
```

**Decoding strategy (experimental).** By default Whisper decodes greedily: one decoder at temperature 0 and, when a
window fails the repetition (`entropyThreshold`) or confidence (`logProbThreshold`) test, sampled retries at higher
temperatures with the best of 5 decoders. `WhisperDecoding.BeamSearch(beamSize)` runs `beamSize` beams at temperature
0 instead, which often lowers the error rate on hard audio (accents, noise, rare words) at about `beamSize` times the
decoding time. `noSpeechThreshold`, `entropyThreshold`, `logProbThreshold`, `suppressBlank` and
`suppressNonSpeechTokens` expose whisper.cpp's fallback and suppression settings; their defaults are whisper.cpp's. Each
extra decoder also needs KV-cache memory (see [Memory and quantization](#memory-and-quantization)); a cache that cannot
be allocated throws `OutOfMemoryException` and the engine stays usable. Streaming partial hypotheses always decode
greedily with one decoder, for latency; committed segments use the configured strategy. These options are experimental
API and need `@OptIn(ExperimentalKggmlApi::class)`:

<!-- snippet: whisper-beam-search -->
```kotlin
// Decoding options are experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun transcribeHardAudio(engine: WhisperEngine, pcm: FloatArray): String {
    // 5 beams at temperature 0: slower than greedy, often fewer errors on accents, noise and rare words.
    val options = TranscriptionOptions(language = "en", decoding = WhisperDecoding.BeamSearch(beamSize = 5))
    return engine.transcribe(pcm, options = options).text
}
```

#### Choosing a Whisper model

Any whisper.cpp `ggml` model file loads: OpenAI's Whisper models and the distil-whisper models, all MIT. They differ in
the languages they know and in whether they can translate (`TranscriptionOptions(translate = true)`, speech in any
language to English text):

| Model | Languages | Translation | File size F16 / Q5 | Peak RAM F16 / Q5 | Download |
| --- | --- | --- | --- | --- | --- |
| `tiny` / `base` / `small` | 99 | yes | 78 / 148 / 488 MB; 32 / 60 / 190 MB (Q5_1) | 0.3 / 0.4 / 0.9 GB; small (Q5_1) 0.5 GB | [`ggerganov/whisper.cpp`](https://huggingface.co/ggerganov/whisper.cpp) |
| `medium` / `large-v3` | 99 / 100 | yes | 1.5 / 3.1 GB; 0.54 / 1.1 GB (Q5_0) | 2.1 / 3.9 GB; 1.0 / 1.8 GB | as above |
| `tiny.en` … `medium.en` | English | no: throws `InvalidInputException` | as the multilingual model of the same size | as the multilingual model | as above |
| `large-v3-turbo` | 100 | poor: trained without translation data | 1.6 GB; 0.57 GB (Q5_0) | 1.8 GB; 0.75 GB | as above |
| `distil-large-v3` / `distil-large-v3.5` | English (reports 100, see below) | no: trained on English only | 1.5 GB; 0.54 GB (Q5_0, convert it yourself) | 1.6 GB; 0.7 GB | [`distil-whisper/distil-large-v3-ggml`](https://huggingface.co/distil-whisper/distil-large-v3-ggml), [`distil-whisper/distil-large-v3.5-ggml`](https://huggingface.co/distil-whisper/distil-large-v3.5-ggml) |

The peak RAM of `large-v3-turbo` and the distil models was measured with the `:benchmarks` harness (`jfk.wav`,
greedy, CPU, Linux x86_64), the other figures come from whisper.cpp's memory table. For English, `distil-large-v3.5` is
reported about 1.5x faster than `large-v3-turbo`, with a slightly lower word error rate on short clips and about one
point higher on long-form audio ([model card](https://huggingface.co/distil-whisper/distil-large-v3.5)). Kggml runs it
with whisper.cpp's sequential long-form decoding, the algorithm the model card recommends.

- **English-only models** (`.en`) reject `translate = true` and any language but English with
  `InvalidInputException` when you call `transcribe` or `transcribeStream`, before any audio is processed (up to 0.4
  they silently returned English). `WhisperEngine.isMultilingual` tells you which kind you loaded.
- **Distilled models** have the multilingual vocabulary, so `isMultilingual` is `true` and `supportedLanguages`
  lists 100 languages, but they were trained on English only: pass `language = "en"`, and do not use them to detect
  a language or translate. The same goes for `large-v3-turbo` and translation: the file does not record how a model
  was trained, so Kggml cannot reject these calls; use `tiny` … `large-v3` for translation.
- **Quantizing.** distil-whisper publishes F16 files only. For phones, convert them with whisper.cpp's `quantize`
  tool (`whisper-quantize ggml-model.bin ggml-distil-large-v3.5-q5_0.bin q5_0`, built from whisper.cpp's
  `examples/quantize`); the result loads like any other Q5_0 model.

Manual check before a release (the test fixtures have random weights, so the automated tests only check that the
option reaches whisper.cpp and that English-only models reject it): download `ggml-base.bin` (multilingual) and a
short clip (5–15 s) of clear speech in German or Spanish. `transcribe` with `translate = true` must return an English
rendering of what is said, and without it a transcript in the spoken language; the same call on `ggml-base.en.bin`
must throw `InvalidInputException`.

#### Shorter encoder window for live dictation

Whisper's encoder processes a fixed 30 s window, so by default a 2 s utterance costs as much encoder work as 30 s of
audio. That fixed cost is most of a streaming turn's latency on phone CPUs. `WhisperEncoderWindow.FitAudio()` encodes a
window fitted to each call's audio instead (its length plus a 2 s margin, rounded up to 1.28 s steps; whisper.cpp's
`audio_ctx`): every speech turn and partial hypothesis of `transcribeStream`, and every `transcribe` of a short clip.
Input longer than 30 s, Core ML encoders and language detection always use the full window. Whisper was trained on
30 s windows, so a shorter window can cost some accuracy and, on some models, repeated or invented words at the end of
the audio ([Known limitations](docs/KNOWN_LIMITATIONS.md)): `Full` stays the default.
The encoder window is experimental API and needs `@OptIn(ExperimentalKggmlApi::class)`:

<!-- snippet: whisper-encoder-window -->
```kotlin
// The encoder window is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
fun liveDictation(engine: WhisperEngine, microphone: Flow<ShortArray>): Flow<TranscriptionEvent> {
    // Each speech turn and each partial hypothesis encodes only its own audio (+ 2 s margin), not 30 s.
    val transcription = TranscriptionOptions(language = "en", encoderWindow = WhisperEncoderWindow.FitAudio())
    val options = StreamingOptions(transcription = transcription)
    return engine.transcribeStream(microphone, sampleRate = 48_000, channels = 1, options = options)
}
```

Measured with the `:benchmarks` suite (`whisper-*-stream` and `whisper-*-stream-fit-audio` scenarios: the 11 s
`jfk.wav` streamed in 20 ms chunks, greedy decoding, Linux x86_64 CPU, 4 threads; median of the suite's repetitions):

| Model | `Full` | `FitAudio()` | Speed-up | Word error rate (`Full` / `FitAudio()`) |
| --- | ---: | ---: | ---: | --- |
| base.en q8_0 | 2,708 ms | 607 ms | 4.5× | 0.00 / 0.00 |
| tiny.en q8_0 | 1,127 ms | 1,097 ms | 1.0× | 0.09 / 8.1 (repeated words) |

Measure on your own models and devices before turning it on; tiny.en is not a good fit for it.

#### Language detection

`detectLanguage` finds out which language is spoken without transcribing: one encoder pass and one decoder step over
the first 30 s, much cheaper than a transcription. Use it to pick a model, a UI locale or a translation target first.
It returns every language the model supports, most likely first. Language detection is experimental API
([Versioning and API stability](#versioning-and-api-stability)).

<!-- snippet: whisper-detect-language -->
```kotlin
// Language detection is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun transcribeInItsLanguage(audio: FloatArray) {
    // A multilingual model, e.g. ggml-base.bin (not .en).
    WhisperEngine(modelPath).use { engine ->
        val detected = engine.detectLanguage(audio) // first 30 s: one encoder pass and one decoder step
        detected.probabilities.take(3).forEach { println("${it.name}: ${it.probability}") }
        val result = engine.transcribe(audio, options = TranscriptionOptions(language = detected.language))
        println("[${result.language}] ${result.text}")
    }
}
```

A transcription with `language = "auto"` (or `null`, on a multilingual model) reports the language it detected in
`TranscriptionResult.language`, with its probability in `languageProbability`. In a stream with `"auto"`, every
finished turn detects its own language. `WhisperEngine.supportedLanguages` lists the model's languages: 99 for
multilingual models before large-v3, 100 for large-v3 and turbo, only `"en"` for English-only (`.en`) models. A
language is checked against the loaded model when you call `transcribe` or `transcribeStream`, before any audio is
processed: an unknown language, one the model has no token for (`"yue"` before large-v3), and any language but English
on an English-only model throw `InvalidInputException`. Codes and whisper's English names are accepted in any case
(`"de"`, `"German"`). Up to 0.3 an English-only model silently transcribed such calls as English.

Manual check before a release (the test fixture has random weights, so the automated tests only check invariants):
download `ggml-base.bin` (multilingual) and take a short clip (5–15 s, any sample rate) of clear speech in each of
English, German, Japanese and Spanish. `detectLanguage` must name each clip's language first (`"en"`, `"de"`, `"ja"`,
`"es"`) with a probability above 0.5, and `transcribe` with `language = "auto"` must report the same `language`.
The showcase's Whisper Studio shows both with its "Detect language" button and the transcript header.

**Word timestamps (experimental).** `TranscriptionOptions(timestamps = TimestampOptions())` fills each segment's
`words` with their start and end times and a confidence (the mean probability of the word's tokens), for caption
highlighting, karaoke-style playback or search in audio; `TimestampOptions(tokens = true)` also fills `tokens`, the
segment's text tokens with their times and (log) probabilities. A stream with these options carries the words on
every `CommittedSegment`, in milliseconds from the start of the stream; partial hypotheses stay without timestamps.
Without `timestamps` (the default) Whisper decodes exactly as before, at no extra cost. Words follow the spaces of
the text; in languages written without spaces (Chinese, Japanese, Thai, ...) every token is a word (tokens that only
together form a character count as one), and punctuation joins the word it belongs to.

By default token times come from whisper.cpp's timestamp-token heuristic. Loading the engine with
`WhisperEngineOptions(alignmentHeads = WhisperAlignmentHeads.AUTO)` times tokens with dynamic time warping over the
model's cross-attention alignment heads (DTW) instead, which is more accurate but needs flash attention off: about
2x slower on mobile CPUs. `AUTO` picks the heads of the model's family from its header (`large-v1` is treated as
`large-v2`, which has the same shape; any other model shape, such as a distilled model, uses the top half of its
decoder layers); a named preset that does not fit the model throws `InvalidInputException`, and an explicit
`BackendConfig(useFlashAttention = true)` together with DTW throws `IllegalArgumentException`.

<!-- snippet: whisper-word-timestamps -->
```kotlin
// Word timestamps are experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun printWords(engine: WhisperEngine, pcm: FloatArray) {
    val result = engine.transcribe(pcm, options = TranscriptionOptions(timestamps = TimestampOptions()))
    for (segment in result.segments) {
        for (word in segment.words) {
            println("[${word.startMs}–${word.endMs} ms] ${word.text} (p = ${word.probability})")
        }
    }
}
```

#### Manual check: word timestamps

Run before a release on a desktop (JVM) or an Apple-silicon Mac; the random-weight test model can only check invariants:

1. Download `ggml-base.en.bin` and take `jfk.wav` from whisper.cpp's `samples/` (16 kHz mono PCM, 11 s).
2. Transcribe it with `TranscriptionOptions(timestamps = TimestampOptions())`, once on an engine with default
   options and once with `WhisperEngineOptions(alignmentHeads = WhisperAlignmentHeads.AUTO)`, printing every word
   with its start and end (the `whisper-word-timestamps` snippet above).
3. Play `jfk.wav` while following the printed times (or open it in an audio editor such as Audacity and compare the
   word starts with the waveform): each word, in particular "ask", "not", "country" and "you", must start within about
   200 ms of the printed start in both runs, and the DTW run must not be worse than the heuristic one. Words follow the
   text ("fellow Americans," keeps its comma), and no word has an empty text.

#### Voice activity detection (Silero)

Whisper decodes silence and noise too, and on them it tends to invent text ("Thank you.", repeated phrases). With a
[Silero VAD](https://github.com/snakers4/silero-vad) model, `transcribe` detects the speech first and decodes only that
(`TranscriptionOptions(vad = SileroVadOptions())`): long recordings with much silence get faster, and those
hallucinations mostly go away. Segment, word and token times still refer to the whole input, and
`TranscriptionResult.speechRegions` lists what was decoded; input without speech gives no segments. `detectSpeech`
returns the speech regions without transcribing (for trimming, chapters or "skip silence" playback). In a stream,
`VadConfig(detector = VadDetector.Silero())` segments the speech turns with Silero instead of the energy gate, which
works far better in background noise (fans, traffic, music) where a fixed energy threshold either never ends a turn or
clips quiet speech. Kggml ships no VAD weights: download `ggml-silero-v6.2.0.bin` (whisper.cpp's format, ~0.9 MB) with
whisper.cpp's `models/download-vad-model.sh` or from [ggml-org/whisper-vad](https://huggingface.co/ggml-org/whisper-vad)
and pass its path as `WhisperEngineOptions.vadModelPath`; the model is MIT-licensed (Silero, by snakers4), and an app
that ships it carries that notice. The VAD always runs on the CPU, whatever the engine's backend, so it is safe in the
iOS background. Silero VAD is experimental API and needs `@OptIn(ExperimentalKggmlApi::class)`:

<!-- snippet: whisper-silero-vad -->
```kotlin
// Silero voice activity detection is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun transcribeSpeechOnly(audio: FloatArray, microphone: Flow<ShortArray>) {
    // ggml-silero-v6.2.0.bin: whisper.cpp's models/download-vad-model.sh, or huggingface.co/ggml-org/whisper-vad
    val options = WhisperEngineOptions(vadModelPath = "/models/ggml-silero-v6.2.0.bin")
    WhisperEngine(modelPath, options = options).use { engine ->
        // Offline: only the detected speech is decoded; every time still refers to the whole recording.
        val result = engine.transcribe(audio, options = TranscriptionOptions(vad = SileroVadOptions()))
        result.speechRegions?.forEach { println("speech ${it.startMs}–${it.endMs} ms") }
        println(result.text)
        // Live: Silero instead of the energy gate segments the speech turns, robust in background noise.
        val streaming = StreamingOptions(vad = VadConfig(detector = VadDetector.Silero()))
        engine.transcribeStream(microphone, sampleRate = 48_000, options = streaming).collect { println(it) }
    }
}
```

#### Manual check: Silero VAD

Run before a release on a desktop (JVM) or an Apple-silicon Mac (the synthetic test models only check the plumbing):

1. Download `ggml-base.en.bin` and `ggml-silero-v6.2.0.bin`, and record (or take) a 1–3 minute English clip with long
   pauses (10 s or more of silence or room noise between sentences).
2. Transcribe it with and without `TranscriptionOptions(vad = SileroVadOptions())` (the snippet above, or the
   showcase's Whisper Studio with its "Silero VAD" toggle). With the VAD, `speechRegions` must cover every sentence and
   none of the long pauses, every segment's times must fall on its sentence in the recording, the transcription must
   be faster, and invented text in the pauses ("Thank you.", repeated phrases) must be gone.
3. Stream the clip with a fan, music or traffic noise playing in the background (the showcase's live dictation with
   the toggle on and off): with `VadDetector.Silero()` every sentence must end its turn within about a second after
   it ends, while the default energy gate keeps a turn open through the noise (or clips quiet words) at the same
   volume.

#### Microphone capture (`kggml-audio`)

The optional `kggml-audio` module turns the device microphone into the `Flow<FloatArray>` that `transcribeStream`
takes, on Android, iOS, macOS and JVM desktops, so an app does not need its own `AudioRecord` / `AVAudioEngine` /
`TargetDataLine` code. Collecting `frames()` opens the microphone and cancelling releases it; `format()` says which
rate the device actually delivers. Audio is read on its own thread into a bounded buffer; with the default
`CaptureOverflow.FAIL` a full buffer ends the flow with `OVERFLOW` instead of dropping audio silently
(`DROP_OLDEST` drops the oldest chunk instead, for level meters). Failures are an `AudioCaptureException` with a `reason`, which
reaches your collector unchanged through `transcribeStream`. The app holds the microphone permission itself; the
library never requests it. Setup per platform (Android permission and foreground service, iOS `Info.plist` and
`AVAudioSession` modes, macOS consent): [`kggml-audio/README.md`](kggml-audio/README.md). The module is experimental
API and needs `@OptIn(ExperimentalKggmlApi::class)`:

<!-- snippet: audio-capture -->
```kotlin
// kggml-audio is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun dictate() {
    val mic = MicrophoneCapture(MicrophoneConfig(sampleRate = 16_000, chunkMs = 100))
    try {
        val format = mic.format() // what this device delivers: 16 kHz, or its fallback rate
        engine.transcribeStream(mic.frames(), sampleRate = format.sampleRate, channels = format.channels)
            .collect { event ->
                if (event is TranscriptionEvent.CommittedSegment) println(event.text)
            }
    } catch (e: AudioCaptureException) {
        println("Microphone stopped: ${e.reason}") // PERMISSION_DENIED, INTERRUPTED, DEVICE_LOST, …
    }
}
```

### Streaming speech-to-text (`kggml-transcribe`)

The optional `kggml-transcribe` module runs Moonshine streaming models (Useful Sensors, MIT, English) with
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) on the shared ggml (from 0.6.0 on). Unlike
Whisper's fixed 30 s windows, a streaming model decodes live audio as it arrives and commits text as soon as it is
stable, which suits dictation and captions. `TranscribeEngine` and `WhisperEngine.asSpeechToTextEngine()` both
implement `SpeechToTextEngine` of `kggml-core-api`, so the same code runs on either engine: `CommittedSegment` events
carry final text, `PartialHypothesis` events the part that may still change, and `SpeechStreamOptions.vad` splits the
audio into speech turns so silence is never decoded. Models such as
[moonshine-streaming-tiny-Q8_0.gguf](https://huggingface.co/handy-computer/moonshine-streaming-tiny-gguf) (50 MB) are
published by transcribe.cpp. Experimental; backends, models and limits:
[`kggml-transcribe/README.md`](kggml-transcribe/README.md).

<!-- snippet: transcribe-stream -->
```kotlin
// kggml-transcribe is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun dictate(engine: SpeechToTextEngine) {
    // The VAD splits the audio into speech turns; silence is never decoded.
    engine.transcribeStream(microphone, sampleRate = 16_000, options = SpeechStreamOptions(vad = SpeechVadConfig()))
        .collect { event ->
            when (event) {
                is TranscriptionEvent.CommittedSegment -> print(event.text) // final, never revised
                is TranscriptionEvent.PartialHypothesis -> println("… ${event.text}") // may still change
                is TranscriptionEvent.Error -> throw event.exception // the stream ends after it
                else -> Unit
            }
        }
}

@OptIn(ExperimentalKggmlApi::class)
suspend fun dictateWithMoonshine() =
    TranscribeEngine("/models/moonshine-streaming-tiny-Q8_0.gguf").use { moonshine -> dictate(moonshine) }
// The same dictate() runs on Whisper too: dictate(whisperEngine.asSpeechToTextEngine())
```

### Text generation (`kggml-llama`)

Use any llama.cpp GGUF model:

<!-- snippet: llama-generate -->
```kotlin
val engine = LlamaEngine(
    modelPath = modelPath, // any llama.cpp GGUF, e.g. a 1–3 B Q4_K_M instruct model
    backendConfig = BackendConfig(backend = ComputeBackend.AUTO, gpuLayers = BackendConfig.ALL_GPU_LAYERS),
    contextConfig = LlamaContextConfig(contextLength = 4096),
)
engine.generate("Write a haiku about the sea.", GenerationOptions(maxTokens = 64)).collect { event ->
    when (event) {
        is TokenEvent.Token -> print(event.text)
        is TokenEvent.Completed -> println("\n[${event.stopReason}]")
        is TokenEvent.Error -> throw event.exception
    }
}

// Structured output: decoding is constrained by a grammar generated from a JSON Schema.
val schema = """{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"""
val json = engine.generateText(
    "Which city is the Eiffel Tower in? Answer in JSON.",
    GenerationOptions(maxTokens = 32, grammar = LlamaGrammar.jsonSchema(schema)),
).text

val vector: FloatArray = engine.embed("on-device inference") // L2-normalized by default
engine.close()
```

To embed many texts, e.g. to index a document collection, pass them as one list: `embed(texts)` evaluates several per
batch, for a higher throughput than one call per text (how much depends on the backend and the texts' length:
[module README](kggml-llama/README.md#batched-embeddings)).

<!-- snippet: llama-embed-batch -->
```kotlin
// Batched embeddings are experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun index(passages: List<String>): List<FloatArray> = LlamaEngine(
    modelPath = modelPath, // an embedding GGUF; its own pooling is used unless embeddingPooling says otherwise
    // One batch holds up to 2048 tokens and 64 passages; a single passage may use all 2048.
    contextConfig = LlamaContextConfig(embeddingContextLength = 2048, embeddingMaxSequences = 64),
).use { engine -> engine.embed(passages) } // one L2-normalized vector per passage, in order
```

To put the best hits of such a search in order, score them with a cross-encoder reranker model, which reads the query and
each passage together ([module README](kggml-llama/README.md#reranking)):

<!-- snippet: llama-rerank -->
```kotlin
// Reranking is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun best(query: String, passages: List<String>): List<String> = LlamaEngine(
    modelPath = modelPath, // a reranker GGUF, e.g. bge-reranker-v2-m3
    // The query and one passage must fit in this many tokens together.
    contextConfig = LlamaContextConfig(embeddingContextLength = 2048),
).use { engine -> engine.rerank(query, passages, topN = 3).map { passages[it.index] } } // most relevant first
```

To generate several texts at once, open the engine with `LlamaContextConfig.maxSequences`: `generateBatch` answers
several prompts and `generateContinuations` gives several answers to one, all decoded together, which a GPU does in
roughly the time of one ([module README](kggml-llama/README.md#parallel-sequences)).

<!-- snippet: llama-generate-batch -->
```kotlin
// Parallel sequences are experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun drafts(question: String): List<String> = LlamaEngine(
    modelPath = modelPath,
    // Up to 4 sequences, which share the 8192 tokens of context.
    contextConfig = LlamaContextConfig(contextLength = 8192, maxSequences = 4),
).use { engine ->
    // Different prompts, streamed: each event names the prompt it belongs to.
    engine.generateBatch(listOf("Summarize: $question", "Translate to French: $question")).collect { (sequence, event) ->
        if (event is TokenEvent.Token) println("$sequence: ${event.text}")
    }
    // Several answers to one prompt, which is evaluated only once.
    engine.generateTextContinuations(question, count = 4).map { it.text }
}
```

For engines that work independently of each other on the same model, load it once as a `LlamaModel`: each engine has its
own session and settings and only adds its context to the memory
([module README](kggml-llama/README.md#sharing-a-model)).

<!-- snippet: llama-shared-model -->
```kotlin
// Sharing a model is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun answerAndTitle(question: String): Pair<String, String> = LlamaModel(modelPath).use { model ->
    model.newEngine(LlamaContextConfig(contextLength = 4096)).use { answers ->
        // Its own session, the same weights.
        model.newEngine(LlamaContextConfig(contextLength = 1024)).use { titles ->
            answers.generateText(question).text to titles.generateText("A title for: $question").text
        }
    }
}
```

`generate` passes the prompt to the model as given. To talk to an instruct model, use `chat` instead: it formats the
conversation with the chat template stored in the model's GGUF, stops at the end of the model's turn and reuses the KV
cache of the earlier turns (experimental: opt in with `@OptIn(ExperimentalKggmlApi::class)`, see
[Versioning and API stability](#versioning-and-api-stability)):

<!-- snippet: llama-chat -->
```kotlin
// The chat API is experimental (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun chat(photo: ByteArray) {
    LlamaMultimodal.install() // images need the kggml-llama-multimodal add-on, registered once per process
    LlamaEngine(
        modelPath = modelPath, // an instruct GGUF: its chat template formats the conversation
        options = LlamaEngineOptions(projectorPath = projectorPath), // its mmproj-*.gguf, only for the image turn
    ).use { engine ->
        // The app keeps the conversation and passes all of it on every turn.
        val messages = mutableListOf(
            ChatMessage.system("You are a concise assistant."),
            ChatMessage.user("Name three uses of a paperclip."),
        )
        val reply = StringBuilder()
        engine.chat(messages, GenerationOptions(maxTokens = 128)).collect { event ->
            when (event) {
                is TokenEvent.Token -> {
                    print(event.text)
                    reply.append(event.text)
                }
                is TokenEvent.Completed -> println() // at the model's end-of-turn token, which is not emitted
                is TokenEvent.Error -> throw event.exception
            }
        }

        // Follow-up turn: the engine reuses the KV cache's matching token prefix, so normally only the new turn is
        // evaluated (a template that re-renders earlier turns differently re-evaluates from the first mismatch).
        messages += ChatMessage.assistant(reply.toString())
        messages += ChatMessage.user("Which one is the most surprising?")
        println(engine.chatText(messages, GenerationOptions(maxTokens = 128)).text)

        // A vision model takes in-memory images on a user message.
        val question = ChatMessage.user("What is in this photo?", media = listOf(LlamaImage.Encoded(photo)))
        println(engine.chatText(listOf(question), GenerationOptions(maxTokens = 64)).text)
    }
}
```

Reasoning models (Qwen3, the DeepSeek-R1 distills, SmolLM3, gpt-oss, ...) write a chain of thought before their answer.
`chatEvents` separates the two with llama.cpp's chat parser, for the model's own format (`<think>` tags, gpt-oss
channels), found from its chat template; the parser is the optional add-on `kggml-llama-agent` (from 0.6.0 on, about
2.7 MB of native code). A final assistant message is continued instead of answered (prefill), with or without the
add-on (experimental; see [`kggml-llama/README.md`, "Reasoning and prefill"](kggml-llama/README.md#reasoning-and-prefill)):

<!-- snippet: llama-reasoning -->
```kotlin
// Reasoning and prefill are experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun think(engine: LlamaEngine) {
    LlamaAgent.install() // reasoning needs the kggml-llama-agent add-on, registered once per process
    val messages = mutableListOf(ChatMessage.user("Is 391 a prime number?"))
    var reply: ChatReply? = null
    engine.chatEvents(messages, GenerationOptions(maxTokens = 1024)).collect { event ->
        when (event) {
            is ChatEvent.ReasoningDelta -> print(event.text) // the chain of thought, e.g. for a "Thinking" pane
            is ChatEvent.ContentDelta -> print(event.text) // the answer
            is ChatEvent.ToolCallParsed -> Unit // only with ChatOptions.tools (below)
            is ChatEvent.Completed -> reply = event.reply
            is ChatEvent.Error -> throw event.exception
        }
    }
    // The reply's message keeps reasoning and answer apart; the template renders the reasoning of earlier turns
    // (as reasoning_content) the way the model expects, often by dropping it.
    messages += checkNotNull(reply).message

    // Prefill: a final assistant message is continued, not answered. HIDE drops the reasoning from the events.
    messages += ChatMessage.user("Answer in JSON.")
    messages += ChatMessage.assistant("{\"prime\": ")
    val json = engine.chatReply(messages, GenerationOptions(maxTokens = 16), ChatOptions(reasoning = ChatReasoning.HIDE))
    println(json.message.content) // the whole message, "{\"prime\": " included
}
```

Tool calling: give the model `ChatTool`s (a name, a description, a JSON Schema of the parameters) and it may answer
with `ToolCall`s instead of text. The engine renders the tools with the model's chat template, constrains each call
with llama.cpp's grammar for the model's format and parses it, through the `kggml-llama-agent` add-on; the app runs the
tool and passes the result back as a `ChatMessage.tool` (experimental; see
[`kggml-llama/README.md`, "Tool calling"](kggml-llama/README.md#tool-calling)):

<!-- snippet: llama-tools -->
```kotlin
// Tool calling is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun umbrella(engine: LlamaEngine): String {
    LlamaAgent.install() // tool calls are parsed by the kggml-llama-agent add-on
    val weather = ChatTool(
        name = "get_weather",
        description = "The current weather in a city",
        parametersJsonSchema = """{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}""",
    )
    val options = ChatOptions(tools = listOf(weather)) // ToolChoice.Auto: the model answers or calls
    val messages = mutableListOf(ChatMessage.user("Do I need an umbrella in Paris today?"))
    repeat(4) {
        val reply = engine.chatReply(messages, GenerationOptions(maxTokens = 512), options)
        messages += reply.message
        if (reply.message.toolCalls.isEmpty()) return reply.message.content
        // Run each call (argumentsJson is the JSON object the model wrote) and hand its result back.
        for (call in reply.message.toolCalls) {
            val result = if (call.name == weather.name) """{"forecast": "rain", "celsius": 14}""" else "unknown tool"
            messages += ChatMessage.tool(call.id, result)
        }
    }
    error("no answer after four rounds of tool calls")
}
```

Long conversations: with `ChatOptions(contextShift = ContextShift.DEFAULT)` a full context no longer ends the reply
with `StopReason.CONTEXT_FULL`. The engine discards old tokens (preferably whole exchanges) from the KV cache, as llama.cpp's
`llama-server --context-shift` does, and continues; `generate(prompt, options, ContextShift())` does the same at token
level. Models that cannot shift (M-RoPE vision models, recurrent and hybrid models: `supportsContextShift`) still stop
(experimental; see [`kggml-llama/README.md`, "Context shifting"](kggml-llama/README.md#context-shifting)):

<!-- snippet: llama-context-shift -->
```kotlin
// Context shifting is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun longChat(engine: LlamaEngine, messages: MutableList<ChatMessage>) {
    // When the context fills, the oldest whole exchanges are preferably discarded (never the system messages or
    // the current request; when no older exchange can go, or the shortened rendering does not match the cache,
    // the start of the reply goes) and the reply continues. Longer conversations are trimmed by exchanges first.
    val chatOptions = ChatOptions(contextShift = ContextShift.DEFAULT)
    val reply = engine.chatText(messages, GenerationOptions(maxTokens = 512), chatOptions)
    messages += ChatMessage.assistant(reply.text)
    // Keep passing the full history: the engine skips the messages it discarded and reuses the KV cache.
    if (engine.chatDroppedMessages > 0) println("${engine.chatDroppedMessages} earlier messages are no longer in context")
}
```

Speculative decoding: a small draft model sharing the model's tokenizer proposes a few tokens per step, and the model
verifies them in one batched decode with its own sampler, so the output stays the model's own (same sampler settings,
grammar and seed) and only arrives faster when drafts are accepted; text prompts only (experimental; see
[`kggml-llama/README.md`, "Speculative decoding"](kggml-llama/README.md#speculative-decoding)):

<!-- snippet: llama-speculative -->
```kotlin
// Speculative decoding is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun fastReply(modelPath: String, draftPath: String, prompt: String): String =
    // A small model with the same tokenizer (e.g. Qwen2.5-0.5B-Instruct for Qwen2.5-7B-Instruct) drafts tokens that
    // the model checks in one batched decode: the reply is the model's own, only faster when drafts are accepted.
    LlamaEngine(modelPath, options = LlamaEngineOptions(draftModel = LlamaDraftModel(draftPath))).use { engine ->
        val reply = engine.generateText(prompt, GenerationOptions.GREEDY.copy(maxTokens = 256)).text
        println("acceptance rate ${engine.speculativeStats?.acceptanceRate}")
        reply
    }
```

`kggml-llama` also provides:

- sampling controls in `GenerationOptions` (temperature, top-k, top-p, min-p, repetition penalty, seed, stop
  sequences), plus, experimental, presence / frequency penalties, logit bias, DRY, XTC, typical-p, top-n-sigma,
  dynamic temperature, mirostat and token log-probabilities in its `SamplerOptions`
  ([details](kggml-llama/README.md#sampling));
- grammars: `LlamaGrammar.gbnf(...)`, `LlamaGrammar.jsonSchema(...)` and `LlamaGrammar.json()`;
- prompt-prefix reuse, and `saveSession()` / `restoreSession()` to persist the KV cache of a conversation;
- LoRA adapters (experimental): fine-tunes converted with `convert_lora_to_gguf.py`, loaded with the model through
  `LlamaEngineOptions(loraAdapters = ...)` and re-weighted at run time with `setLoraScales(...)`
  ([details](kggml-llama/README.md#lora-adapters));
- vision-language models (with the `kggml-llama-multimodal` add-on and `LlamaMultimodal.install()`): pass
  `LlamaEngineOptions(projectorPath = "mmproj-....gguf")` and attach in-memory
  `LlamaImage.Encoded` (PNG, JPEG, ...) or `LlamaImage.Rgb` images to a `ChatMessage.user(...)`, or call
  `generate(prompt, images, options)`;
- audio-language models (Qwen2-Audio, Qwen2.5-Omni, Ultravox, Voxtral, ...; same add-on): attach in-memory
  `LlamaAudio.Pcm` / `LlamaAudio.Pcm16` samples (any rate and channel count) or `LlamaAudio.Encoded` WAV / MP3 / FLAC
  files, alone or mixed with images (`generate(prompt, media, options)`);
- video for vision-language models (same add-on, from 0.7.0 on): attach the frames your app has decoded as
  `LlamaVideo.Frames` (Qwen3-VL, Qwen2.5-VL, ...).

Experimental: vision, audio and video input and `saveSession()` / `restoreSession()` follow upstream formats that still change; opt in
with `@OptIn(ExperimentalKggmlApi::class)` ([Versioning and API stability](#versioning-and-api-stability)):

<!-- snippet: llama-vision -->
```kotlin
// Vision input is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun describe(photo: ByteArray): String {
    LlamaMultimodal.install() // images need the kggml-llama-multimodal add-on, registered once per process
    return LlamaEngine(
        modelPath = modelPath, // a vision-language GGUF, e.g. Qwen2.5-VL or Gemma 3
        options = LlamaEngineOptions(projectorPath = projectorPath), // its mmproj-*.gguf
    ).use { engine ->
        // One LlamaEngine.MEDIA_MARKER per image marks where it goes; the image stays in memory.
        val prompt = "${LlamaEngine.MEDIA_MARKER}\nDescribe this photo in one sentence."
        engine.generateText(prompt, listOf(LlamaImage.Encoded(photo)), GenerationOptions(maxTokens = 64)).text
    }
}
```

Audio-language models take clips the same way ([details](kggml-llama/README.md#audio)):

<!-- snippet: llama-audio -->
```kotlin
// Audio input is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun summarize(samples: ShortArray): String {
    LlamaMultimodal.install() // audio needs the kggml-llama-multimodal add-on, registered once per process
    return LlamaEngine(
        modelPath = modelPath, // an audio-language GGUF, e.g. Qwen2.5-Omni or Ultravox
        contextConfig = LlamaContextConfig(contextLength = 4096), // every started 30 s of audio adds its tokens
        options = LlamaEngineOptions(projectorPath = projectorPath), // its mmproj-*.gguf with an audio encoder
    ).use { engine ->
        check(engine.supportsAudio) { "this projector has no audio input" }
        // 44.1 kHz stereo 16-bit PCM, e.g. from a recorder: converted to mono at engine.audioSampleRate in memory.
        val clip = LlamaAudio.Pcm16(samples, sampleRate = 44_100, channels = 2)
        engine.generateText("Summarize this recording.", listOf(clip), GenerationOptions(maxTokens = 128)).text
    }
}
```

Vision-language models take a video as the frames your app has decoded, up to 768 of them
([sampling and token cost](kggml-llama/README.md#video), #420, from 0.7.0 on):

<!-- snippet: llama-video -->
```kotlin
// Video input is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun narrate(frames: List<LlamaImage.Rgb>): String {
    LlamaMultimodal.install() // video needs the kggml-llama-multimodal add-on, registered once per process
    return LlamaEngine(
        modelPath = modelPath, // a vision-language GGUF trained on video, e.g. Qwen3-VL
        contextConfig = LlamaContextConfig(contextLength = 8192), // every pair of frames costs an image's tokens
        options = LlamaEngineOptions(projectorPath = projectorPath), // its mmproj-*.gguf
    ).use { engine ->
        // RGB frames from the platform's video decoder, scaled down, 2 per second of video.
        val video = LlamaVideo.Frames(frames, fps = 2f)
        engine.generateText("What happens in this video?", listOf(video), GenerationOptions(maxTokens = 128)).text
    }
}
```

The same add-on speaks: `SpeechSynthesizer` turns text into PCM with Kokoro or Pocket TTS, on the CPU and faster than
real time on a desktop ([models, voices, licenses](kggml-llama-multimodal/README.md#text-to-speech), #414, from 0.7.0 on):

<!-- snippet: llama-speech -->
```kotlin
// Text-to-speech is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun speak(text: String, play: suspend (samples: FloatArray, sampleRate: Int) -> Unit) {
    // Kokoro-82M-F32.gguf and its mmproj-Kokoro-82M-F16.gguf; no LlamaEngine and no install() needed
    SpeechSynthesizer(modelPath, projectorPath).use { speech ->
        // Mono PCM, sentence by sentence; cancelling the collector stops the model.
        speech.speak(text, SpeechOptions(voice = "af_heart")).collect { chunk -> play(chunk, speech.sampleRate) }
    }
}
```

Every generation and transcription reports how long it took (experimental, #413): `GenerationResult.timings` and
`TokenEvent.Completed.timings` hold the prompt and generation speed and the time to first token, a Whisper
`TranscriptionResult` (and a stream's `TranscriptionEvent.Completed`) the encoder and decoder time and the real-time
factor, and every engine its model load time (`loadMs`). They are measured on the engine's thread, so time spent
waiting for the engine or for a slow collector is left out:

<!-- snippet: inference-timings -->
```kotlin
// Timing statistics are experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun logSpeed(llama: LlamaEngine, whisper: WhisperEngine, pcm: FloatArray) {
    val generation = llama.generateText("Write a haiku about the sea.").timings ?: return
    println("prompt ${generation.promptTokensPerSecond} tok/s, generation ${generation.generationTokensPerSecond} tok/s")
    println("first token after ${generation.timeToFirstTokenMs} ms; model loaded in ${llama.loadMs} ms")
    val transcription = whisper.transcribe(pcm).timings ?: return
    println("real-time factor ${transcription.realTimeFactor}, encoder ${transcription.encodeMs} ms")
}
```

See [`kggml-llama/README.md`](kggml-llama/README.md) for details.

### Image generation (`kggml-diffusion`)

Use a stable-diffusion.cpp model (SD 1.x / 2.x / XL checkpoints, or Flux / SD 3.5 with their component files via
`DiffusionModelFiles`; experimental: opt in with `@OptIn(ExperimentalKggmlApi::class)`, see
[Versioning and API stability](#versioning-and-api-stability)):

<!-- snippet: diffusion-generate -->
```kotlin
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
```

`width` and `height` must be multiples of `engine.modelInfo.dimensionMultiple` (64 for SD 1.x / 2.x / XL, 8 or 16 for
Flux / SD 3.5): other sizes throw `IllegalArgumentException` before any work. `generate(params)` returns a
`Flow<DiffusionEvent>` with `Progress`, `Completed` and `Error` events if you prefer a stream. Cancellation takes effect between denoising steps.

Image-to-image and inpainting start from an existing picture instead of noise: load the engine with
`DiffusionEngineOptions(imageToImage = true)` and pass a `DiffusionImageToImageParams` with the init image, an optional
mask and a strength:

<!-- snippet: diffusion-img2img -->
```kotlin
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
```

LoRA adapters (styles, characters, LCM / Lightning speed-ups) apply per generation with
`DiffusionGenerationParams.loras`; a file that does not fit the model throws `InvalidInputException`:

<!-- snippet: diffusion-lora -->
```kotlin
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
```

`count` makes several variations in one call (from 0.7.0 on), encoding the prompt once; `generate` emits each one as
`DiffusionEvent.ImageReady` when it is decoded, and `generateImages` returns them all:

<!-- snippet: diffusion-batch -->
```kotlin
// Several images per call are experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun variations(prompt: String): List<DiffusionImage> =
    DiffusionEngine(modelPath, BackendConfig.DEFAULT).use { engine ->
        // Image i uses seed + i, so any of them can be made again on its own.
        engine.generateImages(DiffusionGenerationParams(prompt = prompt, seed = 42, count = 4))
    }
```

A ControlNet (from 0.7.0 on) makes the picture follow the structure of a control image: edges, a sketch, a depth map or
a pose, depending on the ControlNet. `DiffusionImages.cannyEdges` makes the control image of a Canny ControlNet:

<!-- snippet: diffusion-control -->
```kotlin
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
```

A step cache (from 0.7.0 on) skips part of the model runs of a generation with 15 or more steps, for a slightly
different picture ([measurements and settings](kggml-diffusion/README.md#step-caches)):

<!-- snippet: diffusion-cache -->
```kotlin
// Step caches are experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun faster(prompt: String): DiffusionImage =
    DiffusionEngine(modelPath, BackendConfig.DEFAULT).use { engine ->
        // SPECTRUM supports UNets (SD 1.x / 2.x / XL) and DiT models; engine.modelInfo.supportedCacheModes lists them all.
        val cache = DiffusionCache(DiffusionCacheMode.SPECTRUM)
        engine.generateImage(DiffusionGenerationParams(prompt = prompt, sampleSteps = 20, seed = 42, cache = cache))
    }
```

DiT models need a tokenizer add-on for their text encoder (`kggml-diffusion` itself only embeds the CLIP vocabulary of
SD 1.x / 2.x / XL): `kggml-diffusion-tokenizer-t5` for SD3 / 3.5, FLUX.1 and Chroma, `-umt5` for Wan, `-qwen` for
Qwen-Image, Z-Image and FLUX.2 klein, `-mistral` for FLUX.2. Add the dependency and call its `install()` once
(`T5Tokenizer.install()`, ...) before creating the engine; without it the engine throws a `ModelLoadException`
naming the module ([`kggml-diffusion-tokenizer-t5/README.md`](kggml-diffusion-tokenizer-t5/README.md) has the full
table).

See
[`kggml-diffusion/README.md`](kggml-diffusion/README.md).

### Image upscaling (`kggml-upscaler`)

The optional `kggml-upscaler` module upscales any RGB image 2x or 4x on device with an ESRGAN / Real-ESRGAN model
(`.pth`, `.safetensors` or a converted `.gguf`, e.g. `RealESRGAN_x4plus_anime_6B.pth`), using stable-diffusion.cpp's
upscaler. It needs no diffusion model and does not depend on `kggml-diffusion`, so an app that only upscales photos
does not ship the diffusion library. The model decides the factor; large images run tile by tile, with progress per
tile and cancellation between tiles. Experimental; details:
[`kggml-upscaler/README.md`](kggml-upscaler/README.md).

<!-- snippet: upscaler-upscale -->
```kotlin
// kggml-upscaler is experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun upscale(image: DiffusionImage): UpscalerImage =
    // esrganPath: e.g. RealESRGAN_x4plus_anime_6B.pth; the model decides the factor (upscaler.scale).
    ImageUpscaler(esrganPath, BackendConfig.DEFAULT).use { upscaler ->
        // An RGB DiffusionImage (or any RGB8 bytes) converts without a copy.
        upscaler.upscaleImage(UpscalerImage(image.width, image.height, image.pixels)) { progress ->
            println("tile ${progress.tile}/${progress.totalTiles}")
        }
    }
```

### Downloads and memory (`kggml-model-manager`)

<!-- snippet: model-manager -->
```kotlin
val cache = ModelCache(directory = "$appFilesDir/models", maxBytes = 8L shl 30) // 8 GiB disk budget
ModelDownloader().download(
    cache.downloadRequest(url = modelUrl, fileName = "model-Q4_K_M.gguf", expectedSha256 = sha256),
).collect { event ->
    when (event) {
        is DownloadEvent.Started -> println("resuming at ${event.resumedFromBytes} bytes")
        is DownloadEvent.Progress -> println("${((event.fraction ?: 0.0) * 100).toInt()} %")
        is DownloadEvent.Verifying -> println("verifying SHA-256")
        is DownloadEvent.Completed -> println("ready: ${event.path}")
    }
}

// Read the header only (no weights) to decide whether the model fits before loading it.
val path = cache.pathFor("model-Q4_K_M.gguf")
val info = ModelInspector.inspectFile(path)
println("${info.parameterCount} params, ${info.quantization}, ~${info.estimatedPeakRam.totalBytes shr 20} MiB peak")

// Close idle engines when the OS reports memory pressure.
// Android: AndroidMemoryPressureObserver(context); iOS: IosMemoryPressureObserver(); desktop: manual.
val observer = ManualMemoryPressureObserver()
val resident = ResidentModelCache(budgetBytes = 3L shl 30)
// Closing the subscription stops the evictions.
resident.attachTo(observer).use {
    resident.getOrPut(path, info.estimatedPeakRam.totalBytes) { LlamaEngine(modelPath = path) }.use { lease ->
        println(lease.resource.generateText("Hello").text)
    }
}
```

Downloads go to `<file>.part` in HTTP `Range` chunks. They resume after a cancellation, network failure or app
restart, and the size and SHA-256 are checked before the file is renamed into place. Only `https://` URLs are
accepted unless the request sets `allowInsecureHttp = true` (for a local test server); a redirect from HTTPS to plain
HTTP fails, and request headers such as `Authorization` are not sent to a redirect target on another origin. See
[`kggml-model-manager/README.md`](kggml-model-manager/README.md).

Models on the Hugging Face Hub can be resolved instead of downloaded from hand-built URLs: `HuggingFaceResolver` pins
a reference to a commit, reads the file's size and SHA-256 from the Hub API, and returns a verified `DownloadRequest`
(experimental; tokens for gated repositories, offline use and errors:
[Hugging Face Hub](kggml-model-manager/README.md#hugging-face-hub)):

<!-- snippet: model-manager-hf -->
```kotlin
// Resolving Hugging Face Hub files is experimental (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun downloadFromHub(cache: ModelCache): String {
    val resolver = HuggingFaceResolver() // HuggingFaceResolver(token = hfToken) for gated or private repos
    // Pinned to the commit "main" points to now, with the size and SHA-256 the Hub reports for the file.
    val file = HuggingFaceFile.parse("hf://ggml-org/SmolVLM-256M-Instruct-GGUF/SmolVLM-256M-Instruct-Q8_0.gguf")
    val resolved = resolver.resolve(file, cache)
    return ModelDownloader().downloadTo(resolver.downloadRequest(resolved, cache)).path
}
```

### Loading models from Android assets / SAF

`WhisperEngine`, `LlamaEngine`, `LlamaModel` and `ModelInspector` also read a model from an open file descriptor or from
memory, so a model in the APK or a document the user picked needs no copy on disk (experimental, `ModelSource`):

<!-- snippet: model-source -->
```kotlin
// Loading from a ModelSource is experimental (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun loadPackedModel(fd: Int, startOffset: Long, length: Long): LlamaEngine {
    // `length` bytes at `startOffset` of an open file. On Android: assets.openFd("model.gguf").toModelSource()
    val source = ModelSource.FileDescriptor(fd, startOffset, length)
    val info = ModelInspector.inspect(source) // optional: header only, before loading
    println("~${info.estimatedPeakRam.totalBytes shr 20} MiB peak")
    return LlamaEngine(source) // WhisperEngine(source) and LlamaModel(source) work the same way
}
```

On Android, `toModelSource()` turns an `AssetFileDescriptor` or a `ParcelFileDescriptor` into a source:

- **Asset:** `assets.openFd("model.gguf").use { LlamaEngine(it.toModelSource()) }`. The asset must be stored uncompressed,
  or `openFd` throws: add its file extension in the app module,
  `android { androidResources { noCompress += listOf("gguf", "bin") } }`.
- **Storage Access Framework:**
  `contentResolver.openFileDescriptor(uri, "r")!!.use { LlamaEngine(it.toModelSource()) }`. The document must be a regular
  file; one its provider streams (some cloud providers) must be copied to a file first.

The descriptor stays yours: close it once the factory has returned, as `use` does above, even while the engine runs.
On Linux, macOS and iOS any POSIX descriptor works; Windows has none, so use a path there.

- **Memory:** `kggml-llama` maps a model into memory (`BackendConfig.useMmap`) only when its data lies at a multiple of
  32 bytes in the file. A model file of its own, such as a picked document, does. An asset usually does not, because APKs
  align to 4 bytes: its weights are then read into allocated memory, which the system cannot drop and read again under
  memory pressure as it can mapped pages. For a large LLM prefer a file of its own.
- `ModelSource.Bytes(byteArray)` loads a small model from memory and takes up to three times its size during the load.
- Projectors, LoRA adapters, draft and VAD models, Whisper's Core ML encoder, split GGUF files and the image,
  text-to-speech and Moonshine engines still need paths.

## Compute backends

Every engine takes a `BackendConfig` when it is created and reports the backend it actually got.
`BackendConfig(backend, gpuLayers, cpuThreads, useFlashAttention, useMmap, useDeviceProfile)` is applied when the engine loads its
model:

| Field | Default | Meaning |
| --- | --- | --- |
| `backend` | `AUTO` | A `ComputeBackend`: `AUTO`, `CPU_ONLY`, `GPU_METAL`, `GPU_VULKAN`, `GPU_OPENCL` or `NPU_COREML`. `AUTO` picks the first available of Core ML, Metal, OpenCL, Vulkan, CPU, except for Whisper and llama on Android, where it always picks the CPU ([below](#whisper-and-llama-on-android-gpus)), and diffusion on Android, where it never picks OpenCL (ggml's OpenCL backend lacks kernels some diffusion ops need; an explicit `GPU_OPENCL` still uses it). `CPU_ONLY` never creates a GPU backend. |
| `gpuLayers` | `ALL_GPU_LAYERS` (`-1`) | Layers to offload to the GPU (llama.cpp). Must be `0` or `-1` with `CPU_ONLY`. |
| `cpuThreads` | `AUTO_THREADS` (`-1`) | CPU threads. `AUTO_THREADS` uses the number of processors, capped at 8. |
| `useFlashAttention` | `null` | Flash-attention kernels where the backend supports them. `null` uses the engine's default: on for Whisper (about 2× faster on mobile CPUs, same text), llama.cpp's automatic choice for `LlamaEngine`, off for `DiffusionEngine`. `true` / `false` force it on or off. |
| `useMmap` | `true` | Memory-map the weights instead of reading them into memory. |
| `useDeviceProfile` | `true` | Fill the settings left on automatic (`backend = AUTO`, `cpuThreads = AUTO_THREADS`, `useFlashAttention = null`) from Kggml's measured profile for this device, when there is one ([below](#device-profiles)). Explicit settings are never changed; `false` keeps the plain automatic choices. |

`BackendConfig.CPU` and `BackendConfig.DEFAULT` are ready-made configurations. If the requested backend is not
available, the engine falls back along `ComputeBackend.fallback` (Core ML → Metal → CPU; Vulkan, OpenCL → CPU). Set
`allowBackendFallback = false` in the engine options to get a `BackendUnavailableException` instead. After loading,
`engine.activeBackend` tells you what was chosen, and `KggmlRuntime.availableBackends()` lists what this device and
build support.

### Device profiles

The fastest correct configuration differs between devices. On an iPhone 13, llama.cpp generates up to twice as fast on
two CPU threads as on the Metal GPU backend `AUTO` picks there. On a Galaxy S22+, Qwen2.5 on the CPU continues
differently with flash attention on and off from a near-tied token, which the two attention paths round differently
(flash attention on, the automatic choice, is the more precise one; #311). Kggml therefore benchmarks real devices (`kggml-benchmark`) and builds a profile per device from the results. A profile
replaces the automatic choice only when that choice gave wrong output, or when a configuration that was correct for
every benchmarked model was at least 10 % faster.

With `useDeviceProfile = true` (the default), an engine created on a profiled device takes the profile's backend,
thread count and flash-attention setting for every setting left on automatic. The engine's `backendConfig` shows what
was applied, and `engine.activeBackend` the backend that actually loaded. Devices without a profile, desktops and
simulators keep the plain automatic choices.

### Built-in backends and GPU add-ons

A backend is built into `kggml-runtime` when nearly every app wants it and it costs little. It is a separate add-on
module when it is large, depends on the device's drivers, or many apps would rather leave it out.

- **Metal (iOS, macOS)** is built in: every supported Apple device has it, the driver is Apple's, and its shaders add
  about 0.6 MB (compiled on the device). `ComputeBackend.CPU_ONLY` never creates it. The iOS simulator's Metal device
  is not usable by ggml (it aborts Whisper's model load and makes llama generate garbage), so in the simulator the
  runtime reports Metal (and with it Whisper's Core ML) as unavailable: `AUTO` resolves to `CPU_ONLY` for every
  engine, and an explicit `GPU_METAL` falls back to the CPU, or throws `BackendUnavailableException` when fallback is
  off. The same applies to any Apple GPU reporting a `recommendedMaxWorkingSetSize` of 0. A `kggml` warning in the
  log names the reason; set the `KGGML_METAL_ALLOW_SIMULATOR=1` environment variable to offer Metal anyway.
- **Vulkan on Android** is the add-on `kggml-runtime-vulkan`: ggml's Vulkan backend carries tens of MB of precompiled
  shaders per ABI, and phone GPU drivers vary. Add the dependency and the runtime registers it when it loads. On
  devices without a usable Vulkan 1.1 driver (or Android 8.x) the engines keep running on the CPU. Emulators expose
  only software Vulkan, which ggml ignores, so there `AUTO` stays on the CPU. Imagination PowerVR GPUs (Pixel 10 and
  later) are excluded as well: their Vulkan driver computes ggml's shaders incorrectly and can hang a model load, so
  those phones use the CPU unless the `KGGML_VULKAN_ALLOW_POWERVR=1` environment variable is set.
- **OpenCL on Android** is the add-on `kggml-runtime-opencl` (`ComputeBackend.GPU_OPENCL`): ggml's OpenCL backend with
  the matrix-multiplication kernels Qualcomm tuned for Adreno, used through the device vendor's `libOpenCL.so`
  (declared optional in the add-on's manifest). It loads only where the vendor ships OpenCL (in practice Adreno
  phones; not Pixel phones or emulators), and `AUTO` prefers it over Vulkan there for llama (not for Whisper, see
  below, nor for diffusion, whose graphs use ops ggml's OpenCL backend has no kernels for). The
  runtime points ggml's compiled-kernel cache (`GGML_OPENCL_KERNEL_CACHE_DIR`) at `<app cache dir>/kggml-opencl`, so
  only the first launch compiles the kernels; set the variable yourself before the first engine loads to choose
  another directory, or to `off` to disable the cache.
- **Vulkan on desktop Linux and Windows** is the same `kggml-runtime-vulkan` add-on: its jar carries the module for
  `linux-x86_64` and `windows-x86_64`, which the runtime registers at load. It needs the user's Vulkan loader and
  driver (`libvulkan.so.1` / `vulkan-1.dll`, installed with any Mesa, NVIDIA, AMD or Intel GPU driver); without them
  the engines stay on the CPU. A runtime you build yourself can link Vulkan in instead (`KGGML_ENABLE_VULKAN=ON`); the
  add-on is then skipped.

Experimental: the GPU add-ons (`ComputeBackend.GPU_VULKAN`, `GPU_OPENCL`, `KggmlRuntimeVulkan`, `KggmlRuntimeOpenCL`)
depend on device drivers, and their `AUTO` policy is still settling. Naming them needs
`@OptIn(ExperimentalKggmlApi::class)` ([Versioning and API stability](#versioning-and-api-stability)); `AUTO` uses them
without any opt-in.

**Why an engine is not on the GPU.** Every engine reports `backendFallbackReason`: `null` when it runs on the backend
you asked for, otherwise a short reason such as `PowerVR excluded (set KGGML_VULKAN_ALLOW_POWERVR=1 to allow): ...`,
`Vulkan backend failed the load-time warm-up: ...`, `no Vulkan device` or, for an `AUTO` request that ended on the CPU,
the engine's `AUTO` policy. `activeDeviceName` names the GPU in use (e.g. `Adreno (TM) 730`), `null` on the CPU. Each
fallback, and each GPU the runtime does not offer, is also logged once as a `kggml` line (logcat on Android).
`KggmlRuntime.unavailableReason(backend)` and `KggmlRuntime.deviceNames(backend)` answer the same before any model
loads. The reasons are diagnostic text for logs and UIs, not a stable format.

### Whisper and llama on Android GPUs

On Android, `WhisperEngine` and `LlamaEngine` resolve `AUTO` to `CPU_ONLY` even when the OpenCL or Vulkan add-on is
installed; an explicit `ComputeBackend.GPU_OPENCL` or `GPU_VULKAN` still uses the GPU.

**Whisper** models are small enough that the phone's CPU beats its GPU. Measured on a Galaxy S22+ (Snapdragon 8 Gen 1) with
whisper.cpp v1.9.6, its bundled ggml and the Adreno OpenCL kernels; median of 5 runs, CPU with flash attention and 4
threads:

| Model | CPU | OpenCL |
| --- | --- | --- |
| tiny.en q8_0 | 0.39 s | 7.34 s |
| base.en q8_0 | 0.82 s | 6.07 s |
| base.en q4_0 | 0.79 s | 6.12 s |
| base.en f16 | 2.64 s | 3.74 s |
| small.en q8_0 | 2.76 s | 12.8 s |
| large-v3-turbo q5_0 | 41.4 s | 17.4 s |

OpenCL also compiled its kernels for 2–16 s on the first load. Only large-v3-turbo was faster on the GPU, and neither
backend ran it in real time; the text was identical. Request `ComputeBackend.GPU_OPENCL` or `GPU_VULKAN` explicitly to
use the GPU anyway.

**llama.** On the same phone, Qwen2.5-0.5B-Instruct Q4_K_M with a 1,180-token prompt and 24 greedy tokens took 12.5 s
on the CPU and 16.4 s on OpenCL, whose first load also spent 26.3 s compiling kernels (4.2 s on later loads). Its
greedy text for Qwen2.5-0.5B leaves the CPU's at the third token, where two candidates are within 0.04 logits: like any
two backends, OpenCL and the CPU round differently, and its token distribution is as close to the CPU's as another CPU
kernel's (top-1 agreement 96.7 %, #339). Those numbers come from upstream builds at Kggml's pins, without Kggml's OpenCL
patches and against another CPU variant; the same comparison on a Kggml build is still pending, so they do not verify
`GPU_OPENCL` in Kggml. Greedy output is reproducible on one backend, not across backends. Two Adreno
OpenCL kernels did give wrong results for some larger models (head dim 128, #343); Kggml turns them off.

`AUTO` on iOS (Core ML → Metal → CPU) and on the desktop is unchanged, and `DiffusionEngine` keeps using Vulkan
through `AUTO` on Android.

## Native libraries

| Platform | How the native code is shipped |
| --- | --- |
| Android | The AARs carry their `.so` files for `arm64-v8a` and `x86_64`: `libggml*.so` and `libkggml_runtime*.so` in `kggml-runtime`, `libkggml_whisper*.so` in `kggml-whisper`, `libggml-vulkan.so` / `libggml-opencl.so` in the GPU add-ons, and so on. Nothing to configure. |
| JVM desktop | The `kggml-runtime` jar carries the ggml runtime, and each engine jar (`kggml-whisper`, `kggml-llama`, `kggml-diffusion`, `kggml-upscaler`) its own `kggml_<engine>` and `kggml_<engine>_jni` libraries (the add-on jars theirs: `kggml_llama_mtmd`, `kggml_llama_agent`, `kggml_diffusion_vocab_<name>`), for `linux-x86_64`, `linux-aarch64`, `windows-x86_64`, `windows-aarch64` and `macos-aarch64` under `/kggml/native/<os>-<arch>/`; they are extracted on first use, the engine's next to the runtime's, so the published artifacts alone run on these platforms. `-Dkggml.native.path=<dir>` (or `KGGML_NATIVE_PATH`) points the runtime at your own build instead. Each engine looks first in `-Dkggml.whisper.native.path` / `kggml.llama.native.path` / `kggml.diffusion.native.path` / `kggml.upscaler.native.path` (or the matching `KGGML_*_NATIVE_PATH` variable), then in the `kggml.native.path` directory, then in its jar, then on `java.library.path`. To build these libraries yourself, use the engines' `build-host.sh` scripts on Linux and macOS; on Windows, use the engines' `windows-x64` CMake preset (x86_64) or `build-windows-arm64.cmd` (Windows on ARM, cross-compiled with LLVM clang). |
| iOS and macOS (Kotlin/Native) | The Apple klibs (`iosArm64`, `iosSimulatorArm64`, `macosArm64`) carry the native code as static libraries (from 0.6.0 on): `libkggml_runtime.a` (ggml with Metal and Accelerate, plus the A11 / A13 / A15 CPU variants on iOS) in `kggml-runtime`, `libkggml_whisper.a` in `kggml-whisper`, and so on. The Kotlin/Native link of your framework or test executable pulls them in, with the system frameworks they need. Nothing to configure: no download, Swift package, "Embed & Sign" step or search path. (0.6.0 and earlier shipped dynamic xcframeworks instead: see that release's README.) |

### Binary size

What each module adds to an Android app per ABI, stripped, in MB (the size report of this checkout; per-library
numbers and what is planned to shrink them: [docs/MODULES.md](docs/MODULES.md#binary-size)):

| Module | `arm64-v8a` | `x86_64` |
| --- | ---: | ---: |
| `kggml-runtime` (every engine needs it) | 8.91 | 3.55 |
| `kggml-whisper` | 0.63 | 0.67 |
| `kggml-transcribe` (optional, Moonshine) | 0.34 | 0.35 |
| `kggml-llama` | 4.97 | 5.38 |
| `kggml-llama-multimodal` (optional, images, audio and speech) | 2.50 | 2.79 |
| `kggml-llama-agent` (optional, reasoning separation) | 2.34 | 2.50 |
| `kggml-diffusion` | 3.70 | 4.08 |
| `kggml-diffusion-tokenizer-t5` (optional, SD3 / FLUX.1) | 2.43 | 2.43 |
| `kggml-diffusion-tokenizer-umt5` (optional, Wan) | 9.16 | 9.16 |
| `kggml-diffusion-tokenizer-qwen` (optional, Qwen-Image / Z-Image) | 1.68 | 1.68 |
| `kggml-diffusion-tokenizer-mistral` (optional, FLUX.2) | 5.87 | 5.87 |
| `kggml-upscaler` (optional) | 0.83 | 0.91 |
| `kggml-runtime-vulkan` (optional) | 21.62 | 21.77 |
| `kggml-runtime-opencl` (optional) | 5.02 | 5.18 |

On `arm64-v8a`, 6.5 MB of the runtime are seven ggml CPU variants of which each phone loads one; an app can leave
some out ([Dropping CPU variants from an app](kggml-runtime/native/README.md#dropping-cpu-variants-from-an-app)). CI
fails a change that grows a native library more than 5 % past its budget
([`scripts/ci/native-size-budget.txt`](scripts/ci/native-size-budget.txt)).

### One ggml per app

Every Kggml engine uses the one copy of ggml in `kggml-runtime`. Your app must not ship another copy of ggml,
whisper.cpp, llama.cpp or stable-diffusion.cpp next to Kggml, for example a separate Swift llama.cpp package or a
third-party SDK that bundles ggml. Kggml covers those engines already, and two copies are dangerous:

- **Static copy (iOS, macOS).** With static libraries the linker may resolve duplicate symbols to one copy silently
  instead of failing, which leads to undefined behaviour at run time rather than a link error. Kggml ships its ggml as
  one prelinked object, so the linker loads all of it as soon as it needs any of it: another static ggml whose own
  objects are needed then fails the link with `duplicate symbol '_ggml_init'` (and similar) errors. A library whose
  objects only call ggml links cleanly and runs against Kggml's ggml version, which nothing can detect.
- **Dynamic copy (every platform).** A second ggml in its own dynamic library is isolated by two-level namespaces
  (Apple) or `RTLD_LOCAL` and mostly works, but doubles memory and GPU runtimes. When `kggml-runtime` starts, it looks
  for loaded libraries that define ggml symbols of their own and logs a warning once per library: `another copy of
  ggml is loaded in this process (<library>)`. Copies built with hidden symbols are invisible to that check.

## macOS (Kotlin/Native)

Every module has a `macosArm64` target, so a Kotlin/Native macOS app or command-line tool adds the same dependencies
as an iOS one and links the engines' native code from the klibs ([Native libraries](#native-libraries)). It runs on
Apple silicon with macOS 13.3 or later, on the CPU (Accelerate / NEON), Metal, and Core ML for the Whisper encoder
(`ComputeBackend.NPU_COREML` with a `<model>-encoder.mlmodelc` next to the model, falling back to Metal, then the
CPU, as on iOS). Two iOS helpers have no macOS counterpart: `WhisperEngine.observeAppLifecycle` (macOS does not
revoke GPU access from background apps) and `IosMemoryPressureObserver`; on macOS use `ManualMemoryPressureObserver`
and feed it from your own `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` source.

### Manual check: Whisper on a Mac (Kotlin/Native)

Run before a release on an Apple-silicon Mac (the CI's hosted macOS runners have no real GPU):

1. Create a Kotlin Multiplatform project with only a `macosArm64` target and an executable binary, depending on
   `kggml-bom` and `kggml-whisper` from Maven Central (or the release dry-run's staging repository).
2. Download `ggml-base.en.bin` and its Core ML encoder `ggml-base.en-encoder.mlmodelc` into one directory, and take
   `jfk.wav` from whisper.cpp's `samples/` (16 kHz mono PCM).
3. Transcribe `jfk.wav` with `ComputeBackend.GPU_METAL`, `ComputeBackend.NPU_COREML` and `ComputeBackend.CPU_ONLY`:
   each prints the JFK quote, `activeBackend` is the requested backend (with `backendFallbackReason` `null`), and
   `usesGpu` is `false` for `CPU_ONLY`.
4. `nm -gU` on the linked executable shows `_ggml_init` exactly once (`scripts/ci/audit-apple-single-ggml.sh`).

## iOS background audio

iOS does not let apps in the background use the GPU. If a background app submits Metal work, the command buffer
fails with `MTLCommandBufferErrorDomain` / `accessRevoked` and the app crashes. For recording or transcribing in the
background, keep Whisper off the GPU:

<!-- snippet: whisper-ios-background -->
```kotlin
// Background-safe from the start: whisper.cpp is loaded with use_gpu = false (Accelerate / NEON only).
val backgroundEngine = WhisperEngine(modelPath, BackendConfig.CPU)
check(!backgroundEngine.usesGpu)

// Or use Metal / Core ML in the foreground and drop to the CPU while the app is in the background.
val engine = WhisperEngine(modelPath, BackendConfig(backend = ComputeBackend.NPU_COREML))
val fallback = WhisperBackgroundFallback(engine, appScope)
// Call these from your lifecycle callbacks. On iOS, `engine.observeAppLifecycle(appScope)` wires them to the
// UIApplication notifications for you; call it on the main thread, before the first transcription.
fallback.onEnterBackground() // aborts in-flight GPU work, reloads with ComputeBackend.CPU_ONLY
fallback.onEnterForeground() // restores the previous BackendConfig
```

If the reload on the CPU fails, `onError` is called and the engine stays on the GPU. `fallback.awaitReady()`
(experimental) waits for the reload and throws that failure: call it before a transcription that may start in the
background. On iOS, `fallback.observeAppLifecycle()` connects a controller you created yourself.

With `ComputeBackend.CPU_ONLY`, `whisper_context_params.use_gpu` is `false` before the model loads, so whisper.cpp
runs on Apple Accelerate and ARM NEON only. Smaller models (`tiny`, `base`) keep CPU transcription fast. Also enable
the `audio` background mode in your app's `Info.plist` and keep an `AVAudioSession` active, or iOS suspends the app
anyway. [`kggml-audio`](#microphone-capture-kggml-audio)'s `MicrophoneCapture` keeps its session active while it
captures ([`kggml-audio/README.md`, "iOS"](kggml-audio/README.md#ios)).

## Memory and quantization

Peak RAM is roughly the size of the model file plus the KV cache and compute buffers. These are typical figures
for planning. The Whisper figures come from whisper.cpp's memory table (`large-v3-turbo` and the distil
models: measured with the `:benchmarks` harness) and the Stable Diffusion figure from stable-diffusion.cpp's, both at
the pinned commits. The LLM figures are computed for Llama 3.2 1B / 3B, Qwen2.5 3B / 7B,
Mistral 7B and Llama 3.1 8B. Use `ModelInspector.inspectFile(path).estimatedPeakRam` from `kggml-model-manager` to
estimate a specific Whisper or LLM file before loading it. Its estimate is deliberately conservative: it counts logits
for a full batch (the compute buffer llama.cpp reserves, which for a large vocabulary is hundreds of MB at the default
batch of 512, unless the engine caps it with `maxOutputs`, below) and, without flash attention, the whole attention-score buffer, so for LLMs it reads a few hundred MB
above these figures. For hybrid models (Qwen3.5, Jamba, LFM2) it sizes the KV cache of the attention layers only and
adds the recurrent layers' state. For diffusion models it counts only the weights plus a fixed overhead.

| Model | File size | Approximate peak RAM |
| --- | --- | --- |
| Whisper `tiny` / `base` (F16) | 75 MB / 142 MB | 0.3 GB / 0.4 GB |
| Whisper `small` (F16, or Q5_1) | 466 MB (190 MB) | 0.9 GB (0.5 GB) |
| Whisper `medium` / `large-v3` (Q5_0) | 515 MB / 1.1 GB | 1.0 GB / 1.8 GB |
| Whisper `large-v3-turbo` (Q5_0) | 574 MB | 0.75 GB |
| Whisper `distil-large-v3` / `-v3.5` (F16, or Q5_0) | 1.5 GB (538 MB) | 1.6 GB (0.7 GB) |
| LLM, 1 B parameters, Q4_K_M, 4 K context | 0.8 GB | 1.2 GB |
| LLM, 3 B parameters, Q4_K_M, 4 K context | 1.9–2.0 GB | 2.4–2.8 GB |
| LLM, 7–8 B parameters, Q4_K_M, 4 K context | 4.4–4.9 GB | 5.2–5.8 GB |
| Stable Diffusion 1.5, Q8_0, 512×512 | 1.6 GB | 2.1 GB (1.6 GB with flash attention) |

Guidelines:

- **Quantization.** For LLMs, `Q4_K_M` is the usual trade-off between size and quality on phones; `Q5_K_M` and
  `Q8_0` are larger and closer to full quality. Whisper models work well at `Q5_1` / `Q5_0`. Kggml runs any
  quantization the pinned upstream libraries support.
- **Phones.** Plan for about half of the device's RAM. On a 6–8 GB phone that means a Whisper `base` / `small` model
  or a 1–3 B LLM; 7–8 B models need 12 GB or more.
- **Context length.** The KV cache grows with `LlamaContextConfig.contextLength`. `MODEL_CONTEXT_LENGTH` uses the
  model's training length, which can be very large; set an explicit length on mobile.
- **Logits buffer.** llama.cpp reserves `n_vocab x batchSize x 4` bytes of logits in its compute buffer, although
  generation reads only the last token's row: for Qwen3.5 (248,320-token vocabulary) at the default batch of 512 that
  is about 485 MiB, more than its 4 K KV cache and recurrent state together. The experimental
  `LlamaContextConfig(maxOutputs = 1)` caps it at one row (Qwen3.5 0.8B on the CPU: compute buffer 501 MiB → 39 MiB)
  without slowing generation or prompt evaluation, which still runs `batchSize` tokens per call. `LlamaEngine.score`
  then evaluates its scored span in calls of at most `maxOutputs` tokens, which is slower for long spans and gives
  what scoring with `batchSize = maxOutputs` would (quantized models' logits differ slightly between batch sizes);
  leave it `null` (a full batch) when scoring matters.
  Pass the same value to `LlmRamEstimateOptions(maxOutputs = ...)` to size the estimate.
- **KV cache.** Per token, the cache stores `n_layer * n_head_kv * (key_length + value_length)` values: 2 bytes each
  as F16 (the default), 34 bytes per 32 as `Q8_0`, 18 bytes per 32 as `Q4_0`. For Llama 3.2 1B (16 layers, 8 KV
  heads of 64) that is 32 KiB, 17 KiB or 9 KiB per token, so an 8 K context takes 256, 136 or 72 MiB. Choose the
  types with the experimental `LlamaEngine(modelPath, KvCacheConfig(...))` factory: a quantized value cache needs
  flash attention (`BackendConfig.useFlashAttention` `null` or `true`), head sizes must be multiples of 32, and on
  Apple GPUs prefer equal key and value types (Metal runs mixed types' attention on the CPU). Sessions are tied to
  the types ([`kggml-llama/README.md`, "KV cache types"](kggml-llama/README.md#kv-cache-types)):

<!-- snippet: llama-kv-cache -->
```kotlin
// KV cache types are experimental API (README, "Versioning and API stability").
@OptIn(ExperimentalKggmlApi::class)
suspend fun longContextEngine(modelPath: String): LlamaEngine {
    // Keys and values in 8-bit blocks: about half the cache memory of F16, so twice the context fits.
    val kvCache = KvCacheConfig(KvCacheType.Q8_0)
    // Estimate first: the model manager sizes the cache with the same types (GgmlType ids match ggmlTypeId).
    val header = (ModelInspector.inspectFile(modelPath) as ModelHeaderInfo.Gguf).header
    val keyType = GgmlType.entries.first { it.id == kvCache.keyType.ggmlTypeId }
    val valueType = GgmlType.entries.first { it.id == kvCache.valueType.ggmlTypeId }
    val estimate = estimateLlmPeakRam(header, LlmRamEstimateOptions(contextLength = 8192), keyType, valueType)
    println("KV cache ${estimate.kvCacheBytes shr 20} MiB, ~${estimate.totalBytes shr 20} MiB peak")
    // A quantized value cache needs flash attention: leave useFlashAttention on automatic (null) or true.
    return LlamaEngine(modelPath, kvCache, contextConfig = LlamaContextConfig(contextLength = 8192))
}
```

- **Whisper decoders.** Whisper's decoder KV cache starts at one decoder and, the first time a decode needs `n`
  decoders, grows to `n + 2` units, never shrinking while the engine lives. One unit is
  `2 * n_text_layer * n_text_state * 512` F16 values, whatever the weights' quantization. With the default (greedy,
  best of 5) the cache already grows to 7 units on the first temperature fallback, so `BeamSearch(beamSize = 5)`
  raises the peak only for engines that never fell back:

  | Whisper model | 1 decoder | 5 decoders (7 units) | 8 decoders (10 units) |
  | --- | --- | --- | --- |
  | `tiny` / `base` | 3.1 MB / 6.3 MB | 22 MB / 44 MB | 31 MB / 63 MB |
  | `small` / `medium` | 19 MB / 50 MB | 132 MB / 352 MB | 189 MB / 503 MB |
  | `large-v1/v2/v3` / `large-v3-turbo` | 84 MB / 10.5 MB | 587 MB / 73 MB | 839 MB / 105 MB |

- **Memory pressure.** `AndroidMemoryPressureObserver` (`onTrimMemory`) and `IosMemoryPressureObserver` (memory
  warnings), together with `ResidentModelCache`, close idle engines when the OS runs low on memory. On macOS and the
  JVM desktop, feed a `ManualMemoryPressureObserver` yourself.

## Threading, cancellation and errors

- Engines are ordinary `AutoCloseable` objects, not singletons; any number can be open at once. Each engine owns one
  thread, and loading, inference and `close()` run on it one at a time because ggml contexts are not thread-safe.
  Different engines run in parallel. Engines computing on the CPU at the same time need a share of the cores each
  (`BackendConfig.cpuThreads`): with more ggml threads than cores all of them become very slow.
- Cancelling the coroutine that collects a flow (or calls `transcribe` / `generateText`) sets the native abort flag.
  Whisper and llama stop within one ggml graph step; diffusion stops after the denoising step in progress. The
  engine stays usable.
- `abortActiveTranscription()` / `abortActiveGeneration()` and `close()` can be called from any thread. They end the
  running call with `InferenceCancelledException`.
- Audio and image buffers are passed to native code without copies where the format allows it; nothing is written to
  temporary files.
- Native failures surface as subclasses of `InferenceException`: `ModelLoadException`, `InvalidInputException`,
  `BackendUnavailableException`, `OutOfMemoryException`, `InferenceCancelledException` and
  `NativeFailureException`. C++ exceptions never cross into Kotlin.

## Samples

- The [showcase app](samples/kggml-showcase/README.md) is a Compose Multiplatform app for Android, iOS and desktop
  that uses every module: a backend inspector, a model manager with downloads, live Whisper dictation, LLM chat with
  structured output and vision, and an image generation studio.
- The [Whisper-only sample](samples/whisper-only-minimal/README.md) is the smallest integration. CI uses it to check
  that an app depending on one engine contains no code from the others.

## Building from source

You need JDK 17, CMake 3.24+ and a C++17 compiler. Android builds also need the Android SDK and NDK; iOS and macOS
builds need macOS with Xcode.

```bash
git clone --recurse-submodules https://github.com/donfuldauer/kggml.git
cd kggml

# Native libraries for this computer (runtime and engines), with their CTest suites
kggml-runtime/native/scripts/build-host.sh
kggml-whisper/native/scripts/build-host.sh
kggml-llama/native/scripts/build-host.sh
kggml-diffusion/native/scripts/build-host.sh
kggml-upscaler/native/scripts/build-host.sh

# Kotlin tests on the JVM, against the native libraries built above (-Pkggml.werror=true: warnings are errors, as in CI)
./gradlew jvmTest -Pkggml.requireNative=true -Pkggml.werror=true

# Every Linux CI check (what pull requests must pass)
./scripts/ci-local.sh
```

Each `native/README.md` ([runtime](kggml-runtime/native/README.md), [whisper](kggml-whisper/native/README.md),
[llama](kggml-llama/native/README.md), [diffusion](kggml-diffusion/native/README.md)) covers the Android
(`build-android.sh`), Apple (`build-apple-static.sh`; all of them at once: `scripts/ios/build-apple-static.sh`) and
cross-compiled builds. The GPU add-ons are described in
[`kggml-runtime-vulkan/README.md`](kggml-runtime-vulkan/README.md) and
[`kggml-runtime-opencl/README.md`](kggml-runtime-opencl/README.md). [`docs/RELEASING.md`](docs/RELEASING.md) explains
how releases are built, signed and published to Maven Central. To measure performance (load time, transcription and
token speed, peak memory) on your own machine or device and compare a change with `main`, follow
[`benchmarks/README.md`](benchmarks/README.md).

## Contributing, security and license

- [CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up the project, the coding rules and how pull requests are
  checked.
- Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).
- [CHANGELOG.md](CHANGELOG.md) lists what changed in each release, how to upgrade and which vulnerabilities were
  fixed.
- Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

Kggml is released under the [MIT License](LICENSE). The bundled upstream libraries (ggml, whisper.cpp, llama.cpp
with libmtmd, stable-diffusion.cpp) are MIT-licensed. Some of the code they vendor uses other permissive licenses:
stb_image (MIT or public domain), miniaudio (MIT-0 or public domain), miniz (MIT, with parts under the Unlicense) and
darts-clone (BSD-3-Clause). See [NOTICE](NOTICE) for every third-party component, its license and its pinned
commit.
