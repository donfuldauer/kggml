# kggml-transcribe-fastconformer

Optional, experimental model-family add-on of [`kggml-transcribe`](../kggml-transcribe/README.md) (#403):
transcribe.cpp's **FastConformer** family (GGUF architecture `parakeet`), which runs NVIDIA's **Nemotron 3.5 ASR
streaming** and **Parakeet TDT v3** models. It lives in its own native library (`libkggml_transcribe_fastconformer`,
0.46 MB per Android arm64-v8a ABI) so that apps that only use Moonshine do not ship it
([docs/MODULES.md](../docs/MODULES.md#binary-size)).

## Usage

```kotlin
dependencies {
    implementation(platform("com.donfuldauer:kggml-bom:<version>"))
    implementation("com.donfuldauer:kggml-transcribe")
    implementation("com.donfuldauer:kggml-transcribe-fastconformer") // from 0.6.0 on
}
```

```kotlin
@OptIn(ExperimentalKggmlApi::class)
suspend fun openNemotron(path: String): TranscribeEngine {
    FastConformer.install() // once per process, before loading a FastConformer model; idempotent and thread-safe
    // 320 ms chunks: lower latency of the committed text than the default 1120 ms, a little less accurate.
    return TranscribeEngine(path, options = TranscribeEngineOptions(streamChunkMs = 320))
}
```

- **Without the add-on**, creating a `TranscribeEngine` for one of these models fails with a `ModelLoadException`
  naming `com.donfuldauer:kggml-transcribe-fastconformer` and `FastConformer.install()`. It is not a backend failure,
  so the engine does not fall back to another backend.
- **Stream chunk size:** a cache-aware streaming model lists the chunk sizes it was trained with in
  `TranscribeEngine.modelInfo.streamChunkSizesMs` (Nemotron 3.5 ASR: 1120, 560, 320 and 80 ms, the default first);
  `TranscribeEngineOptions.streamChunkMs` picks one. A size the model does not offer, or any size for a model with
  none to choose (Parakeet TDT v3, Moonshine), fails the construction with `InvalidInputException`.
- **Language:** Nemotron 3.5 ASR takes a locale (`SpeechOptions(language = "en-US")`, `"de-DE"`, ...); without one it
  detects the language itself. Parakeet TDT v3 detects it.
- **Versions:** the engine refuses an add-on of another Kggml version (`InvalidInputException`); import both through
  `kggml-bom`.
- **Registration is explicit** (no `ServiceLoader` or reflection), the same on Android, iOS, macOS and the JVM.

## Models

GGUF conversions of the models are published by the transcribe.cpp project (the links below); Kggml bundles none.
Each model has its own license, which applies to the model file and to what you distribute with it:

| Model | Kind | GGUF | License |
| --- | --- | --- | --- |
| [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | cache-aware streaming RNN-T, 32 language-locales | [handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf](https://huggingface.co/handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf) (Q8_0 751 MB, Q4_K_M 496 MB) | [OpenMDW-1.1](https://openmdw.ai/license/1-1/) |
| [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | offline TDT, 25 languages | [handy-computer/parakeet-tdt-0.6b-v3-gguf](https://huggingface.co/handy-computer/parakeet-tdt-0.6b-v3-gguf) | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |

**Attribution (CC-BY-4.0):** an app that ships or downloads Parakeet TDT v3 must credit it, e.g. in its licenses
screen: "Parakeet TDT 0.6B v3 by NVIDIA, licensed under CC BY 4.0
(https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)", and say whether it was modified (a quantized GGUF conversion
is a modification).

transcribe.cpp runs the other models of the family too (Parakeet TDT / RNN-T / CTC v2 and 1.1B, Nemotron Speech
Streaming EN); check each model's license before shipping it (Nemotron Speech Streaming EN, for one, is under the NVIDIA
Open Model License).

## How it is built

The library is built by `kggml-transcribe/native` (option `KGGML_TRANSCRIBE_BUILD_FASTCONFORMER`, target
`kggml_transcribe_fastconformer`, C ABI `include/kggml_transcribe_fastconformer.h`) from the same pinned
transcribe.cpp as the engine: the family's sources (`src/arch/parakeet`, and `src/arch/sortformer`, which its
multi-talker path calls) plus a private, hidden copy of the transcribe.cpp helpers they use, so it exports nothing but
its C ABI. It links the engine's library, whose add-on interface (`kggml_transcribe_addon.h`) it registers the family
with at `install()`, and ggml from `kggml-runtime`. On Apple targets its klib embeds the prelinked
`libkggml_transcribe_fastconformer.a`; on the JVM its jar carries `kggml_transcribe_fastconformer` and
`kggml_transcribe_fastconformer_jni` for the five desktop platforms (`scripts/ci/audit-transcribe-linkage.sh` audits
them).

## Manual verification

CI runs the add-on on synthetic models only. Before a release (`docs/MANUAL_VERIFICATION.md`):

1. Download `nemotron-3.5-asr-streaming-0.6b-Q4_K_M.gguf` and `parakeet-tdt-0.6b-v3-Q4_K_M.gguf` (links above), and
   build the host libraries (`./kggml-runtime/native/scripts/build-host.sh`,
   `./kggml-transcribe/native/scripts/build-host.sh`).
2. For each model, run the add-on's real-model test, which installs the add-on, transcribes whisper.cpp's
   `samples/jfk.wav` and, for Nemotron 3.5, streams it at every chunk size (1120, 560, 320 and 80 ms), printing each
   transcript (`KGGML_FASTCONFORMER ...` lines) and failing unless it contains "ask not what your country can do for
   you":

   ```bash
   KGGML_FASTCONFORMER_MODEL=/path/to/nemotron-3.5-asr-streaming-0.6b-Q4_K_M.gguf \
     ./gradlew :kggml-transcribe-fastconformer:jvmTest --tests '*JvmFastConformerTest.aRealModel*' \
       -Pkggml.requireNative=true --rerun-tasks -i | grep KGGML_FASTCONFORMER
   ```

3. Compare speed and accuracy with Whisper and Moonshine on the host: the streaming scenarios record the word error
   rate on the same clip ([`benchmarks/README.md`](../benchmarks/README.md)):

   ```bash
   python3 -I scripts/ci/benchmark.py run --set extended --scenarios \
     nemotron35-asr-streaming-q4km,nemotron35-asr-streaming-q4km-stream,parakeet-tdt-v3-q4km,parakeet-tdt-v3-q4km-stream,\
   whisper-base-en-q8,whisper-base-en-q8-stream,moonshine-streaming-small-q8,moonshine-streaming-small-q8-stream
   ```

   Note load time, real-time factor and word error rate of each in the release notes.

4. On Android and iPhone the same models run through the same `TranscribeEngine` code in the showcase, which installs
   the add-on, offers both models in its Model Manager and Nemotron 3.5's stream chunk sizes in its Whisper Studio
   (#506): follow
   [`samples/kggml-showcase/README.md` ("FastConformer models")](../samples/kggml-showcase/README.md#fastconformer-models-nemotron-35-asr-and-parakeet-tdt-v3).
