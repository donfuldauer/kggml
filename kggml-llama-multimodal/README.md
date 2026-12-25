# kggml-llama-multimodal

Optional, experimental add-on of [`kggml-llama`](../kggml-llama/README.md) (#450): libmtmd, llama.cpp's projector
runtime, which gives vision-language models their image and video input (#420) and audio-language models their audio input (#297), and
text-to-speech with [`SpeechSynthesizer`](#text-to-speech) (#414, from 0.7.0 on).
It lives in its own native library so that text-only apps do not ship it: per Android ABI it is 2.50 MB (`arm64-v8a`) / 2.79 MB (`x86_64`) stripped, and `kggml-llama`
without it is 4.97 / 5.38 MB ([docs/MODULES.md](../docs/MODULES.md#binary-size)).

## Usage

```kotlin
dependencies {
    implementation(platform("com.donfuldauer:kggml-bom:<version>"))
    implementation("com.donfuldauer:kggml-llama")
    implementation("com.donfuldauer:kggml-llama-multimodal") // from 0.6.0 on
}
```

```kotlin
@OptIn(ExperimentalKggmlApi::class)
fun describe(modelPath: String, projectorPath: String, photo: ByteArray): String {
    LlamaMultimodal.install() // once per process, before an engine with a projector; idempotent and thread-safe
    return LlamaEngine(modelPath, options = LlamaEngineOptions(projectorPath = projectorPath)).use { engine ->
        val question = ChatMessage.user("What is in this picture?", listOf(LlamaImage.Encoded(photo)))
        runBlocking { engine.chatText(listOf(question), GenerationOptions(maxTokens = 96)).text }
    }
}
```

Everything else about images (markers, image sizes, sessions, cancellation) is documented in
[`kggml-llama/README.md`, "Images (VLM)"](../kggml-llama/README.md#images-vlm), and audio clips (`LlamaAudio`: PCM
formats, conversion, the 30 s chunk cost) in [`kggml-llama/README.md`, "Audio"](../kggml-llama/README.md#audio), and
video (`LlamaVideo.Frames`, from 0.7.0 on: frame sampling, frame cap, token cost) in
[`kggml-llama/README.md`, "Video"](../kggml-llama/README.md#video).

- **Without the add-on**, an engine created with `LlamaEngineOptions.projectorPath` fails before loading the model with
  an `InvalidInputException` that names `com.donfuldauer:kggml-llama-multimodal` and `LlamaMultimodal.install()`.
  Text generation, chat and embeddings never need it.
- **Versions:** the add-on checks at `install()` that it was built with the loaded `kggml-llama`
  (`InvalidInputException` otherwise); import both through `kggml-bom`.
- **Registration is explicit** (no `ServiceLoader` or reflection), the same on Android, iOS, macOS and the JVM.

## Text-to-speech

`SpeechSynthesizer` (#414, from 0.7.0 on) speaks text with **Kokoro** or **Pocket TTS** and returns mono PCM. It is an
engine of its own: it needs no `LlamaEngine`, and it registers the add-on itself (no `LlamaMultimodal.install()`). An
app that only speaks depends on the same two modules, `kggml-llama` and `kggml-llama-multimodal`, since llama.cpp runs
the models.

```kotlin
@OptIn(ExperimentalKggmlApi::class)
suspend fun speak(text: String, play: suspend (FloatArray) -> Unit) {
    SpeechSynthesizer("Kokoro-82M-F32.gguf", "mmproj-Kokoro-82M-F16.gguf").use { speech ->
        // speech.sampleRate is 24_000 for both models; play the chunks back to back.
        speech.speak(text, SpeechOptions(voice = "af_heart")).collect { chunk -> play(chunk) }
    }
}
```

- **Playback is the app's:** `AudioTrack` (`ENCODING_PCM_FLOAT`), `AVAudioEngine` or `javax.sound.sampled`; the showcase
  has all three ([`Playback.*.kt`](../samples/kggml-showcase/README.md#speak-and-voice-conversation)).
- **Text** is split into sentences and spoken one after another, so the first audio does not wait for the whole text.
  Kokoro emits a sentence at a time, Pocket TTS 0.64 s at a time. Markup is not interpreted: remove Markdown first.
- **Voices:** `supportedVoices`, the default voice first. Kokoro takes its language from the voice, or from
  `SpeechOptions.language` (e.g. `"en-gb"`). It turns only **English** text into sounds: for a voice of another language
  pass phonemes (e.g. from espeak-ng) as the text.
- **Cancellation:** cancelling the collector, `abortActiveSpeech()` and `close()` stop the model inside its compute
  graphs. The synthesizer stays usable after the first two.
- **Backends:** `AUTO` is the CPU. An explicit GPU backend is used, with the usual fallback, but speech on GPUs has not
  been measured.

| Model | License | Files | Voices | Speed¹ | Peak memory¹ |
| --- | --- | --- | --- | --- | --- |
| Kokoro-82M | Apache-2.0 | [`ggml-org/Kokoro-82M-GGUF`](https://huggingface.co/ggml-org/Kokoro-82M-GGUF): `Kokoro-82M-F32.gguf` (62 MB) + `mmproj-Kokoro-82M-F16.gguf` (208 MB) | 54 built in | real-time factor 0.76–0.86, first audio after the first sentence (4.3–4.9 s for 5 s of audio) | 565 MB |
| Pocket TTS (English) | CC-BY-4.0, attribution required | converted by you, below (159 MB + 43 MB) | built in | real-time factor 0.35–0.36, first audio after 0.6 s | 326 MB |

¹ One sentence on a 4-vCPU Intel Xeon at 2.10 GHz, not a phone ([docs/spikes/TTS.md](../docs/spikes/TTS.md)). Below 1 is
faster than real time.

**Pocket TTS** has no GGUF files published by its authors. Convert one language directory of
[`kyutai/pocket-tts-without-voice-cloning`](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning) with the
script of the llama.cpp version Kggml pins, and credit Kyutai in your app as CC-BY-4.0 asks:

```bash
python convert_hf_to_gguf.py path/to/languages/english --outfile pocket-tts.gguf
python convert_hf_to_gguf.py path/to/languages/english --mmproj --outfile mmproj-pocket-tts.gguf
```

**Voice cloning:** a Pocket TTS projector converted from the gated `kyutai/pocket-tts` weights speaks with the voice of
a recording, `SpeechOptions(speakerReference = SpeakerReference(samples, sampleRate))`: mono, a few seconds, at most
30 s (`supportsSpeakerReference`). Clone a voice only with the consent of the person who is recorded, and follow the
terms you accept with those weights. A model without built-in voices needs a speaker reference for every speech.

## How it is built

The native library is built by `kggml-llama/native` (target `kggml_llama_mtmd`, C ABI in
`include/kggml_llama_mtmd.h`): it links `libkggml_llama` for llama.cpp through the engine's internal add-on interface
(`src/kggml_llama_addon.h`, accessors only, never a shared struct layout) and carries no llama.cpp or ggml copy of
its own (`scripts/ci/audit-llama-linkage.sh`). On Apple targets its klib embeds the prelinked
`libkggml_llama_mtmd.a`, whose llama.cpp and ggml references the Kotlin/Native link resolves against the `kggml-llama`
and `kggml-runtime` klibs. On the JVM, its jar carries `kggml_llama_mtmd` and `kggml_llama_mtmd_jni` for the five
desktop platforms. Lookup: `-Dkggml.llama_mtmd.native.path` (or `KGGML_LLAMA_MTMD_NATIVE_PATH`), then the engine's
`kggml.llama.native.path` (or `KGGML_LLAMA_NATIVE_PATH`) directory when it holds them (a host build tree has both),
then `kggml.native.path`, then the jar, then `java.library.path`.

## Manual verification

Deferred to the release acceptance pass ([docs/MANUAL_VERIFICATION.md](../docs/MANUAL_VERIFICATION.md)).

### Text-to-speech on devices

1. Run the [showcase](../samples/kggml-showcase/README.md) on a mid-range Android phone, an iPhone and the desktop.
   Download **Kokoro 82M (text-to-speech)**, its projector and a chat model in the Model Manager.
2. Ask the chat for two or three sentences and press **Speak** under the answer. Repeat with a voice of another
   language group (`bf_…` for British English).
3. Expected: the words are understandable and complete, without clicks or gaps inside a sentence, and **Stop** silences
   the audio at once. A pause between sentences means that the device speaks slower than real time: note it.
4. Note the first-audio time and the speech length from the status line and the app's peak memory (Android Studio /
   Xcode memory gauge).
5. Measure the real-time factor (synthesis time / audio length) on the CPU and on GPUs. The showcase speaks on the CPU
   and does not show the synthesis time, so use the [benchmark suite](../benchmarks/README.md), whose report has
   `realTimeFactor`, `firstAudioMs` and `peakRssMb`: `python3 -I scripts/ci/benchmark.py android --serial <serial>
   --scenarios speech-kokoro-82m-f32 --backends cpu,vulkan,opencl` on the phone, and `run` with `--backends cpu,metal`
   on a Mac or `cpu,vulkan` on a PC. The suite has no iOS target: on the iPhone note only whether there are pauses
   between sentences. Compare each GPU with the CPU and put the numbers into the table above.
6. Optional, with a Pocket TTS conversion copied to the device and entered as custom paths: the same checks. The audio
   should start within about a second.
