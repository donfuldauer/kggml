# Kggml Showcase

Standalone Compose Multiplatform app (`1.0.0`) for Android, iOS, and JVM Desktop that consumes the Kggml SDK via
`com.donfuldauer:kggml-bom`: from this Kggml checkout on `main`, or the published version from Maven Central at a release
tag ([samples/README.md](../README.md)). The Android app also depends on the `kggml-runtime-vulkan` and
`kggml-runtime-opencl` GPU add-ons. Screens:

| Screen | Phase | What it shows |
| --- | --- | --- |
| Hardware Backend Inspector | 1 | Compute backends (CPU, Metal, Vulkan, OpenCL, Core ML) with their GPU device names and, for an unavailable one, why (`KggmlRuntime.unavailableReason`), thread counts and version metadata from `KggmlRuntime`. |
| **Model Manager** | 4 | Curated catalog, resumable downloads, SHA-256 status, GGUF / Whisper header metadata with a peak-RAM estimate, and manual / OS low-memory eviction, with `:kggml-model-manager`. |
| **Live Whisper Dictation & Audio Studio** | 3 | Live microphone dictation and PCM file transcription with `:kggml-whisper`, or with a Moonshine streaming, Nemotron 3.5 ASR streaming or Parakeet TDT v3 model and `:kggml-transcribe` (+ `:kggml-transcribe-fastconformer`). |
| **LLM Chat, Structured Output & Vision** | 4 | Multi-turn streaming chat with a choice of chat template (the model's, a builtin format or custom Jinja), thinking switch, template variables and the rendered prompt, a tool-calling demo (calculator, clock), thread / GPU-layer controls, KV-cache snapshots, JSON-schema extraction with live validation, embeddings, in-memory VLM image analysis, recorded audio clips for audio-language models and teacher-forced token scoring with `:kggml-llama` (llama.cpp + libmtmd). **Speak** reads an answer aloud and **Talk** holds a voice conversation, with `:kggml-llama-multimodal`. |
| **Diffusion Image Studio** | 4 | Text-to-image with prompt / negative prompt, steps, CFG, seed, width / height checked against the model's size multiple, live progress, cancel and PNG export with `:kggml-diffusion`, plus **Upscale ×N** of the result with `:kggml-upscaler`. |

Every engine screen has a **Use device profile** switch (`BackendConfig.useDeviceProfile`, on by default) and, once
a model is loaded, a **Runs with:** line showing what the engine actually runs with (`InferenceEngine.backendConfig`):
backend, threads, flash attention and GPU layers, and which of them Kggml's measured profile for this device filled
in (`device profile set threads 4, flash attention on`), `device profile: no change for this device`, or `device
profile off`. When an engine did not get the backend that was asked for, a **Fallback:** line gives
`backendFallbackReason` (e.g. a GPU that failed while the model loaded), and the active line names the GPU
(`activeDeviceName`). Replacing a loaded engine (another model, backend or setting) waits for the old engine's native
memory to be released (`closeAndAwait`) before the new one loads, so two models are never resident together.

All screens run on Android, iOS and JVM Desktop. Their state lives in plain-Kotlin controllers created once in
`ShowcaseApp` (so dictation, downloads and generations keep running while another screen is shown); every engine is
behind a small interface (`Transcriber`, `ChatModel`, `ImageGenerator`, `ModelStore`) whose production adapter wraps
the SDK and whose test fake is deterministic. Native model loading and file I/O run on the I/O dispatcher, engines are
closed when the app is disposed, and cancelling a coroutine job aborts native work through the engine's abort
callback.

## Model Manager

- **Catalog** (`ModelCatalog.kt`): Whisper tiny.en, Moonshine streaming tiny Q8_0 (transcribe.cpp's GGUF, 50 MB, MIT,
  #402), NVIDIA's Nemotron 3.5 ASR streaming 0.6B Q4_K_M (496 MB, OpenMDW-1.1) and Parakeet TDT 0.6B v3 Q4_K_M (485 MB,
  CC-BY-4.0; its entry shows the attribution CC BY 4.0 requires), transcribe.cpp's GGUFs for the FastConformer add-on
  (#506), Silero VAD v6.2.0 (whisper.cpp's `ggml-silero-v6.2.0.bin`, 0.9 MB,
  MIT), Qwen2.5 0.5B Instruct Q4_K_M, SmolVLM 256M Instruct + its `mmproj` projector, Kokoro 82M
  (text-to-speech, 62 MB + a 208 MB projector, Apache-2.0, #414), SD-Turbo Q8_0 and Stable Diffusion v1.5, all public files on Hugging Face, plus the **Upscaler (ESRGAN)** Real-ESRGAN x4plus anime 6B
  (17.9 MB, BSD-3-Clause), a `CatalogSource.Direct` GitHub release asset checked against its published SHA-256.
  Each Hugging Face entry is a
  `CatalogSource.Hub` file (`HuggingFaceFile`) pinned to a commit, with the SHA-256 the Hub reports for it, so every
  download is size-checked and SHA-256 verified. Before downloading, `HuggingFaceResolver` resolves the file (commit,
  size, LFS SHA-256; kept as a `<file>.kggml.json` sidecar, so a pinned model resolves again offline); a Hub digest
  that differs from the catalog's fails the row before any byte is fetched. A `CatalogSource.Direct` URL entry (a file
  not on the Hub) without a `sha256` would be labelled **Unverified (no published SHA-256)**. No model is ever
  committed to the repository.
- **Downloads** use `ModelDownloader` (HTTP `Range` chunks into `<file>.part`). The row shows bytes, percent and a
  progress bar; **Pause** cancels the collection and keeps the `.part` file, **Resume** continues from it. Phases:
  Resolving on Hugging Face… → Downloading → Verifying SHA-256 → Installed (or Failed with the reason: Hub errors such
  as a missing file or a gated repository are named on the row; a SHA-256 mismatch deletes the partial file).
  **Delete partial downloads** removes abandoned `.part` files.
- **Verification status:** *SHA-256 verified*, *Unverified (no published SHA-256)*, *Not checked this session* (files
  found on disk at start-up) or *SHA-256 mismatch*. **Verify SHA-256** re-hashes an installed file.
- **Metadata:** installed models are inspected with `ModelInspector` (header only, weights are never loaded): format,
  architecture, name, parameter count, quantization, context length, and the **estimated peak RAM** with its weights /
  KV cache / compute / overhead breakdown. Files that are not GGUF / Whisper ggml (e.g. `.safetensors`) say so.
  **Inspect a model file** does the same for any path.
- **Use in Chat / Whisper / Diffusion** hands the installed path to the matching screen (a vision LLM also gets its
  installed projector; the Silero VAD model turns on the Whisper screen's **Silero VAD** toggle; **Use as voice** hands a
  text-to-speech model and its projector to the chat).
- **Model picker on every feature screen:** the Whisper, Chat (model and vision projector) and Diffusion screens list
  the downloaded models that fit them (installed catalog models, then other files in the model folder matched by
  extension: `.bin` for Whisper, `.gguf` for Chat with `mmproj…` files offered as projectors, `.safetensors` / `.ckpt`
  for Diffusion) next to a **Custom path** field. Picking a vision LLM also fills in its projector when that is
  downloaded; the list follows downloads and deletions in the Model Manager.
- **Loaded engines & low-memory eviction:** the Chat and Diffusion engines live in a `ResidentModelCache` (budget:
  half the physical RAM) subscribed to the platform's memory-pressure observer — `AndroidMemoryPressureObserver`
  (`onTrimMemory`), `IosMemoryPressureObserver` (memory warnings), or a manual observer on desktop. `MODERATE` trims
  idle engines to half the budget, `CRITICAL` closes every idle engine; an engine in the middle of a generation is
  never closed and an evicted one is reloaded on next use (the Chat screen says so). **Trim to half budget** and
  **Evict all idle engines** evict directly; **Simulate OS low-memory warning** emits `CRITICAL` through the platform
  observer, exactly the path a real OS signal takes. The eviction log shows the source, level and evicted engines.
- **Storage:** Android app files dir (`files/models`), iOS Application Support (`kggml/models`), desktop
  `~/.kggml/models` (override with `-Pkggml.models.dir=…` on `run`, `-Dkggml.models.dir` or `KGGML_MODELS_DIR`).

## LLM Chat, Structured Output & Vision

- **Model controls:** GGUF model and optional vision projector (`mmproj`), each picked from the downloaded models or
  given as a custom path, system prompt, compute backend, **CPU threads** (Auto or 1…), **GPU layers** (All,
  or a count; always 0 on CPU) and max tokens. **Load model / Reload with these settings** applies them right away;
  otherwise a changed setting reloads the engine on next use (the old one is closed). The card shows the backend in
  use and its GPU, threads, GPU layers, context, vision and audio support and whether the engine is resident or was evicted,
  followed by the **Runs with:** and **Fallback:** lines.
- **Chat template:** the screen never formats prompts itself. Chat, structured output and vision all call
  `LlamaEngine.chat` (experimental, #289) with the conversation as `ChatMessage`s and the `ChatOptions` of the
  **Chat template** controls:
  - **From the model** (default, `ChatTemplate.Model`): the template stored in the GGUF. The line reads *Chat
    template: from the model*, or *Model has no chat template: using ChatML* for a GGUF without one (the screen then
    passes `ChatTemplate.Builtin("chatml")`).
  - **Builtin format** (`ChatTemplate.Builtin`): one of llama.cpp's formats, listed from
    `LlamaEngine.builtinChatTemplates()` once a model is loaded (`chatml`, `gemma`, `llama3`, …).
  - **Custom Jinja** (`ChatTemplate.Jinja`): a template typed or pasted in; **Start from the model's template** copies
    `LlamaEngine.chatTemplate` into the field to edit.
  - **Thinking** (`ChatOptions.enableThinking`): *Template default* leaves `enable_thinking` undefined, *On* / *Off*
    set it for reasoning models (Qwen3, SmolLM3, …).
  - **Template variables** (`ChatOptions.templateVariablesJson`): a JSON object of extra variables, e.g.
    `{"date_string": "10 Dec 2026"}`, checked as you type.
  - **Show rendered prompt** shows `LlamaEngine.formatChat` of the conversation with the draft as the next user turn
    (or a sample *Hello!* when there is nothing yet): the text the next turn evaluates, special tokens included,
    except that a turn that no longer fits the context first drops the oldest messages (**Continue when the context
    is full**). The prompt is hidden once the draft, system prompt, conversation, model or template changes. An empty Jinja template or invalid variables disable sending and say why; an error the template itself
    raises (`InvalidInputException`) is shown in the error card.
- **Chat:** every turn passes the whole conversation (system prompt first) to `chat`, which streams
  `Flow<TokenEvent>` into an italic "streaming" bubble and stops at the model's end-of-turn token; the engine reuses
  the KV cache of the common prefix, so only the new turn is evaluated.
  **Cancel** aborts the decode natively (the partial reply is kept). **Clear** empties the conversation and the KV
  cache. The status line times each reply: `prefill 512 tok in 0.9 s (568.9 tok/s) · decode 38.2 tok/s · TTFT 0.9 s`.
  TTFT runs from the `chat` call to the first token; prefill tok/s = prompt tokens (`LlamaEngine.tokenize` of the
  whole rendered prompt, `LlamaEngine.formatChat`) / TTFT; decode tok/s = (n − 1) / (time of the last token − time of the first) over the n
  generated tokens. The prefill part is shown only when the whole prompt was evaluated: the first reply after the
  model was loaded (or reloaded) or the conversation was cleared. A later turn only evaluates the part of the prompt
  after the cached prefix, so its status line leaves the prefill out and shows decode and TTFT only.
- **Tools (#408):** the **Tools** switch offers the model a calculator and a clock (`ChatOptions.tools`, parsed by
  `kggml-llama-agent`). A reply with tool calls shows them (*Calls calculator({...})*); the app runs each one, appends
  its result as a *Tool result* (`ChatMessage.tool`) and the model answers again, up to four rounds per turn. Tools
  need a Jinja template (the model's or a custom one): with a builtin format the switch has no effect.
- **Audio clips (libmtmd, #297):** with an audio-language model and its projector (Qwen2-Audio, Ultravox, Voxtral, …;
  the card reads *audio yes*, `LlamaEngine.supportsAudio`), **Attach audio** records a clip with the Whisper Studio's
  microphone (`kggml-audio`, same permission handling: Android asks for `RECORD_AUDIO` at start, iOS on first use):
  tap to start, tap **Stop recording** to stop; the recording stops by itself at 30 s. The pending clip is shown as
  *Audio clip (12.3 s)* with **Remove**, and the next message carries it in `ChatMessage.media` as `LlamaAudio.Pcm`
  with the microphone's sample rate and channel count (libmtmd downmixes and resamples it in memory; **no audio file
  is written**). A clip without text can be sent on its own. Every later turn passes the conversation with its clips
  again, so they are re-encoded (each started 30 s costs one full encoder pass). The button stays disabled until a
  model whose projector takes audio is loaded.
- **KV-cache snapshots:** **Save KV snapshot** stores `LlamaEngine.saveSession()` bytes in memory with the
  conversation; **Restore** loads them back with `restoreSession()` and the conversation it belonged to.
- **Structured output:** a JSON schema (editable, checked live) is compiled to a GBNF grammar with
  `LlamaGrammar.jsonSchema`, and a greedy constrained generation extracts JSON from the input text. The output (also
  editable) is validated live with a small JSON parser: *Incomplete* while it is streaming, *Invalid JSON*, *Schema
  violations* (`type`, `required`, `properties`, `items`, `enum`) or *Valid JSON matching the schema*.
- **Embeddings:** cosine similarity of `LlamaEngine.embed()` vectors of two texts.
- **Vision (libmtmd):** **Photo library** / **Camera** (Android `GetContent` / `TakePicturePreview`; iOS
  `UIImagePickerController`) or, on every platform, a file path read into memory. The image is passed as
  `LlamaImage.Encoded` bytes with `LlamaEngine.MEDIA_MARKER` in the prompt; **no temporary image file is written**.
  A model without a projector reports a clear error.
- **Token scoring:** `LlamaEngine.score` (experimental, #347) evaluates a text after a context in one teacher-forced
  pass, without sampling. The context is tokenized as a prompt and the text as its continuation; the panel lists every
  token of the text with its probability and log-probability, and the model's top choices at that position
  (**Alternatives** 1–10; a token that was not the top choice is shown in the error color), plus the mean
  log-probability, the perplexity and how many tokens were the model's first choice. **Use the last chat reply** fills
  in the last exchange (the question as context, the reply as text). Scoring replaces the KV cache, so the next chat
  turn evaluates its whole prompt again.

### Speak and voice conversation

The **Voice conversation** panel of the chat (#414) uses a text-to-speech model, its projector and, for conversations, a
Whisper model. Downloaded ones are filled in.

- **Speak** under an answer plays it with `SpeechSynthesizer` (`:kggml-llama-multimodal`) while the audio is generated;
  the button turns into **Stop**. The voices of the loaded model can be stepped through. The status line shows the
  length of the speech and the time to its first audio.
- **Talk** records a question (at most 30 s; press again to send it), transcribes it with the Whisper model, sends it as
  a chat turn and speaks the answer. **Stop** ends any step. The Whisper model is closed before the chat answers; the
  voice stays loaded in the `ResidentModelCache` like the chat model.
- Playback is `AudioTrack` on Android, `AVAudioEngine` on iOS and `javax.sound.sampled` on the desktop
  (`speech/Playback.*.kt`). No audio file is written.

## Diffusion Image Studio

- **Models:** the catalog offers **SD-Turbo Q8_0** (2.0 GB, Stability AI Community License; powered by Stability AI), a
  distilled model that makes a 512x512 image in 1–4 steps without classifier-free guidance, and Stable Diffusion v1.5
  (4.3 GB, ~20 steps with CFG, i.e. about ten times the work per image: slow on phones, which run diffusion on the
  CPU). Choosing a model with settings of its own (SD-Turbo: 4 steps, CFG 1, 512x512) applies them; for a quick check
  of SD 1.5 use 256x256 and 4–8 steps.
- Model (a downloaded one, or a custom path to a `.gguf` / `.safetensors` / `.ckpt`), compute backend, prompt and negative prompt, **sampling steps**
  slider (1–50), **CFG scale** slider (1–20 in 0.5 steps), square sizes (256 / 384 / 512) or **Width** / **Height**
  steppers (up to 1024), **seed** field with **Randomize**
  and a "new random seed for every image" switch (the chosen seed is always shown, so an image can be reproduced).
- **Image size:** each model needs a width and height in multiples of its own `DiffusionModelInfo.dimensionMultiple`
  (64 for SD 1.x / 2.x / XL, 8 or 16 for Flux, SD3 and other DiT models), known once the model is loaded and shown on
  the **Active:** line. `DiffusionEngine.generate` rejects another size at once, before any native work (#304): the
  screen then shows the error, explains the multiple and offers **Snap to multiples of N**, and disables
  **Generate** until the size fits. Before a model has loaded only the SDK's minimum multiple of 8 is checked.
- **Generate** streams `DiffusionEvent.Progress` into a progress bar (`Denoising step n / N`, seconds per step) and
  renders the final RGB image. With **Live preview while denoising** (on by default, #410) it asks for
  `DiffusionPreview(DiffusionPreviewMode.PROJECTION)` and shows each step's `DiffusionEvent.Preview` (the picture
  forming, blurry and colour-approximate) below the progress bar until the result replaces it. **Cancel** stops the
  generation at the next step boundary; the engine stays loaded.
- **Sketch / edges** (#419): with a **ControlNet file** for the model (a local path; the original layout, e.g. a scribble or
  Canny ControlNet for SD 1.5) a sketch pad appears. The drawn lines become the `DiffusionControl` image of the next
  generations, or **Use the result's edges** takes the outlines of the current result instead
  (`DiffusionImages.cannyEdges`), e.g. to paint the same scene in another style. **Control strength** (0–2, default 0.90)
  says how closely the picture follows, **Clear** removes the control image.
- **Upscale ×N** (#292, `:kggml-upscaler`): once an upscaler model is installed (the catalog's Real-ESRGAN x4plus
  anime 6B, or a `.pth` in the model folder; **Use for upscaling** in the Model Manager picks one), the result gets an
  **Upscale ×4** button (the factor the model reports). The upscaler is leased from the same evictable resident cache
  as the engines, hands the RGB pixels to `ImageUpscaler.upscale` without a copy, shows `Upscaling tile n / N`, stops
  at the next tile on **Cancel**, and replaces the result with the upscaled image (e.g. 512x512 to 2048x2048), so
  **Export PNG** saves that.
- **Export PNG** encodes the image with a small pure-Kotlin PNG encoder (`PngEncoder`: stored deflate, CRC-32,
  Adler-32) and writes it to the path in the field (default: `~/Pictures` on desktop, the app's external
  `Pictures` dir on Android, Documents on iOS).

## Live Whisper Dictation & Audio Studio

- **Live dictation:** microphone PCM is captured in memory by
  [`kggml-audio`](../../kggml-audio/README.md)'s `MicrophoneCapture` (Android `AudioRecord`, iOS `AVAudioEngine`,
  desktop `javax.sound.sampled`; 16 kHz mono, or the nearest format the device delivers). On iOS the app asks for
  microphone permission first. Chunks are streamed as a `Flow<FloatArray>` straight into
  `WhisperEngine.transcribeStream`, which resamples and downmixes them natively when needed. **No WAV or other
  temporary file is ever written.**
- **Transcript:** the unstable `PartialHypothesis` of the turn in progress is shown in italics with its lag behind the
  microphone (captured audio minus the hypothesis end; target < 400 ms). Each `CommittedSegment` is appended as a
  locked, timestamped line (`m:ss.s → m:ss.s`). **Stop** ends capture and commits the last turn; **Cancel**
  abandons the stream.
- **Waveform visualizer:** a scrolling bar chart of the RMS level of the most recent chunks.
- **Backend switcher:** `Auto`, `CPU`, `Metal`, `Vulkan`, `OpenCL`, `Core ML`. Selecting a backend while a model is loaded and
  idle reloads it right away (`WhisperEngine.reinitialize`); the line below shows the backend actually in use, its GPU
  (`activeDeviceName`) and `use_gpu`, and, when the engine fell back, a **Fallback:** line with
  `backendFallbackReason`, plus the **Runs with:** line. A backend change keeps the engine
  (`WhisperEngine.reinitialize`, which takes the configuration as given), while switching **Use device profile** opens
  the model again, since the profile is applied when an engine is created. Unavailable backends fall back (Core ML → Metal → CPU, Vulkan → CPU, OpenCL → CPU). On Android `Auto` is
  the CPU (see the root README, "Whisper and llama on Android GPUs").
- **iOS background stress toggle:** by default the studio installs a `WhisperBackgroundFallback` that observes the
  app lifecycle (`observeAppLifecycle`) and moves the engine to `CPU_ONLY` while the app is in the background, also when
  the app went there while the model was still loading. Every transcription first waits for that switch
  (`awaitReady`, experimental API); if it failed, the studio shows why and transcribes nothing instead of using the
  GPU, and live dictation stops (#554). The voice conversation does the same. With **Background stress test** on, the studio's fallback is
  removed so the selected backend keeps running in the background: `CPU` keeps transcribing, while `Metal` runs into
  iOS revoking GPU access (the stream ends with an in-band error, or iOS aborts the process).
- **File transcription:** a WAV file (16-bit PCM or 32-bit float, any rate / channel count) or raw 16 kHz mono
  16-bit PCM is read into memory and transcribed in one pass with `WhisperEngine.transcribe(…, onEvent)` (#409,
  experimental API): a progress bar fills as each 30 s decoder window starts, and every segment is appended as soon
  as whisper.cpp finalizes it; **Cancel** stops the decode and keeps the segments shown so far. The status line reads
  `Transcribed 11.0 s in 0.62 s (RTF 0.06) · 16000 Hz, 1 ch · N segment(s)`: the audio duration, the wall time of
  `transcribe` and the real-time factor (transcribe time / audio duration).
  With a multilingual model the transcript header reads `Detected language: de 87.5 %`: the language the model
  detected (`TranscriptionResult.language` and `languageProbability`, experimental API).
- **Detect language:** detects the spoken language of the audio file without transcribing it
  (`WhisperEngine.detectLanguage`, its first 30 s) and lists the three most likely languages with their probabilities.
  It needs a multilingual model (not `.en`); on an English-only model the error card explains that.
- **Word timestamps** (off by default, #303): requests `TranscriptionOptions(timestamps = TimestampOptions())` for file
  transcription and, through `StreamingOptions.transcription`, for live dictation. Each file segment and each committed
  live segment then lists its words with their start times (`m:ss.cc`); words with a probability below 0.5 are dimmed.
- **Fit encoder window** (off by default, #399): live dictation encodes each turn and partial hypothesis with
  `WhisperEncoderWindow.FitAudio()`, a window fitted to its audio instead of Whisper's fixed 30 s (experimental API;
  root README, "Shorter encoder window for live dictation"). Turns finish sooner on base and larger models; tiny.en
  can repeat words with it.
- **Silero VAD** (off by default, #302; experimental API, root README, "Voice activity detection (Silero)"): disabled
  until the catalog's **Silero VAD v6.2.0** model is downloaded in the Model Manager. Once it is, every Whisper model is
  opened with `WhisperEngineOptions(vadModelPath = …)` (a model loaded before the download is opened again the first
  time Silero VAD is used). File transcription then decodes only the detected speech
  (`TranscriptionOptions(vad = SileroVadOptions())`; the status line adds `Silero VAD: N speech region(s)`), and live
  dictation detects turns with `StreamingOptions(vad = VadConfig(detector = VadDetector.Silero()))` instead of the
  energy threshold, which holds up far better in background noise.
- **Moonshine streaming** (#402, `:kggml-transcribe`, experimental API): a Moonshine streaming GGUF (the catalog's
  **Moonshine streaming tiny Q8_0**, or any `.gguf` with `moonshine` in its name in the model folder) is opened with
  `TranscribeEngine` instead of `WhisperEngine` (`SpeechTranscriberFactory`). Live dictation then streams into one
  native stream per speech turn (`SpeechStreamOptions(vad = SpeechVadConfig())`): committed text appears while you
  speak, not only after a pause. **Transcribe file** streams the file through the same gate, so a recording longer
  than one Moonshine decode (81.92 s) works and its segments appear as they are decoded. Word timestamps, the fitted encoder window, Silero VAD, beam search and language
  detection are Whisper features and are ignored (turning Silero VAD on never reloads a Moonshine model; Detect language
  says that the model does not detect languages and names the one it transcribes, English); the iOS
  background fallback is Whisper's only.
- **FastConformer: Nemotron 3.5 ASR and Parakeet TDT v3** (#506, `:kggml-transcribe-fastconformer`, experimental API):
  a FastConformer GGUF (the catalog's two models, or any `.gguf` in the model folder whose name says `parakeet`, or
  `nemotron` with `asr` or `speech`; NVIDIA's Nemotron LLMs stay with the Chat screen) first installs the add-on
  (`FastConformer.install()`, once per process) and then opens `TranscribeEngine` like Moonshine. Once a Nemotron 3.5
  ASR model is loaded, a **Stream chunk size** picker offers the chunk sizes it was trained with
  (`TranscribeModelInfo.streamChunkSizesMs`: 1120 ms, its default, 560, 320 and 80 ms); choosing one opens the model
  again with `TranscribeEngineOptions(streamChunkMs = …)`: smaller chunks commit text sooner, larger ones are more
  accurate. Another model forgets the choice. Parakeet TDT v3 is an offline model with no chunk size to choose: live
  dictation transcribes it turn by turn. Both detect the spoken language themselves; the other Whisper options are
  ignored as for Moonshine.

## Running

```bash
# Desktop, pre-filling the Whisper model path and choosing the Model Manager directory
# (default ~/.kggml/models; pass -Pkggml.{whisper,llama,diffusion}.native.path=... for desktop engines)
cd samples/kggml-showcase
./gradlew run -Pkggml.whisper.model=/path/to/ggml-tiny.en.bin -Pkggml.models.dir=/path/to/models

# Android (published AARs bundle the native libraries; grant microphone permission when asked)
./gradlew :androidApp:installDebug
```

Android needs the `INTERNET` permission (declared) for downloads; the camera uses the system camera app
through `TakePicturePreview`, so no `CAMERA` permission is declared.

iOS: `iosApp/iosApp.xcodeproj` is the Xcode host app (UIKit app delegate hosting the Compose UI, product
`KggmlShowcaseApp`). Its first build phase runs `iosApp/scripts/xcode-kotlin-framework.sh`, which compiles the static
`KggmlShowcase.framework` (`embedAndSignAppleFrameworkForXcode`). Kggml's native code comes in with it: the Apple klibs
of `kggml-runtime` and the engines carry their static libraries, so the app links only that framework plus system
frameworks (Metal, MetalKit, Accelerate, CoreML, Foundation, `libc++`). Against this checkout (`kggml.sdk=checkout`),
build its Apple static libraries first (`./scripts/ios/build-apple-static.sh`); the iOS link tasks fail early naming
that script when they are missing:

```bash
open samples/kggml-showcase/iosApp/iosApp.xcodeproj
```

Pick a simulator, or your iPhone after choosing your team under *Signing & Capabilities* (`DEVELOPMENT_TEAM` is left
empty), and run; `../../scripts/ios/build-sample-apps.sh all kggml-showcase` builds it unsigned from the command line,
as CI does. `Info.plist` declares `NSMicrophoneUsageDescription`, `NSCameraUsageDescription` (VLM camera) and
`UIBackgroundModes` = `audio` (background dictation). Models are downloaded in the Models tab (stored in Application
Support/kggml/models); a `ggml-tiny.en.bin` added to the app target as a resource is pre-filled as the Whisper model.

## Automated tests

```bash
cd samples/kggml-showcase
./gradlew desktopTest                          # state + Compose UI + runtime inspector tests
./gradlew testAndroidHostTest                  # the same commonTest on Android (Robolectric)
./gradlew :androidApp:testDebugUnitTest        # MainActivity tests on Android (Robolectric)
./gradlew iosSimulatorArm64Test                # macOS (Kggml's native code comes with the klibs)
../../scripts/ci/run-android-instrumented.sh   # on a device / emulator, real native libraries
```

The controller and Compose UI tests use deterministic fakes (no native libraries, network or model files) and live
in `commonTest`, so they run on desktop, the iOS simulator, Android local unit tests (Robolectric) and Android devices
(every UI test extends `UiTestBase`, which carries `@RunWith(AndroidJUnit4)` on Android).
`RealEngineEndToEndUiTest` drives the same UI through the production engine factories, runtime inspector and disk
store with the synthetic model fixtures (`TinyWhisperModel`, `TinyLlamaModel`): it skips where the native
libraries do not load (Robolectric, desktop without engine native paths) and fails with `-Pkggml.requireNative=true`.

- **commonTest** (desktop, iOS simulator, Android local and instrumented):
  - `WhisperStudioControllerTest` (`WhisperFakes.kt`): start / stop / cancel, backend switching and reload, partial
    vs. committed rendering, file transcription and its timing status (virtual clock), the detected language of the
    transcript and Detect language, model-load / microphone / in-band stream errors, background stress, Silero VAD
    (energy vs. Silero detector, `TranscriptionOptions.vad`, the toggle disabled without the VAD model).
  - `SpeechTranscriberFactoryTest`: Moonshine and FastConformer GGUFs open `TranscribeEngine` (FastConformer after
    installing its add-on; an add-on that fails to load fails the load), every other model `WhisperEngine` (#402, #506).
  - `WhisperStudioStreamChunkTest`: the stream chunk size picker (#506): the loaded model's sizes with its default
    selected, a choice reopening the model with `streamChunkMs`, another model going back to its default.
  - `ModelManagerControllerTest` (`ModelFakes.kt`, an in-memory `ModelStore` with scripted `DownloadEvent`s): scan of
    installed / partial files, progress → verify → install → inspect, pause and resume from the `.part` file,
    SHA-256 mismatch, network failure, re-verification, delete / clear partials, "use", path inspection, manual and
    simulated-OS eviction (leased engines survive).
  - `ModelChoicesTest`: which downloaded files each screen's model picker offers (kinds, other files by extension,
    projector pairing). `ModelPickerUiTest`: the pickers on the Whisper, Chat and Diffusion screens (choose, custom
    path, vision LLM + projector reaching the engine, nothing downloaded, live update after a download / delete).
  - `LlmChatControllerTest` (`LlmFakes.kt`): multi-turn streaming with the whole conversation passed to `chat`
    (system prompt first), the model's own template or the ChatML fallback for a model without one, cancel mid-stream,
    in-band and load errors, thread / GPU-layer / backend reloads, snapshot save / restore, clear, eviction and
    reload, JSON-schema extraction (grammar, greedy, live validation, schema violations, invalid schema), embedding
    similarity, VLM bytes from a path / gallery / camera, missing projector. `LlmChatAudioTest`: **Attach audio**
    (enabled only with a microphone and a model that takes audio, record / stop, the 30 s cap, the clip reaching
    `chat` as `LlamaAudio.Pcm` in the capture's rate and channels, a clip alone, remove, microphone errors, an empty
    recording).
  - `SpeechControllerTest` (`SpeechFakes.kt`): speaking an answer, voices, Stop while answering and speaking, a voice
    conversation from the microphone to the speech, the 30 s cap, silence, a missing chat model, errors, another model
    and close while speaking. `SpeechUiTest`: the **Speak** / **Stop** button, the voice panel, a conversation, **Use as
    voice**.
  - `LlmChatTimingTest`: prefill / decode / TTFT status (virtual clock); the prefill only when the whole prompt was
    evaluated (first reply after a load or **Clear**, not after a cached turn, a restored snapshot or an extraction);
    a failing token count still ends the streaming reply.
  - `LlmChatToolsTest`: the tools demo (#408): calls run and their results reach the next round, the round cap, no
    tools with a builtin format, the calculator.
  - `LlmChat030FeaturesTest`: template choice, thinking and variables reaching every `chat` call, builtin formats
    from the model, custom Jinja (required, copied from the model), template errors, the rendered prompt, token
    scoring and the last-reply shortcut, the device-profile switch with the applied configuration and `closeAndAwait`
    of the replaced engine, and the fallback reason. `TokenScoringTest`: rows of a `score` result mapped to tokens,
    perplexity, template settings to `ChatOptions`. `EngineConfigTest`: the **Runs with:** line.
  - `DiffusionStudioControllerTest` (`DiffusionFakes.kt`): parameter clamping, progress then image, seed handling,
    cancel mid-generation, in-band / load / parameter errors, sizes checked against the model's multiple and snapped,
    device profile, fallback reason, backend reload with `closeAndAwait`, eviction, PNG export and its failure, and
    "Upscale" with a fake upscaler (tile progress, the result replaced and exported, cancel, errors, the action
    hidden without an upscaler model or a result).
  - `JsonValidationTest`, `PngEncoderTest` (decodes the PNG and checks every CRC / Adler-32),
    `FormatTest`.
  - Compose UI (`runComposeUiTest` with `UiTestSupport.kt`'s `FakeShowcase`): `ModelManagerUiTest`, `LlmChatUiTest`,
    `DiffusionStudioUiTest`, `WhisperStudioUiTest`, `ShowcaseAppUiTest` (every screen reachable, work continues
    across navigation).
  - `RealEngineEndToEndUiTest` (real SDK): runtime inspector, WAV file and live (48 kHz stereo) transcription, LLM
    load / streamed reply / KV snapshot, embeddings and grammar-constrained extraction, a builtin chat template's
    rendered prompt and token scoring, GGUF header inspection, and a typed diffusion load error, all on `CPU_ONLY`.
- **desktopTest**: `DiskModelStoreDesktopTest` (real file system, synthetic GGUF header), `PngExportImageIoDesktopTest`
  (the PNG encoder read back by `javax.imageio`), `PlaybackDesktopTest` (16-bit PCM conversion) and
  `KggmlRuntimeInspectorDesktopTest`.

## macOS

On a Mac the showcase runs as the JVM desktop app (`./gradlew run`), with the `macos-aarch64` natives of the Kggml
jars and Metal. There is no Kotlin/Native `macosArm64` build of the showcase: Compose Multiplatform supports macOS
native only experimentally, and the JVM app already covers macOS with the same engines. The Kotlin/Native macOS klibs
(published for every module since 0.6.0, #93) are exercised by the SDK's own `macosArm64Test` suites and by the
`whisper-only-minimal` sample's Kotlin/Native macOS command-line executable
([whisper-only-minimal, "macOS (Kotlin/Native)"](../whisper-only-minimal/README.md#macos-kotlinnative), #372).

## Manual verification (deferred to the final acceptance pass)

These need a person and real hardware, so they are listed in [`docs/MANUAL_VERIFICATION.md`](../../docs/MANUAL_VERIFICATION.md).

### Model Manager: real downloads on devices

1. Install the showcase on a physical Android phone (`(cd samples/kggml-showcase && ./gradlew :androidApp:installDebug)`)
   and on an iPhone (host app as above); open **Models**.
2. **Download** *Qwen2.5 0.5B Instruct Q4_K_M*. Expected: bytes / percent / progress bar advance; the row ends in
   *Resolving on Hugging Face…* first, then *Installed* with *SHA-256 verified*, a SHA-256 prefix, and metadata (`GGUF v3 · qwen2`,
   ~0.49 B parameters, `Q4_K_M`, a peak-RAM estimate).
3. Start *SmolVLM 256M*, press **Pause** at ~30%, then **Resume**: the percentage continues from where it stopped (not
   from 0). Repeat with airplane mode turned on mid-download (the row shows the error and stays resumable), then off
   and **Resume**. Kill the app mid-download, relaunch: the row shows *Paused (resumable)* with the `.part` size.
4. **Verify SHA-256** on an installed model and compare the digest with the "SHA256" shown on the file's Hugging Face
   page.
5. **Use in Chat** on the LLM: the Chat screen opens with the path filled in.

### Model Manager: OS low-memory eviction on devices

1. On Android, load a model in **Chat** (send one message), go to **Models**: one engine is resident. Run
   `adb shell am send-trim-memory com.donfuldauer.kggml.samples.showcase RUNNING_CRITICAL`. Expected: the eviction
   log shows `OS memory-pressure signal: CRITICAL → evicted llm:…`, the engine list is empty, the Chat card says
   *Evicted from memory*, and the app's RSS (`adb shell dumpsys meminfo …`) drops by roughly the model size. Sending a
   new chat message reloads the model and works.
2. Repeat with `RUNNING_MODERATE` with two engines loaded (Chat + Diffusion): only the least recently used one is
   closed if both exceed half the budget.
3. On iOS: Simulator → Device → Simulate Memory Warning (and on a device under memory pressure): same result.
4. Start a long generation and send the signal while it runs: the generation completes (leased engines are never
   evicted) and the engine is evicted only on a later signal.

### LLM Chat, structured output and vision on hardware

1. Desktop (macOS Metal, Linux Vulkan / CPU), Android and iPhone with *Qwen2.5 0.5B Instruct*, *Gemma 3 1B* and
   *Llama 3.2 1B*: the chat-template line reads *Chat template: from the model*; hold a 3-turn conversation.
   Expected: coherent streamed replies that end at the end of the turn (no template markers such as `<|im_end|>` in
   the text); the second turn starts streaming faster than the first (prefix reuse). **Cancel** mid-reply stops
   within ~1 token.
2. Set **CPU threads** to 2 and **GPU layers** to 0, **Reload**: the card shows the new values and generation still
   works (slower); set **CPU** backend: card shows `CPU (GPU off)`.
3. **Save KV snapshot**, send two more turns, **Restore**: the conversation returns to the snapshot and the next reply
   is consistent with it.
4. **Chat template controls** (#371) with *Qwen3 0.6B* or another reasoning model: **Show rendered prompt** shows the
   model's template with the system prompt and the draft; **Thinking: Off** removes the `<think>` block from replies,
   **On** brings it back; **Builtin format → chatml** and **Custom Jinja → Start from the model's template** chat
   normally. On **Token scoring**, the default *The capital of France is* / *Paris…* scores *Paris* as the top choice
   with a low perplexity, and an unlikely text (*…is Banana.*) scores far higher.
5. **Structured output** with the default schema: output is valid JSON `{"name": "Maria", "age": 34, "city": "Lisbon"}`
   (or equivalent) and the validation line reads *Valid JSON matching the schema*.
6. **Embeddings**: the default pair scores clearly higher than "The cat sat on the mat." vs "Quarterly revenue
   grew 4%.".
7. **Vision** with *SmolVLM 256M* + its projector: pick a photo from the library and take
   one with the camera; **Analyze image** describes each correctly. Confirm no image file appeared in the app's cache /
   temp directories (Android `adb shell run-as … ls cache files`, iOS app container `tmp/`).
8. **Attach audio** (#297) with an audio-language model + its projector (e.g. *Ultravox* or *Qwen2-Audio* GGUFs with
   their `mmproj`) on desktop, Android and iPhone: the card reads *audio yes*; record a spoken question of ~5 s, stop,
   send with *What is said in this clip?*: the reply reflects what was said. Record for longer than 30 s: the recording
   stops by itself and the chip reads *Audio clip (30.0 s)*. No audio file appears in the cache / temp directories.
9. **Tools** (#408) with *Qwen3 0.6B* (or Qwen2.5 / Llama 3.2 Instruct) on desktop, Android and iPhone: turn **Tools**
   on and ask *What is 17.5 * 4 + 3, and what time is it?*: the reply shows *Calls calculator(...)* and
   *Calls current_time()*, two *Tool result* bubbles (*73* and the current UTC time) and an answer that uses them.
   With **Tools** off the same question is answered in prose without calls.

### Diffusion Image Studio on hardware

1. Desktop (Metal / Vulkan / CPU), Android and iPhone with *Stable Diffusion v1.5* (or an SD 1.5 GGUF): 20 steps,
   CFG 7, seed 42, 512×512. Expected: the progress bar advances `0 … 20`, a coherent image of the prompt appears.
2. Generate again with seed 42: the same image. **Randomize** gives a different one, and the shown seed reproduces it.
3. Start a 50-step generation and **Cancel** at ~step 10: it stops within one step; a new generation works.
4. **Export PNG** and open the file in an image viewer: identical to the on-screen image.
5. Sizes and device profiles (#371): with *SD-Turbo* set width 320 and generate: the **Active:** line reads *sizes in
   multiples of 64* and a 320×512 image is made. On a Galaxy S22+ (Adreno 730) choose **Vulkan**: the load falls back
   to the CPU and a **Fallback:** line explains why, with no crash. Turn **Use device profile** off and on: the
   **Runs with:** line changes accordingly and the app's memory does not hold two engines at once (`adb shell dumpsys
   meminfo`).

### Live dictation latency and multi-minute continuity

1. Run the showcase on a desktop (or Android device) with `ggml-base.en.bin` or `ggml-tiny.en.bin` and the `Auto`
   backend.
2. Open **Whisper**, press **Start dictation** and read a text aloud continuously for at least **three minutes**,
   with occasional pauses.
3. Expected: the waveform moves with your voice; italic partial text appears while you speak and its reported lag
   stays mostly **below 400 ms** on a GPU backend; each pause locks a punctuated, timestamped committed line; the
   timestamps keep increasing across the whole run (including past 30 s windows) and wording stays consistent
   across pauses (prompt carry-over).
4. Press **Stop**: the last sentence is committed and the status reads `Completed: N segment(s), … of audio`.
5. Confirm nothing was written to disk, e.g. on desktop compare `find "$TMPDIR" /tmp -newer <marker> -name '*.wav'`
   before and after the run (expected: no new files).

### Live dictation with a fitted encoder window

1. Run the showcase on a mid-range Android phone with `ggml-base.en.bin` (and, if available, `ggml-small.en.bin`) and
   the `CPU` backend.
2. Open **Whisper** with **Fit encoder window** off, press **Start dictation** and read a short paragraph, pausing
   after each sentence. Press **Stop** and wait until the status reads **Idle** (the toggle is disabled while
   dictation runs).
3. Turn **Fit encoder window** on, press **Start dictation** again and read the same paragraph the same way, then
   press **Stop**.
4. Expected: with the toggle on, each sentence's committed line appears noticeably sooner after the pause (the
   partial hypothesis lag is lower), and the committed text matches the run with the toggle off, with no repeated or
   invented words at the end of a sentence.

### Live dictation with Moonshine streaming

1. Run the showcase on a mid-range Android phone and an iPhone, download **Moonshine streaming tiny Q8_0** in the Model
   Manager and press **Use in Whisper**.
2. Press **Start dictation** and read a paragraph aloud, pausing after some sentences; then press **Stop**.
3. Expected: committed text grows while you are still speaking (not only after a pause), the italic partial text
   follows your voice, a pause commits the rest of the sentence, and **Stop** ends the stream at once with a
   `Completed` status. Compare with `ggml-tiny.en.bin` on the same paragraph: the Moonshine text appears sooner.

### FastConformer models: Nemotron 3.5 ASR and Parakeet TDT v3

1. Run the showcase on a mid-range Android phone and an iPhone (and on the desktop), download **Nemotron 3.5 ASR
   streaming 0.6B Q4_K_M** and **Parakeet TDT 0.6B v3 Q4_K_M** in the Model Manager, and check that Parakeet's entry
   shows its CC BY 4.0 attribution.
2. Press **Use in Whisper** on Nemotron 3.5 ASR, then **Start dictation** and read a paragraph aloud, pausing after
   some sentences; press **Stop**. Then pick each **Stream chunk size** in turn (1120, 560, 320 and 80 ms; the model is
   opened again each time) and dictate the same paragraph.
3. Transcribe whisper.cpp's `samples/jfk.wav` with **Transcribe file** on both models.
4. Expected: both models load without a `ModelLoadException` (the add-on is installed), the file transcript contains
   "ask not what your country can do for you", Nemotron's committed text grows while you speak and appears sooner at
   smaller chunk sizes (80 ms: soonest, possibly a little less accurate), and Parakeet's dictation commits each sentence
   after its pause. Note the load time and the transcription status line of each model and chunk size.

### Speak and voice conversation on devices

1. Run the showcase on a mid-range Android phone, an iPhone and the desktop. Download **Whisper tiny.en**, the Qwen2.5
   0.5B chat model, **Kokoro 82M (text-to-speech)** and its projector in the Model Manager.
2. Open the chat, press the talk button, ask a question aloud and press the button again.
3. Expected: the question appears as your message, the answer streams in and is then spoken; the stage line names each
   step. **Stop** ends listening, answering and speaking at once. A second question works without loading the voice
   again.
4. Say nothing and send: the status reads **Heard nothing** and the chat stays unchanged. Deny the microphone: the panel
   shows the error.
5. On the phones: other apps' audio comes back after the speech, and the app does not run out of memory with the chat
   and speech models loaded.

### File transcription progress on a long recording

1. Run the showcase on a mid-range Android phone and an iPhone with `ggml-base.en.bin` (CPU backend) and copy a
   speech recording of 5 to 10 minutes (WAV, any rate) to the device.
2. Open **Whisper**, enter the file's path and press **Transcribe file**.
3. Expected: the progress bar below the activity line advances in steps (one per 30 s of audio) while segments appear
   one after another under **File transcript**, long before the status line reports the finished transcription; the
   final transcript has the same lines as the live ones.
4. Run it again and press **Cancel** after a few segments: the decode stops within about a second (the activity
   returns to **Idle**, the status reads **Cancelled**) and the segments shown so far stay.

### iOS background stress: `CPU_ONLY` vs. Metal

1. Build the iOS host app as above (with the `audio` background mode) and install it on a **physical iPhone**.
2. Select **CPU**, turn **Background stress test** on, start dictation, speak, and lock the phone / switch apps
   for 30 s while still speaking. Return: committed lines covering the background period are present and no error
   is shown.
3. Select **Metal**, keep the toggle on and repeat. Expected: the stream fails (in-band error card, e.g. a Metal /
   cancelled error) or iOS terminates the app — demonstrating why the fallback exists.
4. Turn the toggle off (fallback installed), keep **Metal** and repeat: the app is never terminated. If a GPU decode
   was running at the moment of backgrounding it is aborted and the stream ends with an `InferenceCancelledException`
   error card; otherwise dictation continues on the CPU in the background. On return the engine is back on Metal
   and a new dictation works normally.
5. Run the app from Xcode, so that iOS does not suspend it and its log is visible. Keep the toggle off, select
   **Metal**, start a file transcription with a large model and switch apps at once, while the model is still loading.
   Within 30 s, still in the background, the Xcode console shows whisper.cpp loading the model a second time with
   `use gpu    = 0`. Return: the app was not terminated, the transcript completes, and the console shows another load
   with `use gpu    = 1`.

### Metal on the iOS simulator and on an iPhone

With the showcase on an SDK release that includes #242 (0.6.0 or later):

1. Run the iOS host app in an **iPhone simulator**. In the Backend Inspector, Metal is listed as compiled but not
   available, and the Xcode console shows one `kggml: warning: Metal device '...' is not offered: the iOS simulator's
   Metal device ...` line. In the Whisper and LLM screens select **Auto**, then **Metal**: each loads on `CPU_ONLY`, Whisper
   transcribes without the app crashing, and llama's reply is readable text, not `!!!!…`.
2. Install the same build on a **physical iPhone**. Metal is available in the Backend Inspector, no such warning is
   logged, and **Auto** loads Whisper on Core ML or Metal and llama on Metal, as before.

### GPU fallback reasons on Android phones

With the showcase on an SDK release that includes #244 (0.6.0 or later), run `adb logcat -s kggml` while you test:

1. On a **Pixel 10 or later** (PowerVR GPU): the Backend Inspector lists Vulkan as compiled but unavailable, with
   `PowerVR excluded (set KGGML_VULKAN_ALLOW_POWERVR=1 to allow): PowerVR ...` below it, and logcat shows one
   `Vulkan device 'PowerVR ...' is not offered` line. In the Whisper studio select **Vulkan** and load a model: the
   line under the backend chips reads `Active: CPU`, followed by `Fallback: PowerVR excluded ...`, and logcat shows one
   `GPU_VULKAN requested, using CPU_ONLY: PowerVR excluded ...` line.
2. On a **Galaxy S22+** (Adreno 730): the Backend Inspector lists Vulkan with `Adreno (TM) 730`. In the Whisper studio
   select **Vulkan**: when the Vulkan warm-up fails (#219), the studio shows `Active: CPU` and `Fallback: Vulkan
   backend failed the load-time warm-up: ...`, and logcat shows the matching `GPU_VULKAN requested, using CPU_ONLY`
   line. When it succeeds, the line reads `Active: Vulkan on Adreno (TM) 730` and no fallback is shown.
