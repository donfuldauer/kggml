# kggml-transcribe

Streaming speech-to-text on device with [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (MIT) on the
shared `kggml-runtime` ggml (#402). `TranscribeEngine` runs Moonshine streaming models (MIT): live audio is decoded as
it arrives and text is committed as it becomes stable, instead of Whisper's fixed 30 s windows. The engine implements
the engine-neutral `SpeechToTextEngine` of `kggml-core-api`, so the same code runs on `kggml-whisper` too
(`WhisperEngine.asSpeechToTextEngine()`).

The API is experimental (`@ExperimentalKggmlApi`, see the root README, "Versioning and API stability").

```kotlin
dependencies {
    implementation(platform("com.donfuldauer:kggml-bom:<version>"))
    implementation("com.donfuldauer:kggml-transcribe") // from 0.6.0 on
}
```

## Usage

```kotlin
@OptIn(ExperimentalKggmlApi::class)
suspend fun dictate(microphone: Flow<FloatArray>) { // 16 kHz mono; pass the real rate / channels otherwise
    TranscribeEngine("/models/moonshine-streaming-tiny-Q8_0.gguf").use { engine ->
        engine.transcribeStream(microphone, sampleRate = 16_000, options = SpeechStreamOptions(vad = SpeechVadConfig()))
            .collect { event ->
                when (event) {
                    is TranscriptionEvent.CommittedSegment -> print(event.text) // append-only
                    is TranscriptionEvent.PartialHypothesis -> println("… ${event.text}")
                    is TranscriptionEvent.Completed -> println()
                    is TranscriptionEvent.Error -> throw event.exception
                    else -> Unit
                }
            }
    }
}
```

- `TranscribeEngine(modelPath, backendConfig, options)` loads the model on the engine's own thread. Every engine is an
  ordinary `AutoCloseable` object with its own single-threaded dispatcher; several engines (and other Kggml engines)
  run concurrently.
- `transcribe(samples, sampleRate, channels)` transcribes a whole recording at once; Moonshine reports no timestamps,
  so its one segment spans the input.
- `transcribeStream(audioFlow, ...)` feeds the audio to one native stream in steps of at least 100 ms. Committed text
  arrives as `CommittedSegment` events (never revised; a segment spans the audio fed since the previous one), the rest
  of the hypothesis as `PartialHypothesis` (at most every `SpeechStreamOptions.partialIntervalMs`), then `Completed`.
- With `SpeechStreamOptions.vad`, the energy gate of `kggml-core-api` splits the audio into speech turns: each turn ends
  the native stream (its remaining text is committed) and the silence between turns is skipped (a turn keeps its
  pre-roll and trailing silence). This bounds the decode cost, which
  grows with the length of a stream; without it the stream runs until the audio ends.
- One Moonshine decode covers at most 81.92 s of audio (the model's position table, transcribe.cpp's `max_audio_ms`).
  `transcribe` rejects a longer recording with `InvalidInputException` (split it, or stream it with a VAD); a stream
  continues in a new native stream after 81.92 s, so a word at that boundary can be cut. Use the VAD for dictation.
  FastConformer models have no such limit, but the memory of one decode grows with the length of its audio.
- Moonshine may revise text it has already committed (a comma, a capital letter). Committed text is never rewritten:
  the rest of that native stream is reported as a partial hypothesis and committed when the stream (or VAD turn) ends.
- Any sample rate from 1 kHz to 384 kHz and up to 8 interleaved channels are converted to 16 kHz mono by the runtime's
  resampler. A sample that is not finite fails the call with `InvalidInputException`.
- Cancelling the collector, `abortActiveTranscription()` or `close()` stops the native decode at its next step.

## Models

This build compiles transcribe.cpp's `moonshine_streaming` family only (`TranscribeEngine.nativeInfo().families`); other
families are add-ons. NVIDIA's FastConformer models (Nemotron 3.5 ASR streaming, Parakeet TDT v3) need
[`kggml-transcribe-fastconformer`](../kggml-transcribe-fastconformer/README.md) and `FastConformer.install()`; its
README lists the models with their licenses and the attribution Parakeet TDT v3 (CC-BY-4.0) requires.
Converted GGUF files of Useful Sensors' Moonshine streaming models (MIT, English) are published by transcribe.cpp, e.g.
[moonshine-streaming-tiny-Q8_0.gguf](https://huggingface.co/handy-computer/moonshine-streaming-tiny-gguf/resolve/main/moonshine-streaming-tiny-Q8_0.gguf)
(50 MB) or the `small` and `medium` variants. A missing file, a legacy ggml `.bin` or a model of another family fails
with `ModelLoadException` (naming the add-on to add, for a family that has one). `modelInfo` reports the family, the
variant, the languages, whether the model streams and the stream chunk sizes it offers (`streamChunkSizesMs`,
selected with `TranscribeEngineOptions.streamChunkMs`).

## Backends

| `BackendConfig` | Effect |
| --- | --- |
| `CPU_ONLY` | The ggml CPU device only. |
| `GPU_METAL` / `GPU_VULKAN` | The model runs on that GPU (Vulkan needs `kggml-runtime-vulkan`). |
| `GPU_OPENCL` / `NPU_COREML` | Not supported by transcribe.cpp: falls back along `ComputeBackend.fallback`. |
| `AUTO` | The first available of Metal, Vulkan, CPU. |
| `cpuThreads`, `useMmap` | CPU threads (`AUTO_THREADS` = the performance cores); memory-mapped weights. |
| `gpuLayers`, `useFlashAttention`, `useDeviceProfile` | Ignored: the whole model runs on one backend and there are no measured profiles for this engine yet. |

An unavailable backend falls back with the reason in `backendFallbackReason`, or fails with
`BackendUnavailableException` when `TranscribeEngineOptions(allowBackendFallback = false)`.

## Native layer

`libkggml_transcribe` and its JNI bridge (Android, JVM desktop) or the prelinked `libkggml_transcribe.a` (Apple klibs)
are described in [`native/README.md`](native/README.md).

## Tests

`commonTest` runs the engine against a fake bridge (streaming, voice activity turns, UTF-8 boundaries, cancellation, the
shared lifecycle contract) on every platform, and `NativeTranscribeContract` runs the real library on a tiny
random-weight Moonshine model generated by the test (`TinyMoonshineModel`, never committed) on the JVM, the iOS
simulator, macOS and Android devices.

## Manual verification

Before a release (`docs/MANUAL_VERIFICATION.md`): on a real Android phone and an iPhone, transcribe live speech with
`moonshine-streaming-tiny-Q8_0.gguf` through `kggml-audio`'s `MicrophoneCapture` (the showcase's Whisper screen with
the Moonshine model, [procedure](../samples/kggml-showcase/README.md#live-dictation-with-moonshine-streaming), or the
snippet above with `MicrophoneCapture.frames()` and its `format()`): committed text appears while speaking, partial text follows the speech, a
pause commits the turn, and stopping the collection ends the stream at once.
