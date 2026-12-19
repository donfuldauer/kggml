### New APIs

- **Moonshine streaming speech-to-text** (#402, experimental): the new optional module `com.donfuldauer:kggml-transcribe`
  (in `kggml-bom`) runs [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)'s Moonshine streaming models
  (MIT) on the shared `kggml-runtime` ggml. `TranscribeEngine(modelPath, backendConfig, options)` implements
  `SpeechToTextEngine`: `transcribe` for whole recordings and `transcribeStream` for live audio, which commits text as
  it becomes stable (`CommittedSegment`, append-only) with the rest as `PartialHypothesis`, and with
  `SpeechStreamOptions.vad` starts a fresh stream per speech turn. CPU, Metal and Vulkan backends; Android, iOS, macOS
  and JVM desktop (Linux, macOS, Windows x86_64 and arm64).

### Platforms & distribution

- `kggml-transcribe` adds about 0.34 MB of native code per Android ABI (`libkggml_transcribe` with the Moonshine
  streaming family only, plus its JNI bridge); it is never pulled in by `kggml-whisper` (#402).
