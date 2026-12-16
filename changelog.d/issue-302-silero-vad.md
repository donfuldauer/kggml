### New APIs

- **Silero voice activity detection** (#302, experimental): with `WhisperEngineOptions(vadModelPath = ...)` (a Silero
  VAD model in whisper.cpp's format, e.g. `ggml-silero-v6.2.0.bin`), `TranscriptionOptions(vad = SileroVadOptions())`
  decodes only the detected speech: long recordings with much silence transcribe faster and Whisper's hallucinations on
  silence and noise ("Thank you.", repeated phrases) mostly go away. Segment, word and token times still refer to the
  whole input, and `TranscriptionResult.speechRegions` lists what was decoded. `WhisperEngine.detectSpeech` returns the
  speech regions without transcribing, and `WhisperEngine.hasVadModel` tells whether an engine has a VAD model. The VAD
  always runs on the CPU, so it is safe in the iOS background.
- **Silero turn detection for streams** (#302, experimental): `VadConfig(detector = VadDetector.Silero())` segments
  `transcribeStream` turns with a neural VAD instead of the energy gate (`VadDetector.Energy`, still the default and
  unchanged), which keeps working in background noise where an energy threshold never ends a turn or clips quiet
  speech. Each stream runs its own Silero state on the engine's thread.
- The native C ABI gains `kggml_whisper_vad_*` (load, window size, reset, abort, streaming probabilities, offline
  speech regions), the `vad` / `vad_params` fields of `kggml_whisper_transcribe_params` and
  `kggml_whisper_[state_]speech_region_count` / `_get_speech_region` (#302).

### Fixes

- whisper.cpp's `INFO` / `DEBUG` lines of its VAD (several per detection) no longer reach the log, on every platform;
  warnings and errors still do (#302). On platforms other than Android, whisper.cpp's messages now go through ggml's
  logger (the output is the same unless an app installs its own ggml logger, which then receives them too, provided
  it is installed before the first Whisper model or VAD model is loaded: the filter forwards to the logger it finds
  then).
- A truncated or otherwise invalid Silero VAD model no longer leaks its partly loaded native context, and a model file
  cut short anywhere after its header (no weights, or inside its last tensor) is rejected (`ModelLoadException`)
  instead of loading with incomplete weights (#302).

### Upgrading

- `TranscriptionOptions`' constructor and `copy` gained the `vad` parameter (#302). Code compiled against a
  `0.5.0-SNAPSHOT` with `encoderWindow` (the constructor signature between 0.4.0 and this change) must be recompiled
  if it calls the constructor or `copy`, also without passing `encoderWindow` (e.g. `options.copy()`, which binds to
  that snapshot's default-arguments signature); code compiled against 0.4.0 keeps working unchanged.
- C callers of the native library (#302): `kggml_whisper_transcribe_params` grew by the `vad` / `vad_params` fields
  (appended, so existing offsets are unchanged). Recompile C code against the new `kggml_whisper.h` before linking the
  new library: `kggml_whisper_transcribe_default_params` fills the whole, larger struct. The Kotlin API is unaffected.
