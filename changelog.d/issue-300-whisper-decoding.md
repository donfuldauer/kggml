### New APIs

- **Whisper beam search and decoding thresholds** (#300, experimental): `TranscriptionOptions.decoding` chooses
  `WhisperDecoding.Greedy(bestOf)` (the default, best of 5 on temperature fallback) or
  `WhisperDecoding.BeamSearch(beamSize, bestOf)`, which often lowers the error rate on hard audio (accents, noise,
  rare words) at about `beamSize` times the decoding time. `noSpeechThreshold`, `entropyThreshold`,
  `logProbThreshold`, `suppressBlank` and `suppressNonSpeechTokens` expose whisper.cpp's temperature-fallback,
  no-speech and token-suppression settings. The defaults are exactly what Kggml passed before, so existing
  transcripts do not change. Streaming partial hypotheses stay greedy with one decoder; committed segments use the
  configured strategy. Values out of range (`bestOf` / `beamSize` outside `1..8`, thresholds outside their ranges or
  NaN) throw `IllegalArgumentException`.

### Fixes

- Whisper: a decoder KV cache that cannot be allocated (more decoders need more memory) now throws
  `OutOfMemoryException` instead of `NativeFailureException`, and the engine stays usable, e.g. with fewer decoders
  (#300). Before, a failed allocation could leave whisper.cpp's state without a KV cache, and the next transcription
  aborted the process; now the state is rebuilt (or, if even that fails, every call throws `OutOfMemoryException`
  until the model is reloaded).

### Upgrading

- `TranscriptionOptions.copy(...)` gained the new parameters (#300): code compiled against 0.3.0 that calls `copy`
  must be recompiled (source compatible; the 0.3.0 constructor stays binary compatible).
- C ABI: `kggml_whisper_transcribe_params` gained `decoding`, `best_of`, `beam_size`, `no_speech_thold`,
  `entropy_thold`, `logprob_thold`, `suppress_blank` and `suppress_nst` (#300), which changes the struct's size.
  Native code that calls the C API directly must fill it with `kggml_whisper_transcribe_default_params()` and
  rebuild.
