### New APIs

- **Shorter Whisper encoder window for live dictation** (#399): `TranscriptionOptions.encoderWindow = WhisperEncoderWindow.FitAudio()` encodes a window fitted to each call's audio (its length plus a 2 s margin) instead of a fixed 30 s, for every speech turn and partial hypothesis of `transcribeStream` and every short `transcribe`. Longer input, Core ML encoders and language detection keep the full window. Experimental; `WhisperEncoderWindow.Full` stays the default.

### Performance

- **Faster streaming turns with `FitAudio`** (#399): on the benchmark clip, streaming with base.en q8_0 took 607 ms instead of 2,708 ms (4.5×) on a 4-thread x86_64 CPU, with the same transcript. tiny.en loses accuracy with it (`docs/KNOWN_LIMITATIONS.md`).

### Upgrading

- `TranscriptionOptions`' constructor and `copy(...)` gained a defaulted last parameter, `encoderWindow` (#399): source compatible, and the 0.4.0 constructor and `copy` stay binary compatible.
- C ABI: `kggml_whisper_transcribe_params` gained `audio_ctx` (#399), which changes the struct's size: native code that calls the C API directly must fill it with `kggml_whisper_transcribe_default_params()` and rebuild. New: `kggml_whisper_n_audio_ctx()`.
