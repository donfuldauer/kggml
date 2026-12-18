### New APIs

- **Engine-neutral speech-to-text API** (#402, experimental): `SpeechToTextEngine` in `kggml-core-api`, with `SpeechOptions`, `SpeechStreamOptions`, `SpeechResult`, `TranscriptionSegment` and an energy `SpeechVadConfig`, so the same `transcribe` / `transcribeStream` code runs on Whisper today and on the natively streaming engines that follow (Moonshine streaming). `WhisperEngine.asSpeechToTextEngine()` returns Whisper as one; `WhisperEngine`'s own API is unchanged.
