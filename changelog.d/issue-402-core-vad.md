### Internal

- **Shared voice-activity gate** (#402): the energy VAD turn detector and the lock-free PCM ring buffer behind
  `WhisperEngine.transcribeStream` moved from `:kggml-whisper` into `:kggml-core-api` (`@InternalKggmlApi`), so the
  upcoming Moonshine streaming engine cuts its stream into turns with the same code. Whisper's streaming behaviour and
  its `VadConfig` / `VadDetector` API are unchanged.
