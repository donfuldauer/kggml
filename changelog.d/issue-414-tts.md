### New APIs

- **Text-to-speech** (#414, experimental): `SpeechSynthesizer` in `kggml-llama-multimodal` speaks text with Kokoro
  (54 voices) or Pocket TTS models and streams mono PCM as a `Flow<FloatArray>`, sentence by sentence, on Android, iOS,
  macOS and the desktop. Pocket TTS models that support it can speak with the voice of a recording
  (`SpeakerReference`). It needs no `LlamaEngine`, and cancelling the collector stops the model.

### Internal

- The showcase's chat has a **Speak** button under every answer and a voice conversation (microphone, Whisper, chat
  model, speech), and the benchmark suite measures Kokoro (#414).
