### Internal

- **Moonshine in the showcase and benchmarks** (#402): the showcase's Model Manager offers Moonshine streaming tiny
  (`kggml-transcribe`) next to the Whisper models, and its Whisper screen dictates and transcribes files with either
  engine through `SpeechToTextEngine`. The benchmark suite gains `transcribe` scenarios (whole clip and 20 ms
  streaming, with real-time factor and word error rate), and the root README documents `kggml-transcribe`.
