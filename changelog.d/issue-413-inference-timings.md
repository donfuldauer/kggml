### New APIs

- **Inference timing statistics** (#413): `TokenEvent.Completed.timings` and `GenerationResult.timings` report the prompt and generation speed (tokens per second) and the time to first token of every llama generation and chat (and `ChatReply.timings` of `chatEvents` / `chatReply`), `TranscriptionResult.timings` and the `TranscriptionEvent.Completed.timings` of a stream or of `transcribeEvents` (#409) the Whisper encoder and decoder time and the real-time factor, and `LlamaEngine.loadMs` / `WhisperEngine.loadMs` the model load time. Times are measured on the engine's thread, so waiting for the engine or for a slow collector is left out (`InferenceTimings`, experimental). The native whisper library exports `kggml_whisper_get_timings()` / `kggml_whisper_state_get_timings()`.
- The showcase's chat and Whisper Studio status lines show the engine-reported tok/s, time to first token and real-time factor (#413).

### Upgrading

- `TokenEvent.Completed` and `TranscriptionEvent.Completed` emitted by the engines now carry `timings` (#413), which take part in their data-class equality: a test that compares them with one built by hand compares `copy(timings = null)` or the individual properties instead. `GenerationResult` and `TranscriptionResult` equality ignores `timings`, so two runs of the same deterministic call still give equal results.
- The experimental `ChatReply` (#407) gained a fourth constructor parameter, `timings` (#413, default `null`); its `copy` and `componentN` functions changed with it, and two replies with different `timings` are no longer equal (compare `copy(timings = null)`).
