### Fixes

- `LlamaEngine`: a generation now reads a copy of the collections in its `GenerationOptions` (`stopSequences`,
  `SamplerOptions.logitBias`, `DryOptions.sequenceBreakers`), taken when it is requested and checked again as the
  constructors check them. A mutable list or map changed after the options were built can no longer slip past
  validation: an empty stop sequence used to stop every generation after its first token, and a negative token id or
  `NaN` bias reached llama.cpp. Such options now make `generate`, `generateText` and `chat` throw
  `IllegalArgumentException`, and changing the collections after the call no longer affects the running generation.
