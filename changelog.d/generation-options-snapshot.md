### Fixes

- `LlamaEngine`: a generation now reads a copy of the collections in its `GenerationOptions` (`stopSequences`,
  `SamplerOptions.logitBias`, `DryOptions.sequenceBreakers`), taken when it is requested and checked again as the
  constructors check them. A mutable list or map changed after the options were built can no longer slip past
  validation: an empty stop sequence used to stop every generation after its first token, and a negative token id or
  `NaN` bias reached llama.cpp. Such options now make `generate`, `generateText` and `chat` throw
  `IllegalArgumentException`, and changing the collections after the call no longer affects the running generation.

### Upgrading

- `LlamaEngine`: the `Flow` returned by `generate` (and `chat`) uses the `stopSequences`, `SamplerOptions.logitBias`
  and `DryOptions.sequenceBreakers` of its `GenerationOptions` as they were when `generate` was called, also when the
  flow is collected later or more than once. After changing such a collection, call `generate` again for the change to
  apply. A collection changed after construction so that the options' constructor would reject it now makes that call
  throw `IllegalArgumentException` instead of being used.
