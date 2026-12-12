### New APIs

- **Smaller compute buffer for large vocabularies** (#395): the experimental `LlamaContextConfig.maxOutputs` caps how
  many logit rows llama.cpp reserves per batch (its `n_outputs_max`). By default it reserves a full batch,
  `n_vocab x batchSize x 4` bytes, about 485 MiB for Qwen3.5 at the default batch of 512. Generation, chat and image
  prompts read only the last row, so `maxOutputs = 1` removes nearly all of it (Qwen3.5 0.8B on the CPU: compute
  buffer 501 MiB → 39 MiB, peak RSS 1.4 GB → 0.86 GB) and prompt evaluation runs just as fast. `LlamaEngine.score`
  splits its evaluation into calls of at most `maxOutputs` scored tokens each: slower for long spans, with the rows
  that scoring with `batchSize = maxOutputs` gives (quantized models' logits vary slightly with the batch width). `LlmRamEstimateOptions.maxOutputs` sizes `estimateLlmPeakRam`'s logits term from the same value.

### Upgrading

- C API: `kggml_llama_context_params` gains `n_outputs_max` at its end (#395), which changes the struct's size again
  in 0.4.0. Fill the struct with `kggml_llama_context_default_params()`, which sets it to `0` (a full batch).
