### New APIs

- **Speculative decoding for `LlamaEngine`** (#299, experimental): `LlamaEngineOptions(draftModel = LlamaDraftModel(path))`
  loads a small draft model that shares the model's tokenizer (e.g. Qwen2.5-0.5B-Instruct for Qwen2.5-7B-Instruct).
  For text prompts of `generate` and `chat` it proposes up to `maxDraftTokens` tokens per step, which the model checks
  in one batched decode with the generation's own sampler: the output is the same as without a draft (sampler
  settings, grammar, stop rules and seed), only faster when drafts are accepted. `LlamaEngine.speculativeStats` reports
  the steps, drafted and accepted tokens and the acceptance rate (`resetSpeculativeStats()` zeroes them). A draft whose
  vocabulary does not match the model, or a recurrent / hybrid model or draft, fails the engine's creation with
  `InvalidInputException`; a missing draft file with `ModelLoadException`. Image prompts decode without the draft. See
  `kggml-llama/README.md`, "Speculative decoding".

### Upgrading

- The `LlamaEngineOptions` constructor and `copy` that take `loraAdapters` (added for 0.5.0, #296) take `draftModel`
  as a further last parameter (#299). Kotlin calls with named or default arguments are unaffected; Java and other
  positional callers of that overload pass `null` for `draftModel`.
