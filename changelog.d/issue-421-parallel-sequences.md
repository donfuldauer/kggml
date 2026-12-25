### New APIs

- **Several generations at once** (#421, experimental): with `LlamaContextConfig.maxSequences`, `LlamaEngine.generateBatch(prompts)` answers several prompts in one context, decoding one token of each per step, and `generateContinuations(prompt, count)` gives several continuations of one prompt that is evaluated only once. Events arrive as `BatchTokenEvent(sequence, event)`; `generateTextBatch` and `generateTextContinuations` return the finished texts. In the C ABI: `kggml_llama_decode_batch()` and `kggml_llama_memory_seq_cp()`.

### Upgrading

- **C ABI, generation contexts with several sequences** (#421): `kggml_llama_context_create()` with `n_seq_max > 1` now lets the sequences share `n_ctx` instead of splitting it evenly, as embeddings contexts already do. Size `n_ctx` for all sequences together. The Kotlin API is not affected.
