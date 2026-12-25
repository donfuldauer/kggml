### New APIs

- **Batched embeddings** (#417, experimental): `LlamaEngine.embed(texts)` embeds a list of texts several per batch instead of one per call, for indexing document collections. `LlamaContextConfig.embeddingContextLength` (tokens) and the new `embeddingMaxSequences` (texts, default 64) limit a batch. In the C ABI: `kggml_llama_embed_batch()`.

### Upgrading

- **C ABI, embeddings contexts with several sequences** (#417): `kggml_llama_context_create()` with `embeddings = 1` and `n_seq_max > 1` now lets the sequences share `n_ctx` instead of splitting it evenly, rounds `n_batch` and `n_ubatch` up to a multiple of `n_seq_max`, and raises `n_ctx` and a nonzero `n_outputs_max` to at least that `n_batch`. Size `n_ctx` for all sequences together. The Kotlin API is not affected.
