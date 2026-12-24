### New APIs

- **Batched embeddings** (#417, experimental): `LlamaEngine.embed(texts)` embeds a list of texts several per batch instead of one per call, for indexing document collections. `LlamaContextConfig.embeddingContextLength` (tokens) and the new `embeddingMaxSequences` (texts, default 64) limit a batch. In the C ABI: `kggml_llama_embed_batch()`.
