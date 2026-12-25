### Fixes

- **Texts beyond a BERT model's positions no longer abort the process** (#559): `LlamaEngine.embed()` throws `InvalidInputException` naming the limit when a text has more tokens than a model with absolute position embeddings has positions (512 for many BERT embedders), also with a larger `embeddingContextLength`. Generation with such a model (GPT-2, StarCoder) stops with `StopReason.CONTEXT_FULL` there, or shifts the context: `LlamaEngine.contextLength` is at most the model's training context. Models with RoPE are not affected. In the C ABI, every decoding call returns `KGGML_STATUS_INVALID_ARGUMENT` beyond the new `kggml_llama_model_info.n_pos_max`.

### Upgrading

- **C ABI, `kggml_llama_model_info`** (#559): the struct has a new last field, `n_pos_max`. Recompile code that passes it to `kggml_llama_model_get_info()`.
