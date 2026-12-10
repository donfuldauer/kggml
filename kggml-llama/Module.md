# Module kggml-llama

Text generation with `llama.cpp` and vision-language models with `libmtmd`, dynamically linked against `kggml-runtime`: `LlamaEngine` streams a `Flow<TokenEvent>` and supports KV-cache snapshots, GBNF/JSON-constrained output, llama.cpp's full sampler chain with token log-probabilities (`SamplerOptions`) and embeddings.
