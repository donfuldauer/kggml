### New APIs

- **Reranking** (#416, experimental): `LlamaEngine.rerank(query, documents, topN)` scores documents against a query with a cross-encoder reranker GGUF (BGE, Jina, Qwen3 rerankers) and returns `RerankResult(index, score)`, most relevant first, with the scores of llama.cpp's server. `LlamaModelInfo.isReranker` tells whether a model supports it and `classifierLabels` names its outputs. In the C ABI: `KGGML_LLAMA_POOLING_RANK`, `kggml_llama_model_is_reranker()`, `kggml_llama_rerank_tokenize()`, `kggml_llama_model_n_classifier_labels()` and `kggml_llama_model_classifier_label()`.
