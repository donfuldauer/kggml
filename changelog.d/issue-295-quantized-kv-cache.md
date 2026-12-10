### New APIs

- **Quantized KV cache** (#295, experimental): `LlamaEngine(modelPath, KvCacheConfig(KvCacheType.Q8_0))` stores the
  KV cache in 8-bit (`Q8_0`, about half of F16's memory) or 4-bit (`Q4_0`, about a quarter) blocks, so a longer
  context fits next to the weights. Keys and values can use different types. A quantized value cache needs flash
  attention: `BackendConfig.useFlashAttention = false` makes the factory throw `IllegalArgumentException` before
  anything is loaded. The model's head sizes must be multiples of 32 (and an MLA model needs equal types): that is
  checked once the model is loaded, when its context is created, and fails with `InvalidInputException`.
  `LlamaEngine.kvCacheConfig` reports the types. The factory without `kvCache` keeps F16.
- `estimateLlmPeakRam(header, options, keyCacheType, valueCacheType)` in `kggml-model-manager` (#295, experimental)
  sizes the KV cache for F16, Q8_0 or Q4_0 keys and values with exact block arithmetic.

### Upgrading

- Saved sessions (`saveSession()`) now record the KV cache types (#295): a session saved with other types is rejected
  by `restoreSession()` with `InvalidInputException`, leaving the current session untouched. Sessions saved by
  earlier versions still restore into F16 engines.
- C ABI: `kggml_llama_context_params` gained `type_k` / `type_v` (#295), which changes the struct's size. Native code
  that calls the C API directly must fill it with `kggml_llama_context_default_params()` and rebuild.
