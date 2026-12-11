### Fixes

- `estimateLlmPeakRam` (and `ModelInspector`'s `estimatedPeakRam`) no longer sizes a KV cache for the recurrent
  layers of hybrid models (#390): like llama.cpp, it counts only attention layers (from
  `attention.recurrent_layers`, `full_attention_interval`, or zero entries of a per-layer `head_count_kv`) and sizes
  per-layer KV head counts layer by layer. It now adds the recurrent state of recurrent and hybrid models (Mamba-style
  `ssm.*`, RWKV and LFM2 short-convolution layers) to `kvCacheBytes`, which now covers the model's whole context
  memory. For Qwen3.5-2B at a 6144-token context the context memory drops from about 288 MiB to about 91 MiB (72 MiB
  KV cache plus 19 MiB recurrent state). The logits term still covers a full batch, which is what llama.cpp reserves
  in its compute buffer; a smaller `LlamaContextConfig.batchSize` (and `LlmRamEstimateOptions.batchSize`) shrinks it.
