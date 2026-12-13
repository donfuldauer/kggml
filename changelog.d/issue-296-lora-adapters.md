### New APIs

- **LoRA adapters for `LlamaEngine`** (#296, experimental): list fine-tuned adapters (GGUFs converted with llama.cpp's
  `convert_lora_to_gguf.py`) in `LlamaEngineOptions(loraAdapters = listOf(LlamaLoraAdapter(path, scale)))`. They load
  with the model and apply to generation, chat, scoring and `embed()`; `LlamaEngine.setLoraScales(...)` changes their
  scales at run time (`0` disables one without unloading it) and `loraScales` reads them. A change of the active
  adapters clears the session, since its KV cache was computed with the old weights, and saved sessions only restore
  on an engine with the same active adapters and scales. An adapter that does not fit the model (not an adapter,
  another architecture, wrong tensor shapes, a truncated file) fails the engine's creation with a typed
  `InvalidInputException` or `ModelLoadException`; activated LoRA (aLoRA) adapters are rejected. `kggml-model-manager`
  adds `estimateLoraAdapterRam(header)`. See `kggml-llama/README.md`, "LoRA adapters".

### Upgrading

- `LlamaEngine.saveSession()` now writes session format version 3, which records the active LoRA adapters (#296).
  Sessions saved by earlier versions still restore (as sessions without adapters); sessions saved by this version
  cannot be restored by earlier versions.
