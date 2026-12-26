### New APIs

- **Several engines on one loaded model** (#415, experimental): `LlamaModel(path, backendConfig, options)` loads the weights, projector and LoRA adapters once, and `LlamaModel.newEngine(contextConfig, kvCache, draftModel, cpuThreads)` creates `LlamaEngine`s on them, each with its own session, LoRA scales and thread, for the memory of a context instead of another copy of the model. The weights are freed once the model and all its engines are closed.
- **RAM estimate for a shared model** (#415, experimental, `:kggml-model-manager`): `sharedModelPeakRam(engines)` combines the estimates of several engines on one model, counting its weights once.

### Fixes

- **Several `LlamaEngine`s on OpenCL at the same time** (#415, `kggml-llama`): ggml's OpenCL backend cannot compute for two contexts at once, so engines on `GPU_OPENCL` could disturb each other's decodes; they now take turns.
