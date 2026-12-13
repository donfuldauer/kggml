### New APIs

- **`kggml-llama-multimodal`, an optional add-on for image input** (#450): libmtmd, the projector runtime vision
  models need, moved out of `kggml-llama` into this module. Add `com.donfuldauer:kggml-llama-multimodal` and call
  `LlamaMultimodal.install()` once before creating a `LlamaEngine` with `LlamaEngineOptions.projectorPath`
  (experimental, like the rest of vision input). `LlamaMultimodal.isInstalled` tells whether it is registered.

### Platforms & distribution

- **Text-only LLM apps ship 2.3 MB less native code per Android ABI** (#450): `kggml-llama` is now 4.86 MB on
  `arm64-v8a` (5.26 MB on `x86_64`), down from 7.18 MB (7.87 MB); image input costs 2.46 MB (2.75 MB) more with
  `kggml-llama-multimodal`. The JVM desktop jar and the Apple klibs of the add-on carry its library
  (`kggml_llama_mtmd`) the same way as the engines'.

### Upgrading

- **Image prompts need `kggml-llama-multimodal`** (#450): an app that uses `LlamaEngineOptions.projectorPath`, images
  in `ChatMessage.user(...)` or `generate(prompt, images, options)` adds `com.donfuldauer:kggml-llama-multimodal`
  (through `kggml-bom`) and calls `LlamaMultimodal.install()` once at startup. Without it, creating an engine with a
  projector now throws `InvalidInputException` naming the dependency; text generation, chat and embeddings are
  unchanged.
- **C ABI:** the `kggml_llama_mtmd_*` functions and the `KGGML_LLAMA_IMAGE_*` constants moved from
  `libkggml_llama` / `kggml_llama.h` to the new `libkggml_llama_mtmd` / `kggml_llama_mtmd.h`, which also has its own
  `kggml_llama_mtmd_last_error()`. libmtmd's `mtmd_*` symbols are exported by `libkggml_llama_mtmd` instead of
  `libkggml_llama`. Native code calling them links the new library.
