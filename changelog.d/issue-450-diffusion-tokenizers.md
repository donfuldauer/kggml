### New APIs

- **Tokenizer add-ons for the DiT diffusion models** (#450): `kggml-diffusion` now embeds only the CLIP vocabulary of
  SD 1.x / 2.x / XL. The other text-encoder vocabularies are four optional, experimental modules, each installed once
  with its `install()`:
  - `com.donfuldauer:kggml-diffusion-tokenizer-t5` (`T5Tokenizer`): SD3 / 3.5, FLUX.1, Chroma, Anima;
  - `com.donfuldauer:kggml-diffusion-tokenizer-umt5` (`Umt5Tokenizer`): Wan 2.1 / 2.2;
  - `com.donfuldauer:kggml-diffusion-tokenizer-qwen` (`QwenTokenizer`): Qwen-Image (+ Edit), Z-Image, Ovis-Image,
    FLUX.2 klein, HiDream-O1, Anima;
  - `com.donfuldauer:kggml-diffusion-tokenizer-mistral` (`MistralTokenizer`): FLUX.2, ERNIE-Image.

### Platforms & distribution

- **SD 1.x / 2.x / XL apps ship 19 MB less native code per Android ABI** (#450): `kggml-diffusion` is now 3.70 MB on
  `arm64-v8a` (4.08 MB on `x86_64`), down from 22.79 MB (23.17 MB). The vocabularies cost 2.43 MB (T5), 9.16 MB
  (UMT5), 1.68 MB (Qwen2) and 5.87 MB (Mistral) in the apps that add them. The JVM desktop jars and the Apple klibs
  of the add-ons carry their data libraries (`kggml_diffusion_vocab_<name>`) the same way as the engine's.

### Upgrading

- **SD3 / 3.5, FLUX, Chroma, Wan, Qwen-Image, Z-Image and the other DiT models need their tokenizer add-on** (#450):
  add the module for your model family (table above, or `kggml-diffusion/README.md`) through `kggml-bom` and call its
  `install()` once before creating the `DiffusionEngine`. Without it, loading such a model now throws an
  `InvalidInputException` naming the module to add (it is not a backend failure, so the engine does not fall back).
  SD 1.x / 2.x / XL models need nothing.
- **C ABI:** `kggml_diffusion_register_vocab()` and `kggml_diffusion_vocab_registered()` are new
  (`kggml_diffusion_vocab.h`); `kggml_diffusion_context_create()` returns `KGGML_STATUS_INVALID_ARGUMENT` for a model
  whose vocabulary is not registered.
