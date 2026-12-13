# kggml-diffusion-tokenizer-qwen

Optional, experimental tokenizer add-on of [`kggml-diffusion`](../kggml-diffusion/README.md) (#450): the Qwen2
vocabulary (byte-level BPE merges) that **Qwen-Image (+ Edit), Z-Image, Ovis-Image, FLUX.2 klein, HiDream-O1 and Anima** need. It lives in its own native data library
(`libkggml_diffusion_vocab_qwen`, 1.68 MB per Android ABI) so that apps for other model families do not ship it; SD 1.x / 2.x /
XL models use the CLIP vocabulary built into `kggml-diffusion` and need no tokenizer add-on
([docs/MODULES.md](../docs/MODULES.md#binary-size)).

## Usage

```kotlin
dependencies {
    implementation(platform("com.donfuldauer:kggml-bom:<version>"))
    implementation("com.donfuldauer:kggml-diffusion")
    implementation("com.donfuldauer:kggml-diffusion-tokenizer-qwen") // from 0.5.0 on
}
```

```kotlin
@OptIn(ExperimentalKggmlApi::class)
fun openEngine(paths: DiffusionModelPaths): DiffusionEngine {
    QwenTokenizer.install() // once per process, before loading a model that needs it; idempotent and thread-safe
    return DiffusionEngine(paths)
}
```

- **Without the add-on**, creating a `DiffusionEngine` for one of these models fails with an `InvalidInputException`
  naming `com.donfuldauer:kggml-diffusion-tokenizer-qwen` and `QwenTokenizer.install()`, before any image is generated. It is not a backend failure,
  so the engine does not fall back to another backend.
- **Versions:** the engine refuses vocabulary data of another layout (`InvalidInputException`); import both through
  `kggml-bom`.
- **Registration is explicit** (no `ServiceLoader` or reflection), the same on Android, iOS, macOS and the JVM.

The models each tokenizer serves, at the pinned stable-diffusion.cpp:

| Add-on | Models |
| --- | --- |
| `kggml-diffusion-tokenizer-t5` | SD3 / 3.5, FLUX.1, Chroma, Anima |
| `kggml-diffusion-tokenizer-umt5` | Wan 2.1 / 2.2 |
| `kggml-diffusion-tokenizer-qwen` | Qwen-Image (+ Edit), Z-Image, Ovis-Image, FLUX.2 klein, HiDream-O1, Anima |
| `kggml-diffusion-tokenizer-mistral` | FLUX.2, ERNIE-Image |

Anima needs both T5 and Qwen2.

## How it is built

The data library is built by `kggml-diffusion/native` (target `kggml_diffusion_vocab_qwen`, accessor declared in
`include/kggml_diffusion_vocab_addons.h`) from stable-diffusion.cpp's own generated vocabulary header at the pinned
commit. It links nothing, not even the engine: the Kotlin add-on passes the address of its static data to the
engine's `kggml_diffusion_register_vocab()`. On Apple targets its klib embeds the prelinked `libkggml_diffusion_vocab_qwen.a`; on
the JVM its jar carries `kggml_diffusion_vocab_qwen` and `kggml_diffusion_vocab_qwen_jni` for the five desktop platforms
(`scripts/ci/audit-diffusion-linkage.sh` audits them).
