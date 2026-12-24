# kggml-llama-multimodal

Optional, experimental add-on of [`kggml-llama`](../kggml-llama/README.md) (#450): libmtmd, llama.cpp's projector
runtime, which gives vision-language models their image input and audio-language models their audio input (#297).
It lives in its own native library so that text-only apps do not ship it: per Android ABI it is 2.46 MB (`arm64-v8a`) / 2.75 MB (`x86_64`) stripped, and `kggml-llama`
without it is 4.86 / 5.26 MB ([docs/MODULES.md](../docs/MODULES.md#binary-size)).

## Usage

```kotlin
dependencies {
    implementation(platform("com.donfuldauer:kggml-bom:<version>"))
    implementation("com.donfuldauer:kggml-llama")
    implementation("com.donfuldauer:kggml-llama-multimodal") // from 0.6.0 on
}
```

```kotlin
@OptIn(ExperimentalKggmlApi::class)
fun describe(modelPath: String, projectorPath: String, photo: ByteArray): String {
    LlamaMultimodal.install() // once per process, before an engine with a projector; idempotent and thread-safe
    return LlamaEngine(modelPath, options = LlamaEngineOptions(projectorPath = projectorPath)).use { engine ->
        val question = ChatMessage.user("What is in this picture?", listOf(LlamaImage.Encoded(photo)))
        runBlocking { engine.chatText(listOf(question), GenerationOptions(maxTokens = 96)).text }
    }
}
```

Everything else about images (markers, image sizes, sessions, cancellation) is documented in
[`kggml-llama/README.md`, "Images (VLM)"](../kggml-llama/README.md#images-vlm), and audio clips (`LlamaAudio`: PCM
formats, conversion, the 30 s chunk cost) in [`kggml-llama/README.md`, "Audio"](../kggml-llama/README.md#audio).

- **Without the add-on**, an engine created with `LlamaEngineOptions.projectorPath` fails before loading the model with
  an `InvalidInputException` that names `com.donfuldauer:kggml-llama-multimodal` and `LlamaMultimodal.install()`.
  Text generation, chat and embeddings never need it.
- **Versions:** the add-on checks at `install()` that it was built with the loaded `kggml-llama`
  (`InvalidInputException` otherwise); import both through `kggml-bom`.
- **Registration is explicit** (no `ServiceLoader` or reflection), the same on Android, iOS, macOS and the JVM.

## How it is built

The native library is built by `kggml-llama/native` (target `kggml_llama_mtmd`, C ABI in
`include/kggml_llama_mtmd.h`): it links `libkggml_llama` for llama.cpp through the engine's internal add-on interface
(`src/kggml_llama_addon.h`, accessors only, never a shared struct layout) and carries no llama.cpp or ggml copy of
its own (`scripts/ci/audit-llama-linkage.sh`). On Apple targets its klib embeds the prelinked
`libkggml_llama_mtmd.a`, whose llama.cpp and ggml references the Kotlin/Native link resolves against the `kggml-llama`
and `kggml-runtime` klibs. On the JVM, its jar carries `kggml_llama_mtmd` and `kggml_llama_mtmd_jni` for the five
desktop platforms. Lookup: `-Dkggml.llama_mtmd.native.path` (or `KGGML_LLAMA_MTMD_NATIVE_PATH`), then the engine's
`kggml.llama.native.path` (or `KGGML_LLAMA_NATIVE_PATH`) directory when it holds them (a host build tree has both),
then `kggml.native.path`, then the jar, then `java.library.path`.
