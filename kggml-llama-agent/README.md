# kggml-llama-agent

Optional, experimental add-on of [`kggml-llama`](../kggml-llama/README.md) (#407): llama.cpp's chat layer, the
renderer and reply parser `llama-server` uses, which separates a reasoning model's chain of thought from its answer
and parses tool calls (#408).
It lives in its own native library so that apps which do not parse reasoning do not ship it: 2.34 MB (`arm64-v8a`) to
2.50 MB (`x86_64`) stripped per Android ABI, about 2.7 MB on Linux x86_64 ([docs/MODULES.md](../docs/MODULES.md#binary-size)).

## Usage

```kotlin
dependencies {
    implementation(platform("com.donfuldauer:kggml-bom:<version>"))
    implementation("com.donfuldauer:kggml-llama")
    implementation("com.donfuldauer:kggml-llama-agent") // from 0.6.0 on
}
```

```kotlin
@OptIn(ExperimentalKggmlApi::class)
suspend fun answer(engine: LlamaEngine, question: String): ChatMessage {
    LlamaAgent.install() // once per process, before chatEvents; idempotent and thread-safe
    return engine.chatReply(listOf(ChatMessage.user(question)), GenerationOptions(maxTokens = 1024)).message
}
```

The returned message holds the reasoning (`reasoning`) and the answer (`content`) separately. Streaming
(`ChatEvent.ReasoningDelta` / `ContentDelta`), `ChatOptions.reasoning` (`PARSE`, `HIDE`, `RAW`), the formats that are
recognized and prefill are documented in
[`kggml-llama/README.md`, "Reasoning and prefill"](../kggml-llama/README.md#reasoning-and-prefill).
Tool definitions (`ChatOptions.tools`), the lazy call grammar and `ToolCall`s are documented in
[`kggml-llama/README.md`, "Tool calling"](../kggml-llama/README.md#tool-calling).

- **Without the add-on**, `chatEvents` / `chatReply` with `ChatReasoning.PARSE` (the default) or `HIDE`, or with tools, fail with an
  `InvalidInputException` that names `com.donfuldauer:kggml-llama-agent` and `LlamaAgent.install()`. `RAW`, `chat`,
  `generate` and embeddings never need it.
- **Versions:** the add-on checks at `install()` that it was built with the loaded `kggml-llama`
  (`InvalidInputException` otherwise); import both through `kggml-bom`.
- **Registration is explicit** (no `ServiceLoader` or reflection), the same on Android, iOS, macOS and the JVM.

## How it is built

The native library is built by `kggml-llama/native` (target `kggml_llama_agent`, C ABI in
`include/kggml_llama_agent.h`). It compiles llama.cpp's chat layer from the engine's pinned llama.cpp submodule
(`common/chat*.cpp`, `common/peg-parser.cpp`, `common/parsers/`, `common/json-schema-to-grammar.cpp` and their
helpers) as it is, not ported, and links `libkggml_llama` for llama.cpp's vocabulary API through the engine's internal
add-on interface (`src/kggml_llama_addon.h`), so it carries no llama.cpp or ggml copy of its own
(`scripts/ci/audit-llama-linkage.sh`).

It does carry its own copy of llama.cpp's Jinja engine (which `libkggml_llama` also contains), private to the library
(hidden symbols; on Apple targets the prelinked archive keeps only `kggml_llama_agent_*` global). The chat layer calls
the Jinja engine's C++ API directly, many times per template while it analyses it, so it cannot use the engine's copy
through a C ABI; sharing the C++ API across libraries would need exported C++ symbols on every platform (no
`dllexport` exists for them on Windows) and one C++ runtime identity for type information across them. The copy runs
under the same execution budget as the engine's (#335), so a template that loops or grows without bound fails with
`InvalidInputException` instead of holding the engine thread.

On Apple targets its klib embeds the prelinked `libkggml_llama_agent.a`, whose llama.cpp and ggml references the
Kotlin/Native link resolves against the `kggml-llama` and `kggml-runtime` klibs. On the JVM, its jar carries
`kggml_llama_agent` and `kggml_llama_agent_jni` for the five desktop platforms. Lookup:
`-Dkggml.llama_agent.native.path` (or `KGGML_LLAMA_AGENT_NATIVE_PATH`), then the engine's `kggml.llama.native.path`
(or `KGGML_LLAMA_NATIVE_PATH`) directory when it holds them (a host build tree has both), then `kggml.native.path`,
then the jar, then `java.library.path`.

## Tests

- `kggml-llama/native/tests/test_agent.cpp` (CTest `kggml_llama_agent_tests`): the parser on reply strings in the
  formats of upstream's own tests (Qwen3, DeepSeek-R1, gpt-oss channels, with llama.cpp's reference templates),
  token by token; earlier reasoning rendered; prefill; cut-off replies; UTF-8 boundaries; invalid input and injected
  failures; and a real vocabulary (the tiny test model).
- `kggml-llama`'s `NativeLlamaEngineContract` (JVM, iOS simulator, macOS, Android devices): a tiny generated model
  with a Jinja template that opens a `<think>` block, `PARSE` / `HIDE` / `RAW` and prefill on a real engine; its
  `commonTest` (`LlamaChatEventsTest`) covers the Kotlin side with a fake bridge.
- `src/jvmTest`: installation, the add-on's own errors, and the JNI declarations against `kggml_llama_agent_jni.cpp`.
