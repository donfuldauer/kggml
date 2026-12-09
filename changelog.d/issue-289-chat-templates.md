### New APIs

- **Chat with a list of messages** (#289): `LlamaEngine.chat(messages, options, chatOptions)` renders a conversation of
  `ChatMessage`s (`ChatRole.SYSTEM` / `USER` / `ASSISTANT`, in-memory images on `USER` messages) with the chat template
  stored in the model's GGUF and streams the reply as `Flow<TokenEvent>`, like `generate`. Replies stop on the model's
  end-of-turn token, which is not emitted, so no stop sequences or clean-up are needed, and each turn reuses the KV
  cache of the earlier ones: pass the whole conversation every time and the engine reuses the matching token prefix,
  so normally only the new turn is evaluated (templates that re-render earlier turns differently, e.g. Qwen3 dropping
  older `<think>` blocks, re-evaluate from the first mismatch). `chatText()`
  collects the reply, `formatChat()` returns the rendered prompt. Experimental (`@ExperimentalKggmlApi`).
- **Chat template choice and variables** (#289): `ChatOptions.template` selects the model's own template
  (`ChatTemplate.Model`, the default), a Jinja override (`ChatTemplate.Jinja(source)`) or one of llama.cpp's builtin
  formats (`ChatTemplate.Builtin("chatml")`, names from `LlamaEngine.builtinChatTemplates()`);
  `ChatOptions.enableThinking` switches reasoning models' thinking (`enable_thinking`) and
  `ChatOptions.templateVariablesJson` passes extra template variables. `LlamaEngine.chatTemplate` returns the GGUF's
  template. Templates run on llama.cpp's own Jinja engine, the one `llama-server` uses; a model without a template, a
  template error or invalid messages end the flow with `InvalidInputException` carrying the template's message.
  Experimental (`@ExperimentalKggmlApi`).

### Platforms & distribution

- `libkggml_llama` now also contains llama.cpp's Jinja template engine and the nlohmann/json library it uses (#289),
  all hidden inside the library. `kggml-whisper`-only apps are unaffected.

### Internal

- The showcase's LLM screen chats through `chat` (#289): it no longer guesses a prompt format from the model's file
  name, and shows whether the model brings its own chat template (a model without one chats with ChatML). Chat
  templates are covered by a new libFuzzer target seeded with llama.cpp's reference templates.
