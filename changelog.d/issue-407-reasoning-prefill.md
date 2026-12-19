### New APIs

- **Reasoning apart from the answer** (#407): `LlamaEngine.chatEvents` streams a reasoning model's chain of thought
  (`ChatEvent.ReasoningDelta`) apart from its answer (`ChatEvent.ContentDelta`), and ends with `ChatEvent.Completed`
  carrying the parsed `ChatReply` (the assistant `ChatMessage`, its stop reason and token count); `chatReply` returns
  that reply in one call. The reply is parsed by llama.cpp's own chat parser (the one `llama-server` uses: DeepSeek-R1,
  Qwen3, gpt-oss and the other formats it knows, plus a template analysis for the rest), which lives in the new
  optional add-on `com.donfuldauer:kggml-llama-agent`: add it and call `LlamaAgent.install()` once.
  `ChatOptions.reasoning` picks `ChatReasoning.PARSE` (the default), `HIDE` (drop the reasoning) or `RAW` (no parsing,
  the whole reply as content, no add-on needed). Without the add-on, `PARSE` and `HIDE` fail with an
  `InvalidInputException` naming the coordinate to add. Experimental.
- **Reasoning in the history** (#407): `ChatMessage.reasoning` (and `ChatMessage.assistant(content, reasoning)`)
  passes an earlier turn's reasoning back to the chat template as the message's `reasoning_content`, which reasoning
  models' templates render or drop as they were trained to.
- **Prefill** (#407): a conversation that ends with an ASSISTANT message is continued: `chat`, `chatEvents` and
  `formatChat` render the template without opening a new turn and the model goes on writing that message, so an app
  can put words in the model's mouth (start of a JSON object, a forced first sentence). A template that cannot
  continue a message (its generation prompt opens no assistant turn) is rejected with an
  `InvalidInputException`; continuing a message that has `reasoning` needs the `kggml-llama-agent` add-on.

### Platforms & distribution

- New optional artifact `com.donfuldauer:kggml-llama-agent` (#407), in `kggml-bom`, on Android, iOS, macOS and the JVM
  desktop: about 2.3 MB stripped per Android ABI (2.5 MB on `x86_64`), only for apps that parse reasoning.

### Upgrading

- A conversation passed to `chat`, `chatText` or `formatChat` whose last message is an ASSISTANT message is now
  continued (prefill) instead of being followed by a new assistant turn (#407). To keep the old behaviour, end the
  conversation with a USER message.
- C ABI: `kggml_llama_chat_message` gained `reasoning` / `reasoning_len` (#407); C code that fills the struct
  positionally must set them (`NULL` / `0` for none).
