### New APIs

- **Context shifting** (#290, experimental): `LlamaEngine.generate(prompt, options, ContextShift())` and
  `generateText(prompt, options, ContextShift())` keep generating when the context fills: old tokens are discarded from
  the KV cache and the rest move down, as `llama-server --context-shift` does, instead of ending with
  `StopReason.CONTEXT_FULL`. `ContextShift(keepTokens, discardFraction)` sets what is kept (`ContextShift.KEEP_PROMPT`
  keeps the whole prompt) and how much goes per shift.
- **Long chats** (#290, experimental): `ChatOptions.contextShift` makes `chat` prefer discarding the oldest whole
  exchanges (never the system messages or the current request; when no older exchange can go, or the shortened
  rendering does not match the cache, the start of the reply being generated) when the context fills, and trim a conversation longer than the context by whole exchanges instead of
  rejecting it. `LlamaEngine.chatDroppedMessages` counts the discarded messages; the
  next turn with the full history skips them and reuses the KV cache. `LlamaEngine.supportsContextShift` tells whether
  the model can shift (not M-RoPE vision models such as Qwen2-VL, nor recurrent or hybrid models such as Mamba).

### Upgrading

- `ChatOptions` (experimental) has a fourth constructor parameter and `copy` parameter, `contextShift` (#290): code
  compiled against the previous `ChatOptions` constructor or `copy` must be recompiled.
