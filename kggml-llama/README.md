# `:kggml-llama`

On-device text generation with [llama.cpp](https://github.com/ggml-org/llama.cpp) for Android, iOS and JVM Desktop.
`llama.cpp` is linked dynamically against the shared ggml in `:kggml-runtime`; see [`native/README.md`](native/README.md)
for the native layer, its C ABI and the build scripts.

```kotlin
val engine = LlamaEngine(
    modelPath = "/path/to/model.gguf",
    backendConfig = BackendConfig(backend = ComputeBackend.AUTO, gpuLayers = BackendConfig.ALL_GPU_LAYERS),
    contextConfig = LlamaContextConfig(contextLength = 4096),
)

engine.generate("Write a haiku about the sea.", GenerationOptions(maxTokens = 64)).collect { event ->
    when (event) {
        is TokenEvent.Token -> print(event.text)
        is TokenEvent.Completed -> println("\n[${event.stopReason}]")
        is TokenEvent.Error -> throw event.exception
    }
}
engine.close()
```

## Features

| Feature | API | Notes |
| --- | --- | --- |
| Streaming generation | `generate(prompt, options): Flow<TokenEvent>` | Cold flow; tokens stream as they are sampled, multi-byte UTF-8 characters split across tokens are held back until complete. Stops on end of generation, `maxTokens`, `stopSequences` or a full context (`StopReason`). `generateText()` collects it into a `GenerationResult`. |
| Chat | `chat(messages, options, chatOptions): Flow<TokenEvent>`, `chatText()`, `formatChat()` | Experimental. Renders a `ChatMessage` list (`SYSTEM` / `USER` / `ASSISTANT`, images, audio clips and videos on `USER` messages) with the chat template stored in the GGUF (`chatTemplate`), a Jinja override or a llama.cpp builtin format (`ChatOptions.template`), then streams like `generate`. Stops on the model's end-of-turn token (not emitted) and reuses the KV cache of the earlier turns. See [Chat templates](#chat-templates). |
| Tool calling (experimental, #408) | `ChatOptions.tools`, `toolChoice`, `ChatEvent.ToolCallParsed`, `ChatMessage.tool()` | Tool definitions rendered by the model's template, calls constrained by llama.cpp's lazy grammar and parsed into `ToolCall`s (with the `kggml-llama-agent` add-on). See [Tool calling](#tool-calling). |
| Context shifting (experimental, #290) | `generate(prompt, options, ContextShift())`, `ChatOptions.contextShift`, `supportsContextShift`, `chatDroppedMessages` | When the context fills, discard old tokens from the KV cache and continue instead of ending with `CONTEXT_FULL` (llama-server's `--context-shift`); `chat` discards whole exchanges and trims a conversation longer than the context. See [Context shifting](#context-shifting). |
| Cancellation | cancel the collector, `abortActiveGeneration()`, `close()` | Wired to `llama_set_abort_callback`: a running `llama_decode` stops within one graph step. Collector cancellation throws `CancellationException`; `abortActiveGeneration()` / `close()` end the flow with a terminal `TokenEvent.Error(InferenceCancelledException)`. |
| Sampling | `GenerationOptions`, `SamplerOptions` | temperature (`<= 0` = greedy), top-k, top-p, min-p, repetition penalty, seed; experimental (#298): presence / frequency penalties, logit bias, DRY, XTC, typical-p, top-n-sigma, dynamic temperature, mirostat v1 / v2 and token log-probabilities ([Sampling](#sampling)). |
| Constrained decoding | `GenerationOptions.grammar` | `LlamaGrammar.gbnf(text)`, `LlamaGrammar.jsonSchema(schema)` (JSON Schema → GBNF in common Kotlin), `LlamaGrammar.json()`. |
| Prompt cache | `GenerationOptions.reusePromptCache` | The engine keeps one conversation in its KV cache; a new prompt only evaluates the part after the longest common token prefix. |
| KV-cache sessions | `saveSession(): ByteArray`, `restoreSession(bytes)`, `clearSession()` | Token history + `llama_state_seq_*` data in a versioned, CRC-32-checked container with a model fingerprint and the KV cache types. Restore on any engine with the same model and the same `kvCacheConfig`. Only restore sessions from trusted storage. |
| KV cache types (experimental, #295) | `LlamaEngine(modelPath, KvCacheConfig(keyType, valueType), …)`, `kvCacheConfig` | Store keys and values as F16 (default), `Q8_0` or `Q4_0` (llama.cpp `type_k` / `type_v`): about 1/2 or 1/4 of the F16 cache memory, so a longer context fits. See [KV cache types](#kv-cache-types). |
| Embeddings | `embed(text, normalize = true): FloatArray` | Separate lazily created embedding context (pooling: `LlamaContextConfig.embeddingPooling`), never disturbs the generation session. |
| Batched embeddings (experimental, #417) | `embed(texts, normalize = true): List<FloatArray>`, `LlamaContextConfig.embeddingMaxSequences` | Several texts per `llama_decode()` call for indexing. See [Batched embeddings](#batched-embeddings). |
| Reranking (experimental, #416) | `rerank(query, documents, topN = null): List<RerankResult>`, `LlamaModelInfo.isReranker`, `classifierLabels` | Relevance scores from a cross-encoder reranker GGUF, best document first. See [Reranking](#reranking). |
| Parallel sequences (experimental, #421) | `LlamaContextConfig.maxSequences`, `generateBatch(prompts, options): Flow<BatchTokenEvent>`, `generateContinuations(prompt, count, options)`, `generateTextBatch()`, `generateTextContinuations()` | Several prompts, or several continuations of one, generated at once in one context: one `llama_decode()` call per step for all. See [Parallel sequences](#parallel-sequences). |
| Shared model (experimental, #415) | `LlamaModel(path, backendConfig, options)`, `newEngine(contextConfig, kvCache, draftModel, cpuThreads)` | Several independent engines on one copy of the weights, projector and LoRA adapters. See [Sharing a model](#sharing-a-model). |
| Token scoring (experimental, #347) | `score(tokens, firstScored, topK, queries): TokenScores` | Teacher-forced, one pass over the generation context: per position the log-probability of the next token, the top-k tokens and any queried tokens (perplexity, KL divergence between backends or models). The last row predicts the token after the sequence, so its `tokenLogProbabilities` entry is `NaN`: leave it out of a perplexity. The scored tokens become the session. |
| LoRA adapters (experimental, #296) | `LlamaEngineOptions(loraAdapters = listOf(LlamaLoraAdapter(path, scale)))`, `setLoraScales()`, `loraScales` | Fine-tuned adapters (`convert_lora_to_gguf.py`) loaded with the model and applied to generation, chat, scoring and embeddings; scales change at run time. See [LoRA adapters](#lora-adapters). |
| Speculative decoding (experimental, #299) | `LlamaEngineOptions(draftModel = LlamaDraftModel(path))`, `speculativeStats`, `resetSpeculativeStats()` | A small draft model with the same tokenizer proposes tokens the model verifies in one batched decode with its own sampler: the same output (sampler settings, grammar, seed), faster when drafts are accepted. Text prompts only. See [Speculative decoding](#speculative-decoding). |
| Tokenizer | `tokenize()`, `detokenize()` | |
| Vision-language models | `LlamaEngineOptions(projectorPath)`, `generate(prompt, images, options)` | libmtmd projector (`mmproj-*.gguf`) loaded next to the model on the same backend. `LlamaImage.Encoded` (PNG / JPEG / BMP / GIF / ... bytes) or `LlamaImage.Rgb` (packed RGB888) — in memory only, never written to a temporary file. One `LlamaEngine.MEDIA_MARKER` per image in the prompt (prepended when absent). |
| Audio-language models (experimental, #297) | `generate(prompt, media, options)`, `supportsAudio`, `audioSampleRate`, `ChatMessage.user(content, media)` | `LlamaAudio.Pcm` / `Pcm16` (interleaved float / 16-bit PCM at any rate and channel count) or `LlamaAudio.Encoded` (WAV / MP3 / FLAC bytes), alone or mixed with images (`LlamaMedia`), converted to the projector's mono rate in memory. See [Audio](#audio). |

## Chat templates

Experimental (`@OptIn(ExperimentalKggmlApi::class)`, #289). `chat` takes the whole conversation on every call, renders
it with a chat template and the template's generation prompt, and hands the result to the same decode loop as
`generate`:

```kotlin
val messages = mutableListOf(ChatMessage.system("Be brief."), ChatMessage.user("Hi"))
val first = engine.chatText(messages, GenerationOptions(maxTokens = 128))
messages += ChatMessage.assistant(first.text)
messages += ChatMessage.user("And in French?")
engine.chat(messages).collect { event -> /* TokenEvent.Token / Completed / Error, as for generate */ }
```

- **Template sources** (`ChatOptions.template`):
  - `ChatTemplate.Model` (default): the GGUF's `tokenizer.chat_template` (`engine.chatTemplate`).
  - `ChatTemplate.Jinja(source)`: a template text, as in a GGUF or a Hugging Face `tokenizer_config.json`.
  - `ChatTemplate.Builtin(name)`: one of llama.cpp's fixed formats (`LlamaEngine.builtinChatTemplates()`, e.g.
    `"chatml"`, `"gemma"`, `"llama3"`).

  Jinja templates are rendered by llama.cpp's own Jinja engine (`common/jinja`, the one `llama-server` uses), so a
  template's system-prompt defaults, dates and `raise_exception` checks work as the model author wrote them. A template
  text that is exactly a builtin name (llama.cpp reports `"mistral-v7-tekken"` for some GGUFs without a template)
  uses that builtin format. A model **without** a template is an error, not a silent ChatML guess: a wrong format makes
  small models ramble without ever ending their turn. Pass `ChatTemplate.Builtin("chatml")` (or the right format) when
  you know it.
- **Messages.** The list must not be empty and must end with a `USER` message, or with an `ASSISTANT` message, which is
  continued (see "Reasoning and prefill"); `SYSTEM` messages are only allowed at the start. A template without a system
  role (e.g. Gemma 2) gets the system text merged into the first user message, as `llama-server` does.
- **Prefix reuse.** The rendered prompt reuses the longest common token prefix with the session
  (`GenerationOptions.reusePromptCache`). The reply's end-of-turn token is never decoded, so after appending the reply
  as `ASSISTANT` and a new `USER` message, normally only the end-of-turn marker and the new turn are evaluated. Reuse
  stops early, and the rest is re-evaluated (correct, only slower), when the template renders earlier turns
  differently (Qwen3 drops the `<think>` part of older assistant turns), or when the reply's text tokenizes
  differently from the sampled tokens (e.g. after trimming it).
- **Sessions.** The engine keeps no chat state besides the KV cache. To continue a conversation later,
  `saveSession()` after a turn; then `restoreSession(bytes)` and call `chat` with the full history: the restored
  session's matching token prefix is reused, so normally only the new turn is evaluated (see "Prefix reuse" for the
  templates that re-evaluate from the first mismatch).
- **Images.** `ChatMessage.user(text, images)` needs a projector (`supportsVision`). Put one
  `LlamaEngine.MEDIA_MARKER` per image in the text, or none (one marker per image is then prepended). A conversation
  with images starts a new session like `generate` with images, so every turn re-encodes its images.
- **Thinking and template variables.** `ChatOptions.enableThinking` sets the template variable `enable_thinking`
  for Qwen3, SmolLM3, ... (`null` keeps the template's default; to split the thinking from the answer, see "Reasoning
  and prefill"). `ChatOptions.templateVariablesJson` is a JSON object
  whose keys become template variables (`llama-server`'s `chat_template_kwargs`), e.g. `{"date_string":"26 Jul 2024"}`
  for Llama 3.x. Builtin formats ignore both.
- **Stopping.** Generation stops on the vocabulary's end-of-generation tokens (`<|im_end|>`, `<|eot_id|>`,
  `<end_of_turn>`, `<end_of_utterance>`, ...), which are not emitted: no stop sequences or clean-up are needed.
  `GenerationOptions.stopSequences` still apply, for older GGUFs whose end-of-turn token is not marked.
- **Errors.** Invalid messages, a model without a template, a template that does not parse (with its position), a
  template's own `raise_exception` (e.g. "Conversation roles must alternate user/assistant..."), an unknown builtin
  name and invalid `templateVariablesJson` end the flow with a terminal `TokenEvent.Error(InvalidInputException)`
  carrying the template engine's message; `chatText` / `formatChat` throw it. No C++ exception crosses the native
  boundary, and a GGUF's template is treated as untrusted input (bounded recursion, fuzzed). Every Jinja template load
  and render runs under an execution budget (#335): a template that loops too long, builds huge strings or lists, or
  runs past its deadline (10 seconds, longer for long conversations) fails with `InvalidInputException` ("the chat template exceeded its execution budget ...")
  instead of holding the engine thread. The limits sit far above what real templates use and grow with the
  conversation (the 84 reference templates of llama.cpp use under a third of them with 1000 messages of 4 KiB).
- **Control tokens.** The rendered prompt is tokenized with BOS as the vocabulary requires and with control-token
  text parsed (`GenerationOptions.addSpecialTokens` / `parseSpecialTokens` are ignored), as in `llama-server`. That
  includes control-token text inside a message's content: a user who types `<|im_end|>` ends the turn. Do not pass
  untrusted text that could contain such markers, or strip them first.
- `formatChat(messages, chatOptions, addGenerationPrompt)` returns the prompt `chat` would evaluate (leading BOS text
  removed when the vocabulary adds it), for logging or for building prompts by hand.

## Reasoning and prefill

Experimental (`@OptIn(ExperimentalKggmlApi::class)`, #407).

**Reasoning.** Reasoning models write their chain of thought before the answer, each family in its own format:
`<think>...</think>` (Qwen3, the DeepSeek-R1 distills, SmolLM3, GLM), gpt-oss's `analysis` / `final` channels, and
others. `chatEvents` (and `chatReply`, which returns the `ChatReply` of its `ChatEvent.Completed`) separates them as
`llama-server` does: it renders the conversation with llama.cpp's chat layer, which reads the template to find the
model's format (llama.cpp's dedicated handlers, or the analysis that renders the template with test messages), and
parses the reply as it streams:

- `ChatEvent.ReasoningDelta` / `ContentDelta`: the new reasoning / answer text, never retracted and never split inside
  a UTF-8 character; a marker split across tokens is held back until it is complete.
- `ChatEvent.Completed(reply)`: `reply.message` is the parsed assistant message (`reasoning` and `content`), ready to
  append to the conversation. The template renders an earlier turn's reasoning as `reasoning_content`, which is what
  the model expects (Qwen3 drops it from older turns, gpt-oss keeps the analysis of the current one). A reply cut off
  inside its markers (`maxTokens`, a full context) keeps what had been parsed.
- `ChatOptions.reasoning`: `PARSE` (default), `HIDE` (no `ReasoningDelta`, `reply.message.reasoning` `null`) or `RAW`
  (the reply unparsed, as `ContentDelta`s, rendered by the engine's own renderer as `chat` does).

`PARSE` and `HIDE` need the add-on [`kggml-llama-agent`](../kggml-llama-agent/README.md): add
`com.donfuldauer:kggml-llama-agent` and call `LlamaAgent.install()` once; without it they fail with an
`InvalidInputException` that names it. A template whose format the parser does not know (it has no reasoning markers
llama.cpp can find) is parsed as content only. Builtin templates (`ChatTemplate.Builtin`) are never parsed. `chat`
and `chatText` are unchanged: they stream `TokenEvent`s of the raw reply and never need the add-on. The prompt cache,
prefix reuse and context shifting work as for `chat`; a context shift re-renders the kept turns with the same renderer.

**Prefill.** A conversation that ends with an `ASSISTANT` message continues it instead of opening a new turn
(`continue_final_message`, as in Hugging Face `transformers` and `llama-server`): use it to start the answer the way
you want ("`{"`", "Sure, here is"). `chat`, `chatText` and `formatChat` continue the message's content with the
engine's renderer. When the template's generation prompt opens a reasoning block (`<think>`), that block is closed,
empty, before the content, so the model goes on with the answer. This renderer cannot continue the reasoning itself: a
final assistant message with `reasoning` fails there with an `InvalidInputException`. `chatEvents` with the add-on
continues the reasoning too (an assistant message with reasoning and empty content continues the reasoning). A template
that cannot continue a message (one whose rendering of the message cannot be cut after its text) fails with
`InvalidInputException`. The prefill is not part of the deltas; `reply.message` holds the whole message, prefill
included.

## Tool calling

Experimental (`@OptIn(ExperimentalKggmlApi::class)`, #408). Function calling as `llama-server` does it, for the
models whose chat template renders tools (Qwen 2.5 / 3, Llama 3.1+, Mistral Nemo, Hermes, gpt-oss, Functionary, ...):

- `ChatOptions.tools`: the `ChatTool`s the model may call, each a name (1 to 64 of `[A-Za-z0-9_-]`), a description and
  its parameters as a JSON Schema object (`ChatTool.NO_PARAMETERS` for none). The template renders them into the prompt.
- `ChatOptions.toolChoice`: `ToolChoice.Auto` (the default: the model answers or calls), `None` (tools are described
  but never called), `Required` (at least one call) or `Named(name)` (that tool). `parallelToolCalls` lets the model
  call several tools in one reply.
- The engine constrains the calls with llama.cpp's grammar for the model's format: with `Auto` the grammar is lazy, so
  the model writes free text until it starts a call (the format's trigger), and the call itself is then guaranteed to
  parse; with `Required` / `Named` the whole reply is a call. A `GenerationOptions.grammar` cannot be combined with
  tools (`InvalidInputException`).
- `chatEvents` emits `ChatEvent.ToolCallParsed(index, call)` once each `ToolCall` (`id`, `name`, `argumentsJson`) is
  complete, and `reply.message.toolCalls` holds them all; the call markup never appears in `ContentDelta`. A format
  without call ids gets made-up ones (`call_...`).
- Run each tool yourself, then append the assistant message (`reply.message`) and one `ChatMessage.tool(callId,
  result)` per call, and call `chatEvents` again: the template renders the calls and results in the model's format.

Tool calling needs `chatEvents` / `chatReply` with `ChatReasoning.PARSE` or `HIDE`, the
[`kggml-llama-agent`](../kggml-llama-agent/README.md) add-on and a Jinja template (the model's own or
`ChatTemplate.Jinja`); `RAW`, `chat`, `chatText`, `formatChat` and builtin templates reject tools and `TOOL` messages
with an `InvalidInputException`. A template that renders no tools still gets their definitions only through the
format llama.cpp's template analysis finds; small models often call tools unreliably, so validate the arguments.

## Sampling

`GenerationOptions` holds the classic samplers (temperature, top-k, top-p, min-p, repetition penalty, seed). Its
experimental `sampler: SamplerOptions` (#298) adds the rest of llama.cpp's sampler chain and token log-probabilities.
Every option defaults to off: `SamplerOptions.DEFAULT` builds exactly the classic chain, so existing code samples the
same tokens. Each stage below is added only when it is enabled; a GBNF grammar (`GenerationOptions.grammar`) is applied
before the chain.

| Mode | Chain |
| --- | --- |
| sampling (`temperature > 0`) | logit bias → penalties → DRY → top-n-sigma → top-k → typical-p → top-p → min-p → XTC → temperature (dynamic with `dynamicTemperatureRange`) → distribution (`seed`) |
| mirostat (`temperature > 0`, `mirostat = Mirostat.V1()` / `V2()`) | logit bias → penalties → DRY → temperature → mirostat |
| greedy (`temperature <= 0`) | logit bias → penalties → DRY → argmax |

| Option | Default (off) | Notes |
| --- | --- | --- |
| `presencePenalty`, `frequencyPenalty` | `0` | Share `GenerationOptions.repeatLastN`'s window with `repeatPenalty`. |
| `logitBias: Map<Int, Float>` | empty | Added to the token's logit; `Float.NEGATIVE_INFINITY` bans it. An id outside the vocabulary, or banning an end-of-generation token while a grammar is set, ends the generation with `InvalidInputException`. |
| `dry: DryOptions?` | `null` | `multiplier`, `base` (1.75), `allowedLength` (2), `penaltyLastN` (64), `sequenceBreakers` (`\n`, `:`, `"`, `*`). |
| `xtc: XtcOptions?` | `null` | `probability`, `threshold` (0.1). |
| `typicalP` | `1` | Locally typical sampling. |
| `topNSigma` | `0` | Keeps tokens within `n` standard deviations of the largest logit. |
| `dynamicTemperatureRange`, `dynamicTemperatureExponent` | `0`, `1` | Temperature in `temperature ± range`, by entropy. |
| `mirostat: Mirostat?` | `null` | `Mirostat.V1(tau, eta)` / `Mirostat.V2(tau, eta)` (5, 0.1); needs `temperature > 0`. |
| `topLogprobs` | `0` | `1..20`: report log-probabilities (below). |

- **Penalties and DRY apply in every mode**, mirostat included (llama.cpp's own sampler drops them with mirostat).
  Their history starts with the prompt's last `repeatLastN` (penalties) or `DryOptions.penaltyLastN` (DRY) tokens;
  multimodal prompts contribute only the generated tokens.
- **Mirostat ignores the truncation samplers** (top-k, typical-p, top-p, min-p, XTC, top-n-sigma): it picks its own
  cut-off. XTC and mirostat use `GenerationOptions.seed`, so seeded runs are reproducible.
- **Greedy decoding stays deterministic argmax:** XTC, typical-p, top-n-sigma, the dynamic temperature and the
  truncation samplers are ignored; the logit bias, the penalties and DRY still change which token is the argmax.
- **Log-probabilities** (`topLogprobs = n`): every `TokenEvent.Token` carries `logprobs: TokenLogprobs` with the
  token's `logprob` and the `n` most likely alternatives (`top`, most likely first), and `GenerationResult.logprobs`
  lists them index-aligned with `tokens`. They are natural-log probabilities under the model's **raw** distribution
  (the log-softmax of the logits, before grammar, bias, penalties and temperature), as llama-server reports by
  default: they score the text independently of the sampling settings, so a token forced by a grammar or a bias can
  have a very low `logprob`, and a banned token can still be among the alternatives. Computing them costs one pass
  over the vocabulary per token; with `topLogprobs = 0` (the default) `logprobs` is `null`.

```kotlin
@OptIn(ExperimentalKggmlApi::class)
suspend fun creative(engine: LlamaEngine, bannedTokenId: Int): GenerationResult {
    val options = GenerationOptions(
        temperature = 0.9f,
        seed = 42,
        sampler = SamplerOptions(
            presencePenalty = 0.3f,
            dry = DryOptions(multiplier = 0.8f),
            xtc = XtcOptions(probability = 0.5f),
            logitBias = mapOf(bannedTokenId to Float.NEGATIVE_INFINITY),
            topLogprobs = 3,
        ),
    )
    val result = engine.generateText("Once upon a time", options)
    result.logprobs?.forEachIndexed { i, lp -> println("${result.tokens[i]}: ${lp.logprob} ${lp.top.map { it.text }}") }
    return result
}
```

## Context shifting

Experimental (#290). By default a generation ends with `StopReason.CONTEXT_FULL` when the KV cache is full, and a
`chat` conversation that does not fit is an `InvalidInputException`. A `ContextShift` makes the engine discard old
tokens instead, move the remaining positions down (llama.cpp rotates the cached keys on the next decode) and continue,
as `llama-server --context-shift` does:

- **`generate(prompt, options, ContextShift(keepTokens, discardFraction))`** keeps BOS plus `keepTokens` tokens (or the
  whole prompt with `ContextShift.KEEP_PROMPT`, at most the context minus 4) and discards `discardFraction` (default
  half) of the rest each time the context fills. Token indices keep counting, `maxTokens` counts generated tokens, and
  with `GenerationOptions.UNLIMITED` only an end-of-generation token, a stop sequence or cancellation ends it. A
  prompt longer than the context is still rejected.
- **`chat(messages, options, ChatOptions(contextShift = ContextShift.DEFAULT))`** prefers whole exchanges: it
  discards the oldest exchanges (a `USER` message and the replies after it) when the template's rendering of the
  shortened conversation matches the KV cache exactly, and never the leading `SYSTEM` messages or the current request.
  `keepTokens` is ignored; `discardFraction` is the minimum share discarded per shift. A conversation longer than the
  context is trimmed by whole exchanges before generating (a binary search, a few renderings even for long histories);
  if the system messages and the last user message alone do not fit, that is an `InvalidInputException`. When no
  older exchange can go (only one turn so far, or a template that merges the system prompt into the first user message
  or rewrites older turns), the start of the reply being generated is discarded instead, after the whole rendered
  prompt; if the prompt leaves fewer than 2 positions for that, the reply ends with `CONTEXT_FULL`. The next turn then
  re-evaluates from the cut inside the reply, which is correct, only slower; the discarded earlier exchanges stay
  skipped.
- **Cancellation right after a shift.** The cached keys are rotated for their new positions by the next decode. When
  that decode fails or is cancelled (rare: it directly follows the shift), the session is emptied rather than kept
  half-rotated, and the next call evaluates its prompt from scratch.
- **Dropped messages.** `chatDroppedMessages` counts the messages discarded from the front of the conversation (show
  "N earlier messages are no longer in context"). Keep passing the full history: when it starts with the discarded
  messages, the engine skips them and only the new turn is evaluated. It resets on `clearSession`, `restoreSession`,
  `score`, any `generate`, and a `chat` without `contextShift`, with `reusePromptCache = false` or with a history that
  does not start with the discarded messages. It is not part of `saveSession()`: store it next to the saved session
  and pass the history without those messages after `restoreSession()`.
- **Unsupported models.** `supportsContextShift` is `false` for M-RoPE vision models (Qwen2-VL and later) and
  recurrent or hybrid models (Mamba, RWKV, Jamba, Granite-H, LFM2): their generations end with `CONTEXT_FULL` as
  without a `ContextShift`, and a warning is logged once per engine. A session holding images (a vision chat) does not
  shift either, though a vision conversation longer than the context is still trimmed by whole exchanges with their
  images.
- **Quality.** The model never sees the gap, so what follows a shift depends on the model. With a quantized K cache,
  each shift dequantizes, rotates and re-quantizes the keys, so error accumulates over many shifts (the default F16
  cache only rounds to F16).

## KV cache types

The experimental factory overload `LlamaEngine(modelPath, kvCache = KvCacheConfig(keyType, valueType), …)` (#295)
chooses how the generation context stores its KV cache; the factory without it, and every engine before 0.4, use F16.

| `KvCacheType` | Bytes per 32 values | Memory vs. F16 |
| --- | --- | --- |
| `F16` (default) | 64 | 1 |
| `Q8_0` | 34 | 0.53 |
| `Q4_0` | 18 | 0.28 |

- **Rules.** A quantized value cache needs flash attention: `BackendConfig.useFlashAttention = false` throws
  `IllegalArgumentException` from the factory, `null` (automatic) lets llama.cpp turn it on, and a device profile that
  turns it off is not applied to that setting. A quantized key works with or without it. Quantized types store 32
  values per block, so the model's key / value head sizes must be multiples of 32 (most models' are 64 or 128);
  otherwise, and for unequal types on an MLA model (DeepSeek-V2/V3 style), loading throws `InvalidInputException`.
- **Mixed types.** Keys are the more sensitive half: `KvCacheConfig(Q8_0, Q4_0)` is a common trade-off. Metal's flash
  attention needs equal types, so on Apple GPUs mixed types run attention on the CPU: prefer equal types there.
- **Backends.** F16, Q8_0 and Q4_0 are the types every bundled backend writes and reads on the device: CPU (all),
  Metal (flash attention with equal K / V types), Vulkan (mixed allowed; needs subgroup shuffle + vote or coopmat2,
  otherwise attention runs on the CPU), OpenCL (Q8_0 / Q4_0, same or mixed; Adreno A7x runs quantized attention on
  the CPU). An op a backend lacks falls back to the CPU, which is slower but never wrong.
- **Scope.** Only the generation context uses the types; the embedding context of `embed()` stays F16. After a
  backend fallback (e.g. a failed GPU warm-up with `AUTO`) the CPU context keeps them.
- **Sessions.** `saveSession()` records the types; `restoreSession()` of a session saved with other types throws
  `InvalidInputException` and leaves the current session untouched. Sessions from before 0.4 restore into F16
  engines.
- **Estimate.** `kggml-model-manager`'s `estimateLlmPeakRam(header, options, keyCacheType, valueCacheType)` sizes the
  cache with the same block arithmetic (`GgmlType.entries.first { it.id == type.ggmlTypeId }`).
- **Shifting.** With a quantized K cache each [context shift](#context-shifting) dequantizes, rotates and
  re-quantizes the keys.

## Batched embeddings

`embed(texts)` (experimental, #417) returns one vector per text, in order, and evaluates several texts in one batch, each
as a sequence of its own. The vectors equal those of `embed(text)` up to floating-point differences.

- **Batch size.** Consecutive texts share a batch while they hold at most `LlamaContextConfig.embeddingContextLength`
  tokens together (default 512) and are at most `embeddingMaxSequences` (default 64, up to 256). With passages of a few
  hundred tokens the default holds only one or two: raise `embeddingContextLength` (e.g. 2048 or 4096), which costs
  KV-cache and compute memory, to batch more. Texts of similar length pack best.
- **Limits.** A text longer than `embeddingContextLength`, or without tokens, fails the whole call with
  `InvalidInputException` naming its index, before anything is evaluated. So does a text beyond the training context of
  a model with absolute position embeddings (`LlamaModelInfo.trainContextLength`; 512 tokens for many BERT embedders),
  which a larger `embeddingContextLength` does not raise: split long documents.
- **Cancellation.** Cancelling the caller, `abortActiveGeneration()` and `close()` stop the running batch; finished
  vectors of the call are discarded. The engine serves other calls only after the whole list, so split a very large one.
- **Memory.** The sequences share one KV cache. The state of recurrent and hybrid models (Mamba, RWKV, LFM2) is
  allocated per sequence instead, and their batches run one sequence after the other: set `embeddingMaxSequences = 1` for them.
  The embedding context is created again when the first list needs more sequences than `embed(text)` did.
- **Speed.** On a CPU the gain is modest, because one text already keeps the cores busy: 32 passages of 16 words with
  Qwen2.5-0.5B Q4_K_M took 1.13x less time in batches than one by one (6.5 instead of 5.8 texts/s, 4-core x86_64 cloud
  VM, median of 5). GPU backends have not been measured yet. The `:benchmarks` scenario `llama-qwen05-q4km-embeddings`
  measures both ways on your hardware ([benchmarks/README.md](../benchmarks/README.md)).

## Reranking

`rerank(query, documents)` (experimental, #416) scores how relevant each document is to a query with a cross-encoder
reranker model and returns `RerankResult(index, score)`, best first; `topN` limits the list. A reranker reads query and
document together, so it orders the hits of an embedding search better than the search itself, at the cost of one model
evaluation per document: retrieve 20-100 candidates with `embed`, then rerank those.

- **Models.** GGUFs with a classification head: BERT-style rerankers (bge-reranker, jina-reranker) and Qwen3-Reranker.
  `modelInfo.isReranker` tells, and `rerank` on any other model throws `InvalidInputException`. Other text classifiers
  have such a head too; they are ranked by their first output (`modelInfo.classifierLabels`). A Qwen3-Reranker GGUF must
  contain the head (`cls.output.weight`), which conversions made with an old llama.cpp lack.
- **Scores** are those of llama.cpp's server (`/v1/rerank`). Their scale is the model's: an unbounded logit for BGE,
  -1 to 1 for Jina BERT v2, a probability for Qwen3. Compare scores of the same model only.
- **Pair format.** The model file's rerank template (`tokenizer.chat_template.rerank`) if it has one, otherwise
  llama.cpp's default (`<s> query </s></s> document </s>` for BERT-style vocabularies). With a template, control tokens
  written in the texts act as control tokens, as in llama.cpp: strip them from untrusted text.
- **Limits.** The query and one document must fit in `LlamaContextConfig.embeddingContextLength` (default 512 tokens) and
  in the model's training context together; a longer pair fails the whole call with `InvalidInputException` naming the
  document, before anything is scored. Nothing is truncated, so split long documents.
- **Batches.** Documents share a batch like the texts of [`embed(texts)`](#batched-embeddings), up to
  `embeddingContextLength` tokens and `embeddingMaxSequences` documents. The scores use a context of their own, which
  leaves the generation session alone and takes memory next to the embedding context.
- **Cancellation** works as for `embed(texts)`.

## Parallel sequences

An engine opened with `LlamaContextConfig(maxSequences = n)` (experimental, #421) generates up to `n` texts at once:

```kotlin
@OptIn(ExperimentalKggmlApi::class)
suspend fun titles(engine: LlamaEngine, article: String): List<String> =
    engine.generateTextContinuations("$article\n\nTitle:", count = 4, GenerationOptions(maxTokens = 16, seed = 1)).map { it.text }
```

`generateBatch(prompts)` takes different prompts, `generateContinuations(prompt, count)` forks one. Both stream
`BatchTokenEvent(sequence, event)`, where `sequence` is the index of the prompt or continuation and `event` what
`generate` would send; the `generateText...` variants return one `GenerationResult` per sequence.

- **Options per sequence.** `GenerationOptions` apply to each sequence on its own: sampler state, grammar, stop sequences,
  `maxTokens`. Sequence `i` samples with `seed + i`, so continuation `i` can be repeated alone with `generate`; without
  a seed each gets a random one. With greedy options all continuations of a prompt are the same.
- **Same output.** Greedy output equals that of `generate`, up to the floating-point differences of batched decoding,
  which can turn a near-tie between two tokens.
- **Shared context.** All sequences together fit in `contextLength`: size it for the prompts plus everything they
  generate. Prompts that do not fit fail with `InvalidInputException` before anything is evaluated. When the context
  fills, the sequences with the highest index end with `CONTEXT_FULL` and the others go on in their space.
- **Shared prefixes.** A prefix of 16 tokens or more that all prompts have in common (a system prompt, a document) is
  evaluated and stored once, and so is the prompt of all continuations. `TokenEvent.Completed.timings.promptTokens`
  counts it for sequence 0 only.
- **Prompt cache, sessions, context shifting.** A batch does not use the engine's session and leaves it empty:
  `reusePromptCache` has no effect, there is no context shift, and a conversation to continue is saved first with
  `saveSession()`. Only an empty list, or a batch rejected before anything is evaluated, leaves the session as it was:
  use `clearSession()` when you need it empty. `generate`, `chat`, `score`, `saveSession` and `restoreSession` work on their one sequence whatever
  `maxSequences` is.
- **Errors.** A sampling failure ends its sequence only. A failed decode, `abortActiveGeneration()` and `close()` end
  every unfinished sequence with the same `TokenEvent.Error`; cancelling the collector stops them all.
- **Memory.** The KV cache is sized by `contextLength`, not by `maxSequences`. The state of recurrent and hybrid models
  (Mamba, RWKV, LFM2) is allocated once per sequence.
- **Not combined** with a draft model: `LlamaDraftModel` with `maxSequences > 1` is rejected when the engine is created.
- **Speed.** On a CPU, where one sequence already keeps the cores busy, four short prompts of 64 tokens each ran 1.35x
  faster in one batch than one after the other with Qwen2.5-0.5B Q4_K_M (67 instead of 49 tokens/s in total, 4-core
  x86_64 cloud VM, median of 5). GPU backends have not been measured yet. The `:benchmarks` scenario
  `llama-qwen05-q4km-parallel` measures both ways on your hardware ([benchmarks/README.md](../benchmarks/README.md)).

## Sharing a model

A `LlamaModel` (#415, experimental) loads the weights once, for any number of engines: a chat next to a summarizer, or
one engine per open conversation. Each engine is a full `LlamaEngine` with its own session, options and thread.

```kotlin
val model = LlamaModel(modelPath, BackendConfig.DEFAULT, LlamaModelOptions(projectorPath = projectorPath))
val chat = model.newEngine(LlamaContextConfig(contextLength = 8192))
val titles = model.newEngine(LlamaContextConfig(contextLength = 1024), cpuThreads = 2)
```

- **What is shared.** The weights, the projector and the LoRA adapters of `LlamaModelOptions`, and with them the
  backend: it is chosen when the model loads, fallback included, and holds for every engine. A context the GPU cannot
  create later fails `newEngine` with `BackendUnavailableException`.
- **What is not.** The KV cache and its types, the session, the embedding and rerank contexts, the LoRA scales
  (`setLoraScales` changes one engine) and a draft model, which each engine loads for itself.
- **Closing.** The weights are freed once the model and all its engines are closed, in any order.
  `LlamaModel.close()` only stops `newEngine`; `closeAndAwait()` waits for the memory, so for the engines too.
- **CPU threads.** Engines that generate at the same time compete for the cores, and ggml's threads busy-wait for each
  other: give each engine a share with `cpuThreads`, so that together they use no more than the performance cores. With
  Qwen2.5-0.5B Q4_K_M on a 4-core x86_64 cloud VM, four engines with one thread each generated 50 tokens/s in total
  (one engine with four threads: 41; medians of 2 runs). With four threads for each of the four engines, a benchmark of
  this kind had not finished after five minutes. Expect the same of engines with models of their own.
- **GPU.** Metal and Vulkan contexts compute independently. ggml's OpenCL backend cannot compute for two contexts at
  once, so there all llama engines of the process take turns, one decode at a time. On every backend a projector
  encodes one image or audio clip at a time. Engines get their turns in the order they ask; an abort ends the wait.
- **Memory.** In the run above each engine added 31 MiB to a process that held 463 MiB of weights once (2048-token
  contexts, most of them unused). `sharedModelPeakRam` of `:kggml-model-manager` adds up estimates for one model. The
  `:benchmarks` scenario `llama-qwen05-q4km-shared` measures both on your hardware
  ([benchmarks/README.md](../benchmarks/README.md)).
- **Or one engine.** Prompts that are ready together run faster as [parallel sequences](#parallel-sequences) of one
  engine; several engines are for work that starts, stops and is configured independently.

## Models from a descriptor or memory

`LlamaEngine(source)` and `LlamaModel(source)` load the GGUF from a `ModelSource` (experimental, #418): a path, a byte range
of an open file descriptor (an uncompressed Android asset, a picked document) or a `ByteArray`. Android examples:
[root README](../README.md#loading-models-from-android-assets--saf).

- **Lifetime:** the source is read only until the factory returns, including the second load of a backend fallback. Then
  close the descriptor or drop the array; engines of a `LlamaModel` never read it again.
- **Memory-mapping:** with `useMmap`, a descriptor's range is mapped when the model's tensor data starts at a multiple of
  32 bytes in the file, and the kernel can then drop and reload its pages. Otherwise, and for `ModelSource.Bytes`, the
  weights are read into allocated memory of the size of the model, and a warning is logged for a descriptor.
- **Errors:** a range outside the file, a truncated model and an unreadable descriptor throw `ModelLoadException`; a
  descriptor on Windows throws `InvalidInputException`.
- **Paths only:** the multimodal projector, LoRA adapters, the draft model and split GGUF files.

## LoRA adapters

A LoRA adapter (#296, experimental) is a fine-tune (a persona, an output format, a domain) stored as a few MB of
low-rank weights for one base model, so one copy of the base weights serves several variants. Convert a PEFT adapter
with llama.cpp's `convert_lora_to_gguf.py <adapter dir> --base <base model dir> --outtype f16` (the same base model
the GGUF you load was converted from), then list it in the engine options:

```kotlin
@OptIn(ExperimentalKggmlApi::class)
suspend fun persona(modelPath: String, adapterPath: String): String =
    LlamaEngine(
        modelPath,
        BackendConfig(),
        LlamaContextConfig(),
        LlamaEngineOptions(loraAdapters = listOf(LlamaLoraAdapter(adapterPath, scale = 1f))),
    ).use { engine ->
        val tuned = engine.generateText("Hello", GenerationOptions.GREEDY).text
        engine.setLoraScales(listOf(0f)) // the base model's behaviour, without unloading the adapter
        tuned + " / " + engine.generateText("Hello", GenerationOptions.GREEDY).text
    }
```

- **Scales.** `scale = 1` applies the adapter as trained, `0` keeps it loaded but inactive (bit-identical to an engine
  without it), negative values subtract it; several adapters add up. `setLoraScales(scales)` takes one scale per
  adapter, in the order of `loraAdapters`, and `loraScales` reads them.
- **Cache invalidation.** Keys and values in the KV cache were computed with the weights of their time, so a
  `setLoraScales` that changes the active adapters or a scale clears the session (`sessionTokenCount` is `0`; the next
  prompt is evaluated in full). Setting the current scales again keeps it.
- **Sessions.** `saveSession()` records the active adapters (by a digest of each file's contents, so the same file at
  another path counts as the same adapter) and their scales; `restoreSession()` of a session saved with other active
  adapters or scales throws `InvalidInputException`.
- **Embeddings.** `embed()` uses the adapters too, so a fine-tuned embedding model's adapter applies.
- **Memory.** llama.cpp reads an adapter's tensors into memory when the engine is created (they are not memory-mapped)
  and keeps them until it closes; for layers offloaded to a GPU they live in GPU memory. `kggml-model-manager`'s
  `estimateLoraAdapterRam(header)` returns that size. `ComputeBackend.CPU_ONLY` keeps them on the CPU.
- **Errors.** Creating the engine fails with `ModelLoadException` when an adapter file cannot be opened or is not a
  GGUF file, and with `InvalidInputException` when it is not a LoRA adapter (e.g. a base model), was converted for
  another architecture, or llama.cpp rejects its tensors (another base model of the same architecture, a truncated
  file, or a buffer that could not be allocated; the native log says which). Adapters cannot be added or removed on a
  live engine: create another engine.
- **Not supported.** Activated LoRA (aLoRA, `adapter.alora.invocation_tokens`) adapters are rejected, and control
  vectors are not exposed.

## Speculative decoding

Speculative decoding (#299, experimental) speeds up generation with a small **draft model** from the same family (for
example Qwen2.5-0.5B-Instruct Q8_0 for Qwen2.5-7B-Instruct Q4_K_M): each step the draft proposes up to
`maxDraftTokens` tokens by greedy decoding, and the model checks them all in one batched decode. This is llama.cpp's
`DRAFT_SIMPLE` scheme (`examples/speculative-simple`), implemented in Kggml's native layer over libllama.

```kotlin
@OptIn(ExperimentalKggmlApi::class)
suspend fun withDraft(modelPath: String, draftPath: String) =
    LlamaEngine(
        modelPath,
        BackendConfig(),
        LlamaContextConfig(),
        LlamaEngineOptions(draftModel = LlamaDraftModel(draftPath, maxDraftTokens = 4)),
    ).use { engine ->
        val reply = engine.generateText("Write a haiku about the sea.", GenerationOptions.GREEDY)
        reply.text to engine.speculativeStats?.acceptanceRate
    }
```

- **Choosing a draft.** It must share the model's tokenizer: llama.cpp's checks (the same tokenizer type, the same BOS /
  EOS handling, vocabulary sizes at most 128 apart, identical token texts from id 5 on) run when the engine is created,
  and a mismatch fails it with `InvalidInputException("draft model vocabulary is incompatible with the target: ...")`.
  The smaller and more similar the draft, the better; a draft about 10x smaller than the model is typical.
- **Exact output.** Every emitted token is sampled from the model with the generation's own sampler, in the same order
  and with the same random draws as without a draft, so sampler settings, grammars, stop sequences, `maxTokens` and
  the seed behave as without it, and the output is the same apart from the floating-point differences between a
  batched and a single-token decode (the CPU's differ by less than `1e-4` in log-probability). Log-probabilities
  (`SamplerOptions.topLogprobs`) are reported per token as usual.
- **When it helps.** Only accepted drafts save time: greedy and low-temperature generation of predictable text (code,
  structured output, translation) accept the most. High temperatures, a model that is itself small, or a draft that
  runs on a slow CPU next to a GPU model gain little or lose time. Measure with `speculativeStats`
  (`acceptanceRate`, `steps`, cumulative since the engine loaded or `resetSpeculativeStats()`) and the benchmark
  harness's `speculative` scenario ([`benchmarks/README.md`](../benchmarks/README.md)).
- **Memory.** The draft loads with the model, on the backend the model runs on (after a fallback too; `gpuLayers` sets
  its offload), with the model's threads, flash attention, `mmap` / `mlock` settings and KV cache types, and a context
  as long as the model's: add `estimateLlmPeakRam` of the draft (at the model's `contextLength`) to the model's.
- **Which prompts.** Text prompts of `generate` and `chat` speculate; image prompts decode plainly (image positions
  have no token ids to draft from). `saveSession` never stores the draft's cache, and after `restoreSession`,
  `clearSession` or an image prompt the next text prompt brings the draft up to date first.
- **Failures.** A failing draft decode (e.g. the GPU running out of memory for the draft) only turns speculation off
  for the rest of that generation. Near the end of the context the engine decodes plainly, so a full context ends with
  `StopReason.CONTEXT_FULL` or shifts (`ContextShift`) as without a draft. Cancellation stops the draft too.
- **LoRA and grammars.** The draft never gets the model's LoRA adapters (output stays exact; fewer drafts may be
  accepted), and it drafts without the grammar, so a grammar that rejects what the draft proposes lowers acceptance.
- **Not supported.** Recurrent and hybrid models (Mamba, RWKV, Qwen3.5 ...) as model or draft
  (`InvalidInputException`: their memory cannot drop rejected drafts), and drafters that need model-specific heads
  (EAGLE-3, MTP) or n-gram lookup.

## Images (VLM)

Image input needs the optional add-on `com.donfuldauer:kggml-llama-multimodal` (libmtmd, from 0.6.0 on; 2.46 MB per
`arm64-v8a` APK that text-only apps do not ship, [`kggml-llama-multimodal/README.md`](../kggml-llama-multimodal/README.md)).
Add it and call `LlamaMultimodal.install()` once before creating an engine with a projector; without it such an
engine fails with an `InvalidInputException` naming the dependency.

```kotlin
LlamaMultimodal.install() // kggml-llama-multimodal
val vlm = LlamaEngine(
    modelPath = "/path/to/SmolVLM-500M-Instruct-Q8_0.gguf",
    options = LlamaEngineOptions(projectorPath = "/path/to/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf"),
)
check(vlm.supportsVision)
val photo: ByteArray = readJpegFromCameraOrGallery() // stays in memory
val question = ChatMessage.user("What is in this picture?", listOf(LlamaImage.Encoded(photo)))
println(vlm.chatText(listOf(question), GenerationOptions(maxTokens = 96)).text)
```

`generate(prompt, images, options)` takes a hand-formatted prompt with one `LlamaEngine.MEDIA_MARKER` per image
instead.

The projector uses the engine's backend (`CPU_ONLY` creates no GPU backend for the image encoder either) and its
`cpuThreads` / `useFlashAttention`; `imageMinTokens` / `imageMaxTokens` bound dynamic-resolution projectors. An image
prompt starts a new session (image embeddings are not token ids, so there is no prefix to reuse); sessions with images
save and restore like text ones. Cancellation aborts the text decodes and is checked between image encodes. The
preprocessed images are freed as soon as they are in the KV cache, and the projector is freed by `close()` before
the model; invalid images, a marker / image count mismatch or a prompt that does not fit the context end the flow
with `InvalidInputException`. Audio bytes passed as a `LlamaImage.Encoded` are rejected (use `LlamaAudio.Encoded`).

## Audio

Audio-language models (experimental, #297) take in-memory clips through the same add-on and the same projector
option: Qwen2-Audio, Qwen2.5-Omni, Ultravox, Voxtral, Gemma 4, LFM2-Audio, Granite Speech and the other libmtmd
projectors with a Whisper-style audio encoder. `supportsAudio` says whether the loaded projector takes clips in
prompts, and `audioSampleRate` the rate its encoder expects (16 000 for every Whisper-style encoder).

```kotlin
LlamaMultimodal.install() // kggml-llama-multimodal
val alm = LlamaEngine(
    modelPath = "/path/to/ultravox-v0_5-llama-3_2-1b-Q8_0.gguf",
    contextConfig = LlamaContextConfig(contextLength = 4096),
    options = LlamaEngineOptions(projectorPath = "/path/to/mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf"),
)
check(alm.supportsAudio)
val clip = LlamaAudio.Pcm16(recordedSamples, sampleRate = 48_000, channels = 2) // stays in memory
val question = ChatMessage.user("What does the speaker ask for?", listOf(clip))
println(alm.chatText(listOf(question), GenerationOptions(maxTokens = 96)).text)
```

- **Formats.** `LlamaAudio.Pcm` (interleaved float in `[-1, 1]`) and `LlamaAudio.Pcm16` (interleaved signed 16-bit)
  take any rate in `1_000..384_000` Hz and 1 to 8 channels; `LlamaAudio.Encoded` takes a complete WAV, MP3 or FLAC
  file, decoded with miniaudio in memory. AAC / M4A / Opus are not supported: decode them with the platform
  (`MediaCodec`, `AVAudioFile`) into PCM first.
- **Conversion.** Natively, once per clip: 16-bit samples are scaled by 1 / 32768, channels are averaged to mono and
  the clip is resampled to `audioSampleRate` (miniaudio's linear resampler with its low-pass filter, which libmtmd
  ships). A mono float clip already at that rate is copied once into the projector's buffer and nothing else. Nothing
  is ever written to a temporary file, and `kggml-llama` never depends on `kggml-whisper` for this.
- **Cost.** The encoder works in 30 s chunks: every started chunk is one full encoder pass and adds the projector's
  tokens per chunk to the context, so a 2 s clip costs as much encoder work as a 30 s one. Give clips longer than a few
  seconds a larger `LlamaContextConfig.contextLength`; a prompt that does not fit ends with `InvalidInputException`.
- **Cancellation** is checked between chunks: one 30 s chunk (like one image) is encoded without interruption, so
  cancelling a long recording stops at the next chunk boundary.
- **Prompts.** `generate(prompt, media, options)` takes images and clips in marker order (one
  `LlamaEngine.MEDIA_MARKER` per item, prepended in order when the prompt has none); `ChatMessage.media` does the same
  per message. libmtmd adds the model's audio begin / end tokens itself. An audio prompt starts a new session, like an
  image prompt.
- **Errors** (`InvalidInputException`, naming the media index): a clip on a projector without `supportsAudio`, an image
  on one without `supportsVision`, undecodable bytes, a clip shorter than 2 samples after conversion, a marker / media
  count mismatch. None of them reaches a libmtmd assertion.
- **Out of scope:** realtime (streaming) audio input and models whose audio input is stream-only (e.g. Voxtral
  Realtime) or a voice reference for speech output (TTS, Moshi): their projectors report `supportsAudio == false`.
  Audio generation is not supported.

## Video

Vision-language models also take a video (experimental, #420, from 0.7.0 on) as frames the app has decoded, through the
same add-on and projector option as images. Kggml bundles no video codec: take the frames from the platform
(`MediaMetadataRetriever` or `MediaCodec` on Android, `AVAssetImageGenerator` on iOS and macOS) as packed RGB888.

```kotlin
LlamaMultimodal.install() // kggml-llama-multimodal
val vlm = LlamaEngine(
    modelPath = "/path/to/Qwen3VL-2B-Instruct-Q4_K_M.gguf",
    contextConfig = LlamaContextConfig(contextLength = 8192),
    options = LlamaEngineOptions(projectorPath = "/path/to/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"),
)
check(vlm.supportsVideo)
val frames: List<LlamaImage.Rgb> = decodeFrames(video, fps = 2f, width = 448, height = 256) // the app's decoder
val question = ChatMessage.user("What happens in this video?", listOf(LlamaVideo.Frames(frames, fps = 2f)))
println(vlm.chatText(listOf(question), GenerationOptions(maxTokens = 128)).text)
```

- **What the model gets.** libmtmd marks the frames as one video and adds timestamps. Models with a temporal merge
  (Qwen2-VL and later, LFM3-VL) encode two consecutive frames as one chunk. Qwen3-VL and LFM3-VL get a timestamp before
  every pair; the other models get one every five seconds, and a frame followed by a timestamp is not merged with the
  next one.
- **`supportsVideo`** is `true` for every projector with vision input. It does not say that the model was trained on
  video: one that was not (Gemma 3, SmolVLM) sees a series of images with timestamps.
- **Frame sampling.** Pass 1 to 2 frames per second, and fewer for a long or slow video. `fps` is the rate of the frames
  you pass, not of the file: the timestamps are computed from it. Qwen3-VL and LFM3-VL sample 2 frames per second
  themselves (at least 4 frames) and skip the rest of a denser video, so denser frames only cost memory. Every other
  model gets every frame.
- **Frame cap.** At most 768 frames, or the model's own maximum if that is lower (LFM3-Omni: 384). A longer video ends
  with an `InvalidInputException` that names the cap.
- **Token cost.** With a temporal merge, a pair of frames costs what one image of that size costs; without one, every
  frame does. Qwen3-VL needs one token per 32x32 pixels, so frames of 448x256 cost 112 tokens per pair, about 3 400
  tokens for 30 s at 2 frames per second plus the timestamps. Gemma 3 needs 256 tokens per frame whatever its size, so
  the same 60 frames cost 15 360. Set `LlamaContextConfig.contextLength` accordingly; a prompt that does not fit ends
  with `InvalidInputException`.
- **Frame size.** Scale the frames down before passing them; all must have the same size. Models that split a large
  image into tiles (MiniCPM-V, SmolVLM) do so for every frame.
- **Memory.** All frames are in memory until the prompt is tokenized: the app's own, a native copy (Android and JVM
  only) and libmtmd's. 60 frames of 448x256 are 21 MB per copy, 60 frames of 1920x1080 are 373 MB. No temporary file is
  written.
- **Cancellation** is not checked while the frames are preprocessed, before the first one is encoded; after that it is
  checked between frames or pairs.
- **Prompts** treat a video as one item: one `LlamaEngine.MEDIA_MARKER`, whatever its number of frames. It can be mixed
  with images and clips, and like them it starts a new session.
- **Out of scope:** encoded video files (MP4, WebM) and their soundtrack. For a model that also takes audio, pass the
  soundtrack as a `LlamaAudio` item of its own.

## Timing statistics

Every generation reports how long it took (experimental, #413): `TokenEvent.Completed.timings` and
`GenerationResult.timings` (`InferenceTimings` of `:kggml-core-api`) hold

- `promptTokens` / `promptMs`: the prompt tokens this call evaluated and the time it took to prepare (template,
  tokenization) and evaluate them. A prefix reused from the KV cache (`GenerationOptions.reusePromptCache`, a chat's
  earlier turns) is not evaluated again and not counted; for a multimodal prompt it counts its KV-cache positions;
- `generatedTokens` / `generationMs`: the emitted tokens and the time from the end of the prompt evaluation to the end
  of the generation (sampling, decoding, detokenizing; with a draft model, its proposals too);
- `timeToFirstTokenMs`, `totalMs` and the derived `promptTokensPerSecond` / `generationTokensPerSecond`.

They are measured with a monotonic clock on the engine's thread, from the start of the call's work there: time the
call waited for the engine (another call running) and time the engine waited for a slow collector of `generate` /
`chat` are not included, unlike wall-clock time around the call. `LlamaEngine.loadMs` is how long loading the model,
its context, projector and draft model took. `GenerationResult` equality ignores `timings`, so two runs of a
deterministic generation still compare equal; `TokenEvent.Completed` is a data class and compares them.

## Backends

`BackendConfig` is applied when the model is loaded: `CPU_ONLY` hands llama.cpp an empty device list (no GPU backend
is ever created — safe in the iOS background), `GPU_METAL` / `GPU_OPENCL` / `GPU_VULKAN` offload `gpuLayers` layers
to `LlamaEngineOptions.gpuDevice`, `AUTO` prefers Metal, then OpenCL, then Vulkan, then CPU, except on Android, where it always picks the CPU (it was
faster than OpenCL on an Adreno phone: root README, "Whisper and llama on Android GPUs"). Vulkan and OpenCL are only
available with the `:kggml-runtime-vulkan` / `:kggml-runtime-opencl` add-ons. llama.cpp has no Core ML path:
`NPU_COREML` falls back (or fails with `BackendUnavailableException` when `allowBackendFallback = false`).
`cpuThreads`, `useFlashAttention` and `useMmap` map to the llama.cpp context / model parameters.

## Threading

Every engine owns one dedicated thread (`SerialExecutor`); model loading, every inference call and the native
release in `close()` run on it, one at a time. Engines are ordinary objects: any number can coexist and run
concurrently, with models of their own or [sharing one](#sharing-a-model). `abortActiveGeneration()` and `close()` are
safe from any thread.

## Tests

- `commonTest`: engine lifecycle, generation, cancellation, sessions, embeddings, image prompts (projector
  loading, marker handling, chunk release, abort, invalid images) and audio prompts (`LlamaAudioTest`: validation,
  media order, per-item capability checks, chat media) against a deterministic fake of the C ABI;
  JSON-schema → GBNF conversion; UTF-8 streaming; session container; option validation. `LlamaChatTest`: chat
  message / option validation, special-token handling, prefix reuse across turns and after `restoreSession`, image
  chats, template-handle caching and release, errors, `chatText` / `formatChat`.
- `jvmTest` / `iosSimulatorArm64Test`: `NativeLlamaEngineContract` against the real library, driven by
  `TinyLlamaModel` (a synthetic 100 KB GGUF generated at test time, byte-identical to the native CTest fixture) and
  `TinyMmproj` (a synthetic 64 KB LLaVA-style vision projector for it, likewise byte-identical): real libmtmd
  in-memory RGB / BMP decoding, encoding, generation, cancellation and error codes, and `chat` on a variant of
  `TinyLlamaModel` with a Jinja chat template (rendering, BOS handling, prefix reuse across turns, `Builtin("chatml")`,
  a missing template, a vision chat with `TinyMmproj`), and audio prompts with `TinyAudioMmproj` (a synthetic 54 KB
  Qwen2-Audio projector, byte-identical to the CTest fixture: every `LlamaAudio` kind, errors, cancellation). `jvmTest`
  also checks that no
  temporary file is written and that projector / chunk objects return to their live-object baseline.
  `jvmTest` needs the host build (`native/scripts/build-host.sh`); `-Pkggml.requireNative=true` turns a missing
  library into a failure instead of a skip.
- `androidDeviceTest`: the same contract on a device or emulator, and `AndroidAssetModelTest`, which loads
  `TinyLlamaModel` from an uncompressed asset of the test APK (generated by the task `generateDeviceTestAssets`) and
  from a `ParcelFileDescriptor`. Run by hand with `scripts/ci/run-android-instrumented.sh`.
- `androidHostTest`: the Android binding degrades into a typed `NativeFailureException` on the host JVM.

## Manual verification (real models, physical devices)

Automated tests use a synthetic model, so output quality and GPU offload with real weights are checked by hand
during the final acceptance pass (`docs/MANUAL_VERIFICATION.md`):

1. Download a small instruct GGUF (e.g. a 0.5–1.5 B Q4_K_M model) to the device / desktop.
2. Load it with `BackendConfig.DEFAULT` and with `BackendConfig.CPU`; check `activeBackend` / `usesGpu` (Metal on
   iPhone / Apple Silicon, OpenCL on an Adreno GPU or Vulkan on a supported Android GPU with the matching add-on,
   CPU otherwise).
3. Chat (#289) with `chat(messages, GenerationOptions(maxTokens = 128))` and the model's own template, with several
   instruct GGUFs (e.g. Qwen2.5-0.5B, Gemma 3 1B, Llama 3.2 1B; SmolVLM with an image): text must be coherent, arrive
   token by token and stop at the end of the turn (`StopReason.END_OF_GENERATION`, no template markers in the text).
   Text conversations: append the reply and a second question; the second turn must answer in context and its first
   token must arrive visibly faster than the first turn's. Image chats (SmolVLM): ask a follow-up about the image; the
   answer must be coherent and stop at the end of the turn, but it is not faster (a conversation with images starts a
   new session and re-encodes everything every turn). Cancel the collecting coroutine mid-stream and confirm
   generation stops within ~100 ms.
4. Generate with `LlamaGrammar.jsonSchema(...)` for a small object schema; the output must parse and match the schema.
5. Text conversation only, with a template that renders earlier turns unchanged (e.g. Qwen2.5, Llama 3.2, Gemma; not
   Qwen3 with thinking, which drops earlier `<think>` blocks): `saveSession()` after a first `chat` answer,
   `restoreSession()` on a fresh engine and `chat` with the full history plus a follow-up: it must answer in context and
   reuse the restored prefix instead of re-evaluating the earlier turns (visibly faster first token).
6. `embed()` two paraphrases and one unrelated sentence with an embedding GGUF: the paraphrases' cosine similarity
   must be clearly higher.
7. VLM (#15): load a small vision model and its projector (e.g. SmolVLM-500M-Instruct Q8_0 + `mmproj`) with
   `BackendConfig.DEFAULT` and with `BackendConfig.CPU`. Describe a JPEG taken with the camera (`LlamaImage.Encoded`)
   and an `Rgb` bitmap converted from a platform image: the answers must describe the pictures. Abort a description
   mid-stream (stops promptly after the image encode) and confirm the app's cache / temp directories gain no files.
8. Context shifting (#290): chat past the context in the showcase ("Continue when the context is full" on) with a
   the showcase's default 4096-token context (`LlamaContextConfig.DEFAULT_CONTEXT_LENGTH`; for a quicker check set
   `contextConfig = LlamaContextConfig(contextLength = 1024)` in `LlamaChatModelFactory.open`,
   `samples/kggml-showcase/src/commonMain/kotlin/com/donfuldauer/kggml/samples/showcase/llm/ChatModel.kt`, and rebuild)
   and Qwen2.5-0.5B and Gemma 3 1B, on Android, iPhone and desktop. Raise "Max tokens" and ask for long answers until the
   status shows "earlier messages dropped": replies must stay coherent and keep answering in context of the recent
   turns, and the turn after a drop must not re-evaluate the whole conversation (its first token arrives about as fast
   as before the drop).
9. Quantized KV cache (#295): load Llama 3.2 1B Q4_K_M with `LlamaContextConfig(contextLength = 8192)` three times,
   with the F16 factory, `LlamaEngine(path, KvCacheConfig(KvCacheType.Q8_0), backendConfig, contextConfig)` and the
   same with `KvCacheConfig(KvCacheType.Q4_0)`, for each of these `backendConfig`s:
   - Android with `:kggml-runtime-opencl` on an Adreno GPU: `BackendConfig(ComputeBackend.GPU_OPENCL)`;
   - Android with `:kggml-runtime-vulkan`: `BackendConfig(ComputeBackend.GPU_VULKAN)` (on Android `AUTO` picks the CPU);
   - iPhone: `BackendConfig(ComputeBackend.GPU_METAL)`;
   - desktop GPU: `BackendConfig(ComputeBackend.GPU_METAL)` on a Mac, `BackendConfig(ComputeBackend.GPU_VULKAN)` with
     the Vulkan add-on elsewhere;
   - desktop CPU: `BackendConfig.CPU`.

   A GPU run passes when `activeBackend` is the requested GPU and `backendFallbackReason` is `null`; the CPU run when
   `activeBackend` is `CPU_ONLY` and `usesGpu` is `false`. Each run must answer a few chat questions sensibly, and the
   resident memory of the Q8_0 / Q4_0 runs must be lower than the F16 run's by about the difference of the
   `kvCacheBytes` of `estimateLlmPeakRam(header, options, GgmlType.Q8_0)` / `GgmlType.Q4_0` and of the F16 estimate.
10. LoRA adapters (#296): convert a small public PEFT LoRA for a small base model (e.g. a Qwen2.5-0.5B-Instruct
    adapter) with `convert_lora_to_gguf.py --base <base model dir> --outtype f16`, and the base model with
    `convert_hf_to_gguf.py`. Load the base GGUF with `LlamaEngineOptions(loraAdapters = listOf(LlamaLoraAdapter(adapter)))`
    on desktop CPU, an iPhone (`GPU_METAL`) and Android (CPU, and `GPU_VULKAN` / `GPU_OPENCL` with the add-ons): the
    replies must show the fine-tune's behaviour and, after `setLoraScales(listOf(0f))`, the base model's (compare with
    llama.cpp's `llama-cli -m <base> --lora <adapter>` on the same prompt, greedy). Resident memory must grow by about
    `estimateLoraAdapterRam(header).totalBytes` over the base model alone. An adapter converted for another base model
    must fail with `InvalidInputException`.
11. Speculative decoding (#299): run the benchmark harness's `speculative` scenario
    ([`benchmarks/README.md`](../benchmarks/README.md)) with Qwen2.5-7B-Instruct Q4_K_M and Qwen2.5-0.5B-Instruct Q8_0 on
    desktop (CPU and GPU), an iPhone (`GPU_METAL`) and Android (CPU): the output with the draft must equal the output
    without it (greedy), and the report records tokens/s with and without the draft, the speedup and
    `acceptanceRate`. Say "faster" in this README only for configurations measured at >= 1.3x.
12. Audio input (#297): load a small audio-language model and its audio projector (e.g. Ultravox v0.5 Llama 3.2 1B
    Q8_0 + its `mmproj`, or Qwen2-Audio-7B-Instruct Q4_K_M + its `mmproj`) with `BackendConfig.DEFAULT` and with
    `BackendConfig.CPU`, `LlamaContextConfig(contextLength = 4096)`, on desktop, an iPhone and Android. `supportsAudio`
    must be `true` and `audioSampleRate` 16000. Ask "What does the speaker say?" about (a) a ~10 s recording passed as
    `LlamaAudio.Pcm16` at 48 kHz stereo, (b) the same recording as a WAV file (`LlamaAudio.Encoded`), (c) an MP3 of it:
    all three answers must reflect what was said. In the showcase's LLM chat, record a question with "Attach audio" and
    send it: the reply must answer it. Cancel a prompt with a 90 s clip: it must stop within one 30 s chunk's encode
    time. The app's cache / temp directories must gain no files.
13. Reasoning and prefill (#407): with `kggml-llama-agent` installed, chat with Qwen3-0.6B Q8_0 (`enableThinking`
    default), DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M and gpt-oss-20b MXFP4 (desktop only) on desktop, an iPhone and
    Android through `chatEvents`: the thinking must arrive as `ReasoningDelta`s and the answer as `ContentDelta`s with
    no `<think>` / channel markers in either, and `ChatReasoning.HIDE` must stream the answer alone. In the showcase's
    LLM chat the reply must show a collapsed "Thinking" block above the answer that expands on tap. Send the reply
    back in a follow-up turn: the model must answer coherently. Prefill: end a conversation with
    `ChatMessage.assistant("{\"name\":")` and a JSON request: the reply must continue the object.
14. Tool calling (#408): with `kggml-llama-agent` installed, give Qwen3-0.6B Q8_0, Llama-3.2-1B-Instruct Q4_K_M,
    Mistral-Nemo-Instruct-2407 Q4_K_M and gpt-oss-20b MXFP4 (the last two desktop only) a `get_weather(city)` tool on
    desktop, an iPhone and Android: *What's the weather in Paris?* must end with a `ChatEvent.ToolCallParsed` whose
    `argumentsJson` is `{"city": "Paris"}` (or equivalent) and no call markup in the `ContentDelta`s; after appending
    `ChatMessage.tool(call.id, "sunny, 21 C")` the next reply must use the result. *Hello!* with `ToolChoice.Auto` must
    get a prose answer, and `ToolChoice.Required` a call. In the showcase, run its step 9 ("Tools").
15. Video input (#420): load Qwen3-VL-2B-Instruct Q4_K_M and Qwen2.5-VL-3B-Instruct Q4_K_M with their `mmproj`s,
    `LlamaContextConfig(contextLength = 8192)`, on desktop, an iPhone and Android. Take the frames of a ~10 s clip in
    which something visibly changes (a person enters, a ball is thrown) at 2 frames per second and about 448x256, and
    pass them as `LlamaVideo.Frames(frames, fps = 2f)`. *What happens in this video, in order?* must be answered with
    the events in the right order, and *At what second does ... happen?* roughly right with Qwen3-VL. Cancel a prompt
    with 60 frames once the encoding has started: it must stop within one pair's encode time.
16. Reranking (#416): load bge-reranker-v2-m3 Q8_0 and Qwen3-Reranker-0.6B Q8_0 (converted with a current
    `convert_hf_to_gguf.py`) with `LlamaContextConfig(embeddingContextLength = 2048)`, on desktop, an iPhone and Android,
    with `BackendConfig.CPU` and with the GPU named explicitly (`GPU_METAL`; on Android and desktop Linux / Windows
    `GPU_VULKAN` or `GPU_OPENCL` with its add-on; `DEFAULT` runs on the CPU on Android). A GPU run counts only when
    `activeBackend` is the requested GPU. `rerank("What is a panda?", listOf("hi", "it is a bear", "The
    giant panda is a bear species endemic to China."))` must put index 2 first, in the order and with about the scores of
    `llama-server --rerank` on the same GGUF (`POST /v1/rerank`).
17. Shared model (#415): with one `LlamaModel` of Qwen2.5-1.5B-Instruct Q4_K_M and two engines generating different
    prompts at the same time, on Metal (iPhone and Mac), Vulkan and OpenCL (Adreno; both with their add-on) with the
    GPU named explicitly (a run counts only when `activeBackend` is the requested GPU), each reply must equal the one
    the same prompt gets alone (greedy; a near-tie may flip). Cancel one: the other must go on. On OpenCL their tokens
    must arrive in turns, and cancelling the engine that waits must end it at once.
