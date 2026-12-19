### New APIs

- **Tool calling** (#408): `ChatOptions.tools` gives a model `ChatTool`s (name, description, JSON Schema of the
  parameters), rendered by its chat template as `llama-server` does. With the `kggml-llama-agent` add-on,
  `chatEvents` / `chatReply` constrain each call with llama.cpp's grammar for the model's format (lazy with the default
  `ToolChoice.Auto`, so the model still writes free text until it starts a call), emit
  `ChatEvent.ToolCallParsed` for each completed call and return the calls as `ChatMessage.toolCalls` (`ToolCall`: id,
  name, JSON arguments). `ChatOptions.toolChoice` (`Auto`, `None`, `Required`, `Named`) and `parallelToolCalls` steer
  them; `ChatRole.TOOL` / `ChatMessage.tool(callId, content)` passes a tool's result back, and
  `ChatMessage.assistant(content, reasoning, toolCalls)` an earlier call. Works for the formats llama.cpp's chat parser
  knows (Qwen 2.5 / 3, Llama 3.x, Mistral Nemo, Hermes, gpt-oss, ...) or finds from the template. Experimental.
- C ABI (#408): `kggml_llama_sampler_params` gained lazy grammars (`grammar_lazy`, trigger patterns and tokens) and a
  grammar prefill; the agent add-on's `kggml_llama_agent_session_init` takes a tools document, and
  `kggml_llama_agent_session_tool_call_count` / `kggml_llama_agent_session_json` return the parsed calls and the
  sampling constraints.

### Upgrading

- `ChatEvent` has a new subtype, `ChatEvent.ToolCallParsed` (#408): an exhaustive `when` over `ChatEvent` needs a
  branch for it (`is ChatEvent.ToolCallParsed -> Unit` when tools are not used). `ChatMessage` gained `toolCalls` and
  `toolCallId`, `ChatMessage.assistant` a `toolCalls` parameter and `ChatOptions` the `tools`, `toolChoice` and
  `parallelToolCalls` options, all with defaults; code compiled against an earlier 0.6.0 snapshot recompiles.
- C ABI: `kggml_llama_sampler_params` gained the lazy-grammar and prefill fields at its end (#408); C code that fills
  the struct field by field rather than through `kggml_llama_sampler_default_params` must zero them.
