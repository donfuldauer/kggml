/*
 * kggml_llama_agent.h - C ABI of the Kggml agent add-on (:kggml-llama-agent native layer, #407).
 *
 * libkggml_llama_agent contains llama.cpp's chat layer (common/chat*.cpp, common/peg-parser.cpp, common/parsers/,
 * common/json-schema-to-grammar.cpp and their helpers): the renderer llama-server uses and the parser that splits a
 * model's reply into reasoning (chain of thought) and answer, for the model's own format (<think> tags, gpt-oss
 * channels, ...), found from the chat template. It links libkggml_llama (kggml_llama.h) for llama.cpp's vocabulary API
 * and the shared ggml from :kggml-runtime and contains no copy of either. Its own copy of llama.cpp's Jinja engine is
 * private (hidden) and metered by the same execution budget as libkggml_llama's (#335). An app that does not parse
 * reasoning does not ship it.
 *
 * Conventions are those of kggml_llama.h, with this library's own thread-local error: on failure read
 * kggml_llama_agent_last_error() (not kggml_llama_last_error()). Every function returning kggml_status is wrapped in
 * a C++ try/catch, and status codes 0..6 equal com.donfuldauer.kggml.core.NativeErrorCode.
 *
 * Object graph: kggml_llama_model -> kggml_llama_agent_templates -> kggml_llama_agent_session. A templates object
 * keeps the model's vocabulary: free it, and every session, before the model. A session only reads its templates
 * while it is created (it may outlive them), and the vocabulary in kggml_llama_agent_session_feed(). Threading as in
 * kggml_llama.h: calls on a model and everything created from it are serialized by the caller.
 */
#ifndef KGGML_LLAMA_AGENT_H
#define KGGML_LLAMA_AGENT_H

#include "kggml_llama.h" /* kggml_llama_model, kggml_llama_chat_message, kggml_status */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(KGGML_LLAMA_AGENT_BUILD)
#        define KGGML_LLAMA_AGENT_API __declspec(dllexport)
#    elif defined(KGGML_LLAMA_AGENT_SHARED)
#        define KGGML_LLAMA_AGENT_API __declspec(dllimport)
#    else
#        define KGGML_LLAMA_AGENT_API
#    endif
#else
#    define KGGML_LLAMA_AGENT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------------------------------------ */
/* Versions & errors                                                                                       */
/* ------------------------------------------------------------------------------------------------------ */

/** The add-on's version (KGGML_VERSION); it must equal kggml_llama_version() of the engine it is loaded with. Static. */
KGGML_LLAMA_AGENT_API const char * kggml_llama_agent_version(void);

/**
 * Message describing the most recent failing kggml_llama_agent_* call on the calling thread ("" after a success).
 * Valid until the next kggml_llama_agent_* call on the same thread.
 */
KGGML_LLAMA_AGENT_API const char * kggml_llama_agent_last_error(void);

/** Clears the calling thread's kggml_llama_agent_last_error(). */
KGGML_LLAMA_AGENT_API void kggml_llama_agent_clear_last_error(void);

/**
 * Checks that the loaded libkggml_llama is the one this add-on was built against (same Kggml version and add-on
 * interface). INVALID_ARGUMENT with a message naming both versions otherwise; the bindings call it once when the
 * add-on is installed.
 */
KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_check_engine(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Chat templates (llama.cpp's chat layer)                                                                 */
/* ------------------------------------------------------------------------------------------------------ */

/** A model's chat templates as llama.cpp's chat layer sees them (common_chat_templates), analysed once. */
typedef struct kggml_llama_agent_templates kggml_llama_agent_templates;

/**
 * Parses the chat template for `model` (common_chat_templates_init): `source` = NULL uses the model's own
 * tokenizer.chat_template (and its tool_use variant), otherwise `source_len` bytes of Jinja template text. The
 * template is parsed and analysed here, once (the differential analysis that finds its reasoning and tool-call
 * markers, or one of llama.cpp's dedicated handlers), under the Jinja execution budget. INVALID_ARGUMENT: the model has
 * no template, `source` is empty, the Jinja source does not parse, or the template exceeds the budget.
 */
KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_templates_init(const kggml_llama_model * model,
                                                                    const char * source, size_t source_len,
                                                                    kggml_llama_agent_templates ** out_templates);

/** Frees templates. NULL is a no-op. */
KGGML_LLAMA_AGENT_API void kggml_llama_agent_templates_free(kggml_llama_agent_templates * templates);

/* ------------------------------------------------------------------------------------------------------ */
/* Sessions: one rendered conversation and the parser of its reply                                         */
/* ------------------------------------------------------------------------------------------------------ */

/** A rendered conversation (common_chat_session) and the incremental parser of the reply generated after it. */
typedef struct kggml_llama_agent_session kggml_llama_agent_session;

/**
 * The role of a tool result (#408) in kggml_llama_agent_session_init() messages, next to KGGML_LLAMA_CHAT_ROLE_SYSTEM /
 * _USER / _ASSISTANT (kggml_llama.h): the result of a tool call, answering the call named by its "tool_call_id"
 * (`tools_json` "messages"). Only the agent add-on renders it.
 */
#define KGGML_LLAMA_AGENT_ROLE_TOOL 3

/** Largest `tools_json_len` of kggml_llama_agent_session_init() (#408): 1 MiB. */
#define KGGML_LLAMA_AGENT_MAX_TOOLS_JSON (1024 * 1024)

/** kggml_llama_agent_session_delta() / _message() parts. */
#define KGGML_LLAMA_AGENT_REASONING 0 /* the reasoning (reasoning_content) */
#define KGGML_LLAMA_AGENT_CONTENT   1 /* the answer (content)              */

/**
 * Renders `n_messages` `messages` (kggml_llama_chat_message, with each assistant message's reasoning as its
 * reasoning_content) as llama-server does and creates the parser of the reply (reasoning format "deepseek": the
 * reasoning goes to the REASONING part, including in deltas). `generation` is a KGGML_LLAMA_CHAT_GENERATION_* value
 * (kggml_llama.h): PROMPT ends with the template's generation prompt, CONTINUE continues the final assistant message
 * (continue_final_message: its content, or its reasoning when it has reasoning and no content); the continued text is
 * part of the parsed message but not of any delta. `enable_thinking` -1 = the template's default (true), 0 / 1.
 * `variables_json` (may be NULL) is a JSON object of extra template variables (chat_template_kwargs).
 *
 * A template whose reply format cannot be analysed is rendered as it is, and its reply parsed as content only.
 * `*out_prompt_length` receives the prompt's size in bytes; read it with kggml_llama_agent_session_prompt(). Tokenize
 * it with add_special = 1 and parse_special = 1 (one leading BOS text is already removed when the vocabulary adds BOS).
 *
 * Tool calling (#408): `tools_json` (may be NULL; `tools_json_len` bytes, at most KGGML_LLAMA_AGENT_MAX_TOOLS_JSON) is a
 * JSON object with the optional members
 *   "tools": the tools in OpenAI's format, [{"type": "function", "function": {"name", "description", "parameters"}}];
 *   "tool_choice": "auto" (the default), "none", "required", or {"type": "function", "function": {"name": ...}} (that
 *     tool must be called);
 *   "parallel_tool_calls": whether the reply may hold more than one call (default false);
 *   "messages": one object per message (`n_messages` entries) with the message's optional tool data: "tool_calls"
 *     (an assistant message's calls, [{"id", "name", "arguments"}] with the arguments as JSON text), "tool_call_id"
 *     and "name" (a KGGML_LLAMA_AGENT_ROLE_TOOL message: the call it answers and the tool's name).
 * The tools are rendered as the template describes them, and the reply's tool calls are parsed
 * (kggml_llama_agent_session_tool_call_count(), kggml_llama_agent_session_json()). The constraint that keeps their
 * arguments valid for the schemas is a grammar for the engine's sampler (KGGML_LLAMA_AGENT_JSON_CONSTRAINTS), lazy
 * (applying from the format's tool-call marker on) with "auto". The tools JSON is part of the rendering's execution
 * budget.
 *
 * INVALID_ARGUMENT: an invalid role, a NULL text with a non-zero length, `generation` or `enable_thinking` out of
 * range, CONTINUE without a final assistant message, JSON that does not parse or is not an object, a template error
 * or one over the execution budget, `tools_json` over its limit or with a member of the wrong type, a "messages" array
 * of another length, an unknown tool name in "tool_choice", a schema llama.cpp cannot turn into a grammar, with the
 * message.
 */
KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_init(
    const kggml_llama_agent_templates * templates, const kggml_llama_chat_message * messages, int32_t n_messages,
    int32_t generation, int32_t enable_thinking, const char * variables_json, size_t variables_json_len,
    const char * tools_json, size_t tools_json_len, kggml_llama_agent_session ** out_session,
    size_t * out_prompt_length);

/** Frees a session. NULL is a no-op. */
KGGML_LLAMA_AGENT_API void kggml_llama_agent_session_free(kggml_llama_agent_session * session);

/**
 * Copies the session's rendered prompt (UTF-8). BUFFER_TOO_SMALL protocol on `out_length` (bytes, no NUL; when
 * `capacity` exceeds the length a NUL is written after the text).
 */
KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_prompt(const kggml_llama_agent_session * session,
                                                                    char * buffer, size_t capacity,
                                                                    size_t * out_length);

/**
 * Adds `n_tokens` generated `tokens` to the reply (each as its vocabulary piece; the template's preserved tokens, such
 * as <think> or gpt-oss's <|channel|>, as their special text) and parses it: as a partial reply, or the whole reply when
 * `is_final` = 1 (`n_tokens` may be 0; no feed may follow). `*out_reasoning_length` / `*out_content_length` receive the
 * sizes of the new reasoning and answer text, read with kggml_llama_agent_session_delta(). Deltas are never retracted
 * and end on a UTF-8 character boundary (an incomplete character waits for its next bytes; the final feed flushes it),
 * so the deltas concatenate to a prefix of kggml_llama_agent_session_message(). When the final parse fails (a reply cut
 * off inside the format's markers) the last partial parse is kept. INVALID_ARGUMENT: a NULL session, `tokens` NULL
 * with `n_tokens` > 0, a token outside the vocabulary, a feed after the final one, or a session without a vocabulary.
 */
KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_feed(kggml_llama_agent_session * session,
                                                                  const int32_t * tokens, int32_t n_tokens,
                                                                  int32_t is_final, size_t * out_reasoning_length,
                                                                  size_t * out_content_length);

/**
 * Copies the `part` (KGGML_LLAMA_AGENT_REASONING / _CONTENT) delta of the last kggml_llama_agent_session_feed().
 * BUFFER_TOO_SMALL protocol on `out_length`.
 */
KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_delta(const kggml_llama_agent_session * session,
                                                                   int32_t part, char * buffer, size_t capacity,
                                                                   size_t * out_length);

/**
 * Copies the `part` of the message parsed so far (after the final feed: the parsed reply, a continued message's text
 * included). BUFFER_TOO_SMALL protocol on `out_length`.
 */
KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_message(const kggml_llama_agent_session * session,
                                                                     int32_t part, char * buffer, size_t capacity,
                                                                     size_t * out_length);

/* ------------------------------------------------------------------------------------------------------ */
/* Tool calls (#408)                                                                                       */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * `*out_count` = the number of complete tool calls parsed from the reply so far: while generating, every call but the
 * last one (a call is complete once the next one starts), after the final feed all of them (but a last call the final
 * parse could not complete). It never decreases.
 */
KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_tool_call_count(const kggml_llama_agent_session * session,
                                                                             int32_t * out_count);

/** kggml_llama_agent_session_json() documents. */
#define KGGML_LLAMA_AGENT_JSON_TOOL_CALLS  0 /* the complete tool calls: [{"id", "name", "arguments"}]        */
#define KGGML_LLAMA_AGENT_JSON_CONSTRAINTS 1 /* the sampler settings of the reply (below)                     */

/**
 * Copies a JSON document of the session (UTF-8). KGGML_LLAMA_AGENT_JSON_TOOL_CALLS: the complete tool calls
 * (kggml_llama_agent_session_tool_call_count()), each with its "id" ("" when the format has none), "name" and
 * "arguments" (JSON text). KGGML_LLAMA_AGENT_JSON_CONSTRAINTS: {"grammar": GBNF text ("" for none), "lazy": whether it
 * applies only from a trigger on, "trigger_patterns": [regex], "trigger_tokens": [token], "prefill": [token] (the
 * generation prompt's tokens a non-lazy grammar starts with), "stops": [text that ends the reply]}; the fields of
 * kggml_llama_sampler_params of the same names (kggml_llama.h) and extra stop sequences. BUFFER_TOO_SMALL protocol on
 * `out_length`; INVALID_ARGUMENT for another `what`.
 */
KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_json(const kggml_llama_agent_session * session,
                                                                  int32_t what, char * buffer, size_t capacity,
                                                                  size_t * out_length);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_LLAMA_AGENT_H */
