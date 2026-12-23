// agent_bridge.cpp - extern "C" wrapper of llama.cpp's chat layer for the agent add-on (kggml_llama_agent.h, #407):
// templates (common_chat_templates_init), sessions (common_chat_session: the prompt as llama-server renders it and the
// incremental parser of the reply) and UTF-8-safe, never-retracted reasoning / content deltas. The engine's model is
// reached through libkggml_llama's add-on interface (kggml_llama_addon.h), never through its layout.
//
// Every template run (the analysis at init, the rendering of a session) is metered by the Jinja execution budget of
// #335 (src/jinja_budget.hpp, compiled into this library with its own patched copy of the Jinja engine), since a
// template comes with a downloaded GGUF and is untrusted.
#include "kggml_llama_agent.h"

#include "guard.hpp"
#include "jinja_budget.hpp"
#include "kggml_llama_addon.h"
#include "llama.h"

// llama.cpp common/ (SYSTEM include directory: third-party code).
#include "chat.h"
#include "json.h"
#include "peg-parser.h"

#if defined(KGGML_LLAMA_AGENT_TEST_HOOKS)
#    include "kggml_llama_agent_testing.h"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace kggml::llama_agent {
namespace {

/// The texts of the special tokens of templates made without a model (test hook), longest first, with fake ids.
struct TextSpecials {
    std::vector<std::pair<std::string, llama_token>> pieces;

    /// `text` as a common_chat_input, as llama.cpp's chat tests tokenize it (tests/test-chat.cpp, fake_tokenize): each
    /// special text (longest first) as its fake token, every other UTF-8 character as the one text token kTextToken.
    [[nodiscard]] common_chat_input split(const std::string & text) const {
        common_chat_input input;
        size_t at = 0;
        while (at < text.size()) {
            const auto match = std::find_if(pieces.begin(), pieces.end(), [&](const auto & p) {
                return text.compare(at, p.first.size(), p.first) == 0;
            });
            if (match != pieces.end()) {
                input.append(match->first, match->second);
                at += match->first.size();
                continue;
            }
            size_t len = 1;
            while (at + len < text.size() && (static_cast<unsigned char>(text[at + len]) & 0xC0U) == 0x80U) ++len;
            input.append(text.substr(at, len), kTextToken);
            at += len;
        }
        return input;
    }

    /// The token id of every non-special character (special tokens get 1, 2, ...).
    static constexpr llama_token kTextToken = 0;
};

/// A template / input error of llama.cpp's chat layer: INVALID_ARGUMENT with its message.
kggml_status chat_error(const std::exception & e) noexcept {
    return fail(KGGML_STATUS_INVALID_ARGUMENT, e.what());
}

/// Runs `body` and maps every std::exception except std::bad_alloc (rethrown to guarded(): OUT_OF_MEMORY) to
/// INVALID_ARGUMENT: around llama.cpp's chat layer only, whose exceptions describe the template or its input.
template <typename Fn>
kggml_status chat_guarded(Fn && body) {
    try {
        return std::forward<Fn>(body)();
    } catch (const std::bad_alloc &) {
        throw;
    } catch (const std::exception & e) {
        return chat_error(e);
    }
}

/// The length of the longest prefix of `s` (from `from`) that ends on a UTF-8 character boundary: an incomplete
/// multi-byte sequence at the end is left out.
size_t complete_utf8_end(const std::string & s, size_t from) noexcept {
    size_t end = s.size();
    // Walk back over at most 3 continuation bytes to the lead byte of the last character.
    size_t lead = end;
    for (size_t back = 0; back < 4 && lead > from; ++back) {
        --lead;
        const auto c = static_cast<unsigned char>(s[lead]);
        if ((c & 0xC0U) != 0x80U) {
            size_t need = 1;
            if ((c & 0xE0U) == 0xC0U) {
                need = 2;
            } else if ((c & 0xF0U) == 0xE0U) {
                need = 3;
            } else if ((c & 0xF8U) == 0xF0U) {
                need = 4;
            }
            return end - lead >= need ? end : lead;
        }
    }
    return end; // only continuation bytes (invalid UTF-8): emit them as they are
}

const char * role_name(int32_t role) noexcept {
    switch (role) {
        case KGGML_LLAMA_CHAT_ROLE_SYSTEM: return "system";
        case KGGML_LLAMA_CHAT_ROLE_USER: return "user";
        case KGGML_LLAMA_CHAT_ROLE_ASSISTANT: return "assistant";
        case KGGML_LLAMA_AGENT_ROLE_TOOL: return "tool";
        default: return nullptr;
    }
}

/// BUFFER_TOO_SMALL protocol for a byte string: `*out_length` = size; copies it (plus a NUL when there is room).
kggml_status copy_out(const std::string & s, char * buffer, size_t capacity, size_t * out_length) {
    if (out_length == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_length is NULL");
    *out_length = s.size();
    if (s.empty() && buffer == nullptr) return KGGML_STATUS_OK;
    if (buffer == nullptr || capacity < s.size()) {
        return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                    ("buffer too small, need " + std::to_string(s.size()) + " bytes").c_str());
    }
    if (!s.empty()) std::memcpy(buffer, s.data(), s.size());
    if (capacity > s.size()) buffer[s.size()] = '\0';
    return KGGML_STATUS_OK;
}

bool valid_part(int32_t part) noexcept {
    return part == KGGML_LLAMA_AGENT_REASONING || part == KGGML_LLAMA_AGENT_CONTENT;
}

/// The message common_chat_templates_apply reports when neither a dedicated handler nor the differential analysis
/// gives a parser for the template (common/chat.cpp, common_chat_templates_apply_jinja).
constexpr const char * kNoParser = "Unable to generate parser for this template";

} // namespace
} // namespace kggml::llama_agent

struct kggml_llama_agent_templates {
    kggml::llama_agent::LiveCounter live;
    common_chat_templates_ptr tmpls;
    const llama_vocab * vocab = nullptr; // NULL for test templates (kggml_llama_agent_test_templates_init_source)
    kggml::llama_agent::TextSpecials text_specials;
};

struct kggml_llama_agent_session {
    kggml::llama_agent::LiveCounter live;
    common_chat_session session;
    const llama_vocab * vocab = nullptr;
    std::set<llama_token> preserved; // tokens fed as their special text (common_chat_session::apply_sampling)
    kggml::llama_agent::TextSpecials text_specials;
    std::string prompt;
    std::string constraints;            // KGGML_LLAMA_AGENT_JSON_CONSTRAINTS (#408)
    std::array<std::string, 2> emitted; // bytes of each part handed out as deltas so far
    std::array<std::string, 2> delta;   // the last feed's deltas
    size_t tool_calls = 0;              // complete tool calls (#408), never decreasing
    bool finished = false;
};

namespace kggml::llama_agent {
namespace {

/// The text of one part of `msg`. The reasoning starts at its first non-whitespace character: templates whose
/// generation prompt opens the thinking block ("<think>\n") leave the line break to the reply.
std::string part_text(const common_chat_msg & msg, int32_t part) {
    if (part == KGGML_LLAMA_AGENT_CONTENT) return msg.content;
    const std::string & r = msg.reasoning_content;
    const size_t start = r.find_first_not_of(" \t\r\n");
    return start == std::string::npos ? std::string() : r.substr(start);
}

/// Updates the session's deltas from its current message: the new bytes of each part after what was emitted, up to a
/// UTF-8 boundary (everything at the end). A part that no longer extends what was emitted gives no delta until it does.
void update_deltas(kggml_llama_agent_session & s, bool final) {
    const common_chat_msg & msg = s.session.msg();
    for (int32_t part = 0; part < 2; ++part) {
        const std::string text = part_text(msg, part);
        std::string & emitted = s.emitted[static_cast<size_t>(part)];
        std::string & delta = s.delta[static_cast<size_t>(part)];
        delta.clear();
        if (text.size() <= emitted.size() || text.compare(0, emitted.size(), emitted) != 0) continue;
        const size_t end = final ? text.size() : complete_utf8_end(text, emitted.size());
        if (end <= emitted.size()) continue;
        delta.assign(text, emitted.size(), end - emitted.size());
        emitted.append(delta);
    }
}

kggml_status feed_input(kggml_llama_agent_session & s, const common_chat_input & chunk, bool final,
                        size_t * out_reasoning_length, size_t * out_content_length) {
    if (s.finished) return fail(KGGML_STATUS_INVALID_ARGUMENT, "the session's final feed was already made");
    s.delta[0].clear();
    s.delta[1].clear();
    *out_reasoning_length = 0;
    *out_content_length = 0;
    bool complete = false; // the reply parsed as a whole
    if (final) {
        s.finished = true;
        // A reply cut off inside the format's markers (max tokens, a stop sequence) fails the complete parse: keep the
        // last partial one, which already holds everything parsed so far.
        try {
            const auto & finished = s.session.finish(chunk);
            static_cast<void>(finished); // the session keeps it as msg()
            complete = true;
        } catch (const std::bad_alloc &) {
            throw;
        } catch (const std::exception &) { // NOLINT(bugprone-empty-catch): the partial parse is the result
        }
    } else {
        const auto & parsed = s.session.feed(chunk);
        static_cast<void>(parsed); // the session keeps it as msg()
    }
    // #408: a call is complete once the next one starts, or when the whole reply parsed. The last call of a partial
    // parse may still grow (its arguments are not closed yet).
    const size_t calls = s.session.msg().tool_calls.size();
    const size_t done = complete ? calls : (calls > 0 ? calls - 1 : 0);
    s.tool_calls = std::max(s.tool_calls, std::min(done, calls));
    update_deltas(s, final);
    *out_reasoning_length = s.delta[0].size();
    *out_content_length = s.delta[1].size();
    return KGGML_STATUS_OK;
}

/// The texts of `messages` as common_chat_msg, validated.
kggml_status to_chat_messages(const kggml_llama_chat_message * messages, int32_t n,
                              std::vector<common_chat_msg> & out) {
    out.reserve(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        const kggml_llama_chat_message & m = messages[i];
        const char * role = role_name(m.role);
        const std::string where = "message " + std::to_string(i);
        if (role == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        (where + " has an invalid role " + std::to_string(m.role)).c_str());
        }
        if ((m.content == nullptr && m.content_len > 0) || (m.reasoning == nullptr && m.reasoning_len > 0)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, (where + " has a NULL text with a non-zero length").c_str());
        }
        common_chat_msg msg;
        msg.role = role;
        if (m.content != nullptr) msg.content.assign(m.content, m.content_len);
        if (m.reasoning != nullptr) msg.reasoning_content.assign(m.reasoning, m.reasoning_len);
        out.push_back(std::move(msg));
    }
    return KGGML_STATUS_OK;
}

/// A string member of a JSON object, or "" when it is absent; std::invalid_argument when it is not a string.
std::string string_member(const common_json & object, const char * key, const std::string & where) {
    if (!object.contains(key)) return {};
    const auto & value = object.at(key);
    if (!value.is_string()) throw std::invalid_argument(where + ": \"" + key + "\" must be a string");
    return value.get<std::string>();
}

/// Applies `tools_json` (kggml_llama_agent_session_init(), #408) to `inputs`, whose messages are already set.
void apply_tools(const std::string & tools_json, common_chat_templates_inputs & inputs) {
    const auto doc = common_json::parse(tools_json);
    if (!doc.is_object()) throw std::invalid_argument("tools_json must be a JSON object");
    if (doc.contains("tools")) {
        inputs.tools = common_chat_tools_parse_oaicompat(doc.at("tools"));
        std::set<std::string> names;
        for (const auto & tool : inputs.tools) {
            if (tool.name.empty()) throw std::invalid_argument("a tool has an empty name");
            if (!names.insert(tool.name).second)
                throw std::invalid_argument("tool \"" + tool.name + "\" is defined twice");
        }
    }
    if (doc.contains("tool_choice")) {
        inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(doc.at("tool_choice"), inputs.tools);
        for (const auto & name : inputs.tool_choice.allowed) {
            const bool known = std::any_of(inputs.tools.begin(), inputs.tools.end(),
                                           [&](const common_chat_tool & t) { return t.name == name; });
            if (!known) throw std::invalid_argument("tool_choice names an unknown tool \"" + name + "\"");
        }
        if (inputs.tool_choice.is_required() && inputs.tools.empty()) {
            throw std::invalid_argument("tool_choice \"required\" needs at least one tool");
        }
    }
    if (doc.contains("parallel_tool_calls")) {
        const auto & parallel = doc.at("parallel_tool_calls");
        if (!parallel.is_boolean()) throw std::invalid_argument("parallel_tool_calls must be a boolean");
        inputs.parallel_tool_calls = parallel.get<bool>();
    }
    if (!doc.contains("messages")) return;
    const auto & extras = doc.at("messages");
    if (!extras.is_array() || extras.size() != inputs.messages.size()) {
        throw std::invalid_argument("tools_json \"messages\" must be an array with one object per message");
    }
    for (size_t i = 0; i < extras.size(); ++i) {
        const auto & extra = extras.at(i);
        const std::string where = "message " + std::to_string(i);
        if (!extra.is_object()) throw std::invalid_argument(where + ": tool data must be a JSON object");
        common_chat_msg & msg = inputs.messages[i];
        msg.tool_call_id = string_member(extra, "tool_call_id", where);
        msg.tool_name = string_member(extra, "name", where);
        if (!extra.contains("tool_calls")) continue;
        const auto & calls = extra.at("tool_calls");
        if (!calls.is_array()) throw std::invalid_argument(where + ": \"tool_calls\" must be an array");
        for (const auto & call : calls) {
            if (!call.is_object()) throw std::invalid_argument(where + ": a tool call must be a JSON object");
            common_chat_tool_call tc;
            tc.id = string_member(call, "id", where);
            tc.name = string_member(call, "name", where);
            tc.arguments = string_member(call, "arguments", where);
            if (tc.name.empty()) throw std::invalid_argument(where + ": a tool call has no name");
            msg.tool_calls.push_back(std::move(tc));
        }
    }
}

/// The regex of a word or pattern trigger, as common/sampling.cpp builds it: a word escaped, a full pattern anchored.
std::string trigger_pattern(const common_grammar_trigger & trigger) {
    if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) return regex_escape(trigger.value);
    const std::string & pattern = trigger.value;
    if (trigger.type != COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL) return pattern;
    if (pattern.empty()) return "^$";
    return (pattern.front() != '^' ? "^" : "") + pattern + (pattern.back() != '$' ? "$" : "");
}

/// KGGML_LLAMA_AGENT_JSON_CONSTRAINTS of a session (#408): its grammar and triggers as the engine's sampler takes them
/// (the trigger conversion of llama.cpp's common/sampling.cpp:231-268), the generation prompt's tokens a non-lazy
/// grammar starts with (common/sampling.cpp:290-305) and the template's extra stop strings.
std::string constraints_json(const common_chat_session & session, const common_params_sampling & sampling,
                             const llama_vocab * vocab) {
    common_json patterns = common_json::array();
    common_json trigger_tokens = common_json::array();
    common_json prefill = common_json::array();
    const std::string & grammar = sampling.grammar.grammar;
    if (!grammar.empty()) {
        for (const auto & trigger : sampling.grammar_triggers) {
            if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
                trigger_tokens.push_back(trigger.token);
            } else {
                patterns.push_back(trigger_pattern(trigger));
            }
        }
        if (!sampling.grammar_lazy && vocab != nullptr && !sampling.generation_prompt.empty()) {
            const auto tokens = common_tokenize(vocab, sampling.generation_prompt, false, true);
            for (size_t i = 0; i < tokens.size(); ++i) {
                const std::string piece = common_token_to_piece(vocab, tokens[i], true);
                // Some tokenizers put a space in front of the first special token: not part of the grammar's text.
                if (i == 0 && !piece.empty() && std::isspace(static_cast<unsigned char>(piece[0])) != 0 &&
                    std::isspace(static_cast<unsigned char>(sampling.generation_prompt[0])) == 0) {
                    continue;
                }
                prefill.push_back(tokens[i]);
            }
        }
    }
    common_json out = {
        {"grammar", grammar},           {"lazy", !grammar.empty() && sampling.grammar_lazy},
        {"trigger_patterns", patterns}, {"trigger_tokens", trigger_tokens},
        {"prefill", prefill},           {"stops", session.additional_stops()},
    };
    return out.dump_safe();
}

/// The budget of one common_chat_session, for the limits of one rendering: llama.cpp renders the conversation three
/// times for it, once for the prompt and twice (without and with it) to find the generation prompt
/// (common_chat_template_generation_prompt_impl() in common/chat.cpp).
kggml::llama::jinja_budget::Limits session_limits(const kggml::llama::jinja_budget::Limits & rendering) noexcept {
    constexpr unsigned kRenderings = 3;
    using kggml::llama::jinja_budget::mul_sat;
    return {mul_sat(rendering.steps, kRenderings), mul_sat(rendering.bytes, kRenderings),
            mul_sat(rendering.items, kRenderings), rendering.time * kRenderings};
}

/// A session of `inputs`, retried as content only (force_pure_content: the prompt as the template renders it, the
/// whole reply as content) when llama.cpp finds no parser for the template. `rendering` limits one rendering of the
/// conversation; each of the two attempts has its own budget.
common_chat_session make_session(const kggml_llama_agent_templates & t, common_chat_templates_inputs & inputs,
                                 const common_chat_session_params & params,
                                 const kggml::llama::jinja_budget::Limits & rendering) {
    const auto limits = session_limits(rendering);
    {
        const kggml::llama::jinja_budget::Budget budget(limits);
        try {
            common_chat_session session(t.tmpls.get(), t.vocab, inputs, params);
            budget.check();
            return session;
        } catch (const std::invalid_argument & e) {
            budget.check(); // llama.cpp reports an exhausted budget as a missing parser too: no second attempt
            if (std::strncmp(e.what(), kNoParser, std::strlen(kNoParser)) != 0) throw;
        }
    }
    inputs.force_pure_content = true;
    const kggml::llama::jinja_budget::Budget budget(limits);
    common_chat_session session(t.tmpls.get(), t.vocab, inputs, params);
    budget.check();
    return session;
}

kggml_status templates_init(const std::string & source, const llama_model * model, const std::string & bos,
                            const std::string & eos, kggml_llama_agent_templates & t) {
    return chat_guarded([&]() -> kggml_status {
        size_t template_size = source.size();
        if (source.empty() && model != nullptr) {
            // The model's own templates, as common_chat_templates_init() picks them for an empty source.
            for (const char * name : {static_cast<const char *>(nullptr), "tool_use"}) {
                if (const char * own = llama_model_chat_template(model, name)) template_size += std::strlen(own);
            }
        }
        // The analysis renders the template many times with sample conversations; it runs under one budget.
        const kggml::llama::jinja_budget::Budget budget(kggml::llama::jinja_budget::limits_for_input(template_size, 0));
        t.tmpls = common_chat_templates_init(model, source, bos, eos);
        budget.check();
        return KGGML_STATUS_OK;
    });
}

} // namespace
} // namespace kggml::llama_agent

using kggml::llama_agent::fail;
using kggml::llama_agent::guarded;

extern "C" {

KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_templates_init(const kggml_llama_model * model,
                                                                    const char * source, size_t source_len,
                                                                    kggml_llama_agent_templates ** out_templates) {
    return guarded(__func__, [&]() -> kggml_status {
        if (out_templates == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_templates is NULL");
        *out_templates = nullptr;
        const llama_model * m = kggml_llama_addon_model(model);
        if (m == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "model is NULL");
        if (source == nullptr && source_len != 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "source is NULL but source_len is not 0");
        }
        std::string text;
        if (source == nullptr) {
            // common_chat_templates_init would fall back to ChatML for a model without a template: refuse instead,
            // as kggml_llama_chat_template_init does.
            if (llama_model_chat_template(m, /* name */ nullptr) == nullptr) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT,
                            "the model has no chat template (GGUF key tokenizer.chat_template): pass a Jinja template");
            }
        } else {
            text.assign(source, source_len);
            if (text.empty()) return fail(KGGML_STATUS_INVALID_ARGUMENT, "the chat template is empty");
        }
        auto t = std::make_unique<kggml_llama_agent_templates>();
        t->vocab = llama_model_get_vocab(m);
        const kggml_status s = kggml::llama_agent::templates_init(text, m, "", "", *t);
        if (s != KGGML_STATUS_OK) return s;
        *out_templates = t.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_AGENT_API void kggml_llama_agent_templates_free(kggml_llama_agent_templates * templates) {
    try {
        delete templates;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
    }
}

KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_init(
    const kggml_llama_agent_templates * templates, const kggml_llama_chat_message * messages, int32_t n_messages,
    int32_t generation, int32_t enable_thinking, const char * variables_json, size_t variables_json_len,
    const char * tools_json, size_t tools_json_len, kggml_llama_agent_session ** out_session,
    size_t * out_prompt_length) {
    return guarded(__func__, [&]() -> kggml_status {
        if (out_session == nullptr || out_prompt_length == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_session / out_prompt_length is NULL");
        }
        *out_session = nullptr;
        *out_prompt_length = 0;
        if (templates == nullptr || !templates->tmpls) return fail(KGGML_STATUS_INVALID_ARGUMENT, "templates is NULL");
        if (n_messages < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_messages must be >= 0");
        if (messages == nullptr && n_messages > 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "messages is NULL");
        if (generation < KGGML_LLAMA_CHAT_GENERATION_NONE || generation > KGGML_LLAMA_CHAT_GENERATION_CONTINUE) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "generation must be 0, 1 or 2");
        }
        if (enable_thinking < -1 || enable_thinking > 1) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "enable_thinking must be -1, 0 or 1");
        }
        if (variables_json == nullptr && variables_json_len > 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "variables_json is NULL but variables_json_len is not 0");
        }
        if (tools_json == nullptr && tools_json_len > 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "tools_json is NULL but tools_json_len is not 0");
        }
        if (tools_json_len > KGGML_LLAMA_AGENT_MAX_TOOLS_JSON) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "tools_json is larger than 1 MiB");
        }

        common_chat_templates_inputs inputs;
        if (const auto s = kggml::llama_agent::to_chat_messages(messages, n_messages, inputs.messages);
            s != KGGML_STATUS_OK) {
            return s;
        }
        const bool continuing = generation == KGGML_LLAMA_CHAT_GENERATION_CONTINUE;
        if (continuing && (inputs.messages.empty() || inputs.messages.back().role != "assistant")) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "continuing a message (KGGML_LLAMA_CHAT_GENERATION_CONTINUE) needs a final assistant message");
        }
        inputs.use_jinja = true;
        inputs.add_generation_prompt = generation == KGGML_LLAMA_CHAT_GENERATION_PROMPT;
        inputs.continue_final_message = continuing ? COMMON_CHAT_CONTINUATION_AUTO : COMMON_CHAT_CONTINUATION_NONE;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        if (enable_thinking >= 0) inputs.enable_thinking = enable_thinking != 0;

        size_t input_bytes = variables_json_len + tools_json_len;
        for (const auto & m : inputs.messages) input_bytes += m.content.size() + m.reasoning_content.size();

        auto s = std::make_unique<kggml_llama_agent_session>();
        s->vocab = templates->vocab;
        s->text_specials = templates->text_specials;
        const kggml_status made = kggml::llama_agent::chat_guarded([&]() -> kggml_status {
            if (variables_json != nullptr && variables_json_len > 0) {
                // chat_template_kwargs: each value as JSON text (common_chat_templates_apply_jinja parses them back).
                const auto variables = common_json::parse(std::string(variables_json, variables_json_len));
                if (!variables.is_object()) {
                    return fail(KGGML_STATUS_INVALID_ARGUMENT, "variables_json must be a JSON object");
                }
                for (const auto & [k, v] : variables.items()) inputs.chat_template_kwargs[k] = v.dump();
            }
            if (tools_json != nullptr && tools_json_len > 0) {
                kggml::llama_agent::apply_tools(std::string(tools_json, tools_json_len), inputs);
            }
            common_chat_session_params params;
            params.echo = false; // a continued message is part of the parsed message, not of the first delta
            if (templates->vocab == nullptr) {
                const auto specials = templates->text_specials;
                params.tokenize = [specials](const std::string & text) { return specials.split(text); };
            }
            s->session = kggml::llama_agent::make_session(
                *templates, inputs, params,
                kggml::llama::jinja_budget::limits_for_input(input_bytes, inputs.messages.size()));
            common_params_sampling sampling;
            s->session.apply_sampling(sampling);
            if (templates->vocab != nullptr) s->preserved = sampling.preserved_tokens;
            s->constraints = kggml::llama_agent::constraints_json(s->session, sampling, templates->vocab);
            return KGGML_STATUS_OK;
        });
        if (made != KGGML_STATUS_OK) return made;

        s->prompt = s->session.prompt().str();
        // The starting message (a continued message) is not a delta.
        const common_chat_msg & start = s->session.msg();
        s->emitted[0] = kggml::llama_agent::part_text(start, KGGML_LLAMA_AGENT_REASONING);
        s->emitted[1] = kggml::llama_agent::part_text(start, KGGML_LLAMA_AGENT_CONTENT);
        *out_prompt_length = s->prompt.size();
        *out_session = s.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_AGENT_API void kggml_llama_agent_session_free(kggml_llama_agent_session * session) {
    try {
        delete session;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
    }
}

KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_prompt(const kggml_llama_agent_session * session,
                                                                    char * buffer, size_t capacity,
                                                                    size_t * out_length) {
    return guarded(__func__, [&]() -> kggml_status {
        if (session == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "session is NULL");
        return kggml::llama_agent::copy_out(session->prompt, buffer, capacity, out_length);
    });
}

KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_feed(kggml_llama_agent_session * session,
                                                                  const int32_t * tokens, int32_t n_tokens,
                                                                  int32_t is_final, size_t * out_reasoning_length,
                                                                  size_t * out_content_length) {
    return guarded(__func__, [&]() -> kggml_status {
        if (session == nullptr || out_reasoning_length == nullptr || out_content_length == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "session / out_reasoning_length / out_content_length is NULL");
        }
        if (n_tokens < 0 || (tokens == nullptr && n_tokens > 0)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "tokens is NULL or n_tokens < 0");
        }
        if (session->vocab == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "the session has no vocabulary (made without a model)");
        }
        const int32_t n_vocab = llama_vocab_n_tokens(session->vocab);
        common_chat_input chunk;
        for (int32_t i = 0; i < n_tokens; ++i) {
            const llama_token token = tokens[i];
            if (token < 0 || token >= n_vocab) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT,
                            ("token " + std::to_string(token) + " is outside the vocabulary").c_str());
            }
            // As llama-server renders its output: the template's preserved tokens as their text.
            const bool special = session->preserved.count(token) != 0;
            chunk.append(common_token_to_piece(session->vocab, token, special), token);
        }
        return kggml::llama_agent::chat_guarded([&] {
            return kggml::llama_agent::feed_input(*session, chunk, is_final != 0, out_reasoning_length,
                                                  out_content_length);
        });
    });
}

KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_delta(const kggml_llama_agent_session * session,
                                                                   int32_t part, char * buffer, size_t capacity,
                                                                   size_t * out_length) {
    return guarded(__func__, [&]() -> kggml_status {
        if (session == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "session is NULL");
        if (!kggml::llama_agent::valid_part(part)) return fail(KGGML_STATUS_INVALID_ARGUMENT, "invalid part");
        return kggml::llama_agent::copy_out(session->delta[static_cast<size_t>(part)], buffer, capacity, out_length);
    });
}

KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_message(const kggml_llama_agent_session * session,
                                                                     int32_t part, char * buffer, size_t capacity,
                                                                     size_t * out_length) {
    return guarded(__func__, [&]() -> kggml_status {
        if (session == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "session is NULL");
        if (!kggml::llama_agent::valid_part(part)) return fail(KGGML_STATUS_INVALID_ARGUMENT, "invalid part");
        return kggml::llama_agent::copy_out(kggml::llama_agent::part_text(session->session.msg(), part), buffer,
                                            capacity, out_length);
    });
}

KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_tool_call_count(const kggml_llama_agent_session * session,
                                                                             int32_t * out_count) {
    return guarded(__func__, [&]() -> kggml_status {
        if (session == nullptr || out_count == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "session / out_count is NULL");
        }
        *out_count = static_cast<int32_t>(std::min<size_t>(session->tool_calls, INT32_MAX));
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_session_json(const kggml_llama_agent_session * session,
                                                                  int32_t what, char * buffer, size_t capacity,
                                                                  size_t * out_length) {
    return guarded(__func__, [&]() -> kggml_status {
        if (session == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "session is NULL");
        switch (what) {
            case KGGML_LLAMA_AGENT_JSON_TOOL_CALLS: {
                common_json calls = common_json::array();
                const auto & parsed = session->session.msg().tool_calls;
                for (size_t i = 0; i < session->tool_calls && i < parsed.size(); ++i) {
                    calls.push_back(
                        {{"id", parsed[i].id}, {"name", parsed[i].name}, {"arguments", parsed[i].arguments}});
                }
                return kggml::llama_agent::copy_out(calls.dump_safe(), buffer, capacity, out_length);
            }
            case KGGML_LLAMA_AGENT_JSON_CONSTRAINTS:
                return kggml::llama_agent::copy_out(session->constraints, buffer, capacity, out_length);
            default: return fail(KGGML_STATUS_INVALID_ARGUMENT, "invalid document");
        }
    });
}

#if defined(KGGML_LLAMA_AGENT_TEST_HOOKS)
KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_test_templates_init_source(
    const char * source, size_t source_len, const char * bos, const char * eos, const char * const * specials,
    int32_t n_specials, kggml_llama_agent_templates ** out_templates) {
    return guarded(__func__, [&]() -> kggml_status {
        if (out_templates == nullptr || source == nullptr || source_len == 0 || n_specials < 0 ||
            (specials == nullptr && n_specials > 0)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "invalid argument");
        }
        *out_templates = nullptr;
        auto t = std::make_unique<kggml_llama_agent_templates>();
        const kggml_status s = kggml::llama_agent::templates_init(
            std::string(source, source_len), nullptr, bos != nullptr ? bos : "", eos != nullptr ? eos : "", *t);
        if (s != KGGML_STATUS_OK) return s;
        if (n_specials > 0) {
            // Fake ids as llama.cpp's chat tests use them (tests/test-chat.cpp, peg_tester::specials).
            common_peg_tokens peg;
            llama_token id = kggml::llama_agent::TextSpecials::kTextToken + 1;
            for (int32_t i = 0; i < n_specials; ++i, ++id) {
                const std::string piece = specials[i];
                peg.ids.emplace(piece, id);
                peg.tokens.emplace(id, common_peg_token{piece, LLAMA_TOKEN_ATTR_CONTROL});
                t->text_specials.pieces.emplace_back(piece, id);
            }
            std::sort(t->text_specials.pieces.begin(), t->text_specials.pieces.end(),
                      [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
            common_chat_templates_set_specials(t->tmpls.get(), std::move(peg));
        }
        *out_templates = t.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_test_session_feed_text(kggml_llama_agent_session * session,
                                                                            const char * text, size_t text_len,
                                                                            int32_t is_final,
                                                                            size_t * out_reasoning_length,
                                                                            size_t * out_content_length) {
    return guarded(__func__, [&]() -> kggml_status {
        if (session == nullptr || out_reasoning_length == nullptr || out_content_length == nullptr ||
            (text == nullptr && text_len > 0)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "invalid argument");
        }
        const common_chat_input chunk =
            session->text_specials.split(text != nullptr ? std::string(text, text_len) : std::string());
        return kggml::llama_agent::chat_guarded([&] {
            return kggml::llama_agent::feed_input(*session, chunk, is_final != 0, out_reasoning_length,
                                                  out_content_length);
        });
    });
}
#endif

} // extern "C"
