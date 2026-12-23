// chat_template.cpp - extern "C" chat-template rendering (issue #289): a conversation becomes a prompt through the
// model's own template, rendered by llama.cpp's Jinja engine (common/jinja/, compiled into kggml_llama together with
// common/json.cpp and common/unicode.cpp) or, for a builtin format name, by llama_chat_apply_template().
//
// llama.cpp's common/chat.cpp (llama-server's renderer) is NOT compiled: it pulls in common.h, logging, sampling, the
// PEG / tool-call parsers and JSON-schema grammars. This file re-implements the small part of it a plain chat needs;
// every piece cites the upstream lines (llama.cpp b12816, 7b74cb92d) it mirrors. Every entry point runs behind
// kggml::llama::guarded(); errors of the template engine (lexer / parser / runtime exceptions, raise_exception(),
// common_json_error) become KGGML_STATUS_INVALID_ARGUMENT with the engine's message, std::bad_alloc stays
// KGGML_STATUS_OUT_OF_MEMORY. The engine runs under an execution budget (jinja_budget.hpp, issue #335): a template that
// loops too long or builds too much fails with INVALID_ARGUMENT instead of holding the engine thread.
#include "kggml_llama.h"

#include "guard.hpp"
#include "internal.hpp"
#include "jinja_budget.hpp"

#include "llama.h"

// llama.cpp common/ (SYSTEM include directory: third-party code).
#include "jinja/caps.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"
#include "json.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

struct kggml_llama_chat_template {
    kggml::llama::LiveCounter live;
    bool is_jinja = false;
    std::string source;     // Jinja source as normalised by the lexer, or the builtin format name
    jinja::program program; // Jinja only
    jinja::caps caps;       // Jinja only: the engine's capability probe of `program`
    std::string bos_text;   // "" when the vocabulary has no BOS token
    std::string eos_text;   // "" when the vocabulary has no EOS token
    bool add_bos = false;   // llama_vocab_get_add_bos
    bool add_eos = false;   // llama_vocab_get_add_eos
    std::string result;     // last kggml_llama_chat_template_apply() output

    kggml_llama_chat_template() = default;
    kggml_llama_chat_template(const kggml_llama_chat_template &) = delete;
    kggml_llama_chat_template & operator=(const kggml_llama_chat_template &) = delete;
    kggml_llama_chat_template(kggml_llama_chat_template &&) = delete;
    kggml_llama_chat_template & operator=(kggml_llama_chat_template &&) = delete;
    ~kggml_llama_chat_template() = default;
};

namespace kggml::llama {
namespace {

/// A template / input error: reported as INVALID_ARGUMENT with the engine's message.
kggml_status template_error(const char * where, const std::exception & e) noexcept {
    set_last_error(where, "", e.what());
    return KGGML_STATUS_INVALID_ARGUMENT;
}

/// Runs `body` and maps every std::exception except std::bad_alloc (rethrown to guarded(): OUT_OF_MEMORY) to
/// INVALID_ARGUMENT. Used only around the template engine, whose exceptions all describe the template or its input.
template <typename Fn>
kggml_status template_guarded(const char * where, Fn && body) {
    try {
        return std::forward<Fn>(body)();
    } catch (const std::bad_alloc &) {
        throw;
    } catch (const std::exception & e) {
        return template_error(where, e);
    }
}

/// llama.cpp's builtin format names (llama_chat_builtin_templates, src/llama-chat.cpp:950-957): static strings.
std::vector<const char *> builtin_names() {
    const int32_t n = llama_chat_builtin_templates(nullptr, 0);
    std::vector<const char *> names(static_cast<size_t>(std::max(n, 0)));
    if (!names.empty()) {
        const int32_t got = llama_chat_builtin_templates(names.data(), names.size());
        names.resize(static_cast<size_t>(std::clamp(got, 0, n)));
    }
    return names;
}

bool is_builtin_name(const std::string & name) {
    const auto names = builtin_names();
    return std::any_of(names.begin(), names.end(), [&](const char * n) { return name == n; });
}

std::string builtin_list() {
    std::string list;
    for (const char * n : builtin_names()) {
        if (!list.empty()) list += ", ";
        list += n;
    }
    return list;
}

/// Text of a special token (BOS / EOS), rendered with special = true like common_token_to_piece(vocab, token, true)
/// in common_chat_templates_init (common/chat.cpp:1033-1056). "" for LLAMA_TOKEN_NULL.
std::string special_token_text(const llama_vocab * vocab, llama_token token) {
    if (token == LLAMA_TOKEN_NULL) return {};
    std::string piece(16, '\0');
    int32_t n = llama_token_to_piece(vocab, token, piece.data(), static_cast<int32_t>(piece.size()), 0, true);
    if (n < 0) {
        piece.resize(static_cast<size_t>(-n));
        n = llama_token_to_piece(vocab, token, piece.data(), static_cast<int32_t>(piece.size()), 0, true);
    }
    piece.resize(static_cast<size_t>(std::max(n, 0)));
    return piece;
}

const char * role_name(int32_t role) {
    switch (role) {
        case KGGML_LLAMA_CHAT_ROLE_SYSTEM: return "system";
        case KGGML_LLAMA_CHAT_ROLE_USER: return "user";
        case KGGML_LLAMA_CHAT_ROLE_ASSISTANT: return "assistant";
        default: return nullptr;
    }
}

struct Message {
    std::string role;
    std::string content;
    bool has_reasoning = false;
    std::string reasoning; // reasoning_content (#407), only when has_reasoning
};

bool starts_with(const std::string & s, const std::string & prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/// Removes one leading BOS text when the vocabulary adds BOS, and one trailing EOS text when it adds EOS, so the
/// tokenized prompt does not get them twice. Mirrors common_chat_template_direct_apply_impl
/// (common/chat.cpp:1218-1231), which does this for Jinja output only; it is applied to the builtin formats too, which
/// can emit "<s>" themselves.
void strip_bos_eos(const kggml_llama_chat_template & t, std::string & out) {
    if (t.add_bos && !t.bos_text.empty() && starts_with(out, t.bos_text)) {
        out.erase(0, t.bos_text.size());
    }
    if (t.add_eos && !t.eos_text.empty() && ends_with(out, t.eos_text)) {
        out.resize(out.size() - t.eos_text.size());
    }
}

/// Jinja rendering: common_chat_template_direct_apply_impl (common/chat.cpp:1159-1233) without tools, reasoning
/// options or input marking, plus the system-role workaround applied by common_chat_templates_apply_jinja.
std::string render_jinja(const kggml_llama_chat_template & t, std::vector<Message> messages, bool add_generation_prompt,
                         int32_t enable_thinking, const common_json * variables) {
    // workaround::system_message_not_supported (common/chat.cpp:1283-1297, applied at :1633-1635): a template that
    // never renders a system message gets it merged into the next message with "\n"; a lone one is dropped.
    // Upstream merges the first message only; repeating it merges every leading system message, in order.
    if (!t.caps.supports_system_role) {
        while (!messages.empty() && messages.front().role == "system") {
            if (messages.size() > 1) {
                messages[1].content = messages.front().content + "\n" + messages[1].content;
            }
            messages.erase(messages.begin());
        }
    }

    // messages_inp_normalizer::normalize (common/chat.cpp:545-576): a template that only accepts typed content gets
    // [{"type": "text", "text": ...}]. (Contents are always strings here, so the string-only direction never applies.)
    const bool only_typed = !t.caps.supports_string_content && t.caps.supports_typed_content;
    common_json msgs = common_json::array();
    for (auto & m : messages) {
        common_json msg = common_json::object();
        msg["role"] = m.role;
        if (only_typed) {
            common_json part = common_json::object();
            part["type"] = "text";
            part["text"] = std::move(m.content);
            common_json parts = common_json::array();
            parts.push_back(part);
            msg["content"] = parts;
        } else {
            msg["content"] = std::move(m.content);
        }
        // An assistant turn's reasoning (#407), under the name llama.cpp's server gives it (common_chat_msg ->
        // reasoning_content, common/chat.cpp render_message_to_json): templates render or drop it themselves.
        if (m.has_reasoning) {
            msg["reasoning_content"] = std::move(m.reasoning);
        }
        msgs.push_back(msg);
    }

    // Template variables (common/chat.cpp:1166-1199). Upstream sets enable_thinking first and lets
    // chat_template_kwargs override it; here the caller's extra variables come first and every variable this
    // function controls overrides a key of the same name.
    common_json inp = common_json::object();
    if (variables != nullptr) {
        for (const auto & [k, v] : variables->items()) {
            inp[k] = v;
        }
    }
    inp["messages"] = msgs;
    inp["bos_token"] = t.bos_text;
    inp["eos_token"] = t.eos_text;
    // Upstream sets add_generation_prompt only when true (undefined otherwise); always defining it lets templates
    // that test `add_generation_prompt is false` work too, and keeps a caller's variable from enabling it.
    inp["add_generation_prompt"] = add_generation_prompt;
    if (enable_thinking >= 0) {
        inp["enable_thinking"] = enable_thinking != 0;
    }

    jinja::context ctx(t.source);
    jinja::global_from_json(ctx, inp, /* mark_input */ false);
    // "bos/eos come from the model, not from the user" (common/chat.cpp:1205-1207).
    ctx.set_val("bos_token", jinja::mk_val<jinja::value_string>(t.bos_text));
    ctx.set_val("eos_token", jinja::mk_val<jinja::value_string>(t.eos_text));

    jinja::runtime runtime(ctx);
    const jinja::value results = runtime.execute(t.program);
    const auto parts = jinja::runtime::gather_string_parts(results);
    std::string out;
    for (const auto & part : parts->val_str.parts) {
        out += part.val;
    }
    return out;
}

/// Builtin format: llama_chat_apply_template, as common_chat_templates_apply_legacy does (common/chat.cpp:1725-1780).
/// Its messages are C strings, so a content ends at its first NUL byte.
std::string render_builtin(const kggml_llama_chat_template & t, const std::vector<Message> & messages,
                           bool add_generation_prompt) {
    std::vector<llama_chat_message> chat;
    chat.reserve(messages.size());
    size_t alloc = 0;
    for (const auto & m : messages) {
        chat.push_back({m.role.c_str(), m.content.c_str()});
        alloc += m.role.size() + m.content.size();
    }
    alloc += alloc / 4 + 64;
    std::vector<char> buf(alloc);
    const auto capacity = [&] { return static_cast<int32_t>(std::min<size_t>(buf.size(), INT32_MAX)); };
    int32_t n = llama_chat_apply_template(t.source.c_str(), chat.data(), chat.size(), add_generation_prompt, buf.data(),
                                          capacity());
    if (n >= 0 && static_cast<size_t>(n) >= buf.size()) {
        buf.resize(static_cast<size_t>(n) + 1);
        n = llama_chat_apply_template(t.source.c_str(), chat.data(), chat.size(), add_generation_prompt, buf.data(),
                                      capacity());
    }
    if (n < 0 || static_cast<size_t>(n) >= buf.size()) {
        throw std::invalid_argument("llama_chat_apply_template failed for the builtin template '" + t.source + "'");
    }
    return std::string(buf.data(), static_cast<size_t>(n));
}

/// A marker that opens a reasoning block and the one that closes it.
struct ReasoningMarkers {
    std::string_view open;
    std::string_view close;
};

/// The reasoning markers chat templates end their generation prompt with (llama.cpp's common/chat-diff-analyzer.cpp and
/// common/parsers/ find the same ones for its bundled templates).
constexpr std::array<ReasoningMarkers, 10> kReasoningMarkers = {{
    {"<think>", "</think>"},
    {"<thinking>", "</thinking>"},
    {"<seed:think>", "</seed:think>"},
    {"<mm:think>", "</mm:think>"},
    {"<ifm|think>", "</ifm|think>"},
    {"<think:opensource>", "</think:opensource>"},
    {"[THINK]", "[/THINK]"},
    {"<|START_THINKING|>", "<|END_THINKING|>"},
    {"<|open|>think<|sep|>", "<|close|>think<|sep|>"},
    {"Here are my reasoning steps:", "\n[BEGIN FINAL RESPONSE]\n"},
}};

constexpr std::string_view kWhitespace = " \t\r\n";

/// The markers of the reasoning block the generation prompt of `prompt` (what `without_prompt`, the rendering without
/// it, does not have) leaves open, with the block's position in `out_at`; nullptr when it ends outside such a block.
const ReasoningMarkers * open_reasoning(std::string_view prompt, std::string_view without_prompt, size_t & out_at) {
    size_t generation = 0; // common_chat_template_generation_prompt_impl (common/chat.cpp:1255-1260)
    const size_t shorter = std::min(prompt.size(), without_prompt.size());
    while (generation < shorter && prompt[generation] == without_prompt[generation]) ++generation;
    const size_t last = prompt.find_last_not_of(kWhitespace);
    if (last == std::string_view::npos) return nullptr;
    const std::string_view text = prompt.substr(0, last + 1);
    for (const auto & m : kReasoningMarkers) {
        if (text.size() < generation + m.open.size() || text.substr(text.size() - m.open.size()) != m.open) continue;
        out_at = text.size() - m.open.size();
        return &m;
    }
    return nullptr;
}

/// An empty reasoning block as the template writes one: what `probe`, a rendering of an assistant message with
/// `reasoning` and `content`, has around the reasoning. The bare markers when the template does not render reasoning.
std::string closed_reasoning(const ReasoningMarkers & markers, std::string_view probe, std::string_view reasoning,
                             std::string_view content) {
    std::string bare = std::string(markers.open) + std::string(markers.close);
    const size_t inner = probe.find(reasoning);
    if (inner == std::string_view::npos) return bare;
    const size_t open = probe.substr(0, inner).rfind(markers.open);
    const size_t after = inner + reasoning.size();
    const size_t answer = probe.find(content, after);
    if (open == std::string_view::npos || answer == std::string_view::npos) return bare;
    const std::string_view head = probe.substr(open, inner - open);
    const std::string_view tail = probe.substr(after, answer - after);
    const bool only_the_marker = head.find_first_not_of(kWhitespace, markers.open.size()) == std::string_view::npos;
    if (!only_the_marker || tail.find(markers.close) == std::string_view::npos) return bare;
    return std::string(head) + std::string(tail);
}

/// BUFFER_TOO_SMALL protocol for a byte string: `*out_length` = size; copies it (plus a NUL when there is room).
kggml_status copy_out(const std::string & s, char * buffer, size_t capacity, size_t * out_length) {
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

kggml_status check_model(const kggml_llama_model * model) {
    if (model == nullptr || model->model == nullptr || model->vocab == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "model is NULL");
    }
    return KGGML_STATUS_OK;
}

} // namespace
} // namespace kggml::llama

using kggml::llama::fail;
using kggml::llama::guarded;

extern "C" {

KGGML_LLAMA_API kggml_status kggml_llama_model_chat_template(const kggml_llama_model * model, char * buffer,
                                                             size_t capacity, size_t * out_length,
                                                             int32_t * out_present) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_model(model); s != KGGML_STATUS_OK) return s;
        if (out_length == nullptr || out_present == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_length / out_present is NULL");
        }
        const char * tmpl = llama_model_chat_template(model->model, /* name */ nullptr);
        *out_present = tmpl != nullptr ? 1 : 0;
        return kggml::llama::copy_out(tmpl != nullptr ? std::string(tmpl) : std::string(), buffer, capacity,
                                      out_length);
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_chat_template_init(const kggml_llama_model * model, const char * source,
                                                            size_t source_len, int32_t kind,
                                                            kggml_llama_chat_template ** out_template) {
    const char * const where = __func__; // __func__ inside the lambda would be "operator()"
    return guarded(where, [&]() -> kggml_status {
        if (out_template == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_template is NULL");
        *out_template = nullptr;
        if (const auto s = kggml::llama::check_model(model); s != KGGML_STATUS_OK) return s;
        if (kind != KGGML_LLAMA_CHAT_TEMPLATE_AUTO && kind != KGGML_LLAMA_CHAT_TEMPLATE_BUILTIN) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "kind must be KGGML_LLAMA_CHAT_TEMPLATE_AUTO or _BUILTIN");
        }

        std::string text;
        if (source == nullptr) {
            if (source_len != 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "source is NULL but source_len is not 0");
            const char * own = llama_model_chat_template(model->model, /* name */ nullptr);
            if (own == nullptr) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT,
                            "the model has no chat template (GGUF key tokenizer.chat_template): pass a template "
                            "override, a Jinja template text or a builtin template name such as \"chatml\"");
            }
            text = own;
        } else {
            text.assign(source, source_len);
        }
        if (text.empty()) return fail(KGGML_STATUS_INVALID_ARGUMENT, "the chat template is empty");

        auto t = std::make_unique<kggml_llama_chat_template>();
        const bool builtin = kggml::llama::is_builtin_name(text);
        if (kind == KGGML_LLAMA_CHAT_TEMPLATE_BUILTIN && !builtin) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("unknown builtin chat template '" + text +
                                                        "'; builtin templates: " + kggml::llama::builtin_list())
                                                           .c_str());
        }
        if (builtin) {
            t->is_jinja = false;
            t->source = std::move(text);
        } else {
            // common_chat_template::common_chat_template (common/chat.cpp:1536-1545): lex, parse, probe the caps.
            const kggml_status parsed = kggml::llama::template_guarded(where, [&] {
                // caps_get() runs the template on probe conversations and ignores their failures, so a budget hit
                // during the probes is only seen through check().
                const kggml::llama::jinja_budget::Budget budget(
                    kggml::llama::jinja_budget::limits_for_input(text.size(), 0));
                jinja::lexer lexer;
                jinja::lexer_result lexed = lexer.tokenize(text);
                t->program = jinja::parse_from_tokens(lexed);
                t->source = std::move(lexed.source);
                t->caps = jinja::caps_get(t->program);
                budget.check();
                return KGGML_STATUS_OK;
            });
            if (parsed != KGGML_STATUS_OK) return parsed;
            t->is_jinja = true;
        }

        // BOS / EOS texts and flags (common/chat.cpp:1033-1056).
        const llama_vocab * vocab = model->vocab;
        t->bos_text = kggml::llama::special_token_text(vocab, llama_vocab_bos(vocab));
        t->eos_text = kggml::llama::special_token_text(vocab, llama_vocab_eos(vocab));
        t->add_bos = llama_vocab_get_add_bos(vocab);
        t->add_eos = llama_vocab_get_add_eos(vocab);

        *out_template = t.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API void kggml_llama_chat_template_free(kggml_llama_chat_template * tmpl) {
    try {
        delete tmpl;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
        // Destroying a parsed program never throws in practice; never let anything escape.
    }
}

KGGML_LLAMA_API kggml_status kggml_llama_chat_template_is_jinja(const kggml_llama_chat_template * tmpl,
                                                                int32_t * out_is_jinja) {
    return guarded(__func__, [&] {
        if (tmpl == nullptr || out_is_jinja == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "tmpl / out_is_jinja is NULL");
        }
        *out_is_jinja = tmpl->is_jinja ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_chat_template_apply(kggml_llama_chat_template * tmpl,
                                                             const kggml_llama_chat_message * messages,
                                                             int32_t n_messages, int32_t add_generation_prompt,
                                                             int32_t enable_thinking, const char * variables_json,
                                                             size_t variables_json_len, size_t * out_length) {
    const char * const where = __func__; // __func__ inside the lambda would be "operator()"
    return guarded(where, [&]() -> kggml_status {
        if (tmpl == nullptr || out_length == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "tmpl / out_length is NULL");
        }
        tmpl->result.clear();
        *out_length = 0;
        if (n_messages < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_messages must be >= 0");
        if (messages == nullptr && n_messages > 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "messages is NULL");
        if (enable_thinking < -1 || enable_thinking > 1) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "enable_thinking must be -1, 0 or 1");
        }
        if (add_generation_prompt < KGGML_LLAMA_CHAT_GENERATION_NONE ||
            add_generation_prompt > KGGML_LLAMA_CHAT_GENERATION_CONTINUE) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "add_generation_prompt must be 0, 1 or 2");
        }
        if (variables_json == nullptr && variables_json_len > 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "variables_json is NULL but variables_json_len is not 0");
        }

        std::vector<kggml::llama::Message> msgs;
        msgs.reserve(static_cast<size_t>(n_messages));
        for (int32_t i = 0; i < n_messages; ++i) {
            const kggml_llama_chat_message & m = messages[i];
            const char * role = kggml::llama::role_name(m.role);
            if (role == nullptr) {
                return fail(
                    KGGML_STATUS_INVALID_ARGUMENT,
                    ("message " + std::to_string(i) + " has an invalid role " + std::to_string(m.role)).c_str());
            }
            if (m.content == nullptr && m.content_len > 0) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT,
                            ("message " + std::to_string(i) + " has a NULL content with a non-zero length").c_str());
            }
            if (m.reasoning == nullptr && m.reasoning_len > 0) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT,
                            ("message " + std::to_string(i) + " has a NULL reasoning with a non-zero length").c_str());
            }
            kggml::llama::Message msg;
            msg.role = role;
            if (m.content != nullptr) msg.content.assign(m.content, m.content_len);
            msg.has_reasoning = m.reasoning != nullptr;
            if (msg.has_reasoning) msg.reasoning.assign(m.reasoning, m.reasoning_len);
            msgs.push_back(std::move(msg));
        }

        // Continuing the final assistant message (#407): llama-server's continue_final_message renders the messages
        // before it, then the generation prompt and the message's content (common_chat_templates_apply_jinja and
        // peg_generator::generate_parser, common/chat.cpp:1607-1625 and common/chat-auto-parser-generator.cpp:45-61,
        // which diff the renderings with and without the generation prompt; rendering with it is the same text). When
        // the generation prompt opens a reasoning block, that code cuts it there and closes the block before the
        // content, which would continue the reasoning otherwise.
        const bool continuing = add_generation_prompt == KGGML_LLAMA_CHAT_GENERATION_CONTINUE;
        std::string prefill;
        if (continuing) {
            if (msgs.empty() || msgs.back().role != "assistant") {
                return fail(
                    KGGML_STATUS_INVALID_ARGUMENT,
                    "continuing a message (KGGML_LLAMA_CHAT_GENERATION_CONTINUE) needs a final assistant message");
            }
            if (msgs.back().has_reasoning) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT,
                            "the continued assistant message has reasoning, which needs the template's reasoning "
                            "markers: continue it with reasoning parsing (the kggml-llama-agent add-on)");
            }
            prefill = std::move(msgs.back().content);
            msgs.pop_back();
        }

        std::string out;
        std::string without_prompt; // continuing: the rendering without the generation prompt
        size_t reasoning_at = 0;    // continuing: where `out` opens a reasoning block, and that block closed
        std::string reasoning_block;
        const kggml_status rendered = kggml::llama::template_guarded(where, [&]() -> kggml_status {
            if (!tmpl->is_jinja) {
                if (continuing) without_prompt = kggml::llama::render_builtin(*tmpl, msgs, false);
                out = kggml::llama::render_builtin(*tmpl, msgs, add_generation_prompt != 0);
                if (!prefill.empty()) {
                    if (const auto * m = kggml::llama::open_reasoning(out, without_prompt, reasoning_at)) {
                        reasoning_block = kggml::llama::closed_reasoning(*m, {}, "-", "-");
                    }
                }
                return KGGML_STATUS_OK;
            }
            // chat_template_kwargs: a JSON object (common/chat.cpp:1647-1650 parses each value; here the whole object).
            std::unique_ptr<common_json> variables;
            if (variables_json != nullptr && variables_json_len > 0) {
                variables =
                    std::make_unique<common_json>(common_json::parse(std::string(variables_json, variables_json_len)));
                if (!variables->is_object()) {
                    return fail(KGGML_STATUS_INVALID_ARGUMENT, "variables_json must be a JSON object");
                }
            }
            size_t input_bytes = variables_json_len;
            for (const auto & m : msgs) input_bytes += m.role.size() + m.content.size() + m.reasoning.size();
            const auto limits = kggml::llama::jinja_budget::limits_for_input(input_bytes, msgs.size());
            if (continuing) {
                const kggml::llama::jinja_budget::Budget budget(limits); // the limits are those of one rendering
                without_prompt = kggml::llama::render_jinja(*tmpl, msgs, false, enable_thinking, variables.get());
                budget.check();
            }
            {
                const kggml::llama::jinja_budget::Budget budget(limits);
                out = kggml::llama::render_jinja(*tmpl, std::move(msgs), add_generation_prompt != 0, enable_thinking,
                                                 variables.get());
                budget.check();
            }
            if (prefill.empty()) return KGGML_STATUS_OK;
            const auto * markers = kggml::llama::open_reasoning(out, without_prompt, reasoning_at);
            if (markers == nullptr) return KGGML_STATUS_OK;
            const std::string reasoning = "KGGML_PROBE_REASONING";
            const std::string content = "KGGML_PROBE_CONTENT";
            std::string probe;
            try {
                const kggml::llama::jinja_budget::Budget budget(limits);
                probe = kggml::llama::render_jinja(*tmpl,
                                                   {{"user", "Hi", false, ""}, {"assistant", content, true, reasoning}},
                                                   false, enable_thinking, variables.get());
            } catch (const std::bad_alloc &) {
                throw;
            } catch (const std::exception &) {
                probe.clear(); // the template refuses the probe: the bare markers close the block
            }
            reasoning_block = kggml::llama::closed_reasoning(*markers, probe, reasoning, content);
            return KGGML_STATUS_OK;
        });
        if (rendered != KGGML_STATUS_OK) return rendered;

        if (continuing && out == without_prompt) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "the chat template cannot continue an assistant message: its generation prompt is empty "
                        "(add_generation_prompt opens no assistant turn)");
        }
        if (!reasoning_block.empty()) {
            out.resize(reasoning_at);
            out += reasoning_block;
        }
        kggml::llama::strip_bos_eos(*tmpl, out);
        out += prefill;
        tmpl->result = std::move(out);
        *out_length = tmpl->result.size();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_chat_template_result(const kggml_llama_chat_template * tmpl, char * buffer,
                                                              size_t capacity, size_t * out_length) {
    return guarded(__func__, [&]() -> kggml_status {
        if (tmpl == nullptr || out_length == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "tmpl / out_length is NULL");
        }
        return kggml::llama::copy_out(tmpl->result, buffer, capacity, out_length);
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_chat_builtin_templates(const char ** out_names, int32_t capacity,
                                                                int32_t * out_count) {
    return guarded(__func__, [&]() -> kggml_status {
        if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        if (capacity < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "capacity must be >= 0");
        const auto names = kggml::llama::builtin_names();
        const auto n = static_cast<int32_t>(names.size());
        *out_count = n;
        if (out_names == nullptr || capacity < n) {
            return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                        ("name buffer too small, need " + std::to_string(n) + " entries").c_str());
        }
        std::copy(names.begin(), names.end(), out_names);
        return KGGML_STATUS_OK;
    });
}

} // extern "C"
