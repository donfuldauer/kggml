// tts_prompt.cpp - the "tts" prompt template of speech models (kggml_llama_addon.h, issue #414): what llama.cpp's
// common_chat_get_tts_prompt() (common/chat.cpp) does, on the Jinja engine this library already contains. A template
// such as Kokoro's turns English text into phonemes with the pattern and dictionary functions of
// common/chat-tts-norm.cpp. Like a chat template it comes with a downloaded GGUF, so it runs under the execution budget
// of jinja_budget.hpp (#335), which the patched copy of chat-tts-norm.cpp charges before it builds anything
// (cmake/kggml-jinja-patch.cmake).
#include "guard.hpp"
#include "internal.hpp"
#include "jinja_budget.hpp"
#include "kggml_llama_addon.h"

#include "llama.h"

// llama.cpp common/ (SYSTEM include directory: third-party code).
#include "chat-tts-norm.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"
#include "json.h"

#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <utility>

struct kggml_llama_addon_tts_prompt {
    kggml::llama::LiveCounter live;
    std::string source;
    jinja::program program;
    std::shared_ptr<const common_tts_dicts> dicts;
    std::string result; // the last rendered prompt

    kggml_llama_addon_tts_prompt() = default;
    kggml_llama_addon_tts_prompt(const kggml_llama_addon_tts_prompt &) = delete;
    kggml_llama_addon_tts_prompt & operator=(const kggml_llama_addon_tts_prompt &) = delete;
    kggml_llama_addon_tts_prompt(kggml_llama_addon_tts_prompt &&) = delete;
    kggml_llama_addon_tts_prompt & operator=(kggml_llama_addon_tts_prompt &&) = delete;
    ~kggml_llama_addon_tts_prompt() = default;
};

namespace kggml::llama {
namespace {

constexpr const char * kDictNames = "tokenizer.tts_dicts";

/// Reads the dictionaries tokenizer.tts_dicts names. Returns "" or what is wrong with the file.
std::string load_dicts(const llama_model * model, common_tts_dicts & out) {
    const int32_t n_dicts = llama_model_meta_arr_n(model, kDictNames);
    for (int32_t i = 0; i < n_dicts; ++i) {
        const char * name = llama_model_meta_arr_str(model, kDictNames, i);
        if (name == nullptr) return std::string(kDictNames) + " is not an array of strings";
        const std::string key = std::string("tokenizer.tts_dict.") + name;
        const std::string keys = key + ".keys";
        const std::string values = key + ".values";
        const int32_t n = llama_model_meta_arr_n(model, keys.c_str());
        if (n < 0 || llama_model_meta_arr_n(model, values.c_str()) != n) {
            return "the dictionary '" + std::string(name) + "' has no matching keys and values";
        }
        common_tts_dict & dict = out[name];
        dict.keys.reserve(static_cast<size_t>(n));
        dict.values.reserve(static_cast<size_t>(n));
        for (int32_t j = 0; j < n; ++j) {
            const char * k = llama_model_meta_arr_str(model, keys.c_str(), j);
            const char * v = llama_model_meta_arr_str(model, values.c_str(), j);
            if (k == nullptr || v == nullptr) {
                return "the dictionary '" + std::string(name) + "' is not made of strings";
            }
            dict.keys.emplace_back(k);
            dict.values.emplace_back(v);
        }
    }
    return {};
}

/// Runs `body` with every error of the template engine except std::bad_alloc as INVALID_ARGUMENT.
template <typename Fn>
kggml_status template_guarded(const char * where, Fn && body) {
    try {
        return std::forward<Fn>(body)();
    } catch (const std::bad_alloc &) {
        throw;
    } catch (const std::exception & e) {
        set_last_error(where, "the model's \"tts\" template: ", e.what());
        return KGGML_STATUS_INVALID_ARGUMENT;
    }
}

} // namespace
} // namespace kggml::llama

using kggml::llama::fail;
using kggml::llama::guarded;

extern "C" {

KGGML_LLAMA_API kggml_status kggml_llama_addon_tts_prompt_init(const kggml_llama_model * model,
                                                               kggml_llama_addon_tts_prompt ** out_prompt) {
    const char * const where = __func__;
    return guarded(where, [&]() -> kggml_status {
        if (out_prompt == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_prompt is NULL");
        *out_prompt = nullptr;
        if (model == nullptr || model->model == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "model is NULL");
        const char * own = llama_model_chat_template(model->model, "tts");
        if (own == nullptr || own[0] == '\0') return KGGML_STATUS_OK;

        auto prompt = std::make_unique<kggml_llama_addon_tts_prompt>();
        const std::string text = own;
        const kggml_status parsed = kggml::llama::template_guarded(where, [&] {
            const kggml::llama::jinja_budget::Budget budget(
                kggml::llama::jinja_budget::limits_for_input(text.size(), 0));
            jinja::lexer lexer;
            jinja::lexer_result lexed = lexer.tokenize(text);
            prompt->program = jinja::parse_from_tokens(lexed);
            prompt->source = std::move(lexed.source);
            budget.check();
            return KGGML_STATUS_OK;
        });
        if (parsed != KGGML_STATUS_OK) return parsed;
        auto dicts = std::make_shared<common_tts_dicts>();
        if (const std::string error = kggml::llama::load_dicts(model->model, *dicts); !error.empty()) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, error.c_str());
        }
        prompt->dicts = std::move(dicts);
        *out_prompt = prompt.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API void kggml_llama_addon_tts_prompt_free(kggml_llama_addon_tts_prompt * prompt) {
    try {
        delete prompt;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
    }
}

KGGML_LLAMA_API kggml_status kggml_llama_addon_tts_prompt_render(kggml_llama_addon_tts_prompt * prompt,
                                                                 const char * text, size_t text_len,
                                                                 const char * language, const char * voice,
                                                                 const char ** out_text, size_t * out_len) {
    const char * const where = __func__;
    return guarded(where, [&]() -> kggml_status {
        if (out_text == nullptr || out_len == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_text / out_len is NULL");
        }
        *out_text = nullptr;
        *out_len = 0;
        if (prompt == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "prompt is NULL");
        if (text == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "text is NULL");
        const std::string lang = language != nullptr ? language : "";
        const std::string speaker = voice != nullptr ? voice : "";
        const kggml_status rendered = kggml::llama::template_guarded(where, [&] {
            const kggml::llama::jinja_budget::Budget budget(
                kggml::llama::jinja_budget::limits_for_input(text_len + lang.size() + speaker.size(), 1));
            common_json message = common_json::object();
            message["role"] = std::string("user");
            message["content"] = std::string(text, text_len);
            common_json messages = common_json::array();
            messages.push_back(message);
            common_json inputs = common_json::object();
            inputs["messages"] = messages;
            inputs["language"] = lang;
            inputs["voice"] = speaker;

            jinja::context ctx(prompt->source);
            common_chat_tts_norm_add_builtins(ctx, prompt->dicts);
            jinja::global_from_json(ctx, inputs, /* mark_input */ false);
            jinja::runtime runtime(ctx);
            const jinja::value results = runtime.execute(prompt->program);
            const auto parts = jinja::runtime::gather_string_parts(results);
            std::string out;
            for (const auto & part : parts->val_str.parts) out += part.val;
            budget.check();
            prompt->result = std::move(out);
            return KGGML_STATUS_OK;
        });
        if (rendered != KGGML_STATUS_OK) return rendered;
        *out_text = prompt->result.c_str();
        *out_len = prompt->result.size();
        return KGGML_STATUS_OK;
    });
}

} // extern "C"
