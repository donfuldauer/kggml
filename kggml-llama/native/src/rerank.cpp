// rerank.cpp - cross-encoder rerankers of kggml_llama (#416): detection, classifier labels, (query, document) tokens.
//
// The scores themselves come from the embedding path: a RANK-pooled context, kggml_llama_embed_batch() and
// kggml_llama_get_embeddings(). The pair format is a port of format_prompt_rerank() in llama.cpp's
// tools/server/server-common.cpp, text input only.
#include "guard.hpp"
#include "internal.hpp"

#include "llama-model.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace kggml::llama {
namespace {

using Tokens = std::vector<llama_token>;

/// `text` as tokens, without the special tokens the vocabulary adds. False if the count overflows int32.
bool append_tokens(const llama_vocab * vocab, std::string_view text, bool parse_special, Tokens & out) {
    if (text.empty()) return true;
    const auto length = static_cast<int32_t>(text.size());
    Tokens tokens(text.size() + 8); // a token covers at least one byte: usually enough
    int32_t n = llama_tokenize(vocab, text.data(), length, tokens.data(), static_cast<int32_t>(tokens.size()), false,
                               parse_special);
    if (n == INT32_MIN) return false;
    if (n < 0) {
        tokens.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.data(), length, tokens.data(), static_cast<int32_t>(tokens.size()), false,
                           parse_special);
        if (n < 0) return false;
    }
    out.insert(out.end(), tokens.begin(), tokens.begin() + n);
    return true;
}

/// `format` with every {query} and {document} replaced in one pass, so placeholders inside the texts stay text.
std::string fill_template(std::string_view format, std::string_view query, std::string_view document) {
    constexpr std::string_view kQuery = "{query}";
    constexpr std::string_view kDocument = "{document}";
    std::string out;
    out.reserve(format.size() + query.size() + document.size());
    size_t pos = 0;
    while (pos < format.size()) {
        const std::string_view rest = format.substr(pos);
        if (rest.substr(0, kQuery.size()) == kQuery) {
            out += query;
            pos += kQuery.size();
        } else if (rest.substr(0, kDocument.size()) == kDocument) {
            out += document;
            pos += kDocument.size();
        } else {
            out += format[pos++];
        }
    }
    return out;
}

kggml_status too_long() noexcept {
    return fail(KGGML_STATUS_INVALID_ARGUMENT, "query and document are too long");
}

/// The pair in the model's own rerank template.
kggml_status template_tokens(const llama_vocab * vocab, const char * format, std::string_view query,
                             std::string_view document, Tokens & out) {
    const std::string prompt = fill_template(format, query, document);
    if (prompt.size() > static_cast<size_t>(INT32_MAX)) return too_long();
    return append_tokens(vocab, prompt, true, out) ? KGGML_STATUS_OK : too_long();
}

/// [BOS] query [EOS] [SEP] document [EOS], with the special tokens the vocabulary adds.
kggml_status default_tokens(const llama_vocab * vocab, std::string_view query, std::string_view document,
                            Tokens & out) {
    const llama_token bos = llama_vocab_bos(vocab);
    const llama_token sep = llama_vocab_sep(vocab);
    const llama_token eos = llama_vocab_eos(vocab) != LLAMA_TOKEN_NULL ? llama_vocab_eos(vocab) : sep;
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    const bool add_eos = llama_vocab_get_add_eos(vocab);
    const bool add_sep = llama_vocab_get_add_sep(vocab);
    // llama.cpp's server would evaluate token -1 here, which fails the whole batch.
    if ((add_bos && bos == LLAMA_TOKEN_NULL) || (add_eos && eos == LLAMA_TOKEN_NULL) ||
        (add_sep && sep == LLAMA_TOKEN_NULL)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "the vocabulary lacks a special token that separates the pair");
    }
    if (add_bos) out.push_back(bos);
    if (!append_tokens(vocab, query, false, out)) return too_long();
    if (add_eos) out.push_back(eos);
    if (add_sep) out.push_back(sep);
    if (!append_tokens(vocab, document, false, out)) return too_long();
    if (add_eos) out.push_back(eos);
    return KGGML_STATUS_OK;
}

} // namespace

// A model file rarely says that it is a reranker (BERT conversions do not set pooling_type = RANK), so the loaded
// tensors decide: the last layer of the head, `cls_out` or else `cls` (Jina BERT v2 has only the latter), must give
// n_cls_out values. An embedding projection in cls_out and a pooler in cls (n_embd wide) do not, and llama.cpp would
// hand out hidden values as scores. The per-token head of decision models is none either.
bool is_reranker(const kggml_llama_model * model) noexcept {
    if (model == nullptr || model->model == nullptr) return false;
    const llama_model & m = *model->model;
    const ggml_tensor * head = m.cls_out != nullptr ? m.cls_out : m.cls;
    return head != nullptr && head->ne[1] == static_cast<int64_t>(m.hparams.n_cls_out) && m.decision_labels.empty();
}

} // namespace kggml::llama

using kggml::llama::fail;
using kggml::llama::guarded;

extern "C" {

KGGML_LLAMA_API int32_t kggml_llama_model_is_reranker(const kggml_llama_model * model) {
    return kggml::llama::is_reranker(model) ? 1 : 0;
}

KGGML_LLAMA_API int32_t kggml_llama_model_n_classifier_labels(const kggml_llama_model * model) {
    if (model == nullptr || model->model == nullptr) return 0;
    return static_cast<int32_t>(model->model->classifier_labels.size());
}

KGGML_LLAMA_API const char * kggml_llama_model_classifier_label(const kggml_llama_model * model, int32_t index) {
    if (index < 0 || index >= kggml_llama_model_n_classifier_labels(model)) return nullptr;
    return model->model->classifier_labels[static_cast<size_t>(index)].c_str();
}

KGGML_LLAMA_API kggml_status kggml_llama_rerank_tokenize(const kggml_llama_model * model, const char * query,
                                                         size_t query_len, const char * document, size_t document_len,
                                                         kggml_llama_token * out_tokens, int32_t capacity,
                                                         int32_t * out_count) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_model(model); s != KGGML_STATUS_OK) return s;
        if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        if (capacity < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "capacity must be >= 0");
        if ((query == nullptr && query_len > 0) || (document == nullptr && document_len > 0)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "query or document is NULL");
        }
        if (query_len > static_cast<size_t>(INT32_MAX) || document_len > static_cast<size_t>(INT32_MAX)) {
            return kggml::llama::too_long();
        }
        if (!kggml::llama::is_reranker(model)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "the model has no classification head (not a reranker)");
        }
        const std::string_view q(query != nullptr ? query : "", query_len);
        const std::string_view d(document != nullptr ? document : "", document_len);
        std::vector<llama_token> tokens;
        const char * format = llama_model_chat_template(model->model, "rerank");
        const kggml_status s = format != nullptr ? kggml::llama::template_tokens(model->vocab, format, q, d, tokens)
                                                 : kggml::llama::default_tokens(model->vocab, q, d, tokens);
        if (s != KGGML_STATUS_OK) return s;
        if (tokens.size() > static_cast<size_t>(INT32_MAX)) return kggml::llama::too_long();
        const auto n = static_cast<int32_t>(tokens.size());
        *out_count = n;
        if (n > capacity || (n > 0 && out_tokens == nullptr)) {
            return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                        ("token buffer too small, need " + std::to_string(n) + " entries").c_str());
        }
        std::copy(tokens.begin(), tokens.end(), out_tokens);
        return KGGML_STATUS_OK;
    });
}

} // extern "C"
