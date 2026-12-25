// Cross-encoder rerankers (#416): detection, pair tokens and scores, against llama.cpp called directly.
#include "fixtures.hpp"

#include "llama.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

using Tokens = std::vector<kggml_llama_token>;

const std::string kQuery = "ab z";
const std::vector<std::string> kDocuments = {"z", "the quick brown fox", "ab z", "", "q ab ab z"};

// Scores of kQuery with each of kDocuments on the CPU; NativeRerankChecks.kt asserts the BERT and Qwen3 numbers
// through LlamaEngine.rerank().
constexpr std::array<float, 5> kBertScores = {-0.080617f, -0.911738f, -0.849904f, -0.534566f, -0.010436f};
constexpr std::array<float, 5> kQwen3Scores = {0.936365f, 0.989903f, 0.911246f, 0.937692f, 0.947093f};
constexpr std::array<float, 5> kJinaScores = {0.631713f, 0.621096f, 0.645972f, 0.640107f, 0.627419f};
constexpr float kTolerance = 1e-4f;

ModelPtr load(const std::string & path) {
    kggml_llama_model * m = nullptr;
    EXPECT_EQ(kggml_llama_model_load(path.c_str(), nullptr, &m), KGGML_STATUS_OK) << kggml_llama_last_error();
    return ModelPtr(m);
}

kggml_llama_context_params rank_params(uint32_t n_seq_max) {
    kggml_llama_context_params p = small_context_params();
    p.n_ctx = p.n_batch = kTinyRerankCtxTrain;
    p.embeddings = 1;
    p.pooling = KGGML_LLAMA_POOLING_RANK;
    p.n_seq_max = n_seq_max;
    return p;
}

Tokens pair_tokens(const kggml_llama_model * model, const std::string & query, const std::string & document) {
    int32_t n = 0;
    const auto call = [&](kggml_llama_token * out, int32_t capacity) {
        return kggml_llama_rerank_tokenize(model, query.data(), query.size(), document.data(), document.size(), out,
                                           capacity, &n);
    };
    EXPECT_EQ(call(nullptr, 0), KGGML_STATUS_BUFFER_TOO_SMALL);
    Tokens tokens(static_cast<size_t>(n));
    EXPECT_EQ(call(tokens.data(), n), KGGML_STATUS_OK) << kggml_llama_last_error();
    return tokens;
}

/// Scores of kDocuments in batches of up to `per_batch` pairs.
std::vector<float> scores(kggml_llama_model * model, int32_t per_batch) {
    const auto ctx = make_context(model, rank_params(static_cast<uint32_t>(per_batch)));
    std::vector<float> out;
    for (size_t first = 0; first < kDocuments.size(); first += static_cast<size_t>(per_batch)) {
        Tokens tokens;
        std::vector<int32_t> lengths;
        for (size_t d = first; d < std::min(kDocuments.size(), first + static_cast<size_t>(per_batch)); ++d) {
            const Tokens pair = pair_tokens(model, kQuery, kDocuments[d]);
            tokens.insert(tokens.end(), pair.begin(), pair.end());
            lengths.push_back(static_cast<int32_t>(pair.size()));
        }
        EXPECT_EQ(kggml_llama_embed_batch(ctx.get(), tokens.data(), static_cast<int32_t>(tokens.size()), lengths.data(),
                                          static_cast<int32_t>(lengths.size())),
                  KGGML_STATUS_OK)
            << kggml_llama_last_error();
        for (size_t s = 0; s < lengths.size(); ++s) {
            std::array<float, 4> values{};
            int32_t n = 0;
            EXPECT_EQ(kggml_llama_get_embeddings(ctx.get(), static_cast<int32_t>(s), 1, values.data(), 4, &n),
                      KGGML_STATUS_OK)
                << kggml_llama_last_error();
            EXPECT_EQ(n, std::max(1, kggml_llama_model_n_classifier_labels(model)));
            out.push_back(values[0]);
        }
    }
    return out;
}

struct ModelFree {
    void operator()(llama_model * m) const noexcept { llama_model_free(m); }
};
struct ContextFree {
    void operator()(llama_context * c) const noexcept { llama_free(c); }
};
struct BatchFree {
    void operator()(llama_batch_ext * b) const noexcept { llama_batch_ext_free(b); }
};

/// The score llama.cpp itself gives `tokens`, one pair per context, without any kggml_llama code.
float reference_score(llama_model * model, const Tokens & tokens) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx = p.n_batch = p.n_ubatch = kTinyRerankCtxTrain;
    p.n_threads = p.n_threads_batch = 2;
    p.embeddings = true;
    p.pooling_type = LLAMA_POOLING_TYPE_RANK;
    p.offload_kqv = p.op_offload = false;
    const std::unique_ptr<llama_context, ContextFree> ctx(llama_init_from_model(model, p));
    if (!ctx) {
        ADD_FAILURE() << "llama_init_from_model failed";
        return NAN;
    }
    const std::unique_ptr<llama_batch_ext, BatchFree> batch(llama_batch_ext_init(ctx.get()));
    for (llama_pos pos = 0; pos < static_cast<llama_pos>(tokens.size()); ++pos) {
        const int32_t i = llama_batch_ext_add_token(batch.get(), 0, tokens[static_cast<size_t>(pos)]);
        EXPECT_TRUE(llama_batch_ext_set_pos(batch.get(), i, &pos));
        EXPECT_TRUE(llama_batch_ext_set_output_embd(batch.get(), i, true));
    }
    EXPECT_EQ(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()), 0);
    const float * score = llama_get_embeddings_seq(ctx.get(), 0);
    return score != nullptr ? score[0] : NAN;
}

/// Batches of every size against llama.cpp and the recorded scores.
void expect_scores(const std::string & path, const std::array<float, 5> & golden) {
    const ModelPtr model = load(path);
    ASSERT_TRUE(model);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    const std::unique_ptr<llama_model, ModelFree> reference(llama_model_load_from_file(path.c_str(), mp));
    ASSERT_TRUE(reference);
    for (const int32_t per_batch : {1, 2, 3}) {
        const std::vector<float> actual = scores(model.get(), per_batch);
        ASSERT_EQ(actual.size(), kDocuments.size());
        for (size_t d = 0; d < actual.size(); ++d) {
            const std::string what = "document " + std::to_string(d) + ", " + std::to_string(per_batch) + " per batch";
            EXPECT_NEAR(actual[d], reference_score(reference.get(), pair_tokens(model.get(), kQuery, kDocuments[d])),
                        kTolerance)
                << what;
            EXPECT_NEAR(actual[d], golden[d], kTolerance) << what;
        }
    }
}

/// `text` as tokens, without the special tokens the vocabulary adds.
Tokens plain_tokens(const kggml_llama_model * model, const std::string & text, int32_t parse_special) {
    Tokens tokens(text.size() + 8);
    int32_t n = 0;
    EXPECT_EQ(kggml_llama_tokenize(model, text.data(), text.size(), 0, parse_special, tokens.data(),
                                   static_cast<int32_t>(tokens.size()), &n),
              KGGML_STATUS_OK);
    tokens.resize(static_cast<size_t>(n));
    return tokens;
}

} // namespace

TEST(LlamaRerankTest, BertScoresEqualLlamaCpp) {
    expect_scores(tiny_bert_reranker_path(), kBertScores);
}

TEST(LlamaRerankTest, Qwen3ScoresEqualLlamaCpp) {
    expect_scores(tiny_qwen3_reranker_path(), kQwen3Scores);
}

// The head is in `cls` alone (#560 review).
TEST(LlamaRerankTest, JinaScoresEqualLlamaCpp) {
    expect_scores(tiny_jina_reranker_path(), kJinaScores);
}

TEST(LlamaRerankTest, DetectsRerankersAndTheirLabels) {
    const ModelPtr bert = load(tiny_bert_reranker_path());
    EXPECT_EQ(kggml_llama_model_is_reranker(bert.get()), 1);
    EXPECT_EQ(kggml_llama_model_n_classifier_labels(bert.get()), 0);
    EXPECT_EQ(kggml_llama_model_classifier_label(bert.get(), 0), nullptr);

    const ModelPtr qwen3 = load(tiny_qwen3_reranker_path());
    EXPECT_EQ(kggml_llama_model_is_reranker(qwen3.get()), 1);
    ASSERT_EQ(kggml_llama_model_n_classifier_labels(qwen3.get()), 2);
    EXPECT_STREQ(kggml_llama_model_classifier_label(qwen3.get(), 0), "yes");
    EXPECT_STREQ(kggml_llama_model_classifier_label(qwen3.get(), 1), "no");
    EXPECT_EQ(kggml_llama_model_classifier_label(qwen3.get(), 2), nullptr);
    EXPECT_EQ(kggml_llama_model_classifier_label(qwen3.get(), -1), nullptr);

    EXPECT_EQ(kggml_llama_model_is_reranker(load(tiny_jina_reranker_path()).get()), 1);
    EXPECT_EQ(kggml_llama_model_is_reranker(load(tiny_jina_embedder_path()).get()), 0);
    EXPECT_EQ(kggml_llama_model_is_reranker(nullptr), 0);
    EXPECT_EQ(kggml_llama_model_n_classifier_labels(nullptr), 0);
    EXPECT_EQ(kggml_llama_model_classifier_label(nullptr, 0), nullptr);
}

TEST(LlamaRerankTest, RejectsOtherModels) {
    const ModelPtr model = load_tiny_model();
    EXPECT_EQ(kggml_llama_model_is_reranker(model.get()), 0);
    kggml_llama_context * ctx = nullptr;
    kggml_llama_context_params p = rank_params(1);
    EXPECT_EQ(kggml_llama_context_create(model.get(), &p, &ctx), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(ctx, nullptr);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("classification head"), std::string::npos);
    int32_t n = 0;
    EXPECT_EQ(kggml_llama_rerank_tokenize(model.get(), "a", 1, "b", 1, nullptr, 0, &n), KGGML_STATUS_INVALID_ARGUMENT);
    p.pooling = KGGML_LLAMA_POOLING_RANK + 1;
    EXPECT_EQ(kggml_llama_context_create(model.get(), &p, &ctx), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(LlamaRerankTest, DefaultPairFormat) {
    const ModelPtr model = load(tiny_bert_reranker_path());
    // Control tokens written in the texts stay text.
    const Tokens query = plain_tokens(model.get(), "ab </s>", 0);
    const Tokens document = plain_tokens(model.get(), "z", 0);
    Tokens expected = {kTinyBos};
    expected.insert(expected.end(), query.begin(), query.end());
    expected.insert(expected.end(), {kTinyEos, kTinyEos}); // EOS, SEP
    expected.insert(expected.end(), document.begin(), document.end());
    expected.push_back(kTinyEos);
    EXPECT_EQ(pair_tokens(model.get(), "ab </s>", "z"), expected);
    EXPECT_EQ(pair_tokens(model.get(), "", ""), (Tokens{kTinyBos, kTinyEos, kTinyEos, kTinyEos}));
}

TEST(LlamaRerankTest, TemplatePairFormat) {
    const ModelPtr model = load(tiny_qwen3_reranker_path());
    const Tokens tokens = pair_tokens(model.get(), "ab", "z");
    EXPECT_EQ(tokens, plain_tokens(model.get(), "<s>q ab d z</s>", 1));
    EXPECT_EQ(tokens.front(), kTinyBos);
    EXPECT_EQ(tokens.back(), kTinyEos);
    // A placeholder inside a text is not replaced again.
    EXPECT_EQ(pair_tokens(model.get(), "{document}", "{query}"),
              plain_tokens(model.get(), "<s>q {document} d {query}</s>", 1));
}

TEST(LlamaRerankTest, TokenizeValidatesArguments) {
    const ModelPtr model = load(tiny_bert_reranker_path());
    std::array<kggml_llama_token, 16> out{};
    int32_t n = 0;
    const auto call = [&](const kggml_llama_model * m, const char * q, const char * d, int32_t capacity, int32_t * c) {
        return kggml_llama_rerank_tokenize(m, q, 1, d, 1, out.data(), capacity, c);
    };
    EXPECT_EQ(call(nullptr, "a", "b", 16, &n), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(model.get(), nullptr, "b", 16, &n), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(model.get(), "a", nullptr, 16, &n), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(model.get(), "a", "b", -1, &n), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(model.get(), "a", "b", 16, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(model.get(), "a", "b", 2, &n), KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_GT(n, 2);
    EXPECT_EQ(call(model.get(), "a", "b", 16, &n), KGGML_STATUS_OK) << kggml_llama_last_error();
}

TEST(LlamaRerankTest, AbortCancelsTheBatch) {
    const ModelPtr model = load(tiny_bert_reranker_path());
    const ContextPtr ctx = make_context(model.get(), rank_params(1));
    const Tokens tokens = pair_tokens(model.get(), "ab", "z");
    const auto length = static_cast<int32_t>(tokens.size());
    kggml_llama_request_abort(ctx.get());
    EXPECT_EQ(kggml_llama_embed_batch(ctx.get(), tokens.data(), length, &length, 1), KGGML_STATUS_CANCELLED);
    kggml_llama_clear_abort(ctx.get());
    EXPECT_EQ(kggml_llama_embed_batch(ctx.get(), tokens.data(), length, &length, 1), KGGML_STATUS_OK)
        << kggml_llama_last_error();
}
