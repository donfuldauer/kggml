// kggml_llama_score() (#347): teacher-forced log-probabilities, top-k and queried tokens of every scored position.
#include "fixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

using namespace kggml::test;

namespace {

/// Natural-log softmax of `logits`, in double.
std::vector<double> log_softmax(const std::vector<float> & logits) {
    const float max_logit = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (const float v : logits) sum += std::exp(static_cast<double>(v) - max_logit);
    const double lse = static_cast<double>(max_logit) + std::log(sum);
    std::vector<double> out(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) out[i] = static_cast<double>(logits[i]) - lse;
    return out;
}

class LlamaScoreTest : public ::testing::Test {
protected:
    void SetUp() override {
        model_ = load_tiny_model();
        ASSERT_TRUE(model_);
    }

    /// The logits after decoding tokens[0, length) into an empty cache, one llama_decode() per n_batch.
    std::vector<float> reference_logits(kggml_llama_context * c, const std::vector<kggml_llama_token> & tokens,
                                        int32_t length) {
        EXPECT_EQ(kggml_llama_memory_clear(c), KGGML_STATUS_OK);
        EXPECT_EQ(kggml_llama_decode(c, tokens.data(), length, 0, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
        return last_logits(c);
    }

    ModelPtr model_;
};

} // namespace

TEST_F(LlamaScoreTest, RowsMatchTheLogitsOfEachPrefix) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    // 40 tokens with n_batch = 16: three batches; rows 10..40 start inside the first one.
    const auto tokens = letter_prompt(40);
    constexpr int32_t kFirst = 10;
    constexpr int32_t kRows = 40 - kFirst + 1;
    constexpr int32_t kTopK = 5;
    constexpr int32_t kQueries = 2;
    std::vector<kggml_llama_token> queries;
    for (int32_t r = 0; r < kRows; ++r) {
        queries.push_back(kTinyLetterBase + r % 26);
        queries.push_back(kTinyBos);
    }
    std::vector<float> token_lp(kRows);
    std::vector<kggml_llama_token> top_ids(kRows * kTopK);
    std::vector<float> top_lp(kRows * kTopK);
    std::vector<float> query_lp(kRows * kQueries);
    ASSERT_EQ(kggml_llama_score(ctx.get(), tokens.data(), 40, 0, kFirst, kTopK, queries.data(), kQueries,
                                token_lp.data(), top_ids.data(), top_lp.data(), query_lp.data()),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();

    // Afterwards: the sequence holds every token and the last token's logits are readable (the last row's).
    int32_t pos_max = -2;
    ASSERT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 0, &pos_max), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max, 39);
    const auto last = log_softmax(last_logits(ctx.get()));
    EXPECT_NEAR(top_lp[(kRows - 1) * kTopK], last[static_cast<size_t>(top_ids[(kRows - 1) * kTopK])], 1e-4);
    EXPECT_TRUE(std::isnan(token_lp[kRows - 1])) << "the last row has no following token";

    for (int32_t r = 0; r < kRows; ++r) {
        const int32_t position = kFirst + r;
        const auto expected = log_softmax(reference_logits(ctx.get(), tokens, position));
        ASSERT_EQ(expected.size(), static_cast<size_t>(kTinyVocab));
        if (position < 40) {
            EXPECT_NEAR(token_lp[r], expected[static_cast<size_t>(tokens[position])], 2e-3) << "row " << r;
        }
        std::vector<int32_t> order(expected.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return expected[static_cast<size_t>(a)] > expected[static_cast<size_t>(b)];
        });
        for (int32_t j = 0; j < kTopK; ++j) {
            const auto id = top_ids[r * kTopK + j];
            EXPECT_NEAR(top_lp[r * kTopK + j], expected[static_cast<size_t>(id)], 2e-3) << "row " << r << " top " << j;
            if (j > 0) {
                EXPECT_GE(top_lp[r * kTopK + j - 1], top_lp[r * kTopK + j]) << "row " << r;
            }
        }
        EXPECT_NEAR(top_lp[r * kTopK], expected[static_cast<size_t>(order[0])], 2e-3) << "row " << r;
        for (int32_t q = 0; q < kQueries; ++q) {
            const auto id = queries[static_cast<size_t>(r * kQueries + q)];
            EXPECT_NEAR(query_lp[r * kQueries + q], expected[static_cast<size_t>(id)], 2e-3) << "row " << r;
        }
    }
}

TEST_F(LlamaScoreTest, FullTopKIsANormalizedSortedDistribution) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const auto tokens = letter_prompt(6);
    std::vector<float> token_lp(1);
    std::vector<kggml_llama_token> ids(kTinyVocab);
    std::vector<float> lp(kTinyVocab);
    ASSERT_EQ(kggml_llama_score(ctx.get(), tokens.data(), 6, 0, 6, kTinyVocab, nullptr, 0, token_lp.data(), ids.data(),
                                lp.data(), nullptr),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    double total = 0.0;
    for (int32_t j = 0; j < kTinyVocab; ++j) {
        total += std::exp(static_cast<double>(lp[static_cast<size_t>(j)]));
        if (j > 0) {
            EXPECT_GE(lp[static_cast<size_t>(j - 1)], lp[static_cast<size_t>(j)]);
        }
    }
    EXPECT_NEAR(total, 1.0, 1e-4);
    std::vector<kggml_llama_token> sorted = ids;
    std::sort(sorted.begin(), sorted.end());
    for (int32_t j = 0; j < kTinyVocab; ++j) EXPECT_EQ(sorted[static_cast<size_t>(j)], j) << "every token once";
}

TEST_F(LlamaScoreTest, ReplacesTheSequenceAndIsDeterministic) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const auto other = letter_prompt(30);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), other.data(), 30, 0, 0, 1), KGGML_STATUS_OK);
    const auto tokens = letter_prompt(12);
    std::vector<float> first(12);
    std::vector<float> second(12);
    // Output arrays the call does not size (top_k = 0, no queries) may be NULL.
    ASSERT_EQ(
        kggml_llama_score(ctx.get(), tokens.data(), 12, 0, 1, 0, nullptr, 0, first.data(), nullptr, nullptr, nullptr),
        KGGML_STATUS_OK)
        << kggml_llama_last_error();
    int32_t pos_max = -2;
    ASSERT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 0, &pos_max), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max, 11) << "the earlier 30 positions are gone";
    ASSERT_EQ(
        kggml_llama_score(ctx.get(), tokens.data(), 12, 0, 1, 0, nullptr, 0, second.data(), nullptr, nullptr, nullptr),
        KGGML_STATUS_OK);
    for (size_t i = 0; i + 1 < first.size(); ++i) {
        EXPECT_TRUE(std::isfinite(first[i]));
        EXPECT_LE(first[i], 0.0F);
        EXPECT_NEAR(first[i], second[i], 1e-5) << i;
    }
    // Only the log-probabilities are wanted: no output array at all is valid too.
    EXPECT_EQ(kggml_llama_score(ctx.get(), tokens.data(), 12, 0, 1, 0, nullptr, 0, nullptr, nullptr, nullptr, nullptr),
              KGGML_STATUS_OK);
}

TEST_F(LlamaScoreTest, ValidatesArguments) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const auto tokens = letter_prompt(8);
    float lp[8] = {};
    kggml_llama_token ids[8] = {};
    float top[8] = {};
    const kggml_llama_token bad[2] = {kTinyBos, kTinyVocab};
    const kggml_llama_token query_bad[8] = {0, 0, 0, 0, 0, 0, 0, -1};
    auto * c = ctx.get();
    const auto * t = tokens.data();
    EXPECT_EQ(kggml_llama_score(nullptr, t, 8, 0, 1, 0, nullptr, 0, lp, nullptr, nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_score(c, nullptr, 8, 0, 1, 0, nullptr, 0, lp, nullptr, nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_score(c, t, 0, 0, 1, 0, nullptr, 0, lp, nullptr, nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_score(c, t, 8, 1, 1, 0, nullptr, 0, lp, nullptr, nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT)
        << "n_seq_max = 1";
    EXPECT_EQ(kggml_llama_score(c, t, 8, 0, 0, 0, nullptr, 0, lp, nullptr, nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT)
        << "first_scored 0 has no prefix";
    EXPECT_EQ(kggml_llama_score(c, t, 8, 0, 9, 0, nullptr, 0, lp, nullptr, nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_score(c, t, 8, 0, 8, -1, nullptr, 0, lp, ids, top, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_score(c, t, 8, 0, 8, kTinyVocab + 1, nullptr, 0, lp, ids, top, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_score(c, t, 8, 0, 8, 1, nullptr, 0, lp, nullptr, top, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_score(c, t, 8, 0, 8, 0, nullptr, 1, lp, nullptr, nullptr, top), KGGML_STATUS_INVALID_ARGUMENT)
        << "queries NULL";
    EXPECT_EQ(kggml_llama_score(c, t, 8, 0, 8, 0, bad, 1, lp, nullptr, nullptr, nullptr), KGGML_STATUS_INVALID_ARGUMENT)
        << "out_query_logprobs NULL";
    EXPECT_EQ(kggml_llama_score(c, t, 8, 0, 8, 0, nullptr, -1, lp, nullptr, nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_score(c, bad, 2, 0, 1, 0, nullptr, 0, lp, nullptr, nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT)
        << "token out of the vocabulary";
    // first_scored = 1 over 8 tokens: 8 rows of 1 query each; the last query is out of range.
    EXPECT_EQ(kggml_llama_score(c, t, 8, 0, 1, 0, query_bad, 1, lp, nullptr, nullptr, top),
              KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(LlamaScoreTest, ReportsAFullContextAndAbort) {
    auto p = small_context_params();
    p.n_ctx = 32;
    auto ctx = make_context(model_.get(), p);
    ASSERT_TRUE(ctx);
    uint32_t n_ctx = 0;
    ASSERT_EQ(kggml_llama_context_n_ctx(ctx.get(), &n_ctx), KGGML_STATUS_OK);
    const auto too_long = letter_prompt(static_cast<int32_t>(n_ctx) + 1);
    std::vector<float> lp(too_long.size());
    EXPECT_EQ(kggml_llama_score(ctx.get(), too_long.data(), static_cast<int32_t>(too_long.size()), 0, 1, 0, nullptr, 0,
                                lp.data(), nullptr, nullptr, nullptr),
              KGGML_STATUS_BUFFER_TOO_SMALL);

    const auto tokens = letter_prompt(8);
    kggml_llama_request_abort(ctx.get());
    EXPECT_EQ(kggml_llama_score(ctx.get(), tokens.data(), 8, 0, 1, 0, nullptr, 0, lp.data(), nullptr, nullptr, nullptr),
              KGGML_STATUS_CANCELLED);
    kggml_llama_clear_abort(ctx.get());
    EXPECT_EQ(kggml_llama_score(ctx.get(), tokens.data(), 8, 0, 1, 0, nullptr, 0, lp.data(), nullptr, nullptr, nullptr),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
}

TEST_F(LlamaScoreTest, RejectsAnEmbeddingsContext) {
    auto p = small_context_params();
    p.embeddings = 1;
    auto ctx = make_context(model_.get(), p);
    ASSERT_TRUE(ctx);
    const auto tokens = letter_prompt(4);
    float lp[4] = {};
    EXPECT_EQ(kggml_llama_score(ctx.get(), tokens.data(), 4, 0, 1, 0, nullptr, 0, lp, nullptr, nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(LlamaScoreTest, OutputCapSplitsTheScoredSpanWithTheSameRows) {
    // n_outputs_max (#395) below the scored span: llama.cpp would abort on a llama_decode() call with more output rows
    // than the cap, so kggml_llama_score() splits its calls. The rows must equal those of an uncapped context.
    const auto tokens = letter_prompt(40);
    constexpr int32_t kFirst = 5;
    constexpr int32_t kRows = 40 - kFirst + 1;
    constexpr int32_t kTopK = 3;
    const auto score = [&](kggml_llama_context * c, std::vector<float> & token_lp, std::vector<kggml_llama_token> & ids,
                           std::vector<float> & top_lp) {
        token_lp.assign(kRows, 0.0f);
        ids.assign(kRows * kTopK, -1);
        top_lp.assign(kRows * kTopK, 0.0f);
        return kggml_llama_score(c, tokens.data(), 40, 0, kFirst, kTopK, nullptr, 0, token_lp.data(), ids.data(),
                                 top_lp.data(), nullptr);
    };
    auto full = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(full);
    std::vector<float> want_lp;
    std::vector<kggml_llama_token> want_ids;
    std::vector<float> want_top;
    ASSERT_EQ(score(full.get(), want_lp, want_ids, want_top), KGGML_STATUS_OK) << kggml_llama_last_error();

    for (const uint32_t cap : {1U, 3U, 7U}) {
        SCOPED_TRACE(cap);
        auto p = small_context_params();
        p.n_outputs_max = cap;
        auto capped = make_context(model_.get(), p);
        ASSERT_TRUE(capped);
        std::vector<float> lp;
        std::vector<kggml_llama_token> ids;
        std::vector<float> top;
        ASSERT_EQ(score(capped.get(), lp, ids, top), KGGML_STATUS_OK) << kggml_llama_last_error();
        EXPECT_EQ(ids, want_ids);
        for (int32_t r = 0; r + 1 < kRows; ++r) EXPECT_NEAR(lp[r], want_lp[r], 1e-4) << "row " << r;
        EXPECT_TRUE(std::isnan(lp[kRows - 1]));
        for (size_t i = 0; i < top.size(); ++i) EXPECT_NEAR(top[i], want_top[i], 1e-4) << "top " << i;
        int32_t pos_max = -2;
        ASSERT_EQ(kggml_llama_memory_seq_pos_max(capped.get(), 0, &pos_max), KGGML_STATUS_OK);
        EXPECT_EQ(pos_max, 39);

        // Generation with the cap: a multi-batch prompt and single-token steps output one row each.
        ASSERT_EQ(kggml_llama_memory_clear(capped.get()), KGGML_STATUS_OK);
        ASSERT_EQ(kggml_llama_memory_clear(full.get()), KGGML_STATUS_OK);
        ASSERT_EQ(kggml_llama_decode(capped.get(), tokens.data(), 40, 0, 0, 1), KGGML_STATUS_OK)
            << kggml_llama_last_error();
        ASSERT_EQ(kggml_llama_decode(full.get(), tokens.data(), 40, 0, 0, 1), KGGML_STATUS_OK);
        const auto got = last_logits(capped.get());
        const auto expected = last_logits(full.get());
        ASSERT_EQ(got.size(), expected.size());
        for (size_t i = 0; i < got.size(); ++i) EXPECT_NEAR(got[i], expected[i], 1e-4) << "logit " << i;
    }
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST(LlamaLogprobs, NanLogitsRankLastAndNoLogprobIsNan) {
    // #387 B068: NaN logits broke the comparator's strict weak ordering, and NaN / all -inf rows gave NaN logprobs.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> logits = {nan, 1.0f, nan, 3.0f, 2.0f, nan};
    std::vector<kggml_llama_token> tokens(6);
    std::vector<float> logprobs(6);
    float token0 = 0.0f;
    ASSERT_EQ(kggml_llama_test_top_logprobs(logits.data(), 6, 6, tokens.data(), logprobs.data(), &token0),
              KGGML_STATUS_OK);
    EXPECT_EQ(tokens, (std::vector<kggml_llama_token>{3, 4, 1, 0, 2, 5})) << "numbers first, NaN last by id";
    for (const float lp : logprobs) EXPECT_FALSE(std::isnan(lp));
    EXPECT_EQ(token0, -inf);
    const double total = std::exp(logprobs[0]) + std::exp(logprobs[1]) + std::exp(logprobs[2]);
    EXPECT_NEAR(total, 1.0, 1e-5) << "the finite logits form the distribution";

    const std::vector<float> banned = {-inf, -inf, -inf};
    ASSERT_EQ(kggml_llama_test_top_logprobs(banned.data(), 3, 2, tokens.data(), logprobs.data(), &token0),
              KGGML_STATUS_OK);
    EXPECT_EQ(logprobs[0], -inf);
    EXPECT_EQ(logprobs[1], -inf);
    EXPECT_EQ(token0, -inf);
}
#endif
