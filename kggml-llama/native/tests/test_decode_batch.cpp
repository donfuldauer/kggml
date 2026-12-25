// kggml_llama_decode_batch() and kggml_llama_memory_seq_cp() (#421): several sequences in one context give the
// distributions each would give alone, and a copied prefix is not evaluated again.
#include "fixtures.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

struct Entry {
    kggml_llama_token token;
    int32_t seq;
    int32_t output;
};

kggml_status decode_batch(kggml_llama_context * ctx, const std::vector<Entry> & entries) {
    std::vector<kggml_llama_token> tokens;
    std::vector<int32_t> seqs;
    std::vector<int32_t> outputs;
    for (const Entry & e : entries) {
        tokens.push_back(e.token);
        seqs.push_back(e.seq);
        outputs.push_back(e.output);
    }
    return kggml_llama_decode_batch(ctx, tokens.data(), seqs.data(), outputs.data(),
                                    static_cast<int32_t>(tokens.size()));
}

/// `tokens` as entries of `seq`, an output after the last one.
std::vector<Entry> entries_of(const std::vector<kggml_llama_token> & tokens, int32_t seq) {
    std::vector<Entry> out;
    for (size_t i = 0; i < tokens.size(); ++i) out.push_back({tokens[i], seq, i + 1 == tokens.size() ? 1 : 0});
    return out;
}

/// The most likely tokens at output `idx` of the last decode, with their log-probabilities.
std::map<kggml_llama_token, float> distribution(kggml_llama_model * model, kggml_llama_context * ctx, int32_t idx) {
    kggml_llama_sampler_params p{};
    kggml_llama_sampler_default_params(&p);
    p.temperature = 0.0f;
    p.n_top_logprobs = KGGML_LLAMA_MAX_TOP_LOGPROBS;
    kggml_llama_sampler * raw = nullptr;
    EXPECT_EQ(kggml_llama_sampler_create(model, &p, &raw), KGGML_STATUS_OK) << kggml_llama_last_error();
    const SamplerPtr sampler(raw);
    kggml_llama_token token = 0;
    EXPECT_EQ(kggml_llama_sampler_sample(raw, ctx, idx, &token), KGGML_STATUS_OK) << kggml_llama_last_error();
    float chosen = 0.0f;
    std::vector<kggml_llama_token> tokens(KGGML_LLAMA_MAX_TOP_LOGPROBS);
    std::vector<float> logprobs(KGGML_LLAMA_MAX_TOP_LOGPROBS);
    int32_t n = 0;
    EXPECT_EQ(kggml_llama_sampler_get_logprobs(raw, 0, &chosen, tokens.data(), logprobs.data(),
                                               KGGML_LLAMA_MAX_TOP_LOGPROBS, &n),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    EXPECT_EQ(n, KGGML_LLAMA_MAX_TOP_LOGPROBS);
    std::map<kggml_llama_token, float> out;
    for (size_t i = 0; i < tokens.size(); ++i) out[tokens[i]] = logprobs[i];
    return out;
}

/// The same tokens with the same log-probabilities, except where near-ties at the end of the list swap places.
void expect_near(const std::map<kggml_llama_token, float> & a, const std::map<kggml_llama_token, float> & b,
                 const std::string & what) {
    constexpr float kTolerance = 1e-3f;
    ASSERT_FALSE(b.empty()) << what;
    float least = 0.0f;
    for (const auto & [token, logprob] : b) least = std::min(least, logprob);
    for (const auto & [token, logprob] : a) {
        const auto found = b.find(token);
        ASSERT_NEAR(logprob, found == b.end() ? least : found->second, kTolerance) << what << ", token " << token;
    }
}

int32_t pos_max(kggml_llama_context * ctx, int32_t seq) {
    int32_t pos = -2;
    EXPECT_EQ(kggml_llama_memory_seq_pos_max(ctx, seq, &pos), KGGML_STATUS_OK) << kggml_llama_last_error();
    return pos;
}

class LlamaDecodeBatchTest : public ::testing::Test {
protected:
    void SetUp() override {
        model_ = load_tiny_model();
        ASSERT_TRUE(model_);
        kggml_llama_model * m = nullptr;
        ASSERT_EQ(kggml_llama_model_load(tiny_mamba_model_path().c_str(), nullptr, &m), KGGML_STATUS_OK)
            << kggml_llama_last_error();
        mamba_.reset(m);
    }

    static kggml_llama_context_params params(uint32_t n_seq_max) {
        kggml_llama_context_params p = small_context_params();
        p.n_seq_max = n_seq_max;
        return p;
    }

    /// The distribution after `tokens` evaluated alone in a one-sequence context.
    static std::map<kggml_llama_token, float> alone(kggml_llama_model * model,
                                                    const std::vector<kggml_llama_token> & tokens) {
        auto ctx = make_context(model, small_context_params());
        EXPECT_EQ(kggml_llama_decode(ctx.get(), tokens.data(), static_cast<int32_t>(tokens.size()), 0, 0, 1),
                  KGGML_STATUS_OK)
            << kggml_llama_last_error();
        return distribution(model, ctx.get(), -1);
    }

    /// Prompts of different lengths evaluated together, then steps of one token each, against the sequences alone.
    static void expect_sequences_are_independent(kggml_llama_model * model, const kggml_llama_context_params & p) {
        auto ctx = make_context(model, p);
        ASSERT_TRUE(ctx);
        std::vector<std::vector<kggml_llama_token>> history;
        std::vector<Entry> batch;
        for (const int32_t n : {5, 1, 7}) {
            history.push_back(letter_prompt(n));
            history.back().back() = kTinyLetterBase + n;
            const auto more = entries_of(history.back(), static_cast<int32_t>(history.size()) - 1);
            batch.insert(batch.end(), more.begin(), more.end());
        }
        for (int32_t step = 0; step < 4; ++step) {
            ASSERT_EQ(decode_batch(ctx.get(), batch), KGGML_STATUS_OK) << kggml_llama_last_error();
            batch.clear();
            for (size_t s = 0; s < history.size(); ++s) {
                const auto seq = static_cast<int32_t>(s);
                expect_near(alone(model, history[s]), distribution(model, ctx.get(), seq),
                            "step " + std::to_string(step) + ", sequence " + std::to_string(s));
                EXPECT_EQ(pos_max(ctx.get(), seq), static_cast<int32_t>(history[s].size()) - 1);
                history[s].push_back(kTinyLetterBase + (step * 3 + seq) % 26);
                batch.push_back({history[s].back(), seq, 1});
            }
        }
    }

    /// A prefix evaluated once in sequence 0 and copied to the others, which then diverge.
    static void expect_copies_continue(kggml_llama_model * model) {
        auto ctx = make_context(model, params(3));
        ASSERT_TRUE(ctx);
        const auto prefix = letter_prompt(20); // more than one n_batch slice
        ASSERT_EQ(decode_batch(ctx.get(), {{kTinyBos, 2, 1}}), KGGML_STATUS_OK) << "replaced by the copy";
        ASSERT_EQ(kggml_llama_decode(ctx.get(), prefix.data(), 20, 0, 0, 1), KGGML_STATUS_OK);
        for (const int32_t to : {1, 2}) {
            ASSERT_EQ(kggml_llama_memory_seq_cp(ctx.get(), 0, to), KGGML_STATUS_OK) << kggml_llama_last_error();
            EXPECT_EQ(pos_max(ctx.get(), to), 19);
        }
        expect_near(alone(model, prefix), distribution(model, ctx.get(), 0), "the logits survive the copies");
        std::vector<Entry> batch;
        for (int32_t s = 0; s < 3; ++s) batch.push_back({kTinyLetterBase + s, s, 1});
        // Removing the source leaves its copies alone.
        ASSERT_EQ(decode_batch(ctx.get(), batch), KGGML_STATUS_OK) << kggml_llama_last_error();
        ASSERT_EQ(kggml_llama_memory_seq_rm(ctx.get(), 0, 0, -1), KGGML_STATUS_OK) << kggml_llama_last_error();
        EXPECT_EQ(pos_max(ctx.get(), 0), -1);
        ASSERT_EQ(decode_batch(ctx.get(), {{kTinySpaceZ, 1, 1}, {kTinySpaceZ, 2, 1}}), KGGML_STATUS_OK);
        for (int32_t s = 1; s < 3; ++s) {
            auto history = prefix;
            history.push_back(kTinyLetterBase + s);
            history.push_back(kTinySpaceZ);
            expect_near(alone(model, history), distribution(model, ctx.get(), s - 1), "copy " + std::to_string(s));
        }
    }

    ModelPtr model_;
    ModelPtr mamba_;
};

} // namespace

TEST_F(LlamaDecodeBatchTest, SequencesAreIndependent) {
    for (kggml_llama_model * model : {model_.get(), mamba_.get()}) {
        expect_sequences_are_independent(model, params(3));
        expect_sequences_are_independent(model, params(5));
        kggml_llama_context_params p = params(3);
        p.n_ubatch = 2; // less than one token per sequence
        p.n_outputs_max = 3;
        expect_sequences_are_independent(model, p);
    }
}

TEST_F(LlamaDecodeBatchTest, CopiedPrefixesContinueWithoutBeingEvaluatedAgain) {
    expect_copies_continue(model_.get());
    expect_copies_continue(mamba_.get());
}

TEST_F(LlamaDecodeBatchTest, OutputsAreNumberedInTokenOrder) {
    auto ctx = make_context(model_.get(), params(2));
    ASSERT_TRUE(ctx);
    // The outputs are tokens 0 and 3: neither adjacent nor at the start of what idx used to address.
    ASSERT_EQ(decode_batch(ctx.get(), {{kTinyBos, 1, 1}, {kTinyBos, 0, 0}, {kTinySpaceZ, 0, 0}, {kTinySpaceZ, 0, 1}}),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    expect_near(alone(model_.get(), {kTinyBos}), distribution(model_.get(), ctx.get(), 0), "output 0");
    const auto last = alone(model_.get(), {kTinyBos, kTinySpaceZ, kTinySpaceZ});
    expect_near(last, distribution(model_.get(), ctx.get(), 1), "output 1");
    expect_near(last, distribution(model_.get(), ctx.get(), -1), "the last output");

    kggml_llama_sampler_params sp{};
    kggml_llama_sampler_default_params(&sp);
    kggml_llama_sampler * raw = nullptr;
    ASSERT_EQ(kggml_llama_sampler_create(model_.get(), &sp, &raw), KGGML_STATUS_OK);
    const SamplerPtr sampler(raw);
    kggml_llama_token token = 0;
    EXPECT_EQ(kggml_llama_sampler_sample(raw, ctx.get(), 2, &token), KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(decode_batch(ctx.get(), {{kTinySpaceZ, 0, 0}}), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_sampler_sample(raw, ctx.get(), -1, &token), KGGML_STATUS_INVALID_ARGUMENT) << "no output";
    // A plain decode numbers its single output again.
    const kggml_llama_token next = kTinySpaceZ;
    ASSERT_EQ(kggml_llama_decode(ctx.get(), &next, 1, 1, 1, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    expect_near(alone(model_.get(), {kTinyBos, kTinySpaceZ}), distribution(model_.get(), ctx.get(), 0), "decode");
}

TEST_F(LlamaDecodeBatchTest, SequencesShareTheContextAndAFullOneChangesNothing) {
    auto ctx = make_context(model_.get(), params(4)); // n_ctx 256, n_batch 16
    ASSERT_TRUE(ctx);
    const auto prompt = letter_prompt(250);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 250, 0, 0, 1), KGGML_STATUS_OK)
        << "one sequence may use more than n_ctx / n_seq_max: " << kggml_llama_last_error();
    ASSERT_EQ(kggml_llama_memory_seq_cp(ctx.get(), 0, 1), KGGML_STATUS_OK) << "copies take no cells";
    std::vector<Entry> batch;
    for (int32_t i = 0; i < 7; ++i) batch.push_back({kTinyLetterBase, i % 2, 1});
    EXPECT_EQ(decode_batch(ctx.get(), batch), KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(pos_max(ctx.get(), 0), 249);
    EXPECT_EQ(pos_max(ctx.get(), 1), 249);
    batch.pop_back();
    EXPECT_EQ(decode_batch(ctx.get(), batch), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(pos_max(ctx.get(), 0), 252);
    EXPECT_EQ(pos_max(ctx.get(), 1), 252);
}

TEST_F(LlamaDecodeBatchTest, ValidatesArguments) {
    kggml_llama_context_params p = params(2);
    p.n_outputs_max = 2;
    auto ctx = make_context(model_.get(), p);
    ASSERT_TRUE(ctx);
    const kggml_llama_token token = kTinyBos;
    const int32_t zero = 0;
    EXPECT_EQ(kggml_llama_decode_batch(nullptr, &token, &zero, &zero, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_decode_batch(ctx.get(), nullptr, &zero, &zero, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_decode_batch(ctx.get(), &token, nullptr, &zero, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_decode_batch(ctx.get(), &token, &zero, nullptr, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_decode_batch(ctx.get(), &token, &zero, &zero, 0), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(decode_batch(ctx.get(), {{kTinyVocab, 0, 0}}), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(decode_batch(ctx.get(), {{kTinyBos, 2, 0}}), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(decode_batch(ctx.get(), {{kTinyBos, -1, 0}}), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(decode_batch(ctx.get(), std::vector<Entry>(17, {kTinyBos, 0, 0})), KGGML_STATUS_INVALID_ARGUMENT)
        << "more than n_batch";
    EXPECT_EQ(decode_batch(ctx.get(), std::vector<Entry>(3, {kTinyBos, 0, 1})), KGGML_STATUS_INVALID_ARGUMENT)
        << "more than n_outputs_max (llama.cpp would abort the process)";
    EXPECT_EQ(pos_max(ctx.get(), 0), -1);

    EXPECT_EQ(kggml_llama_memory_seq_cp(nullptr, 0, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_memory_seq_cp(ctx.get(), 0, 0), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_memory_seq_cp(ctx.get(), 0, 2), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_memory_seq_cp(ctx.get(), -1, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_memory_seq_cp(ctx.get(), 0, 1), KGGML_STATUS_OK) << "an empty sequence";

    p = params(2);
    p.embeddings = 1;
    auto embeddings = make_context(model_.get(), p);
    ASSERT_TRUE(embeddings);
    EXPECT_EQ(decode_batch(embeddings.get(), {{kTinyBos, 0, 1}}), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(LlamaDecodeBatchTest, AbortCancelsAndTheSequencesStayAsBefore) {
    auto ctx = make_context(model_.get(), params(2));
    ASSERT_TRUE(ctx);
    const std::vector<Entry> prompts = {{kTinyBos, 0, 0}, {kTinyBos, 1, 0}, {kTinySpaceZ, 0, 1}, {kTinySpaceZ, 1, 1}};
    ASSERT_EQ(decode_batch(ctx.get(), prompts), KGGML_STATUS_OK) << kggml_llama_last_error();
    kggml_llama_request_abort(ctx.get());
    EXPECT_EQ(decode_batch(ctx.get(), prompts), KGGML_STATUS_CANCELLED);
    kggml_llama_clear_abort(ctx.get());
#if defined(KGGML_LLAMA_TEST_HOOKS)
    ASSERT_EQ(kggml_llama_test_abort_after_polls(ctx.get(), 2), KGGML_STATUS_OK); // mid-decode
    EXPECT_EQ(decode_batch(ctx.get(), prompts), KGGML_STATUS_CANCELLED);
    ASSERT_EQ(kggml_llama_test_abort_after_polls(ctx.get(), -1), KGGML_STATUS_OK);
    kggml_llama_clear_abort(ctx.get());
#endif
    EXPECT_EQ(pos_max(ctx.get(), 0), 1);
    EXPECT_EQ(pos_max(ctx.get(), 1), 1);
    ASSERT_EQ(decode_batch(ctx.get(), {{kTinyLetterBase, 1, 1}}), KGGML_STATUS_OK) << kggml_llama_last_error();
    expect_near(alone(model_.get(), {kTinyBos, kTinySpaceZ, kTinyLetterBase}), distribution(model_.get(), ctx.get(), 0),
                "after the aborts");
}
