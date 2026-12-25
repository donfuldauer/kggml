// Models with absolute position embeddings (#559): a position past their table is an error of the call, where ggml used
// to abort the process. BERT stands for the embedders, GPT-2 for the generation contexts.
#include "fixtures.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

using Tokens = std::vector<kggml_llama_token>;

ModelPtr load(const std::string & path) {
    kggml_llama_model * m = nullptr;
    EXPECT_EQ(kggml_llama_model_load(path.c_str(), nullptr, &m), KGGML_STATUS_OK) << kggml_llama_last_error();
    return ModelPtr(m);
}

int32_t position_limit(const kggml_llama_model * model) {
    kggml_llama_model_info info{};
    EXPECT_EQ(kggml_llama_model_get_info(model, &info), KGGML_STATUS_OK);
    return info.n_pos_max;
}

/// Mean pooling over 256 tokens, four times the positions of the tiny BERT.
kggml_llama_context_params embedding_params(uint32_t n_seq_max) {
    kggml_llama_context_params p = small_context_params();
    p.n_ctx = p.n_batch = 256;
    p.embeddings = 1;
    p.pooling = KGGML_LLAMA_POOLING_MEAN;
    p.n_seq_max = n_seq_max;
    return p;
}

kggml_status decode(kggml_llama_context * ctx, const Tokens & tokens, int32_t pos0, int32_t logits_last = 1) {
    return kggml_llama_decode(ctx, tokens.data(), static_cast<int32_t>(tokens.size()), pos0, 0, logits_last);
}

int32_t pos_max(kggml_llama_context * ctx, int32_t seq_id = 0) {
    int32_t pos = -2;
    EXPECT_EQ(kggml_llama_memory_seq_pos_max(ctx, seq_id, &pos), KGGML_STATUS_OK);
    return pos;
}

/// The last call failed because of the position table, and its message names the limit.
void expect_position_error(kggml_status status) {
    EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("embeddings for 64 positions"), std::string::npos)
        << kggml_llama_last_error();
}

class LlamaGpt2PositionsTest : public ::testing::Test {
protected:
    void SetUp() override {
        model_ = load(tiny_gpt2_model_path());
        ASSERT_TRUE(model_);
    }
    ModelPtr model_;
};

} // namespace

TEST(LlamaPositions, TheModelInfoNamesTheLimit) {
    EXPECT_EQ(position_limit(load(tiny_bert_reranker_path()).get()), kTinyRerankCtxTrain);
    EXPECT_EQ(position_limit(load(tiny_gpt2_model_path()).get()), kTinyGpt2CtxTrain);
    for (const auto & path : {tiny_model_path(), tiny_qwen3_reranker_path(), tiny_jina_embedder_path(),
                              tiny_mamba_model_path()}) {
        EXPECT_EQ(position_limit(load(path).get()), 0) << path;
    }
}

TEST(LlamaPositions, BertEmbedsUpToItsLastPositionAndRejectsLongerTexts) {
    const auto model = load(tiny_bert_reranker_path());
    ASSERT_TRUE(model);
    const auto ctx = make_context(model.get(), embedding_params(1));
    ASSERT_TRUE(ctx);
    for (const int32_t n : {kTinyRerankCtxTrain + 1, 100, 256}) {
        expect_position_error(decode(ctx.get(), letter_prompt(n), 0));
        EXPECT_EQ(pos_max(ctx.get()), -1) << "nothing was evaluated";
    }
    expect_position_error(decode(ctx.get(), letter_prompt(1), kTinyRerankCtxTrain));
    EXPECT_EQ(decode(ctx.get(), letter_prompt(kTinyRerankCtxTrain), 0), KGGML_STATUS_OK) << kggml_llama_last_error();
}

TEST(LlamaPositions, ABatchMayHoldMoreTokensThanPositionsButNoSequenceMay) {
    const auto model = load(tiny_bert_reranker_path());
    ASSERT_TRUE(model);
    const auto ctx = make_context(model.get(), embedding_params(4));
    ASSERT_TRUE(ctx);
    const Tokens tokens = letter_prompt(3 * kTinyRerankCtxTrain);
    const auto embed = [&](const std::vector<int32_t> & lengths) {
        return kggml_llama_embed_batch(ctx.get(), tokens.data(), static_cast<int32_t>(tokens.size()), lengths.data(),
                                       static_cast<int32_t>(lengths.size()));
    };
    expect_position_error(embed({kTinyRerankCtxTrain - 1, kTinyRerankCtxTrain + 1, kTinyRerankCtxTrain}));
    EXPECT_NE(std::string(kggml_llama_last_error()).find("sequence 1"), std::string::npos) << kggml_llama_last_error();
    EXPECT_EQ(embed({kTinyRerankCtxTrain, kTinyRerankCtxTrain, kTinyRerankCtxTrain}), KGGML_STATUS_OK)
        << kggml_llama_last_error();
}

TEST(LlamaPositions, RopeModelsMayExceedTheirTrainingContext) {
    const auto model = load_tiny_model();
    ASSERT_TRUE(model);
    kggml_llama_context_params p = small_context_params();
    p.n_ctx = 2 * kTinyCtxTrain;
    p.n_batch = 256;
    const auto ctx = make_context(model.get(), p);
    ASSERT_TRUE(ctx);
    EXPECT_EQ(decode(ctx.get(), letter_prompt(kTinyCtxTrain + 10), 0), KGGML_STATUS_OK) << kggml_llama_last_error();
}

TEST_F(LlamaGpt2PositionsTest, DecodeStopsAtTheLastPositionAndKeepsTheSequence) {
    const auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    expect_position_error(decode(ctx.get(), letter_prompt(kTinyGpt2CtxTrain + 1), 0));
    ASSERT_EQ(decode(ctx.get(), letter_prompt(kTinyGpt2CtxTrain), 0), KGGML_STATUS_OK) << kggml_llama_last_error();
    const auto logits = last_logits(ctx.get());
    expect_position_error(decode(ctx.get(), {kTinyLetterBase}, kTinyGpt2CtxTrain));
    EXPECT_EQ(pos_max(ctx.get()), kTinyGpt2CtxTrain - 1);
    EXPECT_EQ(last_logits(ctx.get()), logits) << "a rejected call changes nothing";
}

TEST_F(LlamaGpt2PositionsTest, AShiftMakesRoomBelowTheLimit) {
    const auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    ASSERT_EQ(decode(ctx.get(), letter_prompt(kTinyGpt2CtxTrain), 0), KGGML_STATUS_OK) << kggml_llama_last_error();
    ASSERT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 0, 1, 20), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(decode(ctx.get(), letter_prompt(20), kTinyGpt2CtxTrain - 20), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    EXPECT_EQ(pos_max(ctx.get()), kTinyGpt2CtxTrain - 1);
}

TEST_F(LlamaGpt2PositionsTest, DecodeBatchChecksEverySequenceOnItsOwn) {
    kggml_llama_context_params p = small_context_params();
    p.n_batch = 128;
    p.n_seq_max = 2;
    const auto ctx = make_context(model_.get(), p);
    ASSERT_TRUE(ctx);
    const auto decode_batch = [&](int32_t first, int32_t second) {
        const auto n = static_cast<size_t>(first) + static_cast<size_t>(second);
        std::vector<int32_t> seq_ids(n, 1);
        std::fill_n(seq_ids.begin(), first, 0);
        std::vector<int32_t> outputs(n, 0);
        outputs.back() = 1;
        const Tokens tokens(n, kTinyLetterBase);
        return kggml_llama_decode_batch(ctx.get(), tokens.data(), seq_ids.data(), outputs.data(),
                                        static_cast<int32_t>(n));
    };
    expect_position_error(decode_batch(10, kTinyGpt2CtxTrain + 1));
    EXPECT_NE(std::string(kggml_llama_last_error()).find("sequence 1"), std::string::npos) << kggml_llama_last_error();
    EXPECT_EQ(pos_max(ctx.get(), 0), -1);
    ASSERT_EQ(decode_batch(50, kTinyGpt2CtxTrain), KGGML_STATUS_OK) << kggml_llama_last_error();
    expect_position_error(decode_batch(1, 1));
    EXPECT_EQ(pos_max(ctx.get(), 0), 49);
    EXPECT_EQ(decode_batch(14, 0), KGGML_STATUS_OK) << "sequence 0 still has 14 positions";
}

TEST_F(LlamaGpt2PositionsTest, ScoreRejectsMoreTokensThanPositions) {
    const auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const auto score = [&](int32_t n) {
        const Tokens tokens = letter_prompt(n);
        std::vector<float> logprobs(static_cast<size_t>(n));
        return kggml_llama_score(ctx.get(), tokens.data(), n, 0, 1, 0, nullptr, 0, logprobs.data(), nullptr, nullptr,
                                 nullptr);
    };
    expect_position_error(score(kTinyGpt2CtxTrain + 1));
    EXPECT_EQ(score(kTinyGpt2CtxTrain), KGGML_STATUS_OK) << kggml_llama_last_error();
}

TEST_F(LlamaGpt2PositionsTest, SpeculationEndsWithTheTargetsPositionsAndSurvivesTheDrafts) {
    // Target and draft as (limited, limited) and (unlimited, limited): neither may pass position 63.
    const auto rope = load_tiny_model();
    ASSERT_TRUE(rope);
    for (kggml_llama_model * target_model : {model_.get(), rope.get()}) {
        const bool limited = target_model == model_.get();
        const auto target = make_context(target_model, small_context_params());
        const auto draft = make_context(model_.get(), small_context_params());
        const kggml_llama_speculative_params params{4, 0.0f};
        kggml_llama_speculative * raw = nullptr;
        ASSERT_EQ(kggml_llama_speculative_create(target.get(), draft.get(), &params, &raw), KGGML_STATUS_OK)
            << kggml_llama_last_error();
        const std::unique_ptr<kggml_llama_speculative, decltype(&kggml_llama_speculative_free)> spec(
            raw, &kggml_llama_speculative_free);
        kggml_llama_sampler_params sp{};
        ASSERT_EQ(kggml_llama_sampler_default_params(&sp), KGGML_STATUS_OK);
        sp.temperature = 0.0f;
        kggml_llama_sampler * raw_sampler = nullptr;
        ASSERT_EQ(kggml_llama_sampler_create(target_model, &sp, &raw_sampler), KGGML_STATUS_OK);
        const SamplerPtr sampler(raw_sampler);

        const Tokens prompt = letter_prompt(40);
        ASSERT_EQ(decode(target.get(), prompt, 0), KGGML_STATUS_OK) << kggml_llama_last_error();
        ASSERT_EQ(kggml_llama_speculative_sync(spec.get(), prompt.data(), 40), KGGML_STATUS_OK);
        int32_t n_past = 40;
        int32_t total_drafted = 0;
        kggml_llama_token pending = kTinyLetterBase;
        kggml_status s = KGGML_STATUS_OK;
        while (n_past < 100) {
            kggml_llama_token out[5] = {};
            int32_t count = 0;
            int32_t drafted = 0;
            s = kggml_llama_speculative_step(spec.get(), sampler.get(), pending, n_past, 5, out, 5, &count, &drafted);
            if (s != KGGML_STATUS_OK) break;
            ASSERT_GT(count, 0);
            total_drafted += drafted;
            n_past += count;
            pending = out[count - 1];
        }
        EXPECT_GT(total_drafted, 0);
        if (limited) {
            EXPECT_EQ(s, KGGML_STATUS_BUFFER_TOO_SMALL) << "as in a full context";
            EXPECT_EQ(n_past, kTinyGpt2CtxTrain);
        } else {
            EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_last_error();
            EXPECT_GE(n_past, 100);
        }
    }
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST_F(LlamaGpt2PositionsTest, TheWarmUpStaysWithinThePositions) {
    kggml_llama_test_warmup_mode(1);
    const auto ctx = make_context(model_.get(), small_context_params());
    kggml_llama_test_warmup_mode(0);
    ASSERT_TRUE(ctx);
    EXPECT_EQ(decode(ctx.get(), letter_prompt(kTinyGpt2CtxTrain), 0), KGGML_STATUS_OK) << kggml_llama_last_error();
}
#endif
