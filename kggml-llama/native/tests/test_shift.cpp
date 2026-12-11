// Context shifting (#290): kggml_llama_context_can_shift() and kggml_llama_memory_seq_shift().
#include "fixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

class LlamaShiftTest : public ::testing::Test {
protected:
    void SetUp() override {
        model_ = load_tiny_model();
        ASSERT_TRUE(model_);
        params_ = small_context_params();
        params_.n_ctx = 64;
        // Flash attention off: the F16 K cache is rotated in place, the reference is evaluated fresh.
        params_.flash_attn = 0;
    }

    static int32_t pos_max(kggml_llama_context * ctx) {
        int32_t pos = -2;
        EXPECT_EQ(kggml_llama_memory_seq_pos_max(ctx, 0, &pos), KGGML_STATUS_OK);
        return pos;
    }

    ModelPtr model_;
    kggml_llama_context_params params_{};
};

} // namespace

TEST_F(LlamaShiftTest, TinyLlamaModelCanShift) {
    auto ctx = make_context(model_.get(), params_);
    ASSERT_TRUE(ctx);
    int32_t can_shift = -1;
    ASSERT_EQ(kggml_llama_context_can_shift(ctx.get(), &can_shift), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(can_shift, 1);
    EXPECT_EQ(kggml_llama_context_can_shift(ctx.get(), nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_context_can_shift(nullptr, &can_shift), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(LlamaShiftTest, ShiftFreesPositionsAndDecodingContinues) {
    auto ctx = make_context(model_.get(), params_);
    ASSERT_TRUE(ctx);
    const auto tokens = letter_prompt(60);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), tokens.data(), 60, 0, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    ASSERT_EQ(pos_max(ctx.get()), 59);

    ASSERT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 0, 1, 30), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(pos_max(ctx.get()), 29);
    const float * logits = nullptr;
    int32_t n_vocab = 0;
    EXPECT_EQ(kggml_llama_get_logits(ctx.get(), &logits, &n_vocab), KGGML_STATUS_INVALID_ARGUMENT)
        << "a shift invalidates the logits";

    // The cache accepts tokens up to the full context again: 34 more positions (30 .. 63).
    const auto more = letter_prompt(35);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), more.data() + 1, 34, 30, 0, 1), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    EXPECT_EQ(pos_max(ctx.get()), 63);
    for (float v : last_logits(ctx.get())) ASSERT_TRUE(std::isfinite(v));
}

TEST_F(LlamaShiftTest, ShiftedCacheMatchesAFreshEvaluationOfTheCompactedTokens) {
    auto shifted = make_context(model_.get(), params_);
    auto fresh = make_context(model_.get(), params_);
    ASSERT_TRUE(shifted);
    ASSERT_TRUE(fresh);
    const auto tokens = letter_prompt(60);
    ASSERT_EQ(kggml_llama_decode(shifted.get(), tokens.data(), 60, 0, 0, 0), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_memory_seq_shift(shifted.get(), 0, 1, 30), KGGML_STATUS_OK) << kggml_llama_last_error();
    const kggml_llama_token next = kTinyLetterBase + 3;
    ASSERT_EQ(kggml_llama_decode(shifted.get(), &next, 1, 30, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();

    // The same history without positions 1 .. 30, evaluated from scratch.
    std::vector<kggml_llama_token> compacted{tokens[0]};
    compacted.insert(compacted.end(), tokens.begin() + 31, tokens.end());
    compacted.push_back(next);
    ASSERT_EQ(compacted.size(), 31U);
    ASSERT_EQ(kggml_llama_decode(fresh.get(), compacted.data(), 31, 0, 0, 1), KGGML_STATUS_OK);

    const auto a = last_logits(shifted.get());
    const auto b = last_logits(fresh.get());
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i])) << i; // a NaN would pass the max-difference check
    }
    // The rotated keys are rounded to F16 once more than freshly computed ones: close, not bit-identical.
    constexpr float kTolerance = 2e-2f;
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
    EXPECT_LT(worst, kTolerance);
}

TEST_F(LlamaShiftTest, ScoringOrLoadingAWholeStateAppliesThePendingShift) {
    auto ctx = make_context(model_.get(), params_);
    ASSERT_TRUE(ctx);
    const auto tokens = letter_prompt(40);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), tokens.data(), 40, 0, 0, 1), KGGML_STATUS_OK);
    size_t size = 0;
    ASSERT_EQ(kggml_llama_state_size(ctx.get(), -1, &size), KGGML_STATUS_OK);
    std::vector<uint8_t> state(size);
    size_t written = 0;
    ASSERT_EQ(kggml_llama_state_save(ctx.get(), -1, state.data(), state.size(), &written), KGGML_STATUS_OK);
    state.resize(written);

    // A score decodes the sequence again: nothing is left pending afterwards, so a save works (#387).
    ASSERT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 0, 1, 10), KGGML_STATUS_OK) << kggml_llama_last_error();
    std::vector<float> logprobs(8);
    ASSERT_EQ(kggml_llama_score(ctx.get(), tokens.data(), 8, 0, 1, 0, nullptr, 0, logprobs.data(), nullptr, nullptr,
                                nullptr),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    std::vector<uint8_t> after(size);
    EXPECT_EQ(kggml_llama_state_save(ctx.get(), -1, after.data(), after.size(), &written), KGGML_STATUS_OK)
        << kggml_llama_last_error();

    // So does loading a whole-context state, which replaces every cell.
    ASSERT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 0, 1, 2), KGGML_STATUS_OK) << kggml_llama_last_error();
    ASSERT_EQ(kggml_llama_state_load(ctx.get(), -1, state.data(), state.size()), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    EXPECT_EQ(kggml_llama_state_save(ctx.get(), -1, after.data(), after.size(), &written), KGGML_STATUS_OK)
        << kggml_llama_last_error();
}

TEST_F(LlamaShiftTest, InvalidArgumentsLeaveTheCacheUnchanged) {
    auto ctx = make_context(model_.get(), params_);
    ASSERT_TRUE(ctx);
    const auto tokens = letter_prompt(20);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), tokens.data(), 20, 0, 0, 1), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 0, -1, 5), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 0, 1, 0), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 0, 10, 11), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 1, 1, 5), KGGML_STATUS_INVALID_ARGUMENT) << "bad seq_id";
    EXPECT_EQ(kggml_llama_memory_seq_shift(ctx.get(), -1, 1, 5), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_memory_seq_shift(nullptr, 0, 1, 5), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(pos_max(ctx.get()), 19);
    EXPECT_EQ(last_logits(ctx.get()).size(), static_cast<size_t>(kTinyVocab)) << "a rejected shift keeps the logits";

    // The largest valid shift: everything after n_keep.
    ASSERT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 0, 10, 10), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(pos_max(ctx.get()), 9);
}

TEST_F(LlamaShiftTest, SaveAfterShiftRestoresIntoANewContext) {
    auto ctx = make_context(model_.get(), params_);
    ASSERT_TRUE(ctx);
    const auto tokens = letter_prompt(60);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), tokens.data(), 60, 0, 0, 1), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 0, 4, 20), KGGML_STATUS_OK);
    // The K rotation is pending until the next decode: saving now would store keys rotated for the old positions.
    size_t pending_written = 0;
    std::vector<uint8_t> early(1 << 20);
    EXPECT_EQ(kggml_llama_state_save(ctx.get(), 0, early.data(), early.size(), &pending_written),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("context shift is pending"), std::string::npos);
    const kggml_llama_token next = kTinyLetterBase;
    ASSERT_EQ(kggml_llama_decode(ctx.get(), &next, 1, 40, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();

    size_t size = 0;
    ASSERT_EQ(kggml_llama_state_size(ctx.get(), 0, &size), KGGML_STATUS_OK) << kggml_llama_last_error();
    std::vector<uint8_t> state(size);
    size_t written = 0;
    ASSERT_EQ(kggml_llama_state_save(ctx.get(), 0, state.data(), state.size(), &written), KGGML_STATUS_OK);

    auto restored = make_context(model_.get(), params_);
    ASSERT_TRUE(restored);
    ASSERT_EQ(kggml_llama_state_load(restored.get(), 0, state.data(), written), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    EXPECT_EQ(pos_max(restored.get()), 40);
    const kggml_llama_token after = kTinyLetterBase + 1;
    EXPECT_EQ(kggml_llama_decode(restored.get(), &after, 1, 41, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST_F(LlamaShiftTest, ContextThatCannotShiftRefusesWithoutAborting) {
    auto ctx = make_context(model_.get(), params_);
    ASSERT_TRUE(ctx);
    ASSERT_EQ(kggml_llama_test_force_no_shift(ctx.get()), KGGML_STATUS_OK);
    int32_t can_shift = -1;
    ASSERT_EQ(kggml_llama_context_can_shift(ctx.get(), &can_shift), KGGML_STATUS_OK);
    EXPECT_EQ(can_shift, 0);
    const auto tokens = letter_prompt(30);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), tokens.data(), 30, 0, 0, 1), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 0, 1, 10), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("does not support context shifting"), std::string::npos);
    EXPECT_EQ(pos_max(ctx.get()), 29);
    // The cache is untouched, so decoding continues where it was.
    const kggml_llama_token next = kTinyLetterBase;
    EXPECT_EQ(kggml_llama_decode(ctx.get(), &next, 1, 30, 0, 1), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_test_force_no_shift(nullptr), KGGML_STATUS_INVALID_ARGUMENT);
}
#endif
