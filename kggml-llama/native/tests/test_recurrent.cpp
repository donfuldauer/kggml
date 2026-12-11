// Recurrent memories (#388): the tiny Mamba model loads and decodes, cannot shift, and refuses to remove the end of a
// sequence with KGGML_STATUS_INVALID_ARGUMENT and an untouched cache, the status LlamaEngine answers by clearing the
// session and evaluating the whole prompt.
#include "fixtures.hpp"

#include <algorithm>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

class LlamaRecurrentTest : public ::testing::Test {
protected:
    void SetUp() override {
        kggml_llama_model * m = nullptr;
        ASSERT_EQ(kggml_llama_model_load(tiny_mamba_model_path().c_str(), nullptr, &m), KGGML_STATUS_OK)
            << kggml_llama_last_error();
        model_ = ModelPtr(m);
    }

    static int32_t pos_max(kggml_llama_context * ctx) {
        int32_t pos = -2;
        EXPECT_EQ(kggml_llama_memory_seq_pos_max(ctx, 0, &pos), KGGML_STATUS_OK);
        return pos;
    }

    static int32_t argmax(const std::vector<float> & v) {
        return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
    }

    ModelPtr model_;
};

} // namespace

TEST_F(LlamaRecurrentTest, CannotShift) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    int32_t can_shift = -1;
    ASSERT_EQ(kggml_llama_context_can_shift(ctx.get(), &can_shift), KGGML_STATUS_OK);
    EXPECT_EQ(can_shift, 0);
}

TEST_F(LlamaRecurrentTest, RefusesToRemoveTheEndOfASequenceAndKeepsItsState) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const auto tokens = letter_prompt(12);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), tokens.data(), 12, 0, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    const int32_t next = argmax(last_logits(ctx.get()));

    EXPECT_EQ(kggml_llama_memory_seq_rm(ctx.get(), 0, 6, -1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("partial sequence removal is not supported"),
              std::string::npos);
    EXPECT_EQ(pos_max(ctx.get()), 11) << "a refused removal leaves the sequence as it was";
    // Removing nothing past the end, or the whole sequence, is allowed.
    EXPECT_EQ(kggml_llama_memory_seq_rm(ctx.get(), 0, 12, -1), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(pos_max(ctx.get()), 11);

    // Clearing and evaluating the prompt again (what LlamaEngine falls back to) predicts the same next token.
    ASSERT_EQ(kggml_llama_memory_clear(ctx.get()), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max(ctx.get()), -1);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), tokens.data(), 12, 0, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(argmax(last_logits(ctx.get())), next);
    EXPECT_EQ(kggml_llama_memory_seq_rm(ctx.get(), 0, 0, -1), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(pos_max(ctx.get()), -1);
}
