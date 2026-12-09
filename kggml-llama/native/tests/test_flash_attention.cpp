// Flash attention on/off agreement on the CPU for a Qwen2-architecture model (#311).
//
// The tiny Qwen2 model (tiny_model.hpp) has Qwen2.5-0.5B's attention shape: 64-wide heads, grouped-query attention
// and a large K bias. Two contexts on it, one with flash attention off and one with it on, are fed the same tokens
// (teacher forcing: every step appends the flash-attention-off argmax to both), and their logits must agree within a
// tolerance at every step. The cases cover each ggml CPU flash attention kernel: the tiled kernel (a prompt micro-batch
// of >= 64 queries), the one-row kernel (single-token decode) and the split-KV kernel (single-token decode over >= 512
// cached cells).
//
// The two paths are not bit-identical: without flash attention ggml rounds the softmax probabilities to F16 before
// the product with the F16 V cache, while the flash attention kernels accumulate in F32. So a real model can greedily
// pick a different token at a near-tie (the S22+ report of #311 was such a flip, reproduced bit-exact with qemu on
// both the armv8.6 and armv8.0 ggml CPU builds); what this test rules out is a kernel computing something else.
#include "fixtures.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

/// Largest |logit difference| allowed, relative to the logits' range. The paths differ by F16 rounding only, far below
/// this; a wrong mask, scale, GQA mapping or accumulation moves logits by a large fraction of their range.
constexpr float kRelativeTolerance = 2e-3f;

struct FlashCase {
    const char * name;
    int32_t prompt_tokens;
    int32_t decode_steps;
    int32_t n_threads;
};

ModelPtr load_qwen2_model() {
    kggml_llama_model * m = nullptr;
    const kggml_status s = kggml_llama_model_load(tiny_qwen2_model_path().c_str(), nullptr, &m);
    EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_last_error();
    return ModelPtr(m);
}

ContextPtr qwen2_context(kggml_llama_model * model, int32_t flash_attn, int32_t n_threads) {
    kggml_llama_context_params p{};
    EXPECT_EQ(kggml_llama_context_default_params(&p), KGGML_STATUS_OK);
    p.n_ctx = 1024;
    p.n_batch = 512;
    p.n_threads = n_threads;
    p.flash_attn = flash_attn;
    return make_context(model, p);
}

/// Deterministic prompt over the whole vocabulary (bytes and letters), so attention sees varied keys.
std::vector<kggml_llama_token> varied_prompt(int32_t n) {
    std::vector<kggml_llama_token> t{kTinyBos};
    for (int32_t i = 1; i < n; ++i) t.push_back(kTinyByteBase + (i * 37 + i / 5) % (kTinyVocab - kTinyByteBase));
    return t;
}

int32_t argmax(const std::vector<float> & v) {
    return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

/// Gap between the largest and the second-largest logit.
float top2_margin(const std::vector<float> & v) {
    std::vector<float> s = v;
    std::partial_sort(s.begin(), s.begin() + 2, s.end(), [](float a, float b) { return a > b; });
    return s[0] - s[1];
}

class LlamaFlashAttentionTest : public ::testing::TestWithParam<FlashCase> {
protected:
    void SetUp() override {
        model_ = load_qwen2_model();
        ASSERT_TRUE(model_);
    }
    ModelPtr model_;
};

} // namespace

TEST_P(LlamaFlashAttentionTest, FlashAttentionOnMatchesOffOnTheCpu) {
    const FlashCase & c = GetParam();
    auto off = qwen2_context(model_.get(), 0, c.n_threads);
    auto on = qwen2_context(model_.get(), 1, c.n_threads);
    ASSERT_TRUE(off);
    ASSERT_TRUE(on);

    const auto prompt = varied_prompt(c.prompt_tokens);
    ASSERT_EQ(kggml_llama_decode(off.get(), prompt.data(), c.prompt_tokens, 0, 0, 1), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    ASSERT_EQ(kggml_llama_decode(on.get(), prompt.data(), c.prompt_tokens, 0, 0, 1), KGGML_STATUS_OK)
        << kggml_llama_last_error();

    float largest_diff = 0.0f;
    for (int32_t step = 0; step <= c.decode_steps; ++step) {
        const auto ref = last_logits(off.get());
        const auto got = last_logits(on.get());
        ASSERT_EQ(ref.size(), static_cast<size_t>(kTinyVocab));
        ASSERT_EQ(got.size(), ref.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            ASSERT_TRUE(std::isfinite(ref[i])) << "flash attention off, step " << step << " token " << i;
        }

        const auto [lo, hi] = std::minmax_element(ref.begin(), ref.end());
        const float range = *hi - *lo;
        ASSERT_GT(range, 1.0f) << "degenerate logits at step " << step;
        const float tolerance = kRelativeTolerance * range;
        float max_diff = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            ASSERT_TRUE(std::isfinite(got[i])) << "step " << step << " token " << i;
            max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
        }
        largest_diff = std::max(largest_diff, max_diff);
        EXPECT_LE(max_diff, tolerance) << "step " << step << ": logit range " << range;
        // Greedy decoding agrees wherever the reference is not a near-tie.
        if (top2_margin(ref) > 2.0f * tolerance) {
            EXPECT_EQ(argmax(got), argmax(ref)) << "step " << step;
        }

        if (step == c.decode_steps) break;
        const kggml_llama_token next = argmax(ref);
        const int32_t pos = c.prompt_tokens + step;
        ASSERT_EQ(kggml_llama_decode(off.get(), &next, 1, pos, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
        ASSERT_EQ(kggml_llama_decode(on.get(), &next, 1, pos, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    }
    // The two contexts ran different kernels (identical logits would mean flash attention was not used).
    EXPECT_GT(largest_diff, 0.0f) << "flash attention on and off produced bit-identical logits";
}

INSTANTIATE_TEST_SUITE_P(
    CpuKernels, LlamaFlashAttentionTest,
    ::testing::Values(
        // Prompt below the 64-query tile: one-row kernel throughout.
        FlashCase{"ShortPromptOneRowKernel", 24, 12, 2},
        // 96-token prompt micro-batch: tiled kernel, then one-row decode.
        FlashCase{"TiledPromptKernel", 96, 12, 4},
        // 600 cached cells (512 + 88 in two micro-batches): single-token decode takes the split-KV kernel.
        FlashCase{"SplitKvDecodeKernel", 600, 8, 4},
        // Single thread: no chunking across threads.
        FlashCase{"SingleThread", 96, 4, 1}),
    [](const ::testing::TestParamInfo<FlashCase> & param_info) { return std::string(param_info.param.name); });
