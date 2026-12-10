// Quantized KV cache types (kggml_llama_context_params.type_k / type_v, #295): validation before llama.cpp, every
// supported type pair on the head-32 tiny model, greedy agreement with F16 and state compatibility.
#include "fixtures.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

constexpr std::array<int32_t, 3> kTypes = {KGGML_LLAMA_KV_CACHE_F16, KGGML_LLAMA_KV_CACHE_Q8_0,
                                           KGGML_LLAMA_KV_CACHE_Q4_0};

ModelPtr load_head32_model() {
    kggml_llama_model * m = nullptr;
    const kggml_status s = kggml_llama_model_load(tiny_head32_model_path().c_str(), nullptr, &m);
    EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_last_error();
    return ModelPtr(m);
}

kggml_llama_context_params kv_params(int32_t type_k, int32_t type_v, int32_t flash_attn) {
    kggml_llama_context_params p = small_context_params();
    p.type_k = type_k;
    p.type_v = type_v;
    p.flash_attn = flash_attn;
    return p;
}

int32_t argmax(const std::vector<float> & v) {
    return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

/// Greedy continuation of a fixed prompt: `steps` argmax tokens, each decoded back into the context.
std::vector<int32_t> greedy(kggml_llama_context * ctx, int32_t steps) {
    const auto prompt = letter_prompt(10);
    EXPECT_EQ(kggml_llama_decode(ctx, prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    std::vector<int32_t> out;
    int32_t pos = static_cast<int32_t>(prompt.size());
    for (int32_t i = 0; i < steps; ++i) {
        const int32_t token = argmax(last_logits(ctx));
        out.push_back(token);
        EXPECT_EQ(kggml_llama_decode(ctx, &token, 1, pos++, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    }
    return out;
}

std::string error_of(kggml_llama_model * model, const kggml_llama_context_params & p) {
    kggml_llama_context * c = nullptr;
    const kggml_status s = kggml_llama_context_create(model, &p, &c);
    EXPECT_EQ(s, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(c, nullptr);
    kggml_llama_context_free(c);
    return kggml_llama_last_error();
}

class LlamaKvCacheTest : public ::testing::Test {
protected:
    void SetUp() override {
#if defined(KGGML_LLAMA_TEST_HOOKS)
        baseline_ = kggml_llama_test_live_objects();
#endif
        head32_ = load_head32_model();
        ASSERT_TRUE(head32_);
    }
    void TearDown() override {
        head32_.reset();
#if defined(KGGML_LLAMA_TEST_HOOKS)
        EXPECT_EQ(kggml_llama_test_live_objects(), baseline_) << "every model / context was freed";
#endif
    }
    ModelPtr head32_;
#if defined(KGGML_LLAMA_TEST_HOOKS)
    int64_t baseline_ = 0;
#endif
};

} // namespace

TEST_F(LlamaKvCacheTest, DefaultsAreF16) {
    kggml_llama_context_params p{};
    ASSERT_EQ(kggml_llama_context_default_params(&p), KGGML_STATUS_OK);
    EXPECT_EQ(p.type_k, 1);
    EXPECT_EQ(p.type_v, 1);
    EXPECT_EQ(KGGML_LLAMA_KV_CACHE_Q8_0, 8);
    EXPECT_EQ(KGGML_LLAMA_KV_CACHE_Q4_0, 2);
}

TEST_F(LlamaKvCacheTest, EveryTypePairCreatesDecodesAndSaves) {
    for (const int32_t flash_attn : {-1, 1}) {
        for (const int32_t type_k : kTypes) {
            for (const int32_t type_v : kTypes) {
                SCOPED_TRACE("flash_attn " + std::to_string(flash_attn) + ", type_k " + std::to_string(type_k) +
                             ", type_v " + std::to_string(type_v));
                auto ctx = make_context(head32_.get(), kv_params(type_k, type_v, flash_attn));
                ASSERT_TRUE(ctx);
                const auto first = greedy(ctx.get(), 4);
                ASSERT_EQ(kggml_llama_memory_clear(ctx.get()), KGGML_STATUS_OK);
                EXPECT_EQ(greedy(ctx.get(), 4), first) << "deterministic";
                size_t size = 0;
                ASSERT_EQ(kggml_llama_state_size(ctx.get(), 0, &size), KGGML_STATUS_OK);
                std::vector<uint8_t> state(size);
                size_t written = 0;
                EXPECT_EQ(kggml_llama_state_save(ctx.get(), 0, state.data(), state.size(), &written), KGGML_STATUS_OK)
                    << kggml_llama_last_error();
            }
        }
    }
}

TEST_F(LlamaKvCacheTest, Q8CacheGeneratesTheSameGreedyTokensAsF16) {
    auto f16 = make_context(head32_.get(), kv_params(1, 1, 1));
    auto q8 = make_context(head32_.get(), kv_params(8, 8, 1));
    ASSERT_TRUE(f16);
    ASSERT_TRUE(q8);
    EXPECT_EQ(greedy(q8.get(), 8), greedy(f16.get(), 8));
}

TEST_F(LlamaKvCacheTest, InvalidTypesAreRejectedBeforeLlamaCpp) {
    for (const int32_t bad : {3, 0, -1}) {
        SCOPED_TRACE(bad);
        EXPECT_NE(error_of(head32_.get(), kv_params(bad, 1, -1)).find("unknown KV cache type"), std::string::npos);
        EXPECT_NE(error_of(head32_.get(), kv_params(1, bad, -1)).find("unknown KV cache type"), std::string::npos);
    }
    for (const int32_t type_v : {KGGML_LLAMA_KV_CACHE_Q8_0, KGGML_LLAMA_KV_CACHE_Q4_0}) {
        EXPECT_NE(error_of(head32_.get(), kv_params(1, type_v, 0)).find("needs flash attention"), std::string::npos);
    }
    // A quantized key alone works without flash attention.
    auto ctx = make_context(head32_.get(), kv_params(KGGML_LLAMA_KV_CACHE_Q8_0, 1, 0));
    ASSERT_TRUE(ctx);
    EXPECT_EQ(greedy(ctx.get(), 2).size(), 2u);
}

TEST_F(LlamaKvCacheTest, HeadSizesThatTheBlockDoesNotDivideAreRejected) {
    auto head16 = load_tiny_model();
    ASSERT_TRUE(head16);
    EXPECT_EQ(error_of(head16.get(), kv_params(KGGML_LLAMA_KV_CACHE_Q8_0, 1, -1)),
              "K cache type q8_0 (block size 32) does not divide the model's key head size 16");
    EXPECT_EQ(error_of(head16.get(), kv_params(1, KGGML_LLAMA_KV_CACHE_Q4_0, 1)),
              "V cache type q4_0 (block size 32) does not divide the model's value head size 16");
    EXPECT_EQ(error_of(head16.get(), kv_params(KGGML_LLAMA_KV_CACHE_Q4_0, KGGML_LLAMA_KV_CACHE_Q4_0, 0)),
              "a quantized value cache (q4_0) needs flash attention (flash_attn -1 or 1)");
    // F16 is always fine.
    EXPECT_TRUE(make_context(head16.get(), kv_params(1, 1, -1)));
}

TEST_F(LlamaKvCacheTest, AStateOfOtherTypesFailsToLoadAndLeavesTheContextUsable) {
    auto q8 = make_context(head32_.get(), kv_params(8, 8, 1));
    ASSERT_TRUE(q8);
    const auto tokens = greedy(q8.get(), 2);
    ASSERT_EQ(tokens.size(), 2u);
    size_t size = 0;
    ASSERT_EQ(kggml_llama_state_size(q8.get(), 0, &size), KGGML_STATUS_OK);
    std::vector<uint8_t> state(size);
    size_t written = 0;
    ASSERT_EQ(kggml_llama_state_save(q8.get(), 0, state.data(), state.size(), &written), KGGML_STATUS_OK);
    state.resize(written);

    auto f16 = make_context(head32_.get(), kv_params(1, 1, 1));
    ASSERT_TRUE(f16);
    EXPECT_EQ(kggml_llama_state_load(f16.get(), 0, state.data(), state.size()), KGGML_STATUS_INVALID_ARGUMENT);
    int32_t pos_max = 0;
    ASSERT_EQ(kggml_llama_memory_seq_pos_max(f16.get(), 0, &pos_max), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max, -1);
    EXPECT_EQ(greedy(f16.get(), 2).size(), 2u) << "the context still decodes";

    // The same types restore.
    auto q8b = make_context(head32_.get(), kv_params(8, 8, 1));
    ASSERT_TRUE(q8b);
    EXPECT_EQ(kggml_llama_state_load(q8b.get(), 0, state.data(), state.size()), KGGML_STATUS_OK)
        << kggml_llama_last_error();
}
