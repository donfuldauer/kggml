// Context lifecycle, batched decoding, logits, KV-cache management, state serialization and embeddings.
#include "fixtures.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

class LlamaContextTest : public ::testing::Test {
protected:
    void SetUp() override {
        model_ = load_tiny_model();
        ASSERT_TRUE(model_);
    }
    ModelPtr model_;
};

} // namespace

TEST_F(LlamaContextTest, CreateValidatesParameters) {
    kggml_llama_context * c = nullptr;
    kggml_llama_context_params p = small_context_params();
    p.n_batch = 0;
    EXPECT_EQ(kggml_llama_context_create(model_.get(), &p, &c), KGGML_STATUS_INVALID_ARGUMENT);
    p = small_context_params();
    p.n_seq_max = 100000;
    EXPECT_EQ(kggml_llama_context_create(model_.get(), &p, &c), KGGML_STATUS_INVALID_ARGUMENT);
    p = small_context_params();
    p.flash_attn = 7;
    EXPECT_EQ(kggml_llama_context_create(model_.get(), &p, &c), KGGML_STATUS_INVALID_ARGUMENT);
    p = small_context_params();
    p.pooling = 99;
    EXPECT_EQ(kggml_llama_context_create(model_.get(), &p, &c), KGGML_STATUS_INVALID_ARGUMENT);
    p = small_context_params();
    p.n_threads = -1;
    EXPECT_EQ(kggml_llama_context_create(model_.get(), &p, &c), KGGML_STATUS_INVALID_ARGUMENT);
    // n_outputs_max (#395): llama.cpp reserves n_seq_max rows at creation and asserts they fit, and an embeddings
    // context outputs every token of a batch; both would abort the process inside llama.cpp.
    p = small_context_params();
    p.n_seq_max = 2;
    p.n_outputs_max = 1;
    EXPECT_EQ(kggml_llama_context_create(model_.get(), &p, &c), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("n_outputs_max"), std::string::npos);
    p = small_context_params();
    p.embeddings = 1;
    p.n_outputs_max = p.n_batch - 1;
    EXPECT_EQ(kggml_llama_context_create(model_.get(), &p, &c), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(c, nullptr);
    EXPECT_EQ(kggml_llama_context_create(model_.get(), nullptr, nullptr), KGGML_STATUS_INVALID_ARGUMENT);

    // NULL params = defaults (n_ctx = training length).
    ASSERT_EQ(kggml_llama_context_create(model_.get(), nullptr, &c), KGGML_STATUS_OK) << kggml_llama_last_error();
    ContextPtr ctx(c);
    uint32_t n_ctx = 0;
    ASSERT_EQ(kggml_llama_context_n_ctx(c, &n_ctx), KGGML_STATUS_OK);
    EXPECT_EQ(n_ctx, static_cast<uint32_t>(kTinyCtxTrain));
}

TEST_F(LlamaContextTest, DecodeProducesDeterministicFiniteLogits) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const float * logits = nullptr;
    int32_t n_vocab = 0;
    EXPECT_EQ(kggml_llama_get_logits(ctx.get(), &logits, &n_vocab), KGGML_STATUS_INVALID_ARGUMENT) << "no decode yet";

    // 40 tokens with n_batch = 16: three llama_decode() calls.
    const auto prompt = letter_prompt(40);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 40, 0, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    const auto first = last_logits(ctx.get());
    ASSERT_EQ(first.size(), static_cast<size_t>(kTinyVocab));
    for (float v : first) ASSERT_TRUE(std::isfinite(v));
    int32_t pos_max = -2;
    ASSERT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 0, &pos_max), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max, 39);

    // Same input after clearing the cache, in a single batch layout, gives the same logits.
    ASSERT_EQ(kggml_llama_memory_clear(ctx.get()), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_get_logits(ctx.get(), &logits, &n_vocab), KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 0, &pos_max), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max, -1);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 20, 0, 0, 0), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_get_logits(ctx.get(), &logits, &n_vocab), KGGML_STATUS_INVALID_ARGUMENT)
        << "logits_last = 0 computes no outputs";
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data() + 20, 20, 20, 0, 1), KGGML_STATUS_OK);
    const auto second = last_logits(ctx.get());
    ASSERT_EQ(second.size(), first.size());
    for (size_t i = 0; i < first.size(); ++i) EXPECT_NEAR(first[i], second[i], 1e-3f) << i;
}

TEST_F(LlamaContextTest, DecodeRejectsInvalidInput) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const kggml_llama_token bad[] = {kTinyBos, kTinyVocab};
    EXPECT_EQ(kggml_llama_decode(ctx.get(), bad, 2, 0, 0, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("out of range"), std::string::npos);
    const kggml_llama_token neg[] = {-3};
    EXPECT_EQ(kggml_llama_decode(ctx.get(), neg, 1, 0, 0, 1), KGGML_STATUS_INVALID_ARGUMENT);
    const kggml_llama_token ok[] = {kTinyBos};
    EXPECT_EQ(kggml_llama_decode(ctx.get(), ok, 0, 0, 0, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_decode(ctx.get(), nullptr, 1, 0, 0, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_decode(ctx.get(), ok, 1, -1, 0, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_decode(ctx.get(), ok, 1, 0, 1, 1), KGGML_STATUS_INVALID_ARGUMENT) << "n_seq_max = 1";
    EXPECT_EQ(kggml_llama_decode(ctx.get(), ok, 1, 0, -1, 1), KGGML_STATUS_INVALID_ARGUMENT);
    // Still usable.
    EXPECT_EQ(kggml_llama_decode(ctx.get(), ok, 1, 0, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
}

TEST_F(LlamaContextTest, FullContextIsBufferTooSmall) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    uint32_t n_ctx = 0;
    ASSERT_EQ(kggml_llama_context_n_ctx(ctx.get(), &n_ctx), KGGML_STATUS_OK);
    const auto prompt = letter_prompt(static_cast<int32_t>(n_ctx));
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), static_cast<int32_t>(n_ctx), 0, 0, 1), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    const kggml_llama_token one[] = {kTinyLetterBase};
    EXPECT_EQ(kggml_llama_decode(ctx.get(), one, 1, static_cast<int32_t>(n_ctx), 0, 1), KGGML_STATUS_BUFFER_TOO_SMALL)
        << kggml_llama_last_error();
    // Making room (context shift by removal) makes decoding possible again.
    ASSERT_EQ(kggml_llama_memory_seq_rm(ctx.get(), 0, static_cast<int32_t>(n_ctx) - 8, -1), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_decode(ctx.get(), one, 1, static_cast<int32_t>(n_ctx) - 8, 0, 1), KGGML_STATUS_OK)
        << kggml_llama_last_error();
}

TEST_F(LlamaContextTest, WholeStateRoundTripRestoresTheKvCache) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const auto prompt = letter_prompt(24);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 24, 0, 0, 1), KGGML_STATUS_OK);
    size_t size = 0;
    ASSERT_EQ(kggml_llama_state_size(ctx.get(), -1, &size), KGGML_STATUS_OK);
    ASSERT_GT(size, 0u);
    size_t written = 0;
    std::vector<uint8_t> small(size / 2);
    EXPECT_EQ(kggml_llama_state_save(ctx.get(), -1, small.data(), small.size(), &written),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(written, size);
    std::vector<uint8_t> state(size);
    ASSERT_EQ(kggml_llama_state_save(ctx.get(), -1, state.data(), state.size(), &written), KGGML_STATUS_OK);
    ASSERT_GT(written, 0u);
    state.resize(written);

    // Continue decoding from the original, then from a restored fresh context: identical results.
    const kggml_llama_token next[] = {kTinyLetterBase + 3};
    ASSERT_EQ(kggml_llama_decode(ctx.get(), next, 1, 24, 0, 1), KGGML_STATUS_OK);
    const auto expected = last_logits(ctx.get());

    auto restored = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(restored);
    ASSERT_EQ(kggml_llama_state_load(restored.get(), -1, state.data(), state.size()), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    int32_t pos_max = 0;
    ASSERT_EQ(kggml_llama_memory_seq_pos_max(restored.get(), 0, &pos_max), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max, 23);
    const float * no_logits = nullptr;
    int32_t n_vocab = 0;
    EXPECT_EQ(kggml_llama_get_logits(restored.get(), &no_logits, &n_vocab), KGGML_STATUS_INVALID_ARGUMENT)
        << "a restored state carries the KV cache, not the outputs of the last decode";
    ASSERT_EQ(kggml_llama_decode(restored.get(), next, 1, 24, 0, 1), KGGML_STATUS_OK);
    const auto actual = last_logits(restored.get());
    for (size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR(actual[i], expected[i], 1e-4f) << i;
}

TEST_F(LlamaContextTest, RejectedWholeStateLeavesAnEmptyCache) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const auto prompt = letter_prompt(24);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 24, 0, 0, 1), KGGML_STATUS_OK);
    size_t size = 0;
    ASSERT_EQ(kggml_llama_state_size(ctx.get(), -1, &size), KGGML_STATUS_OK);
    std::vector<uint8_t> state(size);
    size_t written = 0;
    ASSERT_EQ(kggml_llama_state_save(ctx.get(), -1, state.data(), state.size(), &written), KGGML_STATUS_OK);
    state.resize(written);

    // Every truncation of the data is rejected and never leaves a partly restored cache (#387).
    auto target = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(target);
    for (size_t keep = 8; keep < state.size(); keep += std::max<size_t>(1, state.size() / 64)) {
        ASSERT_EQ(kggml_llama_decode(target.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_OK);
        if (kggml_llama_state_load(target.get(), -1, state.data(), keep) == KGGML_STATUS_OK) continue;
        int32_t pos_max = 0;
        ASSERT_EQ(kggml_llama_memory_seq_pos_max(target.get(), 0, &pos_max), KGGML_STATUS_OK);
        EXPECT_EQ(pos_max, -1) << "truncated to " << keep << " of " << state.size() << " bytes";
        ASSERT_EQ(kggml_llama_memory_clear(target.get()), KGGML_STATUS_OK);
    }
}

TEST_F(LlamaContextTest, SequenceStateRoundTripAndCorruptDataIsRejected) {
    kggml_llama_context_params p = small_context_params();
    p.n_seq_max = 2;
    auto ctx = make_context(model_.get(), p);
    ASSERT_TRUE(ctx);
    const auto prompt = letter_prompt(12);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 12, 0, 0, 1), KGGML_STATUS_OK);

    size_t size = 0;
    ASSERT_EQ(kggml_llama_state_size(ctx.get(), 0, &size), KGGML_STATUS_OK);
    ASSERT_GT(size, 0u);
    std::vector<uint8_t> state(size);
    size_t written = 0;
    ASSERT_EQ(kggml_llama_state_save(ctx.get(), 0, state.data(), state.size(), &written), KGGML_STATUS_OK);
    state.resize(written);

    // Reference: continue sequence 0 directly.
    const kggml_llama_token next[] = {kTinySpaceZ};
    ASSERT_EQ(kggml_llama_decode(ctx.get(), next, 1, 12, 0, 1), KGGML_STATUS_OK);
    const auto expected = last_logits(ctx.get());

    // Restore into sequence 1 and continue there.
    ASSERT_EQ(kggml_llama_state_load(ctx.get(), 1, state.data(), state.size()), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    int32_t pos_max = 0;
    ASSERT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 1, &pos_max), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max, 11);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), next, 1, 12, 1, 1), KGGML_STATUS_OK);
    const auto actual = last_logits(ctx.get());
    for (size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR(actual[i], expected[i], 1e-4f) << i;

    // Corrupt / truncated data is rejected without crashing.
    std::vector<uint8_t> junk(16, 0xAB);
    EXPECT_EQ(kggml_llama_state_load(ctx.get(), 1, junk.data(), junk.size()), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_state_load(ctx.get(), 1, state.data(), state.size() / 3), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_state_load(ctx.get(), 5, state.data(), state.size()), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_state_load(ctx.get(), 0, nullptr, 4), KGGML_STATUS_INVALID_ARGUMENT);
}

// fuzz_llama_state regressions (#204): a whole-context state whose leading fields are all zero (so a zero-length string
// field is read, memcpy(NULL, p, 0) inside llama.cpp) followed by junk, and one whose model-info length exceeds the
// data, are rejected, and the context stays usable.
TEST_F(LlamaContextTest, ZeroedStateWithEmptyStringFieldIsRejected) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    std::vector<uint8_t> state(53, 0);
    for (const char c : std::string("\x01not a state")) state.push_back(static_cast<uint8_t>(c));
    EXPECT_EQ(kggml_llama_state_load(ctx.get(), -1, state.data(), state.size()), KGGML_STATUS_INVALID_ARGUMENT);
    // A model-info length beyond the data is rejected before llama.cpp allocates it (it would allocate ~4 GiB here).
    const std::vector<uint8_t> huge_arch{0xFF, 0xFF, 0xFF, 0xF0, 'l', 'l', 'a', 'm', 'a'};
    EXPECT_EQ(kggml_llama_state_load(ctx.get(), -1, huge_arch.data(), huge_arch.size()), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("model info"), std::string::npos) << kggml_llama_last_error();
    EXPECT_EQ(kggml_llama_state_load(ctx.get(), -1, huge_arch.data(), 3), KGGML_STATUS_INVALID_ARGUMENT);

    ASSERT_EQ(kggml_llama_memory_clear(ctx.get()), KGGML_STATUS_OK);
    const auto prompt = letter_prompt(3);
    EXPECT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    EXPECT_EQ(last_logits(ctx.get()).size(), static_cast<size_t>(kTinyVocab));
}

TEST_F(LlamaContextTest, FailedDecodeLeavesNoPartialBatchBehind) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    uint32_t n_ctx = 0;
    ASSERT_EQ(kggml_llama_context_n_ctx(ctx.get(), &n_ctx), KGGML_STATUS_OK);
    const auto head = letter_prompt(10);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), head.data(), 10, 0, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    // More tokens than the context holds: several n_batch slices are stored before the cache runs out (#387).
    const auto n = static_cast<int32_t>(n_ctx) + 32;
    const auto prompt = letter_prompt(n);
    EXPECT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), n, 10, 0, 1), KGGML_STATUS_BUFFER_TOO_SMALL);
    int32_t pos_max = -2;
    ASSERT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 0, &pos_max), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max, 9) << "the tokens stored before the call stay, the partial batch is removed";
    EXPECT_EQ(kggml_llama_decode(ctx.get(), head.data(), 4, 10, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
}

TEST_F(LlamaContextTest, PooledEmbeddingsNeedOneBatch) {
    kggml_llama_context_params p = small_context_params();
    p.embeddings = 1;
    p.pooling = KGGML_LLAMA_POOLING_MEAN;
    auto ctx = make_context(model_.get(), p);
    ASSERT_TRUE(ctx);
    const auto prompt = letter_prompt(static_cast<int32_t>(p.n_batch) + 1);
    EXPECT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), static_cast<int32_t>(p.n_batch) + 1, 0, 0, 1),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), static_cast<int32_t>(p.n_batch), 0, 0, 1), KGGML_STATUS_OK)
        << kggml_llama_last_error();
}

TEST_F(LlamaContextTest, PooledEmbeddingsNeedOneMicroBatch) {
    const auto prompt = letter_prompt(12);
    const auto embed = [&](int32_t pooling, uint32_t n_ubatch, std::vector<float> & out) {
        kggml_llama_context_params p = small_context_params();
        p.embeddings = 1;
        p.pooling = pooling;
        p.n_ubatch = n_ubatch;
        auto ctx = make_context(model_.get(), p);
        const kggml_status s = kggml_llama_decode(ctx.get(), prompt.data(), 12, 0, 0, 1);
        if (s != KGGML_STATUS_OK) return s;
        out.assign(kTinyEmbd, 0.0f);
        int32_t n = 0;
        return kggml_llama_get_embeddings(ctx.get(), 0, 1, out.data(), kTinyEmbd, &n);
    };
    std::vector<float> full;
    std::vector<float> small;
    for (const int32_t pooling : {KGGML_LLAMA_POOLING_MEAN, KGGML_LLAMA_POOLING_CLS}) {
        // llama.cpp pools per micro-batch: a smaller one would give the vector of the last micro-batch only.
        EXPECT_EQ(embed(pooling, 4, small), KGGML_STATUS_INVALID_ARGUMENT) << "pooling " << pooling;
        EXPECT_NE(std::string(kggml_llama_last_error()).find("n_ubatch 4"), std::string::npos)
            << kggml_llama_last_error();
        EXPECT_EQ(embed(pooling, 12, small), KGGML_STATUS_OK) << kggml_llama_last_error();
    }
    // The last token's embedding does not depend on the micro-batches.
    ASSERT_EQ(embed(KGGML_LLAMA_POOLING_LAST, 0, full), KGGML_STATUS_OK) << kggml_llama_last_error();
    ASSERT_EQ(embed(KGGML_LLAMA_POOLING_LAST, 4, small), KGGML_STATUS_OK) << kggml_llama_last_error();
    for (size_t i = 0; i < full.size(); ++i) EXPECT_NEAR(full[i], small[i], 1e-4f) << i;
}

TEST_F(LlamaContextTest, EmbeddingsArePooledAndNormalized) {
    kggml_llama_context_params p = small_context_params();
    p.embeddings = 1;
    p.pooling = KGGML_LLAMA_POOLING_MEAN;
    auto ctx = make_context(model_.get(), p);
    ASSERT_TRUE(ctx);
    const auto prompt = letter_prompt(10);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 10, 0, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();

    int32_t n = 0;
    EXPECT_EQ(kggml_llama_get_embeddings(ctx.get(), 0, 0, nullptr, 0, &n), KGGML_STATUS_BUFFER_TOO_SMALL);
    ASSERT_EQ(n, kTinyEmbd);
    std::vector<float> raw(static_cast<size_t>(n));
    ASSERT_EQ(kggml_llama_get_embeddings(ctx.get(), 0, 0, raw.data(), n, &n), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    std::vector<float> unit(static_cast<size_t>(n));
    ASSERT_EQ(kggml_llama_get_embeddings(ctx.get(), 0, 1, unit.data(), n, &n), KGGML_STATUS_OK);
    double norm = 0.0;
    double raw_norm = 0.0;
    ASSERT_EQ(unit.size(), raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        ASSERT_TRUE(std::isfinite(raw[i]));
        norm += static_cast<double>(unit[i]) * unit[i];
        raw_norm += static_cast<double>(raw[i]) * raw[i];
    }
    EXPECT_NEAR(norm, 1.0, 1e-4);
    EXPECT_GT(raw_norm, 0.0);
    EXPECT_EQ(kggml_llama_get_embeddings(ctx.get(), 1, 0, raw.data(), n, &n), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(LlamaContextTest, EmbeddingsRequireEmbeddingMode) {
    auto ctx = make_context(model_.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const auto prompt = letter_prompt(4);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_OK);
    float out[kTinyEmbd];
    int32_t n = 0;
    EXPECT_EQ(kggml_llama_get_embeddings(ctx.get(), 0, 0, out, kTinyEmbd, &n), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(LlamaContextTest, LastTokenEmbeddingWithoutPooling) {
    kggml_llama_context_params p = small_context_params();
    p.embeddings = 1;
    p.pooling = KGGML_LLAMA_POOLING_NONE;
    auto ctx = make_context(model_.get(), p);
    ASSERT_TRUE(ctx);
    const auto prompt = letter_prompt(5);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 5, 0, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    std::vector<float> out(kTinyEmbd);
    int32_t n = 0;
    ASSERT_EQ(kggml_llama_get_embeddings(ctx.get(), 0, 1, out.data(), kTinyEmbd, &n), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    EXPECT_EQ(n, kTinyEmbd);
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
namespace {

/// Restores the default warm-up mode (GPU models only) when a test ends, pass or fail.
struct WarmupModeScope {
    explicit WarmupModeScope(int32_t mode) { kggml_llama_test_warmup_mode(mode); }
    ~WarmupModeScope() { kggml_llama_test_warmup_mode(0); }
    WarmupModeScope(const WarmupModeScope &) = delete;
    WarmupModeScope & operator=(const WarmupModeScope &) = delete;
};

} // namespace

TEST_F(LlamaContextTest, FailedWarmupIsBackendUnavailableAndLeavesNothingBehind) {
    // Stands in for a GPU backend whose compute pipeline the driver cannot build (#223): the context create reports
    // BACKEND_UNAVAILABLE, which LlamaEngine answers by falling back along ComputeBackend.fallback.
    const WarmupModeScope scope(2);
    const int64_t live = kggml_llama_test_live_objects();
    kggml_llama_context * c = reinterpret_cast<kggml_llama_context *>(0x1);
    const kggml_llama_context_params p = small_context_params();
    EXPECT_EQ(kggml_llama_context_create(model_.get(), &p, &c), KGGML_STATUS_BACKEND_UNAVAILABLE);
    EXPECT_EQ(c, nullptr);
    const std::string error = kggml_llama_last_error();
    EXPECT_NE(error.find("warm-up"), std::string::npos) << error;
    EXPECT_NE(error.find("CPU"), std::string::npos) << error;
    EXPECT_EQ(kggml_llama_test_live_objects(), live) << "a failed warm-up must free the context";
}

TEST_F(LlamaContextTest, WarmedUpContextDecodesLikeAColdOne) {
    // The warm-up decodes on the context itself; it must leave an empty KV cache, no logits and no abort polls.
    const auto prompt = letter_prompt(40);
    std::vector<float> cold;
    {
        auto ctx = make_context(model_.get(), small_context_params());
        ASSERT_TRUE(ctx);
        ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 40, 0, 0, 1), KGGML_STATUS_OK);
        cold = last_logits(ctx.get());
    }
    const WarmupModeScope scope(1);
    for (const int32_t embeddings : {0, 1}) {
        kggml_llama_context_params p = small_context_params();
        p.embeddings = embeddings;
        auto warm = make_context(model_.get(), p);
        ASSERT_TRUE(warm) << "embeddings " << embeddings;
        int32_t pos_max = -2;
        ASSERT_EQ(kggml_llama_memory_seq_pos_max(warm.get(), 0, &pos_max), KGGML_STATUS_OK);
        EXPECT_EQ(pos_max, -1) << "the warm-up must clear the KV cache";
        int64_t polls = -1;
        ASSERT_EQ(kggml_llama_test_abort_poll_count(warm.get(), &polls), KGGML_STATUS_OK);
        EXPECT_EQ(polls, 0);
        const float * logits = nullptr;
        int32_t n_vocab = 0;
        EXPECT_EQ(kggml_llama_get_logits(warm.get(), &logits, &n_vocab), KGGML_STATUS_INVALID_ARGUMENT);
        if (embeddings != 0) continue;
        ASSERT_EQ(kggml_llama_decode(warm.get(), prompt.data(), 40, 0, 0, 1), KGGML_STATUS_OK)
            << kggml_llama_last_error();
        const auto second = last_logits(warm.get());
        ASSERT_EQ(second.size(), cold.size());
        for (size_t i = 0; i < cold.size(); ++i) EXPECT_NEAR(cold[i], second[i], 1e-3f) << i;
    }
}
#endif // KGGML_LLAMA_TEST_HOOKS

TEST_F(LlamaContextTest, EncoderDecoderModelsAreRejectedInsteadOfAborting) {
    // kggml never runs llama.cpp's encode pass, and a T5 decoder without an encoder output is a GGML_ASSERT.
    kggml_llama_model * m = nullptr;
    ASSERT_EQ(kggml_llama_model_load(tiny_t5_model_path().c_str(), nullptr, &m), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    const ModelPtr t5(m);
    kggml_llama_model_info info{};
    ASSERT_EQ(kggml_llama_model_get_info(t5.get(), &info), KGGML_STATUS_OK);
    ASSERT_EQ(info.has_encoder, 1);
    ASSERT_EQ(info.has_decoder, 1);
    for (const int32_t embeddings : {0, 1}) {
        auto p = small_context_params();
        p.embeddings = embeddings;
        kggml_llama_context * c = nullptr;
        EXPECT_EQ(kggml_llama_context_create(t5.get(), &p, &c), KGGML_STATUS_INVALID_ARGUMENT);
        const ContextPtr ctx(c);
        EXPECT_EQ(ctx, nullptr);
        EXPECT_NE(std::string(kggml_llama_last_error()).find("encoder-decoder"), std::string::npos)
            << kggml_llama_last_error();
    }
}

TEST_F(LlamaContextTest, NonCausalModelsDecodeABatchLargerThanTheRequestedMicroBatch) {
    kggml_llama_model * m = nullptr;
    ASSERT_EQ(kggml_llama_model_load(tiny_variant_model_path(TinyVariant::NON_CAUSAL).c_str(), nullptr, &m),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    const ModelPtr model(m);
    const auto tokens = letter_prompt(100);
    const auto n = static_cast<int32_t>(tokens.size());
    std::vector<std::vector<float>> logits;
    std::vector<std::vector<float>> scores;
    for (const uint32_t n_ubatch : {0u, 16u}) { // 0 = n_batch: the reference
        auto p = small_context_params();
        p.n_batch = 128;
        p.n_ubatch = n_ubatch;
        auto ctx = make_context(model.get(), p);
        ASSERT_TRUE(ctx);
        ASSERT_EQ(kggml_llama_decode(ctx.get(), tokens.data(), n, 0, 0, 1), KGGML_STATUS_OK)
            << kggml_llama_last_error();
        logits.push_back(last_logits(ctx.get()));
        std::vector<float> logprobs(tokens.size());
        ASSERT_EQ(kggml_llama_score(ctx.get(), tokens.data(), n, 0, 1, 0, nullptr, 0, logprobs.data(), nullptr, nullptr,
                                    nullptr),
                  KGGML_STATUS_OK)
            << kggml_llama_last_error();
        logprobs.pop_back(); // the last row has no next token: NaN
        scores.push_back(logprobs);
    }
    EXPECT_EQ(logits[0], logits[1]);
    EXPECT_EQ(scores[0], scores[1]);
}
