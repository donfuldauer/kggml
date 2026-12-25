// kggml_llama_embed_batch() (#417): several sequences in one batch give the vectors of single decodes.
#include "fixtures.hpp"

#include <cmath>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

using Sequences = std::vector<std::vector<kggml_llama_token>>;

/// Sequences of 5, 1, 9 and 3 tokens: 18 in all.
Sequences sample_sequences() {
    Sequences sequences;
    for (const int32_t n : {5, 1, 9, 3}) {
        sequences.push_back(letter_prompt(n));
        sequences.back().back() = kTinyLetterBase + n; // the same prefix, another last token
    }
    return sequences;
}

kggml_llama_context_params embedding_params(int32_t pooling, uint32_t n_seq_max) {
    kggml_llama_context_params p = small_context_params();
    p.n_ctx = 32;
    p.n_batch = 32;
    p.embeddings = 1;
    p.pooling = pooling;
    p.n_seq_max = n_seq_max;
    return p;
}

kggml_status embed_batch(kggml_llama_context * ctx, const Sequences & sequences) {
    std::vector<kggml_llama_token> tokens;
    std::vector<int32_t> lengths;
    for (const auto & s : sequences) {
        tokens.insert(tokens.end(), s.begin(), s.end());
        lengths.push_back(static_cast<int32_t>(s.size()));
    }
    return kggml_llama_embed_batch(ctx, tokens.data(), static_cast<int32_t>(tokens.size()), lengths.data(),
                                   static_cast<int32_t>(lengths.size()));
}

std::vector<float> embedding(kggml_llama_context * ctx, int32_t seq_id) {
    std::vector<float> out(kTinyEmbd);
    int32_t n = 0;
    EXPECT_EQ(kggml_llama_get_embeddings(ctx, seq_id, 0, out.data(), kTinyEmbd, &n), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    EXPECT_EQ(n, kTinyEmbd);
    return out;
}

std::vector<float> single_embedding(kggml_llama_context * ctx, const std::vector<kggml_llama_token> & tokens) {
    EXPECT_EQ(kggml_llama_memory_clear(ctx), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_decode(ctx, tokens.data(), static_cast<int32_t>(tokens.size()), 0, 0, 1), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    return embedding(ctx, 0);
}

void expect_near(const std::vector<float> & a, const std::vector<float> & b, const std::string & what) {
    ASSERT_EQ(a.size(), b.size()) << what;
    for (size_t i = 0; i < a.size(); ++i) ASSERT_NEAR(a[i], b[i], 1e-4f) << what << ", value " << i;
}

class LlamaEmbedBatchTest : public ::testing::Test {
protected:
    void SetUp() override {
        model_ = load_tiny_model();
        ASSERT_TRUE(model_);
    }

    /// Every sequence of a batch against its own decode, in `model`, twice (the second batch replaces the first).
    static void expect_batch_equals_single(kggml_llama_model * model, kggml_llama_context_params p) {
        auto batched = make_context(model, p);
        p.n_seq_max = 1;
        auto single = make_context(model, p);
        ASSERT_TRUE(batched && single);
        Sequences sequences = sample_sequences();
        for (int round = 0; round < 2; ++round) {
            ASSERT_EQ(embed_batch(batched.get(), sequences), KGGML_STATUS_OK) << kggml_llama_last_error();
            for (size_t s = 0; s < sequences.size(); ++s) {
                expect_near(single_embedding(single.get(), sequences[s]),
                            embedding(batched.get(), static_cast<int32_t>(s)),
                            "pooling " + std::to_string(p.pooling) + ", sequence " + std::to_string(s));
            }
            sequences.erase(sequences.begin());
        }
        // A plain decode on the same context afterwards reads its own vector again.
        expect_near(single_embedding(single.get(), sequences[0]), single_embedding(batched.get(), sequences[0]),
                    "decode after a batch");
    }

    ModelPtr model_;
};

} // namespace

TEST_F(LlamaEmbedBatchTest, EqualsSingleDecodes) {
    for (const int32_t pooling :
         {KGGML_LLAMA_POOLING_NONE, KGGML_LLAMA_POOLING_MEAN, KGGML_LLAMA_POOLING_CLS, KGGML_LLAMA_POOLING_LAST}) {
        expect_batch_equals_single(model_.get(), embedding_params(pooling, 4));
    }
}

TEST_F(LlamaEmbedBatchTest, RecurrentModelEqualsSingleDecodes) {
    kggml_llama_model * m = nullptr;
    ASSERT_EQ(kggml_llama_model_load(tiny_mamba_model_path().c_str(), nullptr, &m), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    const ModelPtr mamba(m);
    for (const int32_t pooling : {KGGML_LLAMA_POOLING_NONE, KGGML_LLAMA_POOLING_MEAN, KGGML_LLAMA_POOLING_LAST}) {
        expect_batch_equals_single(mamba.get(), embedding_params(pooling, 4));
    }
}

TEST_F(LlamaEmbedBatchTest, SmallMicroBatchesOnlyForLastAndNoPooling) {
    for (const int32_t pooling : {KGGML_LLAMA_POOLING_NONE, KGGML_LLAMA_POOLING_LAST}) {
        kggml_llama_context_params p = embedding_params(pooling, 4);
        p.n_ubatch = 4;
        expect_batch_equals_single(model_.get(), p);
    }
    kggml_llama_context_params p = embedding_params(KGGML_LLAMA_POOLING_MEAN, 4);
    p.n_ubatch = 4;
    auto ctx = make_context(model_.get(), p);
    EXPECT_EQ(embed_batch(ctx.get(), sample_sequences()), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("n_ubatch 4"), std::string::npos) << kggml_llama_last_error();
}

TEST_F(LlamaEmbedBatchTest, SequenceCountsThatDoNotDivideTheBatch) {
    // llama.cpp aborts the process on these with mean pooling unless the batch sizes are rounded up.
    for (const int32_t pooling : {KGGML_LLAMA_POOLING_NONE, KGGML_LLAMA_POOLING_MEAN, KGGML_LLAMA_POOLING_CLS}) {
        for (const uint32_t n_seq_max : {5U, 7U, 31U, 64U, 256U}) {
            expect_batch_equals_single(model_.get(), embedding_params(pooling, n_seq_max));
        }
        kggml_llama_context_params p = embedding_params(pooling, 5);
        p.n_ctx = 0; // the training length, with a larger batch
        p.n_batch = p.n_outputs_max = 1024;
        expect_batch_equals_single(model_.get(), p);
    }
}

TEST_F(LlamaEmbedBatchTest, SequencesShareTheWholeContext) {
    // One sequence may use all of n_ctx although n_seq_max is 4: the sequences do not split it.
    kggml_llama_context_params p = embedding_params(KGGML_LLAMA_POOLING_MEAN, 4);
    p.n_ctx = 512;
    p.n_batch = 512;
    auto ctx = make_context(model_.get(), p);
    ASSERT_TRUE(ctx);
    EXPECT_EQ(embed_batch(ctx.get(), {letter_prompt(500), letter_prompt(12)}), KGGML_STATUS_OK)
        << kggml_llama_last_error();
}

TEST_F(LlamaEmbedBatchTest, ValidatesArguments) {
    auto ctx = make_context(model_.get(), embedding_params(KGGML_LLAMA_POOLING_NONE, 2));
    ASSERT_TRUE(ctx);
    const auto tokens = letter_prompt(6);
    const auto call = [&](const kggml_llama_token * t, int32_t n, const std::vector<int32_t> & lengths) {
        return kggml_llama_embed_batch(ctx.get(), t, n, lengths.data(), static_cast<int32_t>(lengths.size()));
    };
    const std::vector<int32_t> lengths = {4, 2};
    EXPECT_EQ(kggml_llama_embed_batch(nullptr, tokens.data(), 6, lengths.data(), 2), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_embed_batch(ctx.get(), tokens.data(), 6, nullptr, 2), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(nullptr, 6, {4, 2}), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(tokens.data(), 6, {}), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(tokens.data(), 6, {2, 2, 2}), KGGML_STATUS_INVALID_ARGUMENT) << "more than n_seq_max";
    EXPECT_EQ(call(tokens.data(), 6, {6, 0}), KGGML_STATUS_INVALID_ARGUMENT) << "an empty sequence";
    EXPECT_EQ(call(tokens.data(), 6, {7, -1}), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(tokens.data(), 6, {4, 1}), KGGML_STATUS_INVALID_ARGUMENT) << "lengths do not add up";
    EXPECT_EQ(call(tokens.data(), 6, {INT32_MAX, INT32_MAX}), KGGML_STATUS_INVALID_ARGUMENT);
    const std::vector<kggml_llama_token> unknown = {kTinyBos, kTinyVocab};
    EXPECT_EQ(call(unknown.data(), 2, {1, 1}), KGGML_STATUS_INVALID_ARGUMENT);
    const auto large = letter_prompt(33);
    EXPECT_EQ(call(large.data(), 33, {20, 13}), KGGML_STATUS_INVALID_ARGUMENT) << "more than n_batch";

    ASSERT_EQ(call(tokens.data(), 6, {6}), KGGML_STATUS_OK) << kggml_llama_last_error();
    std::vector<float> out(kTinyEmbd);
    int32_t n = 0;
    EXPECT_EQ(kggml_llama_get_embeddings(ctx.get(), 1, 0, out.data(), kTinyEmbd, &n), KGGML_STATUS_INVALID_ARGUMENT)
        << "the last batch had no sequence 1";

    auto generation = make_context(model_.get(), small_context_params());
    EXPECT_EQ(embed_batch(generation.get(), {letter_prompt(3)}), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(LlamaEmbedBatchTest, AbortCancelsAndTheNextBatchStartsClean) {
    auto ctx = make_context(model_.get(), embedding_params(KGGML_LLAMA_POOLING_MEAN, 4));
    ASSERT_TRUE(ctx);
    kggml_llama_request_abort(ctx.get());
    EXPECT_EQ(embed_batch(ctx.get(), sample_sequences()), KGGML_STATUS_CANCELLED);
    std::vector<float> out(kTinyEmbd);
    int32_t n = 0;
    EXPECT_EQ(kggml_llama_get_embeddings(ctx.get(), 0, 0, out.data(), kTinyEmbd, &n), KGGML_STATUS_INVALID_ARGUMENT);
    kggml_llama_clear_abort(ctx.get());
#if defined(KGGML_LLAMA_TEST_HOOKS)
    ASSERT_EQ(kggml_llama_test_abort_after_polls(ctx.get(), 2), KGGML_STATUS_OK); // mid-decode
    EXPECT_EQ(embed_batch(ctx.get(), sample_sequences()), KGGML_STATUS_CANCELLED);
    ASSERT_EQ(kggml_llama_test_abort_after_polls(ctx.get(), -1), KGGML_STATUS_OK);
    kggml_llama_clear_abort(ctx.get());
#endif
    EXPECT_EQ(embed_batch(ctx.get(), sample_sequences()), KGGML_STATUS_OK) << kggml_llama_last_error();
}
