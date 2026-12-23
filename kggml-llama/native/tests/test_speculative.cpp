// Speculative decoding (#299): kggml_llama_speculative_create()'s checks (the port of
// common_speculative_are_compatible(), transformer memory), the draft / verify step against plain decoding (greedy and
// seeded sampling, self-draft and a related draft), the KV contract after every step, n_max_out, the abort link and
// cancellation at every phase, draft failures, log-probability records and deterministic freeing.
#include "fixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

struct SpecDeleter {
    void operator()(kggml_llama_speculative * s) const noexcept { kggml_llama_speculative_free(s); }
};
using SpecPtr = std::unique_ptr<kggml_llama_speculative, SpecDeleter>;

ModelPtr load_model(const std::string & path) {
    kggml_llama_model * m = nullptr;
    const kggml_status s = kggml_llama_model_load(path.c_str(), nullptr, &m);
    EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_last_error();
    return ModelPtr(m);
}

kggml_llama_speculative_params spec_params(int32_t n_draft = 4, float p_min = 0.0f) {
    return kggml_llama_speculative_params{n_draft, p_min};
}

SamplerPtr make_sampler(kggml_llama_model * model, float temperature, uint32_t seed = 42, int32_t top_logprobs = 0) {
    kggml_llama_sampler_params p{};
    kggml_llama_sampler_default_params(&p);
    p.temperature = temperature;
    p.seed = seed;
    p.n_top_logprobs = top_logprobs;
    kggml_llama_sampler * s = nullptr;
    EXPECT_EQ(kggml_llama_sampler_create(model, &p, &s), KGGML_STATUS_OK) << kggml_llama_last_error();
    return SamplerPtr(s);
}

int32_t pos_max(kggml_llama_context * ctx) {
    int32_t pos = -2;
    EXPECT_EQ(kggml_llama_memory_seq_pos_max(ctx, 0, &pos), KGGML_STATUS_OK);
    return pos;
}

/// `n` tokens of plain decoding after `prompt` (sample at the last output, decode the token, repeat).
std::vector<kggml_llama_token> plain(kggml_llama_context * ctx, kggml_llama_sampler * sampler,
                                     const std::vector<kggml_llama_token> & prompt, int32_t n) {
    EXPECT_EQ(kggml_llama_memory_clear(ctx), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_decode(ctx, prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1), KGGML_STATUS_OK);
    std::vector<kggml_llama_token> out;
    auto pos = static_cast<int32_t>(prompt.size());
    while (static_cast<int32_t>(out.size()) < n) {
        kggml_llama_token t = -1;
        EXPECT_EQ(kggml_llama_sampler_sample(sampler, ctx, -1, &t), KGGML_STATUS_OK) << kggml_llama_last_error();
        out.push_back(t);
        EXPECT_EQ(kggml_llama_decode(ctx, &t, 1, pos++, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    }
    return out;
}

struct SpecRun {
    std::vector<kggml_llama_token> tokens;
    int64_t steps = 0;
    int64_t drafted = 0;
    int64_t accepted = 0;
};

/// `n` tokens of speculative decoding after `prompt`, checking the KV contract after every step.
SpecRun speculate(kggml_llama_speculative * spec, kggml_llama_context * target, kggml_llama_sampler * sampler,
                  const std::vector<kggml_llama_token> & prompt, int32_t n) {
    SpecRun run;
    EXPECT_EQ(kggml_llama_memory_clear(target), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_decode(target, prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_speculative_sync(spec, prompt.data(), static_cast<int32_t>(prompt.size())), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    kggml_llama_token pending = -1;
    EXPECT_EQ(kggml_llama_sampler_sample(sampler, target, -1, &pending), KGGML_STATUS_OK);
    run.tokens.push_back(pending);
    auto n_past = static_cast<int32_t>(prompt.size());
    std::vector<kggml_llama_token> out(KGGML_LLAMA_SPECULATIVE_MAX_DRAFT + 1);
    while (static_cast<int32_t>(run.tokens.size()) < n) {
        int32_t count = 0;
        int32_t drafted = 0;
        const int32_t left = n - static_cast<int32_t>(run.tokens.size());
        const kggml_status s = kggml_llama_speculative_step(spec, sampler, pending, n_past, left, out.data(),
                                                            static_cast<int32_t>(out.size()), &count, &drafted);
        EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_last_error();
        if (s != KGGML_STATUS_OK) break;
        EXPECT_GE(count, 1);
        EXPECT_LE(count, left) << "n_max_out";
        EXPECT_LE(count, drafted + 1);
        // The target holds pending and the count - 1 accepted drafts.
        EXPECT_EQ(pos_max(target), n_past + count - 1);
        if (drafted > 0) ++run.steps;
        run.drafted += drafted;
        run.accepted += count - 1;
        run.tokens.insert(run.tokens.end(), out.begin(), out.begin() + count);
        n_past += count;
        pending = out[static_cast<size_t>(count - 1)];
    }
    return run;
}

class LlamaSpeculativeTest : public ::testing::Test {
protected:
    void SetUp() override {
#if defined(KGGML_LLAMA_TEST_HOOKS)
        kggml_llama_test_speculative_perturb(KGGML_LLAMA_TEST_SPEC_PERTURB_NONE);
#endif
        target_model_ = load_tiny_model();
        ASSERT_NE(target_model_, nullptr);
        target_ = make_context(target_model_.get(), small_context_params());
        ASSERT_NE(target_, nullptr);
    }
    void TearDown() override {
#if defined(KGGML_LLAMA_TEST_HOOKS)
        kggml_llama_test_speculative_perturb(KGGML_LLAMA_TEST_SPEC_PERTURB_NONE);
#endif
    }

    /// A draft context on a fresh load of `variant`, kept alive by the fixture.
    kggml_llama_context * draft_context(TinyVariant variant) {
        draft_models_.push_back(load_model(tiny_variant_model_path(variant)));
        draft_contexts_.push_back(make_context(draft_models_.back().get(), small_context_params()));
        return draft_contexts_.back().get();
    }

    SpecPtr create(kggml_llama_context * draft, kggml_llama_speculative_params p = spec_params()) {
        kggml_llama_speculative * spec = nullptr;
        EXPECT_EQ(kggml_llama_speculative_create(target_.get(), draft, &p, &spec), KGGML_STATUS_OK)
            << kggml_llama_last_error();
        return SpecPtr(spec);
    }

    /// The status and last error of a create expected to fail; checks nothing was returned.
    std::pair<kggml_status, std::string> create_failure(kggml_llama_context * target, kggml_llama_context * draft,
                                                        const kggml_llama_speculative_params * p) {
        kggml_llama_speculative * spec = reinterpret_cast<kggml_llama_speculative *>(static_cast<uintptr_t>(1));
        const kggml_status s = kggml_llama_speculative_create(target, draft, p, &spec);
        std::string error = kggml_llama_last_error();
        EXPECT_EQ(spec, nullptr);
        return {s, error};
    }

    ModelPtr target_model_;
    ContextPtr target_;
    std::vector<ModelPtr> draft_models_;
    std::vector<ContextPtr> draft_contexts_;
};

TEST_F(LlamaSpeculativeTest, CreateValidatesItsArguments) {
    kggml_llama_context * draft = draft_context(TinyVariant::BASE);
    const auto p = spec_params();
    EXPECT_EQ(create_failure(nullptr, draft, &p).first, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(create_failure(target_.get(), nullptr, &p).first, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(create_failure(target_.get(), draft, nullptr).first, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(create_failure(target_.get(), target_.get(), &p).first, KGGML_STATUS_INVALID_ARGUMENT);
    for (const int32_t n : {0, KGGML_LLAMA_SPECULATIVE_MAX_DRAFT + 1}) {
        const auto bad = spec_params(n);
        const auto [status, error] = create_failure(target_.get(), draft, &bad);
        EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_NE(error.find("n_draft_max"), std::string::npos) << error;
    }
    for (const float p_min : {-0.1f, 1.5f, std::nanf("")}) {
        const auto bad = spec_params(3, p_min);
        EXPECT_EQ(create_failure(target_.get(), draft, &bad).first, KGGML_STATUS_INVALID_ARGUMENT) << p_min;
    }
    EXPECT_EQ(kggml_llama_speculative_create(target_.get(), draft, &p, nullptr), KGGML_STATUS_INVALID_ARGUMENT);

    auto params = small_context_params();
    params.embeddings = 1;
    params.n_batch = params.n_ctx;
    auto embedding = make_context(draft_models_.back().get(), params);
    const auto [status, error] = create_failure(target_.get(), embedding.get(), &p);
    EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(error.find("embeddings"), std::string::npos) << error;
}

TEST_F(LlamaSpeculativeTest, CreateRejectsMultiSequenceContextsAndADraftBatchBelowNDraftMaxPlusOne) {
    kggml_llama_context * draft = draft_context(TinyVariant::BASE);
    const auto p = spec_params(4);
    auto two_seq_params = small_context_params();
    two_seq_params.n_seq_max = 2;
    auto two_seq = make_context(draft_models_.back().get(), two_seq_params);
    ASSERT_NE(two_seq, nullptr);
    for (const auto & [target, draft_ctx] :
         {std::pair{target_.get(), two_seq.get()}, std::pair{two_seq.get(), draft}}) {
        const auto [status, error] = create_failure(target, draft_ctx, &p);
        EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_NE(error.find("n_seq_max"), std::string::npos) << error;
    }

    auto small_batch_params = small_context_params();
    small_batch_params.n_batch = 4; // below n_draft_max + 1 = 5
    auto small_batch = make_context(draft_models_.back().get(), small_batch_params);
    ASSERT_NE(small_batch, nullptr);
    const auto [status, error] = create_failure(target_.get(), small_batch.get(), &p);
    EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(error.find("n_batch"), std::string::npos) << error;
    const auto three = spec_params(3); // n_batch 4 = n_draft_max + 1 is enough
    kggml_llama_speculative * spec = nullptr;
    EXPECT_EQ(kggml_llama_speculative_create(target_.get(), small_batch.get(), &three, &spec), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    kggml_llama_speculative_free(spec);
}

TEST_F(LlamaSpeculativeTest, IncompatibleVocabulariesAreRejectedWithTheFailedCheck) {
    const auto p = spec_params();
    {
        const auto [status, error] = create_failure(target_.get(), draft_context(TinyVariant::INCOMPATIBLE_VOCAB), &p);
        EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_NE(error.find("draft model vocabulary is incompatible with the target: the text of token 260 differs"),
                  std::string::npos)
            << error;
    }
#if defined(KGGML_LLAMA_TEST_HOOKS)
    kggml_llama_context * draft = draft_context(TinyVariant::BASE);
    const std::vector<std::pair<int32_t, const char *>> cases = {
        {KGGML_LLAMA_TEST_SPEC_PERTURB_VOCAB_TYPE, "vocabulary types differ"},
        {KGGML_LLAMA_TEST_SPEC_PERTURB_ADD_BOS, "BOS tokens differ"},
        {KGGML_LLAMA_TEST_SPEC_PERTURB_BOS, "BOS tokens differ"},
        {KGGML_LLAMA_TEST_SPEC_PERTURB_ADD_EOS, "EOS tokens differ"},
        {KGGML_LLAMA_TEST_SPEC_PERTURB_SIZE, "vocabulary sizes differ by more than 128"},
        {KGGML_LLAMA_TEST_SPEC_PERTURB_TEXT, "the text of token 5 differs"},
    };
    const int64_t live = kggml_llama_test_live_objects();
    for (const auto & [perturb, fragment] : cases) {
        kggml_llama_test_speculative_perturb(perturb);
        const auto [status, error] = create_failure(target_.get(), draft, &p);
        EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT) << perturb;
        EXPECT_NE(error.find(fragment), std::string::npos) << perturb << ": " << error;
    }
    EXPECT_EQ(kggml_llama_test_live_objects(), live) << "a rejected create leaves nothing behind";
    kggml_llama_test_speculative_perturb(KGGML_LLAMA_TEST_SPEC_PERTURB_NONE);
    EXPECT_NE(create(draft), nullptr);
#endif
}

TEST_F(LlamaSpeculativeTest, RecurrentModelsAreRejected) {
    const auto p = spec_params();
    auto mamba = load_model(tiny_mamba_model_path());
    auto mamba_ctx = make_context(mamba.get(), small_context_params());
    const char * expected = "speculative decoding needs a transformer target and draft";
    {
        const auto [status, error] = create_failure(target_.get(), mamba_ctx.get(), &p);
        EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_NE(error.find(expected), std::string::npos) << error;
    }
    {
        const auto [status, error] = create_failure(mamba_ctx.get(), target_.get(), &p);
        EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_NE(error.find(expected), std::string::npos) << error;
    }
#if defined(KGGML_LLAMA_TEST_HOOKS)
    kggml_llama_test_speculative_perturb(KGGML_LLAMA_TEST_SPEC_PERTURB_RECURRENT);
    const auto [status, error] = create_failure(target_.get(), draft_context(TinyVariant::BASE), &p);
    EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(error.find(expected), std::string::npos) << error;
#endif
}

TEST_F(LlamaSpeculativeTest, SelfDraftAcceptsEveryGreedyDraftAndMatchesPlainDecoding) {
    auto spec = create(draft_context(TinyVariant::BASE));
    const auto prompt = letter_prompt(6);
    auto s1 = make_sampler(target_model_.get(), 0.0f);
    const auto expected = plain(target_.get(), s1.get(), prompt, 40);
    auto s2 = make_sampler(target_model_.get(), 0.0f);
    const auto run = speculate(spec.get(), target_.get(), s2.get(), prompt, 40);
    EXPECT_EQ(run.tokens, expected);
    EXPECT_GT(run.drafted, 0);
    EXPECT_EQ(run.accepted, run.drafted) << "a model drafting for itself greedily is always right";
    EXPECT_LT(run.steps, 39) << "fewer target decodes than tokens";
}

TEST_F(LlamaSpeculativeTest, SeededSamplingWithASelfDraftMatchesPlainDecodingWithTheSameSeed) {
    auto spec = create(draft_context(TinyVariant::BASE));
    const auto prompt = letter_prompt(6);
    auto s1 = make_sampler(target_model_.get(), 0.8f, 1234);
    const auto expected = plain(target_.get(), s1.get(), prompt, 40);
    auto s2 = make_sampler(target_model_.get(), 0.8f, 1234);
    const auto run = speculate(spec.get(), target_.get(), s2.get(), prompt, 40);
    EXPECT_EQ(run.tokens, expected);
}

TEST_F(LlamaSpeculativeTest, ARelatedDraftIsPartlyAcceptedAndOutputStaysThePlainOutput) {
    auto spec = create(draft_context(TinyVariant::ALT_WEIGHTS));
    const auto prompt = letter_prompt(6);
    for (const float temperature : {0.0f, 0.8f}) {
        auto s1 = make_sampler(target_model_.get(), temperature, 77);
        const auto expected = plain(target_.get(), s1.get(), prompt, 60);
        auto s2 = make_sampler(target_model_.get(), temperature, 77);
        const auto run = speculate(spec.get(), target_.get(), s2.get(), prompt, 60);
        EXPECT_EQ(run.tokens, expected) << "temperature " << temperature;
        if (temperature == 0.0f) {
            EXPECT_GT(run.accepted, 0) << "the draft is sometimes right";
            EXPECT_LT(run.accepted, run.drafted) << "and sometimes wrong (partial removal exercised)";
        }
    }
}

TEST_F(LlamaSpeculativeTest, GrammarConstrainedOutputIsTheSameWithADraft) {
    auto spec = create(draft_context(TinyVariant::ALT_WEIGHTS));
    kggml_llama_sampler_params p{};
    kggml_llama_sampler_default_params(&p);
    p.temperature = 0.0f;
    p.grammar = "root ::= (\"ab\" | \"z\" | \" \")+";
    kggml_llama_sampler * a = nullptr;
    kggml_llama_sampler * b = nullptr;
    ASSERT_EQ(kggml_llama_sampler_create(target_model_.get(), &p, &a), KGGML_STATUS_OK) << kggml_llama_last_error();
    ASSERT_EQ(kggml_llama_sampler_create(target_model_.get(), &p, &b), KGGML_STATUS_OK) << kggml_llama_last_error();
    SamplerPtr s1(a);
    SamplerPtr s2(b);
    const auto prompt = letter_prompt(4);
    const auto expected = plain(target_.get(), s1.get(), prompt, 24);
    const auto run = speculate(spec.get(), target_.get(), s2.get(), prompt, 24);
    EXPECT_EQ(run.tokens, expected);
}

TEST_F(LlamaSpeculativeTest, BatchedVerificationLogitsMatchSingleTokenDecodes) {
    // The verify batch is one llama_decode() over several positions, as kggml_llama_score() is: its rows agree with
    // single-token decodes to 1e-4 on the CPU (fixed threads), so greedy outputs are equal.
    const auto tokens = letter_prompt(12);
    const auto n = static_cast<int32_t>(tokens.size());
    std::vector<float> batched(static_cast<size_t>(n));
    ASSERT_EQ(kggml_llama_score(target_.get(), tokens.data(), n, 0, 1, 0, nullptr, 0, batched.data(), nullptr, nullptr,
                                nullptr),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    ASSERT_EQ(kggml_llama_memory_clear(target_.get()), KGGML_STATUS_OK);
    for (int32_t i = 0; i + 1 < n; ++i) {
        ASSERT_EQ(kggml_llama_decode(target_.get(), &tokens[static_cast<size_t>(i)], 1, i, 0, 1), KGGML_STATUS_OK);
        const auto logits = last_logits(target_.get());
        double max_logit = -INFINITY;
        for (const float l : logits) max_logit = std::max(max_logit, static_cast<double>(l));
        double sum = 0.0;
        for (const float l : logits) sum += std::exp(static_cast<double>(l) - max_logit);
        const double single =
            logits[static_cast<size_t>(tokens[static_cast<size_t>(i + 1)])] - max_logit - std::log(sum);
        EXPECT_NEAR(batched[static_cast<size_t>(i)], single, 1e-4) << "position " << i;
    }
}

TEST_F(LlamaSpeculativeTest, StepsNeverExceedNMaxOutAndWritePlainStepsAtOne) {
    auto spec = create(draft_context(TinyVariant::BASE), spec_params(8));
    auto sampler = make_sampler(target_model_.get(), 0.0f);
    const auto prompt = letter_prompt(5);
    ASSERT_EQ(kggml_llama_decode(target_.get(), prompt.data(), 5, 0, 0, 1), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_speculative_sync(spec.get(), prompt.data(), 5), KGGML_STATUS_OK);
    kggml_llama_token pending = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(sampler.get(), target_.get(), -1, &pending), KGGML_STATUS_OK);
    std::vector<kggml_llama_token> out(KGGML_LLAMA_SPECULATIVE_MAX_DRAFT + 1);
    int32_t count = 0;
    int32_t drafted = 0;
    ASSERT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), pending, 5, 1, out.data(), 17, &count, &drafted),
              KGGML_STATUS_OK);
    EXPECT_EQ(count, 1);
    EXPECT_EQ(drafted, 0) << "n_max_out = 1 leaves no room for a draft";
    EXPECT_EQ(pos_max(target_.get()), 5);
    pending = out[0];
    ASSERT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), pending, 6, 3, out.data(), 17, &count, &drafted),
              KGGML_STATUS_OK);
    EXPECT_EQ(drafted, 2);
    EXPECT_EQ(count, 3);
    EXPECT_EQ(pos_max(target_.get()), 8);

    // Argument checks.
    EXPECT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), out[2], 10, 3, out.data(), 17, &count, &drafted),
              KGGML_STATUS_INVALID_ARGUMENT)
        << "n_past beyond the known history";
    EXPECT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), out[2], 9, 0, out.data(), 17, &count, &drafted),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), out[2], 9, 8, out.data(), 4, &count, &drafted),
              KGGML_STATUS_INVALID_ARGUMENT)
        << "out_capacity below min(n_max_out, n_draft_max + 1)";
    EXPECT_EQ(
        kggml_llama_speculative_step(spec.get(), sampler.get(), kTinyVocab, 9, 3, out.data(), 17, &count, &drafted),
        KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_speculative_step(nullptr, sampler.get(), out[2], 9, 3, out.data(), 17, &count, &drafted),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_speculative_step(spec.get(), nullptr, out[2], 9, 3, out.data(), 17, &count, &drafted),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_speculative_sync(spec.get(), nullptr, 3), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_speculative_sync(nullptr, prompt.data(), 3), KGGML_STATUS_INVALID_ARGUMENT);
    // The KV cache is untouched by the rejected calls: continuing from n_past = 9 works.
    EXPECT_EQ(pos_max(target_.get()), 8);
    ASSERT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), out[2], 9, 3, out.data(), 17, &count, &drafted),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
}

TEST_F(LlamaSpeculativeTest, TheContextEndCapsTheDraftAndAFullContextIsBufferTooSmall) {
    auto params = small_context_params();
    params.n_ctx = 16;
    auto small_target = make_context(target_model_.get(), params);
    auto draft_model = load_model(tiny_model_path());
    auto small_draft = make_context(draft_model.get(), params);
    const auto n_ctx = [](kggml_llama_context * c) {
        uint32_t n = 0;
        EXPECT_EQ(kggml_llama_context_n_ctx(c, &n), KGGML_STATUS_OK);
        return static_cast<int32_t>(n);
    }(small_target.get());
    auto p = spec_params(8);
    kggml_llama_speculative * raw = nullptr;
    ASSERT_EQ(kggml_llama_speculative_create(small_target.get(), small_draft.get(), &p, &raw), KGGML_STATUS_OK);
    SpecPtr spec(raw);
    auto sampler = make_sampler(target_model_.get(), 0.0f);
    const auto prompt = letter_prompt(n_ctx - 3);
    const auto n = static_cast<int32_t>(prompt.size());
    ASSERT_EQ(kggml_llama_decode(small_target.get(), prompt.data(), n, 0, 0, 1), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_speculative_sync(spec.get(), prompt.data(), n), KGGML_STATUS_OK);
    kggml_llama_token pending = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(sampler.get(), small_target.get(), -1, &pending), KGGML_STATUS_OK);
    std::vector<kggml_llama_token> out(17);
    int32_t count = 0;
    int32_t drafted = 0;
    ASSERT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), pending, n, 16, out.data(), 17, &count, &drafted),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    EXPECT_EQ(drafted, n_ctx - n - 2) << "k <= n_ctx - n_past - 2";
    EXPECT_EQ(
        kggml_llama_speculative_step(spec.get(), sampler.get(), pending, n_ctx, 16, out.data(), 17, &count, &drafted),
        KGGML_STATUS_INVALID_ARGUMENT)
        << "n_past is beyond the history";
    const auto full = letter_prompt(n_ctx);
    ASSERT_EQ(kggml_llama_speculative_sync(spec.get(), full.data(), n_ctx), KGGML_STATUS_OK);
    EXPECT_EQ(
        kggml_llama_speculative_step(spec.get(), sampler.get(), pending, n_ctx, 16, out.data(), 17, &count, &drafted),
        KGGML_STATUS_BUFFER_TOO_SMALL);
}

TEST_F(LlamaSpeculativeTest, ASmallOutputCapLimitsTheDraft) {
    auto params = small_context_params();
    params.n_outputs_max = 3;
    auto capped = make_context(target_model_.get(), params);
    auto draft_model = load_model(tiny_model_path());
    auto draft = make_context(draft_model.get(), small_context_params());
    auto p = spec_params(8);
    kggml_llama_speculative * raw = nullptr;
    ASSERT_EQ(kggml_llama_speculative_create(capped.get(), draft.get(), &p, &raw), KGGML_STATUS_OK);
    SpecPtr spec(raw);
    auto s1 = make_sampler(target_model_.get(), 0.0f);
    auto s2 = make_sampler(target_model_.get(), 0.0f);
    const auto prompt = letter_prompt(5);
    const auto expected = plain(target_.get(), s1.get(), prompt, 20);
    const auto run = speculate(spec.get(), capped.get(), s2.get(), prompt, 20);
    EXPECT_EQ(run.tokens, expected);
    EXPECT_LE(run.drafted, run.steps * 2) << "k <= n_outputs_max - 1";
}

TEST_F(LlamaSpeculativeTest, TheTargetsAbortStopsTheDraftAndStepsLeaveTheCachesAsBefore) {
    kggml_llama_context * draft = draft_context(TinyVariant::BASE);
    auto spec = create(draft);
    auto sampler = make_sampler(target_model_.get(), 0.0f);
    const auto prompt = letter_prompt(6);
    ASSERT_EQ(kggml_llama_decode(target_.get(), prompt.data(), 6, 0, 0, 1), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_speculative_sync(spec.get(), prompt.data(), 6), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max(draft), 5) << "sync brings the draft to the target's history";
    kggml_llama_token pending = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(sampler.get(), target_.get(), -1, &pending), KGGML_STATUS_OK);
    std::vector<kggml_llama_token> out(17);
    int32_t count = 0;
    int32_t drafted = 0;

    // The link: the target's flag is the draft's too.
    kggml_llama_request_abort(target_.get());
    EXPECT_EQ(kggml_llama_abort_requested(draft), 1);
#if defined(KGGML_LLAMA_TEST_HOOKS)
    int32_t polled = 0;
    ASSERT_EQ(kggml_llama_test_poll_abort(draft, &polled), KGGML_STATUS_OK);
    EXPECT_EQ(polled, 1) << "the draft's abort callback sees the target's request";
#endif
    EXPECT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), pending, 6, 8, out.data(), 17, &count, &drafted),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(pos_max(target_.get()), 5);
    kggml_llama_clear_abort(target_.get());
    EXPECT_EQ(kggml_llama_abort_requested(draft), 0) << "clear_abort(target) clears the linked flag";

#if defined(KGGML_LLAMA_TEST_HOOKS)
    // An abort that lands inside a draft decode, and one inside the verify decode, return CANCELLED and leave the
    // target at n_past; the draft keeps a prefix of its history.
    ASSERT_EQ(kggml_llama_test_abort_after_polls(draft, 1), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), pending, 6, 8, out.data(), 17, &count, &drafted),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(pos_max(target_.get()), 5);
    EXPECT_LE(pos_max(draft), 6);
    ASSERT_EQ(kggml_llama_test_abort_after_polls(draft, -1), KGGML_STATUS_OK);
    kggml_llama_clear_abort(draft);

    ASSERT_EQ(kggml_llama_test_abort_after_polls(target_.get(), 1), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), pending, 6, 8, out.data(), 17, &count, &drafted),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(pos_max(target_.get()), 5);
    ASSERT_EQ(kggml_llama_test_abort_after_polls(target_.get(), -1), KGGML_STATUS_OK);
    kggml_llama_clear_abort(target_.get());
#endif

    // The engine-level contract: after the cancellations the same step succeeds and matches plain decoding.
    ASSERT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), pending, 6, 8, out.data(), 17, &count, &drafted),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    auto fresh = make_sampler(target_model_.get(), 0.0f);
    const auto expected = plain(target_.get(), fresh.get(), prompt, 1 + count);
    EXPECT_EQ(std::vector<kggml_llama_token>(out.begin(), out.begin() + count),
              std::vector<kggml_llama_token>(expected.begin() + 1, expected.end()));

    // Freeing unlinks the draft.
    spec.reset();
    kggml_llama_request_abort(target_.get());
    EXPECT_EQ(kggml_llama_abort_requested(draft), 0);
    kggml_llama_clear_abort(target_.get());
}

TEST_F(LlamaSpeculativeTest, FreeingOneObjectKeepsTheAbortLinkOfAnotherOnTheSameDraft) {
    kggml_llama_context * draft = draft_context(TinyVariant::BASE);
    auto other_target = make_context(target_model_.get(), small_context_params());
    ASSERT_NE(other_target, nullptr);
    const auto prompt = letter_prompt(6);
    const auto params = spec_params();
    // The second object belongs to another target, then to the same one.
    for (kggml_llama_context * target : {other_target.get(), target_.get()}) {
        auto first = create(draft);
        kggml_llama_speculative * raw = nullptr;
        ASSERT_EQ(kggml_llama_speculative_create(target, draft, &params, &raw), KGGML_STATUS_OK)
            << kggml_llama_last_error();
        const SpecPtr second(raw);
        first.reset();
        kggml_llama_request_abort(target);
        EXPECT_EQ(kggml_llama_speculative_sync(second.get(), prompt.data(), 6), KGGML_STATUS_CANCELLED);
        kggml_llama_clear_abort(target);
        EXPECT_EQ(kggml_llama_speculative_sync(second.get(), prompt.data(), 6), KGGML_STATUS_OK)
            << kggml_llama_last_error();
    }
}

TEST_F(LlamaSpeculativeTest, ObjectsSharingADraftContextDraftFromTheirOwnHistory) {
    kggml_llama_context * draft = draft_context(TinyVariant::BASE);
    auto other_target = make_context(target_model_.get(), small_context_params());
    ASSERT_NE(other_target, nullptr);
    const auto prompt = letter_prompt(12);
    auto other_prompt = prompt;
    for (size_t i = 1; i < other_prompt.size(); ++i) { // the letters in reverse, after BOS
        other_prompt[i] = kTinyLetterBase + 25 - (other_prompt[i] - kTinyLetterBase);
    }
    // The other object leaves a history of the same length, then a shorter one, in the shared draft context.
    for (const int32_t n_other : {12, 6}) {
        SCOPED_TRACE(n_other);
        auto first = create(draft);
        const auto params = spec_params();
        kggml_llama_speculative * raw = nullptr;
        ASSERT_EQ(kggml_llama_speculative_create(other_target.get(), draft, &params, &raw), KGGML_STATUS_OK);
        const SpecPtr second(raw);
        auto sampler = make_sampler(target_model_.get(), 0.0f);
        ASSERT_EQ(kggml_llama_memory_clear(target_.get()), KGGML_STATUS_OK);
        ASSERT_EQ(kggml_llama_decode(target_.get(), prompt.data(), 12, 0, 0, 1), KGGML_STATUS_OK);
        ASSERT_EQ(kggml_llama_speculative_sync(first.get(), prompt.data(), 12), KGGML_STATUS_OK);
        kggml_llama_token pending = -1;
        ASSERT_EQ(kggml_llama_sampler_sample(sampler.get(), target_.get(), -1, &pending), KGGML_STATUS_OK);

        ASSERT_EQ(kggml_llama_speculative_sync(second.get(), other_prompt.data(), n_other), KGGML_STATUS_OK);
        EXPECT_EQ(pos_max(draft), n_other - 1) << "the draft holds the last synced history";

        int32_t n_past = 12;
        std::vector<kggml_llama_token> out(KGGML_LLAMA_SPECULATIVE_MAX_DRAFT + 1);
        for (int i = 0; i < 3; ++i) {
            int32_t count = 0;
            int32_t drafted = 0;
            ASSERT_EQ(kggml_llama_speculative_step(first.get(), sampler.get(), pending, n_past, 16, out.data(),
                                                   static_cast<int32_t>(out.size()), &count, &drafted),
                      KGGML_STATUS_OK)
                << kggml_llama_last_error();
            EXPECT_GT(drafted, 0) << "step " << i;
            EXPECT_EQ(count, drafted + 1) << "a self-draft is always accepted, step " << i;
            n_past += count;
            pending = out[static_cast<size_t>(count - 1)];
        }
    }
}

TEST_F(LlamaSpeculativeTest, AFailingSampleAfterAcceptedDraftsKeepsThem) {
    // Plain greedy decoding of the grammar below delivers t0, t1 and then fails: its third token is banned.
    const auto prompt = letter_prompt(8);
    auto free_run = make_sampler(target_model_.get(), 0.0f);
    const auto t = plain(target_.get(), free_run.get(), prompt, 2);
    const kggml_llama_token banned = t[0] == kTinyLetterBase || t[1] == kTinyLetterBase ? kTinySpaceZ : kTinyLetterBase;
    ASSERT_NE(t[0], banned);
    ASSERT_NE(t[1], banned);
    const std::string grammar =
        "root ::= <[" + std::to_string(t[0]) + "]> <[" + std::to_string(t[1]) + "]> <[" + std::to_string(banned) + "]>";
    const kggml_llama_logit_bias bias{banned, -INFINITY};
    kggml_llama_sampler_params p{};
    kggml_llama_sampler_default_params(&p);
    p.temperature = 0.0f;
    p.grammar = grammar.c_str();
    p.logit_bias = &bias;
    p.n_logit_bias = 1;
    p.n_top_logprobs = 1;
    kggml_llama_sampler * raw = nullptr;
    ASSERT_EQ(kggml_llama_sampler_create(target_model_.get(), &p, &raw), KGGML_STATUS_OK) << kggml_llama_last_error();
    const SamplerPtr sampler(raw);

    auto spec = create(draft_context(TinyVariant::BASE));
    ASSERT_NE(spec, nullptr);
    ASSERT_EQ(kggml_llama_memory_clear(target_.get()), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_decode(target_.get(), prompt.data(), 8, 0, 0, 1), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_speculative_sync(spec.get(), prompt.data(), 8), KGGML_STATUS_OK);
    kggml_llama_token pending = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(sampler.get(), target_.get(), -1, &pending), KGGML_STATUS_OK);
    ASSERT_EQ(pending, t[0]);

    std::vector<kggml_llama_token> out(17, -1);
    int32_t count = 0;
    int32_t drafted = 0;
    ASSERT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), pending, 8, 16, out.data(), 17, &count, &drafted),
              KGGML_STATUS_OK)
        << "the accepted token is lost: " << kggml_llama_last_error();
    EXPECT_GE(drafted, 1);
    ASSERT_EQ(count, 1);
    EXPECT_EQ(out[0], t[1]);
    EXPECT_EQ(pos_max(target_.get()), 8) << "the target holds the prompt and `pending`";
    EXPECT_STREQ(kggml_llama_last_error(), "");

    // The next step continues from the delivered token and reports the failure, as plain decoding does.
    EXPECT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), out[0], 9, 16, out.data(), 17, &count, &drafted),
              KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_EQ(count, 0);
    EXPECT_EQ(pos_max(target_.get()), 8);
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST_F(LlamaSpeculativeTest, ADraftFailureFallsBackToPlainStepsUntilTheNextSync) {
    auto spec = create(draft_context(TinyVariant::BASE));
    auto sampler = make_sampler(target_model_.get(), 0.0f);
    const auto prompt = letter_prompt(6);
    ASSERT_EQ(kggml_llama_decode(target_.get(), prompt.data(), 6, 0, 0, 1), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_speculative_sync(spec.get(), prompt.data(), 6), KGGML_STATUS_OK);
    kggml_llama_token pending = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(sampler.get(), target_.get(), -1, &pending), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_test_speculative_fail_draft(spec.get(), 1), KGGML_STATUS_OK);
    std::vector<kggml_llama_token> out(17);
    int32_t count = 0;
    int32_t drafted = 0;
    ASSERT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), pending, 6, 8, out.data(), 17, &count, &drafted),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    EXPECT_EQ(drafted, 0);
    EXPECT_EQ(count, 1);
    int32_t drafting = -1;
    int32_t history = -1;
    ASSERT_EQ(kggml_llama_test_speculative_drafting(spec.get(), &drafting, &history), KGGML_STATUS_OK);
    EXPECT_EQ(drafting, 0);
    EXPECT_EQ(history, 0) << "the failed draft was emptied";
    ASSERT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), out[0], 7, 8, out.data(), 17, &count, &drafted),
              KGGML_STATUS_OK);
    EXPECT_EQ(drafted, 0) << "drafting stays off for the rest of the generation";

    // A sync turns it back on.
    const auto run = speculate(spec.get(), target_.get(), sampler.get(), prompt, 10);
    EXPECT_GT(run.drafted, 0);

    // A failing sync is not an error either.
    ASSERT_EQ(kggml_llama_test_speculative_fail_draft(spec.get(), 1), KGGML_STATUS_OK);
    const std::vector<kggml_llama_token> other = {kTinyBos, kTinySpaceZ, kTinySpaceAb}; // must be decoded on the draft
    EXPECT_EQ(kggml_llama_speculative_sync(spec.get(), other.data(), 3), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_test_speculative_drafting(spec.get(), &drafting, &history), KGGML_STATUS_OK);
    EXPECT_EQ(drafting, 0);
}
#endif

TEST_F(LlamaSpeculativeTest, EverySampleOfAStepKeepsItsLogprobRecord) {
    auto spec = create(draft_context(TinyVariant::BASE));
    auto sampler = make_sampler(target_model_.get(), 0.0f, 42, 3);
    const auto prompt = letter_prompt(6);
    ASSERT_EQ(kggml_llama_decode(target_.get(), prompt.data(), 6, 0, 0, 1), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_speculative_sync(spec.get(), prompt.data(), 6), KGGML_STATUS_OK);
    kggml_llama_token pending = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(sampler.get(), target_.get(), -1, &pending), KGGML_STATUS_OK);
    std::vector<kggml_llama_token> out(17);
    int32_t count = 0;
    int32_t drafted = 0;
    ASSERT_EQ(kggml_llama_speculative_step(spec.get(), sampler.get(), pending, 6, 8, out.data(), 17, &count, &drafted),
              KGGML_STATUS_OK);
    ASSERT_GT(count, 1);
    for (int32_t r = 0; r < count; ++r) {
        float lp = 0.0f;
        std::vector<kggml_llama_token> top(3);
        std::vector<float> top_lp(3);
        int32_t n = 0;
        ASSERT_EQ(kggml_llama_sampler_get_logprobs(sampler.get(), r, &lp, top.data(), top_lp.data(), 3, &n),
                  KGGML_STATUS_OK)
            << r;
        EXPECT_EQ(top[0], out[static_cast<size_t>(r)]) << "greedy samples the most likely token";
        EXPECT_FLOAT_EQ(lp, top_lp[0]);
    }
    float lp = 0.0f;
    int32_t n = 0;
    EXPECT_EQ(kggml_llama_sampler_get_logprobs(sampler.get(), count, &lp, nullptr, nullptr, 0, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    // After a step only idx = -1 is left (the outputs were consumed).
    kggml_llama_token t = -1;
    EXPECT_EQ(kggml_llama_sampler_sample(sampler.get(), target_.get(), 0, &t), KGGML_STATUS_INVALID_ARGUMENT);
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST_F(LlamaSpeculativeTest, FreeingReleasesEveryObject) {
    const int64_t before = kggml_llama_test_live_objects();
    {
        auto spec = create(draft_context(TinyVariant::ALT_WEIGHTS));
        EXPECT_GT(kggml_llama_test_live_objects(), before);
        auto sampler = make_sampler(target_model_.get(), 0.0f);
        const auto run = speculate(spec.get(), target_.get(), sampler.get(), letter_prompt(4), 12);
        EXPECT_EQ(run.tokens.size(), 12U);
    }
    draft_contexts_.clear();
    draft_models_.clear();
    EXPECT_EQ(kggml_llama_test_live_objects(), before);
    kggml_llama_speculative_free(nullptr);
}
#endif

} // namespace
