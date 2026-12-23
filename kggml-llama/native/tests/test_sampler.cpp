// Sampler chains and GBNF grammar constraints.
#include "fixtures.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <string>
#include <vector>

// LeakSanitizer is on in the Linux ASan builds (scripts/ci/sanitizers/env.sh; Apple's has none).
#if defined(__linux__) && defined(__SANITIZE_ADDRESS__)
#    define KGGML_TEST_LSAN 1
#elif defined(__linux__) && defined(__has_feature)
#    if __has_feature(address_sanitizer)
#        define KGGML_TEST_LSAN 1
#    endif
#endif
#ifdef KGGML_TEST_LSAN
#    include <sanitizer/lsan_interface.h>
#endif

using namespace kggml::test;

namespace {

class LlamaSamplerTest : public ::testing::Test {
protected:
    void SetUp() override {
        model_ = load_tiny_model();
        ASSERT_TRUE(model_);
        ctx_ = make_context(model_.get(), small_context_params());
        ASSERT_TRUE(ctx_);
    }

    SamplerPtr make(const kggml_llama_sampler_params & p) {
        kggml_llama_sampler * s = nullptr;
        EXPECT_EQ(kggml_llama_sampler_create(model_.get(), &p, &s), KGGML_STATUS_OK) << kggml_llama_last_error();
        return SamplerPtr(s);
    }

    static kggml_llama_sampler_params greedy(const char * grammar = nullptr) {
        kggml_llama_sampler_params p{};
        kggml_llama_sampler_default_params(&p);
        p.temperature = 0.0f;
        p.grammar = grammar;
        return p;
    }

    std::string piece(kggml_llama_token t) {
        char buf[32];
        int32_t len = 0;
        EXPECT_EQ(kggml_llama_token_to_piece(model_.get(), t, 0, buf, sizeof(buf), &len), KGGML_STATUS_OK);
        return std::string(buf, static_cast<size_t>(len));
    }

    /// Greedy-generates up to `max` tokens (stopping at EOG) and returns the text.
    std::string generate(kggml_llama_sampler * s, int32_t max, bool * hit_eog = nullptr) {
        const auto prompt = letter_prompt(4);
        EXPECT_EQ(kggml_llama_memory_clear(ctx_.get()), KGGML_STATUS_OK);
        EXPECT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_OK);
        int32_t pos = 4;
        std::string out;
        if (hit_eog != nullptr) *hit_eog = false;
        for (int32_t i = 0; i < max; ++i) {
            kggml_llama_token t = -1;
            const kggml_status st = kggml_llama_sampler_sample(s, ctx_.get(), -1, &t);
            EXPECT_EQ(st, KGGML_STATUS_OK) << kggml_llama_last_error();
            if (st != KGGML_STATUS_OK) break;
            if (kggml_llama_token_is_eog(model_.get(), t) == 1) {
                if (hit_eog != nullptr) *hit_eog = true;
                break;
            }
            out += piece(t);
            EXPECT_EQ(kggml_llama_decode(ctx_.get(), &t, 1, pos++, 0, 1), KGGML_STATUS_OK);
        }
        return out;
    }

    ModelPtr model_;
    ContextPtr ctx_;
};

} // namespace

TEST_F(LlamaSamplerTest, SampleRequiresLogits) {
    auto s = make(greedy());
    kggml_llama_token t = 0;
    EXPECT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_INVALID_ARGUMENT);
    const auto prompt = letter_prompt(3);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 3, 0, 0, 1), KGGML_STATUS_OK);
    // idx >= 0 numbers the outputs of the last decode (#299): logits_last = 1 has exactly one, idx 0.
    EXPECT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), 1, &t), KGGML_STATUS_INVALID_ARGUMENT) << "one output";
    EXPECT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -2, &t), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("out of range"), std::string::npos)
        << kggml_llama_last_error();
    EXPECT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
    EXPECT_GE(t, 0);
    EXPECT_LT(t, kTinyVocab);
}

TEST_F(LlamaSamplerTest, IndexZeroIsTheLastTokenOfALogitsLastDecode) {
    auto s = make(greedy());
    const auto prompt = letter_prompt(5);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 5, 0, 0, 1), KGGML_STATUS_OK);
    kggml_llama_token last = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &last), KGGML_STATUS_OK);
    kggml_llama_token zero = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), 0, &zero), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(zero, last);
    // A removal invalidates the outputs.
    ASSERT_EQ(kggml_llama_memory_seq_rm(ctx_.get(), 0, 4, -1), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), 0, &zero), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(LlamaSamplerTest, GreedyIsArgmaxAndDeterministic) {
    auto s = make(greedy());
    const auto prompt = letter_prompt(5);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 5, 0, 0, 1), KGGML_STATUS_OK);
    const auto logits = last_logits(ctx_.get());
    kggml_llama_token best = 0;
    for (int32_t i = 1; i < kTinyVocab; ++i) {
        if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)]) best = i;
    }
    kggml_llama_token t = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
    EXPECT_EQ(t, best);
}

TEST_F(LlamaSamplerTest, SeededSamplingIsReproducible) {
    kggml_llama_sampler_params p{};
    kggml_llama_sampler_default_params(&p);
    p.seed = 1234;
    p.temperature = 1.5f;
    p.repeat_penalty = 1.1f;
    auto a = make(p);
    auto b = make(p);
    EXPECT_EQ(generate(a.get(), 12), generate(b.get(), 12));
}

TEST_F(LlamaSamplerTest, GrammarConstrainsOutputToTheLanguage) {
    // A JSON-ish object over the tiny alphabet: {"<letters>"} followed by end of generation.
    const char * gbnf = R"(root ::= "{" "\"" [a-z]+ "\"" "}")";
    for (const float temperature : {0.0f, 0.9f}) {
        kggml_llama_sampler_params p = greedy(gbnf);
        p.temperature = temperature;
        p.seed = 7;
        auto s = make(p);
        bool eog = false;
        const std::string text = generate(s.get(), 40, &eog);
        ASSERT_GE(text.size(), 4u) << text;
        EXPECT_EQ(text.front(), '{') << text;
        EXPECT_EQ(text[1], '"') << text;
        if (eog) {
            EXPECT_EQ(text.substr(text.size() - 2), "\"}") << text;
        }
        for (size_t i = 2; i + 2 < text.size(); ++i) {
            EXPECT_TRUE(text[i] >= 'a' && text[i] <= 'z') << text;
        }
    }
}

TEST_F(LlamaSamplerTest, FiniteGrammarEndsWithEndOfGeneration) {
    auto s = make(greedy(R"(root ::= "ab")"));
    bool eog = false;
    EXPECT_EQ(generate(s.get(), 10, &eog), "ab");
    EXPECT_TRUE(eog) << "a completed grammar admits only end-of-generation tokens";

    // Reset restarts the grammar.
    ASSERT_EQ(kggml_llama_sampler_reset(s.get()), KGGML_STATUS_OK);
    EXPECT_EQ(generate(s.get(), 10, &eog), "ab");
}

TEST_F(LlamaSamplerTest, InvalidGrammarsAreRejected) {
    kggml_llama_sampler * s = nullptr;
    auto p = greedy("root ::= (");
    EXPECT_EQ(kggml_llama_sampler_create(model_.get(), &p, &s), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("GBNF"), std::string::npos);
    p = greedy(R"(start ::= "a")");
    EXPECT_EQ(kggml_llama_sampler_create(model_.get(), &p, &s), KGGML_STATUS_INVALID_ARGUMENT) << "no 'root' rule";
    p.grammar_root = "start";
    ASSERT_EQ(kggml_llama_sampler_create(model_.get(), &p, &s), KGGML_STATUS_OK) << kggml_llama_last_error();
    kggml_llama_sampler_free(s);
    s = nullptr;
    // Found by fuzz_llama_grammar: only the first definition of "x", replaced by the second, refers to the root symbol.
    // It is known but has no rule, and llama.cpp read past its rule list.
    p = greedy("x ::= start\nx ::= \"a\"");
    p.grammar_root = "start";
    EXPECT_EQ(kggml_llama_sampler_create(model_.get(), &p, &s), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("undefined root symbol 'start'"), std::string::npos);
    const char * trigger = "a";
    p.grammar_lazy = 1;
    p.grammar_trigger_patterns = &trigger;
    p.n_grammar_trigger_patterns = 1;
    EXPECT_EQ(kggml_llama_sampler_create(model_.get(), &p, &s), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(s, nullptr);
    p = greedy();
    p.repeat_penalty = 0.0f;
    EXPECT_EQ(kggml_llama_sampler_create(model_.get(), &p, &s), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(s, nullptr);
}

TEST_F(LlamaSamplerTest, AcceptRejectsTokensOutsideTheGrammar) {
    auto s = make(greedy(R"(root ::= "ab")"));
    const kggml_llama_token a = kTinyLetterBase + 0;
    const kggml_llama_token b = kTinyLetterBase + 1;
    const kggml_llama_token z = kTinyLetterBase + 25;
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), z, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), kTinyEos, 1), KGGML_STATUS_INVALID_ARGUMENT)
        << "EOG before the grammar is complete must be rejected, not abort the process";
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), z, 0), KGGML_STATUS_OK) << "prompt tokens bypass the grammar";
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), kTinyVocab, 0), KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(kggml_llama_sampler_accept(s.get(), a, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    ASSERT_EQ(kggml_llama_sampler_accept(s.get(), b, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), a, 1), KGGML_STATUS_INVALID_ARGUMENT) << "grammar complete";

    // The grammar is now complete: sampling yields end of generation.
    const auto prompt = letter_prompt(3);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 3, 0, 0, 1), KGGML_STATUS_OK);
    kggml_llama_token t = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(kggml_llama_token_is_eog(model_.get(), t), 1) << t;
}

TEST_F(LlamaSamplerTest, ALazyGrammarStartsAtItsTriggerToken) {
    const kggml_llama_token a = kTinyLetterBase + 0;
    const kggml_llama_token b = kTinyLetterBase + 1;
    const kggml_llama_token q = kTinyLetterBase + 16;
    const kggml_llama_token z = kTinyLetterBase + 25;
    auto p = greedy(R"(root ::= "q" "ab")");
    p.grammar_lazy = 1;
    p.grammar_trigger_tokens = &q;
    p.n_grammar_trigger_tokens = 1;
    auto s = make(p);
    ASSERT_NE(s, nullptr);
    // Free text until the trigger.
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), z, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), a, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), q, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), z, 1), KGGML_STATUS_INVALID_ARGUMENT) << "constrained now";
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), a, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), b, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
    // Reset waits for the trigger again.
    ASSERT_EQ(kggml_llama_sampler_reset(s.get()), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), z, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
}

TEST_F(LlamaSamplerTest, ALazyGrammarStartsWhereItsPatternMatches) {
    const kggml_llama_token a = kTinyLetterBase + 0;
    const kggml_llama_token m = kTinyLetterBase + 12;
    const kggml_llama_token x = kTinyLetterBase + 23;
    const kggml_llama_token y = kTinyLetterBase + 24;
    const kggml_llama_token z = kTinyLetterBase + 25;
    const char * patterns[] = {"xy"};
    auto p = greedy(R"(root ::= "xy" [a-c]+)");
    p.grammar_lazy = 1;
    p.grammar_trigger_patterns = patterns;
    p.n_grammar_trigger_patterns = 1;
    auto s = make(p);
    ASSERT_NE(s, nullptr);
    for (const kggml_llama_token t : {m, z, x, y}) {
        EXPECT_EQ(kggml_llama_sampler_accept(s.get(), t, 1), KGGML_STATUS_OK) << t << ": " << kggml_llama_last_error();
    }
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), z, 1), KGGML_STATUS_INVALID_ARGUMENT) << "constrained after xy";
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), a, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
}

TEST_F(LlamaSamplerTest, APrefillStartsTheGrammarPastItsTokens) {
    const kggml_llama_token a = kTinyLetterBase + 0;
    const kggml_llama_token b = kTinyLetterBase + 1;
    const kggml_llama_token q = kTinyLetterBase + 16;
    const kggml_llama_token z = kTinyLetterBase + 25;
    auto p = greedy(R"(root ::= "q" "ab")");
    p.grammar_prefill = &q;
    p.n_grammar_prefill = 1;
    auto s = make(p);
    ASSERT_NE(s, nullptr);
    bool eog = false;
    EXPECT_EQ(generate(s.get(), 10, &eog), "ab");
    EXPECT_TRUE(eog);
    ASSERT_EQ(kggml_llama_sampler_reset(s.get()), KGGML_STATUS_OK) << kggml_llama_last_error();
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), a, 1), KGGML_STATUS_OK) << "prefilled again after a reset";
    EXPECT_EQ(kggml_llama_sampler_accept(s.get(), b, 1), KGGML_STATUS_OK) << kggml_llama_last_error();

    // A prefill the grammar does not admit is an invalid argument.
    kggml_llama_sampler * bad = nullptr;
    p.grammar_prefill = &z;
    EXPECT_EQ(kggml_llama_sampler_create(model_.get(), &p, &bad), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(bad, nullptr);
}

TEST_F(LlamaSamplerTest, LazyGrammarParametersAreValidated) {
    const kggml_llama_token q = kTinyLetterBase + 16;
    const kggml_llama_token outside = kTinyVocab;
    const char * good[] = {"q"};
    const char * broken[] = {"("};
    const char * null_pattern[] = {nullptr};
    const auto lazy = [&]() {
        auto p = greedy(R"(root ::= "q")");
        p.grammar_lazy = 1;
        p.grammar_trigger_patterns = good;
        p.n_grammar_trigger_patterns = 1;
        return p;
    };
    std::vector<kggml_llama_sampler_params> invalid;
    auto p = lazy();
    p.grammar_lazy = 2;
    invalid.push_back(p);
    p = lazy();
    p.n_grammar_trigger_patterns = 0;
    invalid.push_back(p); // lazy without a trigger
    p = lazy();
    p.grammar = nullptr;
    invalid.push_back(p); // lazy without a grammar
    p = lazy();
    p.grammar_trigger_patterns = nullptr;
    invalid.push_back(p);
    p = lazy();
    p.grammar_trigger_patterns = null_pattern;
    invalid.push_back(p);
    p = lazy();
    p.n_grammar_trigger_patterns = -1;
    invalid.push_back(p);
    p = lazy();
    p.grammar_trigger_tokens = &outside;
    p.n_grammar_trigger_tokens = 1;
    invalid.push_back(p);
    p = lazy();
    p.n_grammar_trigger_tokens = 1;
    invalid.push_back(p); // NULL tokens
    p = lazy();
    p.n_grammar_trigger_patterns = KGGML_LLAMA_MAX_GRAMMAR_TRIGGERS + 1;
    invalid.push_back(p);
    p = greedy(R"(root ::= "q")");
    p.n_grammar_prefill = 1;
    invalid.push_back(p); // NULL prefill
    p.grammar_prefill = &outside;
    invalid.push_back(p);
    p = greedy();
    p.grammar_prefill = &q;
    p.n_grammar_prefill = 1;
    invalid.push_back(p); // prefill without a grammar
    for (size_t i = 0; i < invalid.size(); ++i) {
        kggml_llama_sampler * s = nullptr;
        EXPECT_EQ(kggml_llama_sampler_create(model_.get(), &invalid[i], &s), KGGML_STATUS_INVALID_ARGUMENT) << i;
        EXPECT_EQ(s, nullptr) << i;
    }
    {
        // An invalid trigger pattern: llama.cpp's llama_sampler_init_grammar_impl news its context, then
        // llama_grammar_init_impl throws std::regex_error and the context is never freed (pinned b12816), which
        // kggml_llama.cpp cannot reach. LeakSanitizer ignores only the allocations of this one call (#482), so any
        // other grammar sampler leak still fails the ASan run.
        p = lazy();
        p.grammar_trigger_patterns = broken;
#ifdef KGGML_TEST_LSAN
        __lsan_disable();
#endif
        kggml_llama_sampler * s = nullptr;
        const auto status = kggml_llama_sampler_create(model_.get(), &p, &s);
#ifdef KGGML_TEST_LSAN
        __lsan_enable();
#endif
        EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT) << "an invalid trigger pattern";
        EXPECT_EQ(s, nullptr);
    }
    EXPECT_NE(make(lazy()), nullptr);
}

TEST_F(LlamaSamplerTest, SamplerAndContextMustShareTheModel) {
    auto other = load_tiny_model();
    ASSERT_TRUE(other);
    kggml_llama_sampler * s = nullptr;
    const auto p = greedy();
    ASSERT_EQ(kggml_llama_sampler_create(other.get(), &p, &s), KGGML_STATUS_OK);
    SamplerPtr sampler(s);
    const auto prompt = letter_prompt(3);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 3, 0, 0, 1), KGGML_STATUS_OK);
    kggml_llama_token t = 0;
    EXPECT_EQ(kggml_llama_sampler_sample(s, ctx_.get(), -1, &t), KGGML_STATUS_INVALID_ARGUMENT);
}

namespace {

/// Seeded / greedy generations of the tiny model with the classic options (#298 golden ids): `n` tokens after
/// letter_prompt(5), EOG included, decoding each sampled token.
std::vector<kggml_llama_token> classic_ids(kggml_llama_model * model, kggml_llama_context * ctx,
                                           const kggml_llama_sampler_params & p, int32_t n) {
    kggml_llama_sampler * raw = nullptr;
    EXPECT_EQ(kggml_llama_sampler_create(model, &p, &raw), KGGML_STATUS_OK) << kggml_llama_last_error();
    SamplerPtr s(raw);
    const auto prompt = letter_prompt(5);
    EXPECT_EQ(kggml_llama_memory_clear(ctx), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_decode(ctx, prompt.data(), 5, 0, 0, 1), KGGML_STATUS_OK);
    std::vector<kggml_llama_token> ids;
    int32_t pos = 5;
    for (int32_t i = 0; i < n; ++i) {
        kggml_llama_token t = -1;
        EXPECT_EQ(kggml_llama_sampler_sample(s.get(), ctx, -1, &t), KGGML_STATUS_OK) << kggml_llama_last_error();
        ids.push_back(t);
        EXPECT_EQ(kggml_llama_decode(ctx, &t, 1, pos++, 0, 1), KGGML_STATUS_OK);
    }
    return ids;
}

} // namespace

TEST_F(LlamaSamplerTest, ClassicOptionsKeepTheirGoldenIds) {
    kggml_llama_sampler_params sampled{};
    kggml_llama_sampler_default_params(&sampled);
    sampled.seed = 42;
    sampled.temperature = 1.2f;
    kggml_llama_sampler_params penalized = sampled;
    penalized.repeat_penalty = 1.3f;
    kggml_llama_sampler_params argmax{};
    kggml_llama_sampler_default_params(&argmax);
    argmax.temperature = 0.0f;
    argmax.repeat_penalty = 1.5f;
    // Recorded with the sampler of 0.3.0 (before #298) on Linux x86_64. Other hosts may round the tiny model's logits
    // differently, so they only compare the chains (DefaultChainsAreUnchanged) and the run-to-run determinism.
    const std::vector<std::vector<kggml_llama_token>> golden = {
        {27, 254, 158, 250, 89, 117, 89, 131, 153, 203, 15, 65},
        {27, 254, 158, 250, 70, 191, 286, 230, 81, 10, 263, 277},
        {254, 101, 263, 181, 235, 140, 228, 176, 262, 125, 2, 209},
    };
    const std::vector<const kggml_llama_sampler_params *> params = {&sampled, &penalized, &argmax};
    for (size_t i = 0; i < params.size(); ++i) {
        const auto ids = classic_ids(model_.get(), ctx_.get(), *params[i], 12);
        EXPECT_EQ(ids, classic_ids(model_.get(), ctx_.get(), *params[i], 12)) << "configuration " << i;
#if defined(__linux__) && defined(__x86_64__)
        EXPECT_EQ(ids, golden[i]) << "configuration " << i;
#else
        (void) golden;
#endif
    }
}

// ---------------------------------------------------------------------------------------------------------------
// #298: advanced samplers and log-probabilities
// ---------------------------------------------------------------------------------------------------------------

namespace {

std::string chain_of(kggml_llama_sampler * s) {
    char buf[512];
    size_t len = 0;
    EXPECT_EQ(kggml_llama_test_sampler_chain(s, buf, sizeof(buf), &len), KGGML_STATUS_OK) << kggml_llama_last_error();
    return std::string(buf, len);
}

/// Samples `n` tokens with an existing sampler after letter_prompt(5), decoding each one.
std::vector<kggml_llama_token> ids_after(kggml_llama_context * ctx, kggml_llama_sampler * s, int32_t n) {
    const auto prompt = letter_prompt(5);
    EXPECT_EQ(kggml_llama_memory_clear(ctx), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_decode(ctx, prompt.data(), 5, 0, 0, 1), KGGML_STATUS_OK);
    std::vector<kggml_llama_token> ids;
    for (int32_t i = 0; i < n; ++i) {
        kggml_llama_token t = -1;
        EXPECT_EQ(kggml_llama_sampler_sample(s, ctx, -1, &t), KGGML_STATUS_OK) << kggml_llama_last_error();
        ids.push_back(t);
        EXPECT_EQ(kggml_llama_decode(ctx, &t, 1, 5 + i, 0, 1), KGGML_STATUS_OK);
    }
    return ids;
}

kggml_llama_sampler_params defaults() {
    kggml_llama_sampler_params p{};
    kggml_llama_sampler_default_params(&p);
    return p;
}

/// Every #298 sampler on (the chain then shows which ones the mode keeps).
kggml_llama_sampler_params everything_on() {
    static const kggml_llama_logit_bias kBias[] = {{kTinyLetterBase, 0.5f}};
    kggml_llama_sampler_params p = defaults();
    p.seed = 9;
    p.repeat_penalty = 1.1f;
    p.frequency_penalty = 0.2f;
    p.presence_penalty = 0.3f;
    p.logit_bias = kBias;
    p.n_logit_bias = 1;
    p.dry_multiplier = 0.8f;
    p.xtc_probability = 0.5f;
    p.typical_p = 0.9f;
    p.top_n_sigma = 1.5f;
    p.dynatemp_range = 0.3f;
    return p;
}

} // namespace

TEST_F(LlamaSamplerTest, DefaultChainsAreUnchanged) {
    auto p = defaults();
    EXPECT_EQ(chain_of(make(p).get()), "top-k,top-p,min-p,temp,dist");
    p.repeat_penalty = 1.2f;
    EXPECT_EQ(chain_of(make(p).get()), "penalties,top-k,top-p,min-p,temp,dist");
    p.temperature = 0.0f;
    EXPECT_EQ(chain_of(make(p).get()), "penalties,greedy");
    p.repeat_penalty = 1.0f;
    EXPECT_EQ(chain_of(make(p).get()), "greedy");
    // NULL params are the defaults too.
    kggml_llama_sampler * raw = nullptr;
    ASSERT_EQ(kggml_llama_sampler_create(model_.get(), nullptr, &raw), KGGML_STATUS_OK);
    SamplerPtr s(raw);
    EXPECT_EQ(chain_of(s.get()), "top-k,top-p,min-p,temp,dist");
}

TEST_F(LlamaSamplerTest, ChainOrderPerMode) {
    auto p = everything_on();
    EXPECT_EQ(chain_of(make(p).get()),
              "logit-bias,penalties,dry,top-n-sigma,top-k,typical,top-p,min-p,xtc,temp-ext,dist");
    p.mirostat = KGGML_LLAMA_MIROSTAT_V1;
    EXPECT_EQ(chain_of(make(p).get()), "logit-bias,penalties,dry,temp,mirostat");
    p.mirostat = KGGML_LLAMA_MIROSTAT_V2;
    EXPECT_EQ(chain_of(make(p).get()), "logit-bias,penalties,dry,temp,mirostat-v2");
    p.mirostat = KGGML_LLAMA_MIROSTAT_OFF;
    p.temperature = 0.0f;
    EXPECT_EQ(chain_of(make(p).get()), "logit-bias,penalties,dry,greedy");
}

TEST_F(LlamaSamplerTest, NegativeRepeatWindowIsRejected) {
    // #387 B054: -1 was accepted and llama.cpp then clamped it to an empty window, disabling every penalty.
    auto p = defaults();
    p.repeat_penalty = 1.3f;
    p.repeat_last_n = -1;
    kggml_llama_sampler * s = nullptr;
    EXPECT_EQ(kggml_llama_sampler_create(model_.get(), &p, &s), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(s, nullptr);
}

TEST_F(LlamaSamplerTest, EachSamplerAppearsExactlyWhenEnabled) {
    const auto with = [&](auto && change) {
        auto p = defaults();
        change(p);
        return chain_of(make(p).get());
    };
    EXPECT_EQ(with([](auto & p) { p.frequency_penalty = 0.5f; }), "penalties,top-k,top-p,min-p,temp,dist");
    EXPECT_EQ(with([](auto & p) { p.presence_penalty = 0.5f; }), "penalties,top-k,top-p,min-p,temp,dist");
    EXPECT_EQ(with([](auto & p) {
                  p.presence_penalty = 0.5f;
                  p.repeat_last_n = 0;
              }),
              "top-k,top-p,min-p,temp,dist")
        << "an empty window turns the penalties off";
    EXPECT_EQ(with([](auto & p) { p.dry_multiplier = 1.0f; }), "dry,top-k,top-p,min-p,temp,dist");
    EXPECT_EQ(with([](auto & p) {
                  p.dry_multiplier = 1.0f;
                  p.dry_penalty_last_n = 0;
              }),
              "top-k,top-p,min-p,temp,dist");
    EXPECT_EQ(with([](auto & p) { p.xtc_probability = 0.3f; }), "top-k,top-p,min-p,xtc,temp,dist");
    EXPECT_EQ(with([](auto & p) { p.typical_p = 0.5f; }), "top-k,typical,top-p,min-p,temp,dist");
    EXPECT_EQ(with([](auto & p) { p.top_n_sigma = 2.0f; }), "top-n-sigma,top-k,top-p,min-p,temp,dist");
    EXPECT_EQ(with([](auto & p) { p.dynatemp_range = 0.5f; }), "top-k,top-p,min-p,temp-ext,dist");
    EXPECT_EQ(with([](auto & p) { p.mirostat = KGGML_LLAMA_MIROSTAT_V2; }), "temp,mirostat-v2");
    EXPECT_EQ(with([](auto & p) { p.n_top_logprobs = 5; }), "top-k,top-p,min-p,temp,dist")
        << "log-probabilities do not change the chain";
}

TEST_F(LlamaSamplerTest, CreateValidatesEveryField) {
    const kggml_llama_logit_bias out_of_vocab[] = {{kTinyVocab, 1.0f}};
    const kggml_llama_logit_bias negative_id[] = {{-1, 1.0f}};
    const kggml_llama_logit_bias nan_bias[] = {{5, std::nanf("")}};
    const kggml_llama_logit_bias plus_inf[] = {{5, INFINITY}};
    const kggml_llama_logit_bias ban_eos[] = {{kTinyEos, -INFINITY}};
    const char * empty_breaker[] = {""};
    const char * null_breaker[] = {nullptr};
    const auto rejected = [&](auto && change, const char * fragment) {
        auto p = defaults();
        change(p);
        kggml_llama_sampler * s = nullptr;
        EXPECT_EQ(kggml_llama_sampler_create(model_.get(), &p, &s), KGGML_STATUS_INVALID_ARGUMENT) << fragment;
        EXPECT_EQ(s, nullptr);
        EXPECT_NE(std::string(kggml_llama_last_error()).find(fragment), std::string::npos)
            << kggml_llama_last_error() << " lacks " << fragment;
        kggml_llama_sampler_free(s);
    };
    rejected([](auto & p) { p.frequency_penalty = NAN; }, "frequency_penalty");
    rejected([](auto & p) { p.presence_penalty = INFINITY; }, "presence_penalty");
    rejected([](auto & p) { p.presence_penalty = -1e10f; }, "presence_penalty");
    rejected([](auto & p) { p.frequency_penalty = 100.5f; }, "frequency_penalty");
    rejected([](auto & p) { p.n_logit_bias = -1; }, "n_logit_bias");
    rejected([](auto & p) { p.n_logit_bias = 1; }, "n_logit_bias");
    rejected([&](auto & p) { p.logit_bias = out_of_vocab, p.n_logit_bias = 1; }, "out of range");
    rejected([&](auto & p) { p.logit_bias = negative_id, p.n_logit_bias = 1; }, "out of range");
    rejected([&](auto & p) { p.logit_bias = nan_bias, p.n_logit_bias = 1; }, "NaN or +infinity");
    const kggml_llama_logit_bias repeated[] = {{7, 1e4f}, {9, 0.0f}, {7, 1e4f}};
    rejected([&](auto & p) { p.logit_bias = repeated, p.n_logit_bias = 3; }, "more than once");
    rejected([&](auto & p) { p.logit_bias = plus_inf, p.n_logit_bias = 1; }, "NaN or +infinity");
    rejected(
        [&](auto & p) {
            p.logit_bias = ban_eos;
            p.n_logit_bias = 1;
            p.grammar = R"(root ::= "ab")";
        },
        "end-of-generation");
    rejected([](auto & p) { p.dry_multiplier = -1.0f; }, "dry_multiplier");
    rejected([](auto & p) { p.dry_multiplier = 1.0f, p.dry_base = 0.5f; }, "dry_base");
    rejected([](auto & p) { p.dry_allowed_length = -1; }, "dry_allowed_length");
    rejected([](auto & p) { p.dry_penalty_last_n = -1; }, "dry_penalty_last_n");
    rejected([](auto & p) { p.n_dry_sequence_breakers = 65; }, "n_dry_sequence_breakers");
    rejected([](auto & p) { p.n_dry_sequence_breakers = 1; }, "n_dry_sequence_breakers");
    rejected([&](auto & p) { p.dry_sequence_breakers = empty_breaker, p.n_dry_sequence_breakers = 1; }, "empty");
    rejected([&](auto & p) { p.dry_sequence_breakers = null_breaker, p.n_dry_sequence_breakers = 1; }, "empty");
    rejected([](auto & p) { p.xtc_probability = 1.5f; }, "xtc_probability");
    rejected([](auto & p) { p.xtc_probability = 0.5f, p.xtc_threshold = 0.6f; }, "xtc_threshold");
    rejected([](auto & p) { p.xtc_probability = 0.5f, p.xtc_threshold = 0.0f; }, "xtc_threshold");
    rejected([](auto & p) { p.typical_p = 0.0f; }, "typical_p");
    rejected([](auto & p) { p.typical_p = 1.5f; }, "typical_p");
    rejected([](auto & p) { p.top_n_sigma = NAN; }, "top_n_sigma");
    rejected([](auto & p) { p.dynatemp_range = -0.1f; }, "dynatemp_range");
    rejected([](auto & p) { p.dynatemp_exponent = 0.0f; }, "dynatemp_exponent");
    rejected([](auto & p) { p.mirostat = 3; }, "mirostat");
    rejected([](auto & p) { p.mirostat = KGGML_LLAMA_MIROSTAT_V1, p.mirostat_tau = 0.0f; }, "mirostat_tau");
    rejected([](auto & p) { p.mirostat = KGGML_LLAMA_MIROSTAT_V2, p.mirostat_eta = -1.0f; }, "mirostat_eta");
    rejected([](auto & p) { p.mirostat = KGGML_LLAMA_MIROSTAT_V2, p.temperature = 0.0f; }, "greedy");
    rejected([](auto & p) { p.n_top_logprobs = -1; }, "n_top_logprobs");
    rejected([](auto & p) { p.n_top_logprobs = KGGML_LLAMA_MAX_TOP_LOGPROBS + 1; }, "n_top_logprobs");

    // Accepted boundaries: -inf bans (no grammar), XTC threshold 0.5, typical_p 1, the inactive-field values.
    auto p = defaults();
    const kggml_llama_logit_bias ban[] = {{kTinyEos, -INFINITY}};
    p.logit_bias = ban;
    p.n_logit_bias = 1;
    p.xtc_probability = 1.0f;
    p.xtc_threshold = 0.5f;
    p.n_top_logprobs = KGGML_LLAMA_MAX_TOP_LOGPROBS;
    make(p);
    // Huge windows are clamped to KGGML_LLAMA_MAX_PENALTY_LAST_N instead of allocating gigabytes.
    p = defaults();
    p.repeat_penalty = 1.1f;
    p.repeat_last_n = INT32_MAX;
    p.dry_multiplier = 1.0f;
    p.dry_penalty_last_n = INT32_MAX;
    EXPECT_EQ(chain_of(make(p).get()), "penalties,dry,top-k,top-p,min-p,temp,dist");
    p = defaults();
    p.xtc_threshold = 0.9f; // ignored while XTC is off
    p.dry_base = 0.0f;      // ignored while DRY is off
    p.mirostat_tau = 0.0f;  // ignored while mirostat is off
    make(p);
}

TEST_F(LlamaSamplerTest, LogitBiasBansAndForcesTokens) {
    const auto prompt = letter_prompt(5);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 5, 0, 0, 1), KGGML_STATUS_OK);
    const auto logits = last_logits(ctx_.get());
    const auto best = static_cast<kggml_llama_token>(std::max_element(logits.begin(), logits.end()) - logits.begin());

    // Ban the argmax: greedy picks something else, and seeded sampling never picks it.
    const kggml_llama_logit_bias ban[] = {{best, -INFINITY}};
    auto p = greedy();
    p.logit_bias = ban;
    p.n_logit_bias = 1;
    auto banned = make(p);
    kggml_llama_token t = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(banned.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
    EXPECT_NE(t, best);
    auto q = defaults();
    q.temperature = 2.0f;
    q.top_k = 0;
    q.top_p = 1.0f;
    q.min_p = 0.0f;
    q.logit_bias = ban;
    q.n_logit_bias = 1;
    for (uint32_t seed = 0; seed < 64; ++seed) {
        q.seed = seed;
        auto s = make(q);
        ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
        EXPECT_NE(t, best) << "seed " << seed;
    }

    // A large positive bias forces a token under greedy decoding; ids may come in any order.
    const kggml_llama_token forced = kTinyLetterBase + 25;
    const kggml_llama_logit_bias force[] = {{forced, 50.0f}, {3, 0.0f}, {kTinyLetterBase, -1.0f}};
    p.logit_bias = force;
    p.n_logit_bias = 3;
    auto forcing = make(p);
    ASSERT_EQ(kggml_llama_sampler_sample(forcing.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
    EXPECT_EQ(t, forced);
}

TEST_F(LlamaSamplerTest, BanningEveryTokenFailsInsteadOfReturningABannedOne) {
    std::vector<kggml_llama_logit_bias> all(static_cast<size_t>(kTinyVocab));
    for (int32_t t = 0; t < kTinyVocab; ++t) all[static_cast<size_t>(t)] = {t, -INFINITY};
    const auto prompt = letter_prompt(4);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_OK);
    for (const float temperature : {0.0f, 0.8f}) {
        auto p = greedy();
        p.temperature = temperature;
        p.logit_bias = all.data();
        p.n_logit_bias = kTinyVocab;
        auto s = make(p);
        kggml_llama_token t = -1;
        EXPECT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_NATIVE_FAILURE)
            << "temperature " << temperature << " returned " << t;
        EXPECT_NE(std::string(kggml_llama_last_error()).find("banned"), std::string::npos);
    }
}

TEST_F(LlamaSamplerTest, HugeBiasesStillForceTheTokenThroughTheBucketSort) {
    // top_k > 128 makes llama.cpp's top-k use its bucket sort, which cannot place a logit near 1e10 (#298): the bias
    // is clamped to KGGML_LLAMA_MAX_LOGIT_BIAS first.
    const auto prompt = letter_prompt(4);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_OK);
    const kggml_llama_token forced = kTinyLetterBase + 7;
    const kggml_llama_logit_bias huge[] = {{forced, 1e10f}};
    auto p = defaults();
    p.top_k = 200;
    p.top_p = 1.0f;
    p.min_p = 0.0f;
    p.logit_bias = huge;
    p.n_logit_bias = 1;
    for (uint32_t seed = 0; seed < 16; ++seed) {
        p.seed = seed;
        auto s = make(p);
        kggml_llama_token t = -1;
        ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
        EXPECT_EQ(t, forced) << "seed " << seed;
    }
}

TEST_F(LlamaSamplerTest, TheLargestNegativePenaltyStillForcesARepeatedTokenThroughTheBucketSort) {
    // A negative presence / frequency penalty raises the logit of a token in the history; at the bound (-100 each,
    // with the token accepted many times) it stays representable for llama.cpp's bucket sort (top_k > 128).
    const auto prompt = letter_prompt(4);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_OK);
    const kggml_llama_token repeated = kTinyLetterBase + 11;
    auto p = defaults();
    p.top_k = 200;
    p.top_p = 1.0f;
    p.min_p = 0.0f;
    p.repeat_last_n = KGGML_LLAMA_MAX_PENALTY_LAST_N;
    p.presence_penalty = -KGGML_LLAMA_MAX_PENALTY;
    p.frequency_penalty = -KGGML_LLAMA_MAX_PENALTY;
    const std::vector<kggml_llama_token> history(4096, repeated);
    for (uint32_t seed = 0; seed < 8; ++seed) {
        p.seed = seed;
        auto s = make(p);
        ASSERT_EQ(kggml_llama_sampler_accept_tokens(s.get(), history.data(), static_cast<int32_t>(history.size()), 0),
                  KGGML_STATUS_OK);
        kggml_llama_token t = -1;
        ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
        EXPECT_EQ(t, repeated) << "seed " << seed;
    }
}

TEST_F(LlamaSamplerTest, ATinyRepeatPenaltyOnABiasedTokenStillForcesItThroughTheBucketSort) {
    // repeat_penalty < 1 divides a repeated token's positive logit: with the largest bias and a tiny penalty both are
    // clamped (KGGML_LLAMA_MAX_LOGIT_BIAS, KGGML_LLAMA_MIN_REPEAT_PENALTY), so the logit stays placeable (top_k > 128).
    const auto prompt = letter_prompt(4);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_OK);
    const kggml_llama_token boosted = kTinyLetterBase + 13;
    const kggml_llama_logit_bias bias[] = {{boosted, 1e6f}};
    auto p = defaults();
    p.top_k = 200;
    p.top_p = 1.0f;
    p.min_p = 0.0f;
    p.repeat_penalty = 1e-6f;
    p.logit_bias = bias;
    p.n_logit_bias = 1;
    for (uint32_t seed = 0; seed < 8; ++seed) {
        p.seed = seed;
        auto s = make(p);
        ASSERT_EQ(kggml_llama_sampler_accept(s.get(), boosted, 0), KGGML_STATUS_OK);
        kggml_llama_token t = -1;
        ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
        EXPECT_EQ(t, boosted) << "seed " << seed;
    }
}

TEST_F(LlamaSamplerTest, LogprobsAreTheRawLogSoftmax) {
    const int32_t n = 7;
    const auto prompt = letter_prompt(6);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 6, 0, 0, 1), KGGML_STATUS_OK);
    const auto logits = last_logits(ctx_.get());
    ASSERT_EQ(logits.size(), static_cast<size_t>(kTinyVocab));
    double max_logit = logits[0];
    for (const float l : logits) max_logit = std::max(max_logit, static_cast<double>(l));
    double sum = 0.0;
    for (const float l : logits) sum += std::exp(static_cast<double>(l) - max_logit);
    const double lse = max_logit + std::log(sum);

    // Different temperatures, grammars and biases change the chosen token, never the reported distribution.
    const kggml_llama_logit_bias bias[] = {{kTinyLetterBase + 3, 30.0f}};
    std::vector<std::vector<kggml_llama_token>> tops;
    for (int variant = 0; variant < 4; ++variant) {
        auto p = defaults();
        p.n_top_logprobs = n;
        p.seed = 3;
        if (variant == 1) p.temperature = 0.0f;
        if (variant == 2) p.grammar = R"(root ::= [a-c]+)";
        if (variant == 3) p.logit_bias = bias, p.n_logit_bias = 1;
        auto s = make(p);
        kggml_llama_token t = -1;
        ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
        float logprob = 0.0f;
        std::vector<kggml_llama_token> top(n);
        std::vector<float> top_lp(n);
        int32_t count = 0;
        ASSERT_EQ(kggml_llama_sampler_get_logprobs(s.get(), 0, &logprob, top.data(), top_lp.data(), n, &count),
                  KGGML_STATUS_OK)
            << kggml_llama_last_error();
        ASSERT_EQ(count, n);
        EXPECT_NEAR(logprob, static_cast<double>(logits[static_cast<size_t>(t)]) - lse, 1e-4) << "variant " << variant;
        for (int32_t j = 0; j < n; ++j) {
            EXPECT_NEAR(top_lp[static_cast<size_t>(j)], logits[static_cast<size_t>(top[static_cast<size_t>(j)])] - lse,
                        1e-4);
            if (j > 0) {
                const auto prev = logits[static_cast<size_t>(top[static_cast<size_t>(j - 1)])];
                const auto cur = logits[static_cast<size_t>(top[static_cast<size_t>(j)])];
                EXPECT_TRUE(prev > cur ||
                            (prev == cur && top[static_cast<size_t>(j - 1)] < top[static_cast<size_t>(j)]))
                    << "logit descending, then id ascending";
            }
        }
        tops.push_back(top);
        if (variant == 3) {
            EXPECT_EQ(t, kTinyLetterBase + 3) << "the bias picks the token, not the distribution";
        }
    }
    for (const auto & top : tops) EXPECT_EQ(top, tops.front());

    // The full distribution sums to 1.
    auto p = defaults();
    p.n_top_logprobs = KGGML_LLAMA_MAX_TOP_LOGPROBS;
    auto s = make(p);
    kggml_llama_token t = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
    double total = 0.0;
    for (const float l : logits) total += std::exp(static_cast<double>(l) - lse);
    EXPECT_NEAR(total, 1.0, 1e-6);
}

TEST_F(LlamaSamplerTest, LogprobRecordsFollowTheLastSample) {
    auto p = greedy();
    p.n_top_logprobs = 3;
    auto s = make(p);
    float logprob = 0.0f;
    int32_t count = -1;
    kggml_llama_token top[3];
    float top_lp[3];
    EXPECT_EQ(kggml_llama_sampler_get_logprobs(s.get(), 0, &logprob, top, top_lp, 3, &count),
              KGGML_STATUS_INVALID_ARGUMENT)
        << "no sample yet";

    const auto prompt = letter_prompt(4);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_OK);
    kggml_llama_token t = -1;
    ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_sampler_get_logprobs(s.get(), 1, &logprob, top, top_lp, 3, &count),
              KGGML_STATUS_INVALID_ARGUMENT)
        << "one record per sample";
    EXPECT_EQ(kggml_llama_sampler_get_logprobs(s.get(), 0, &logprob, nullptr, nullptr, 0, &count),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(count, 3);
    ASSERT_EQ(kggml_llama_sampler_get_logprobs(s.get(), 0, &logprob, top, top_lp, 3, &count), KGGML_STATUS_OK);
    EXPECT_EQ(top[0], t) << "greedy picks the most likely token";
    EXPECT_FLOAT_EQ(logprob, top_lp[0]);

    // A failed sample (no logits after a clear) and a reset both drop the record.
    ASSERT_EQ(kggml_llama_memory_clear(ctx_.get()), KGGML_STATUS_OK);
    EXPECT_NE(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_sampler_get_logprobs(s.get(), 0, &logprob, top, top_lp, 3, &count),
              KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_sampler_reset(s.get()), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_sampler_get_logprobs(s.get(), 0, &logprob, top, top_lp, 3, &count),
              KGGML_STATUS_INVALID_ARGUMENT);

    auto off = make(greedy());
    ASSERT_EQ(kggml_llama_sampler_sample(off.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_sampler_get_logprobs(off.get(), 0, &logprob, top, top_lp, 3, &count),
              KGGML_STATUS_INVALID_ARGUMENT)
        << "n_top_logprobs = 0";
}

TEST_F(LlamaSamplerTest, AcceptTokensEqualsSingleAccepts) {
    auto p = defaults();
    p.seed = 5;
    p.temperature = 1.0f;
    p.repeat_penalty = 1.4f;
    p.frequency_penalty = 0.5f;
    p.presence_penalty = 0.5f;
    p.dry_multiplier = 1.0f;
    const auto history = letter_prompt(12);
    auto bulk = make(p);
    auto single = make(p);
    ASSERT_EQ(kggml_llama_sampler_accept_tokens(bulk.get(), history.data(), static_cast<int32_t>(history.size()), 0),
              KGGML_STATUS_OK);
    for (const auto t : history) ASSERT_EQ(kggml_llama_sampler_accept(single.get(), t, 0), KGGML_STATUS_OK);
    EXPECT_EQ(ids_after(ctx_.get(), bulk.get(), 8), ids_after(ctx_.get(), single.get(), 8));

    EXPECT_EQ(kggml_llama_sampler_accept_tokens(bulk.get(), nullptr, 0, 0), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_sampler_accept_tokens(bulk.get(), nullptr, 1, 0), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_sampler_accept_tokens(bulk.get(), history.data(), -1, 0), KGGML_STATUS_INVALID_ARGUMENT);

    // Partial acceptance: the tokens before an invalid one stay accepted into the grammar.
    auto g = make(greedy(R"(root ::= "abc")"));
    const kggml_llama_token a = kTinyLetterBase;
    const kggml_llama_token b = kTinyLetterBase + 1;
    const kggml_llama_token z = kTinyLetterBase + 25;
    const kggml_llama_token tokens[] = {a, b, z};
    EXPECT_EQ(kggml_llama_sampler_accept_tokens(g.get(), tokens, 3, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("not admitted"), std::string::npos);
    EXPECT_EQ(kggml_llama_sampler_accept(g.get(), a, 1), KGGML_STATUS_INVALID_ARGUMENT) << "'a' and 'b' were accepted";
    EXPECT_EQ(kggml_llama_sampler_accept(g.get(), kTinyLetterBase + 2, 1), KGGML_STATUS_OK);
}

TEST_F(LlamaSamplerTest, SeededAdvancedSamplersAreReproducible) {
    for (int32_t mode = 0; mode < 3; ++mode) {
        auto p = everything_on();
        p.mirostat = mode; // 0: XTC + typical + top-n-sigma + dynamic temperature; 1 / 2: mirostat
        p.seed = 77;
        const auto first = classic_ids(model_.get(), ctx_.get(), p, 16);
        EXPECT_EQ(first, classic_ids(model_.get(), ctx_.get(), p, 16)) << "mode " << mode;
    }
}

TEST_F(LlamaSamplerTest, TypicalSamplingIgnoresTokensWithoutProbability) {
    // typical_p this small keeps exactly the most typical admissible token: the one whose surprisal is closest to the
    // entropy. A banned token (p = 0) must not turn the entropy into NaN.
    const auto most_typical = [](const std::vector<float> & logits, const std::vector<bool> & admitted) {
        double z = 0.0;
        double entropy = 0.0;
        for (size_t i = 0; i < logits.size(); ++i) {
            if (admitted[i]) z += std::exp(static_cast<double>(logits[i]));
        }
        const auto surprisal = [&](size_t i) { return std::log(z) - static_cast<double>(logits[i]); };
        for (size_t i = 0; i < logits.size(); ++i) {
            if (admitted[i]) entropy += std::exp(-surprisal(i)) * surprisal(i);
        }
        size_t best = logits.size();
        for (size_t i = 0; i < logits.size(); ++i) {
            if (!admitted[i]) continue;
            if (best == logits.size() || std::fabs(surprisal(i) - entropy) < std::fabs(surprisal(best) - entropy)) {
                best = i;
            }
        }
        return static_cast<kggml_llama_token>(best);
    };
    auto p = defaults();
    p.temperature = 1.0f;
    p.top_k = 0;
    p.top_p = 1.0f;
    p.min_p = 0.0f;
    p.typical_p = 1e-6f;
    const auto check = [&](const char * what, const std::vector<bool> & admitted) {
        SCOPED_TRACE(what);
        for (int32_t n = 3; n < 13; ++n) {
            const auto prompt = letter_prompt(n);
            ASSERT_EQ(kggml_llama_memory_clear(ctx_.get()), KGGML_STATUS_OK);
            ASSERT_EQ(kggml_llama_decode(ctx_.get(), prompt.data(), n, 0, 0, 1), KGGML_STATUS_OK);
            const auto logits = last_logits(ctx_.get());
            auto s = make(p);
            kggml_llama_token t = -1;
            ASSERT_EQ(kggml_llama_sampler_sample(s.get(), ctx_.get(), -1, &t), KGGML_STATUS_OK)
                << kggml_llama_last_error();
            EXPECT_EQ(t, most_typical(logits, admitted)) << "prompt length " << n;
        }
    };
    std::vector<bool> admitted(static_cast<size_t>(kTinyVocab), true);
    check("nothing banned", admitted);

    kggml_llama_logit_bias bias{kTinyLetterBase, -INFINITY};
    p.logit_bias = &bias;
    p.n_logit_bias = 1;
    admitted[static_cast<size_t>(kTinyLetterBase)] = false;
    check("a banned token", admitted);
    bias.bias = -1000.0f; // finite, but its probability underflows to 0
    check("a token biased out of float range", admitted);

    p.logit_bias = nullptr;
    p.n_logit_bias = 0;
    p.grammar = "root ::= <[263]> | <[264]> | <[265]> | <[266]> | <[267]> | <[268]>";
    for (int32_t t = 0; t < kTinyVocab; ++t) admitted[static_cast<size_t>(t)] = t >= 263 && t <= 268;
    check("a grammar", admitted);
}
