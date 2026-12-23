// Decoding strategy (greedy best-of / beam search), fallback thresholds and suppression flags of
// kggml_whisper_transcribe_params (#300): defaults, validation, the whisper_full_params they produce, and real
// decodes of the tiny model with every decoder count kggml accepts.
#include "kggml_whisper.h"
#include "tiny_model.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#if defined(KGGML_WHISPER_TEST_HOOKS)
#    include "kggml_whisper_testing.h"
#endif

namespace {

using ContextPtr = std::unique_ptr<kggml_whisper_context, decltype(&kggml_whisper_free)>;
using StatePtr = std::unique_ptr<kggml_whisper_state, decltype(&kggml_whisper_state_free)>;

ContextPtr make_context() {
    kggml_whisper_context * ctx = nullptr;
    EXPECT_EQ(kggml_whisper_init_from_file(kggml::test::tiny_model_path().c_str(), nullptr, &ctx), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    return ContextPtr(ctx, kggml_whisper_free);
}

kggml_whisper_transcribe_params fast_params() {
    kggml_whisper_transcribe_params p{};
    EXPECT_EQ(kggml_whisper_transcribe_default_params(&p), KGGML_STATUS_OK);
    p.n_threads = 2;
    p.max_tokens = 8;
    return p;
}

std::vector<float> one_second() {
    return std::vector<float>(16000, 0.01f);
}

/// Transcribes one second with `p` and checks the segments are well-formed.
void expect_decodes(kggml_whisper_context * ctx, const kggml_whisper_transcribe_params & p) {
    const auto pcm = one_second();
    ASSERT_EQ(kggml_whisper_transcribe(ctx, pcm.data(), pcm.size(), &p), KGGML_STATUS_OK) << kggml_whisper_last_error();
    int32_t n = -1;
    ASSERT_EQ(kggml_whisper_segment_count(ctx, &n), KGGML_STATUS_OK);
    ASSERT_GE(n, 0);
    int64_t previous_end = 0;
    for (int32_t i = 0; i < n; ++i) {
        kggml_whisper_segment seg{};
        ASSERT_EQ(kggml_whisper_get_segment(ctx, i, &seg), KGGML_STATUS_OK);
        EXPECT_GE(seg.t0_ms, 0);
        EXPECT_GE(seg.t1_ms, seg.t0_ms);
        EXPECT_GE(seg.t0_ms, previous_end - 1);
        EXPECT_NE(seg.text, nullptr);
        previous_end = seg.t1_ms;
    }
}

} // namespace

TEST(Decoding, DefaultParamsAreGreedyWithUpstreamThresholds) {
    kggml_whisper_transcribe_params p{};
    ASSERT_EQ(kggml_whisper_transcribe_default_params(&p), KGGML_STATUS_OK);
    EXPECT_EQ(p.decoding, KGGML_WHISPER_DECODING_GREEDY);
    EXPECT_EQ(p.best_of, 5);
    EXPECT_EQ(p.beam_size, 5);
    EXPECT_FLOAT_EQ(p.no_speech_thold, 0.6f);
    EXPECT_FLOAT_EQ(p.entropy_thold, 2.4f);
    EXPECT_FLOAT_EQ(p.logprob_thold, -1.0f);
    EXPECT_EQ(p.suppress_blank, 1);
    EXPECT_EQ(p.suppress_nst, 0);
    EXPECT_EQ(KGGML_WHISPER_MAX_DECODERS, 8);
}

TEST(Decoding, RejectsOutOfRangeValues) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = one_second();
    const auto expect_rejected = [&](const kggml_whisper_transcribe_params & p, const char * field) {
        EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_INVALID_ARGUMENT)
            << field;
        EXPECT_NE(std::string(kggml_whisper_last_error()).find(field), std::string::npos) << kggml_whisper_last_error();
    };
    auto p = fast_params();
    p.decoding = 2;
    expect_rejected(p, "decoding");
    p = fast_params();
    p.best_of = 0;
    expect_rejected(p, "best_of");
    p.best_of = KGGML_WHISPER_MAX_DECODERS + 1;
    expect_rejected(p, "best_of");
    p = fast_params();
    p.beam_size = 0;
    expect_rejected(p, "beam_size");
    p.beam_size = 9;
    expect_rejected(p, "beam_size");
    p = fast_params();
    p.no_speech_thold = 1.5f;
    expect_rejected(p, "no_speech_thold");
    p.no_speech_thold = std::numeric_limits<float>::quiet_NaN();
    expect_rejected(p, "no_speech_thold");
    p = fast_params();
    p.entropy_thold = std::numeric_limits<float>::quiet_NaN();
    expect_rejected(p, "entropy_thold");
    p.entropy_thold = std::numeric_limits<float>::infinity();
    expect_rejected(p, "entropy_thold");
    p.entropy_thold = -0.1f;
    expect_rejected(p, "entropy_thold");
    p = fast_params();
    p.logprob_thold = 0.5f;
    expect_rejected(p, "logprob_thold");
    p.logprob_thold = std::numeric_limits<float>::quiet_NaN();
    expect_rejected(p, "logprob_thold");

    // Rejected params never touched the context: it still decodes.
    expect_decodes(ctx.get(), fast_params());
}

TEST(Decoding, BoundaryValuesAreAccepted) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    auto p = fast_params();
    p.no_speech_thold = 0.0f;
    p.entropy_thold = 0.0f;
    p.logprob_thold = -std::numeric_limits<float>::infinity();
    p.suppress_blank = 0;
    p.suppress_nst = 1;
    expect_decodes(ctx.get(), p);
    p.no_speech_thold = 1.0f;
    p.logprob_thold = 0.0f;
    expect_decodes(ctx.get(), p);
}

TEST(Decoding, GreedyBestOfOneAndEightDecode) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    for (const int32_t best_of : {1, KGGML_WHISPER_MAX_DECODERS}) {
        auto p = fast_params();
        p.best_of = best_of;
        p.temperature = 0.4f; // sampled decoders run only at temperature > 0
        SCOPED_TRACE(best_of);
        expect_decodes(ctx.get(), p);
    }
}

TEST(Decoding, BeamSearchDecodesWithEveryBeamSize) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    // Up to KGGML_WHISPER_MAX_DECODERS: fails if whisper.cpp ever lowers WHISPER_MAX_DECODERS below kggml's bound.
    for (const int32_t beam_size : {1, 5, KGGML_WHISPER_MAX_DECODERS}) {
        auto p = fast_params();
        p.decoding = KGGML_WHISPER_DECODING_BEAM_SEARCH;
        p.beam_size = beam_size;
        p.best_of = KGGML_WHISPER_MAX_DECODERS;
        SCOPED_TRACE(beam_size);
        expect_decodes(ctx.get(), p);
    }
    // And back to greedy on the same context (the grown KV cache stays usable).
    expect_decodes(ctx.get(), fast_params());
}

TEST(Decoding, BeamSearchOnAStreamingState) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    kggml_whisper_state * raw = nullptr;
    ASSERT_EQ(kggml_whisper_state_create(ctx.get(), &raw), KGGML_STATUS_OK) << kggml_whisper_last_error();
    StatePtr st(raw, kggml_whisper_state_free);
    auto p = fast_params();
    p.decoding = KGGML_WHISPER_DECODING_BEAM_SEARCH;
    p.beam_size = 4;
    p.single_segment = 1;
    p.no_timestamps = 1;
    const auto pcm = one_second();
    EXPECT_EQ(kggml_whisper_transcribe_with_state(ctx.get(), st.get(), pcm.data(), pcm.size(), &p, nullptr, 0, nullptr,
                                                  nullptr),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    int32_t n = -1;
    ASSERT_EQ(kggml_whisper_state_segment_count(st.get(), &n), KGGML_STATUS_OK);
    EXPECT_LE(n, 1);
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
TEST(Decoding, DefaultsReproduceThePreviousWhisperParams) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    // What kggml passed before #300: whisper_full_default_params(WHISPER_SAMPLING_GREEDY) with only the
    // temperature fields overridden (whisper.cpp src/whisper.cpp, whisper_full_default_params).
    for (const bool null_params : {true, false}) {
        SCOPED_TRACE(null_params);
        kggml_whisper_transcribe_params defaults{};
        ASSERT_EQ(kggml_whisper_transcribe_default_params(&defaults), KGGML_STATUS_OK);
        kggml_whisper_test_full_params w{};
        ASSERT_EQ(kggml_whisper_test_effective_full_params(ctx.get(), null_params ? nullptr : &defaults, &w),
                  KGGML_STATUS_OK)
            << kggml_whisper_last_error();
        EXPECT_EQ(w.strategy, 0); // WHISPER_SAMPLING_GREEDY
        EXPECT_EQ(w.greedy_best_of, 5);
        EXPECT_EQ(w.beam_size, -1); // not initialized for greedy, never read
        EXPECT_FLOAT_EQ(w.beam_patience, -1.0f);
        EXPECT_FLOAT_EQ(w.length_penalty, -1.0f);
        EXPECT_FLOAT_EQ(w.temperature, 0.0f);
        EXPECT_FLOAT_EQ(w.temperature_inc, 0.2f);
        EXPECT_FLOAT_EQ(w.no_speech_thold, 0.6f);
        EXPECT_FLOAT_EQ(w.entropy_thold, 2.4f);
        EXPECT_FLOAT_EQ(w.logprob_thold, -1.0f);
        EXPECT_EQ(w.suppress_blank, 1);
        EXPECT_EQ(w.suppress_nst, 0);
        EXPECT_EQ(w.n_decoders_first, 1);
        EXPECT_EQ(w.n_decoders_max, 5);
    }
}

TEST(Decoding, BeamSearchRunsBeamSizeDecodersAtTemperatureZero) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    auto p = fast_params();
    p.decoding = KGGML_WHISPER_DECODING_BEAM_SEARCH;
    p.beam_size = 5;
    p.best_of = 3;
    p.no_speech_thold = 0.25f;
    p.entropy_thold = 3.0f;
    p.logprob_thold = -2.0f;
    p.suppress_blank = 0;
    p.suppress_nst = 1;
    kggml_whisper_test_full_params w{};
    ASSERT_EQ(kggml_whisper_test_effective_full_params(ctx.get(), &p, &w), KGGML_STATUS_OK);
    EXPECT_EQ(w.strategy, 1); // WHISPER_SAMPLING_BEAM_SEARCH
    EXPECT_EQ(w.beam_size, 5);
    EXPECT_EQ(w.greedy_best_of, 3);
    EXPECT_EQ(w.n_decoders_first, 5);
    EXPECT_EQ(w.n_decoders_max, 5);
    EXPECT_FLOAT_EQ(w.no_speech_thold, 0.25f);
    EXPECT_FLOAT_EQ(w.entropy_thold, 3.0f);
    EXPECT_FLOAT_EQ(w.logprob_thold, -2.0f);
    EXPECT_EQ(w.suppress_blank, 0);
    EXPECT_EQ(w.suppress_nst, 1);

    p.decoding = KGGML_WHISPER_DECODING_GREEDY;
    p.best_of = 8;
    p.temperature = 0.2f;
    ASSERT_EQ(kggml_whisper_test_effective_full_params(ctx.get(), &p, &w), KGGML_STATUS_OK);
    EXPECT_EQ(w.strategy, 0);
    EXPECT_EQ(w.n_decoders_first, 8);
    EXPECT_EQ(w.n_decoders_max, 8);
}

TEST(Decoding, NonFiniteTemperaturesAreRejected) {
    // #387 B040: NaN / +Inf passed validation and whisper_full never advanced.
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    kggml_whisper_test_full_params w{};
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        auto p = fast_params();
        p.temperature = bad;
        EXPECT_EQ(kggml_whisper_test_effective_full_params(ctx.get(), &p, &w), KGGML_STATUS_INVALID_ARGUMENT) << bad;
        p = fast_params();
        p.temperature_inc = bad;
        EXPECT_EQ(kggml_whisper_test_effective_full_params(ctx.get(), &p, &w), KGGML_STATUS_INVALID_ARGUMENT) << bad;
    }
}

TEST(Decoding, TemperatureAboveOneDecodesOnceWithoutFallback) {
    // #387 B040: from above 1 whisper.cpp's fallback temperature list (t, t + inc, ... <= 1) is empty, and
    // whisper_full looped forever re-encoding the same window.
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    auto p = fast_params();
    p.temperature = 1.5f;
    p.temperature_inc = 0.2f;
    kggml_whisper_test_full_params w{};
    ASSERT_EQ(kggml_whisper_test_effective_full_params(ctx.get(), &p, &w), KGGML_STATUS_OK);
    EXPECT_FLOAT_EQ(w.temperature, 1.5f);
    EXPECT_FLOAT_EQ(w.temperature_inc, 0.0f);
    p.temperature = 1.0f;
    ASSERT_EQ(kggml_whisper_test_effective_full_params(ctx.get(), &p, &w), KGGML_STATUS_OK);
    EXPECT_FLOAT_EQ(w.temperature_inc, 0.2f);

    const auto pcm = one_second();
    p.temperature = 1.5f;
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
}

TEST(Decoding, TinyTemperatureIncrementIsRaisedSoTheFallbackListStaysFinite) {
    // whisper.cpp builds the list t, t + inc, ... <= 1 up front: an increment too small to change `t` as a float grew
    // it until memory ran out, before the abort callback was ever polled.
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    auto p = fast_params();
    kggml_whisper_test_full_params w{};
    for (const float tiny : {std::numeric_limits<float>::denorm_min(), 1e-9f, 1e-6f}) {
        SCOPED_TRACE(tiny);
        p.temperature_inc = tiny;
        ASSERT_EQ(kggml_whisper_test_effective_full_params(ctx.get(), &p, &w), KGGML_STATUS_OK);
        ASSERT_FLOAT_EQ(w.temperature_inc, 0.01f);
    }
    for (const float kept : {0.0f, 0.01f, 0.05f}) {
        p.temperature_inc = kept;
        ASSERT_EQ(kggml_whisper_test_effective_full_params(ctx.get(), &p, &w), KGGML_STATUS_OK);
        EXPECT_FLOAT_EQ(w.temperature_inc, kept);
    }

    const auto pcm = one_second();
    p.temperature = 1.0f;
    p.temperature_inc = 1e-8f;
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
}

TEST(Decoding, FullReturnCodesMapToTypedStatuses) {
    EXPECT_EQ(kggml_whisper_test_status_from_full_rc(0), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_whisper_test_status_from_full_rc(-4), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_test_status_from_full_rc(-7), KGGML_STATUS_OUT_OF_MEMORY);
    EXPECT_EQ(kggml_whisper_test_status_from_full_rc(-5), KGGML_STATUS_INVALID_ARGUMENT);
    for (const int32_t rc : {-1, -2, -3, -6, -8, -9, 1}) {
        EXPECT_EQ(kggml_whisper_test_status_from_full_rc(rc), KGGML_STATUS_NATIVE_FAILURE) << rc;
    }
}

TEST(Decoding, KvCacheAllocationFailureIsOutOfMemoryAndTheContextRecovers) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = one_second();
    auto beam = fast_params();
    beam.decoding = KGGML_WHISPER_DECODING_BEAM_SEARCH;
    ASSERT_EQ(kggml_whisper_test_force_full_rc(ctx.get(), -7), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &beam), KGGML_STATUS_OUT_OF_MEMORY);
    EXPECT_NE(std::string(kggml_whisper_last_error()).find("code -7"), std::string::npos) << kggml_whisper_last_error();
    int32_t n = -1;
    ASSERT_EQ(kggml_whisper_segment_count(ctx.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 0);
    expect_decodes(ctx.get(), fast_params()); // greedy afterwards

    // The streaming entry point maps it the same way.
    kggml_whisper_state * raw = nullptr;
    ASSERT_EQ(kggml_whisper_state_create(ctx.get(), &raw), KGGML_STATUS_OK);
    StatePtr st(raw, kggml_whisper_state_free);
    ASSERT_EQ(kggml_whisper_test_force_full_rc(ctx.get(), -7), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_whisper_transcribe_with_state(ctx.get(), st.get(), pcm.data(), pcm.size(), &beam, nullptr, 0,
                                                  nullptr, nullptr),
              KGGML_STATUS_OUT_OF_MEMORY);
    ASSERT_EQ(kggml_whisper_test_force_full_rc(ctx.get(), -6), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_whisper_transcribe_with_state(ctx.get(), st.get(), pcm.data(), pcm.size(), &beam, nullptr, 0,
                                                  nullptr, nullptr),
              KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_EQ(kggml_whisper_transcribe_with_state(ctx.get(), st.get(), pcm.data(), pcm.size(), &beam, nullptr, 0,
                                                  nullptr, nullptr),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
}

/// Arms `n` KV-cache allocation failures for its lifetime (always disarmed afterwards, also on a failed assertion).
class FailKvAllocs {
public:
    explicit FailKvAllocs(int32_t n) { kggml_whisper_test_fail_kv_allocs(n); }
    ~FailKvAllocs() { kggml_whisper_test_fail_kv_allocs(0); }
    FailKvAllocs(const FailKvAllocs &) = delete;
    FailKvAllocs & operator=(const FailKvAllocs &) = delete;
    FailKvAllocs(FailKvAllocs &&) = delete;
    FailKvAllocs & operator=(FailKvAllocs &&) = delete;
};

kggml_whisper_transcribe_params beam_params(int32_t beam_size) {
    auto p = fast_params();
    p.decoding = KGGML_WHISPER_DECODING_BEAM_SEARCH;
    p.beam_size = beam_size;
    return p;
}

// A real failed KV cache growth (whisper_full_with_state -7): 1 = the growth fails and upstream restores a
// one-decoder cache; 2 = the restoration fails too (a NULL cache buffer that the next decode would assert on).
class KvCacheGrowthFailure : public ::testing::TestWithParam<int32_t> {};

TEST_P(KvCacheGrowthFailure, IsOutOfMemoryAndTheContextStaysUsable) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = one_second();
    const auto beam = beam_params(5);
    {
        const FailKvAllocs failing(GetParam());
        EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &beam), KGGML_STATUS_OUT_OF_MEMORY);
        EXPECT_NE(std::string(kggml_whisper_last_error()).find("code -7"), std::string::npos)
            << kggml_whisper_last_error();
    }
    // The rebuilt state decodes greedily, grows its cache for beam search, and decodes greedily again.
    expect_decodes(ctx.get(), fast_params());
    expect_decodes(ctx.get(), beam);
    expect_decodes(ctx.get(), fast_params());
}

TEST_P(KvCacheGrowthFailure, OnAStreamingStateIsOutOfMemoryAndTheStateStaysUsable) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    kggml_whisper_state * raw = nullptr;
    ASSERT_EQ(kggml_whisper_state_create(ctx.get(), &raw), KGGML_STATUS_OK);
    StatePtr st(raw, kggml_whisper_state_free);
    const auto pcm = one_second();
    const auto beam = beam_params(5);
    const auto run = [&](const kggml_whisper_transcribe_params & p) {
        return kggml_whisper_transcribe_with_state(ctx.get(), st.get(), pcm.data(), pcm.size(), &p, nullptr, 0, nullptr,
                                                   nullptr);
    };
    {
        const FailKvAllocs failing(GetParam());
        EXPECT_EQ(run(beam), KGGML_STATUS_OUT_OF_MEMORY);
    }
    EXPECT_EQ(run(fast_params()), KGGML_STATUS_OK) << kggml_whisper_last_error();
    EXPECT_EQ(run(beam), KGGML_STATUS_OK) << kggml_whisper_last_error();
    // The context's own state was never touched.
    expect_decodes(ctx.get(), fast_params());
}

INSTANTIATE_TEST_SUITE_P(GrowthAndRestoration, KvCacheGrowthFailure, ::testing::Values(1, 2));

TEST(Decoding, CancellationRacingAFailedKvCacheGrowthStillRebuildsTheState) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = one_second();
    const auto beam = beam_params(5);
    // The abort lands exactly when the cache growth fails (and its restoration too): the call reports CANCELLED,
    // and the damaged state must still have been replaced, or the next decode clears a NULL cache buffer.
    kggml_whisper_test_on_forced_kv_failure(
        [](void * c) { kggml_whisper_request_abort(static_cast<kggml_whisper_context *>(c)); }, ctx.get());
    {
        const FailKvAllocs failing(2);
        EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &beam), KGGML_STATUS_CANCELLED);
    }
    kggml_whisper_test_on_forced_kv_failure(nullptr, nullptr);
    kggml_whisper_clear_abort(ctx.get());
    expect_decodes(ctx.get(), fast_params());
    expect_decodes(ctx.get(), beam);

    // The streaming entry point too.
    kggml_whisper_state * raw = nullptr;
    ASSERT_EQ(kggml_whisper_state_create(ctx.get(), &raw), KGGML_STATUS_OK);
    StatePtr st(raw, kggml_whisper_state_free);
    const auto run = [&](const kggml_whisper_transcribe_params & p) {
        return kggml_whisper_transcribe_with_state(ctx.get(), st.get(), pcm.data(), pcm.size(), &p, nullptr, 0, nullptr,
                                                   nullptr);
    };
    kggml_whisper_test_on_forced_kv_failure(
        [](void * c) { kggml_whisper_request_abort(static_cast<kggml_whisper_context *>(c)); }, ctx.get());
    {
        const FailKvAllocs failing(2);
        EXPECT_EQ(run(beam), KGGML_STATUS_CANCELLED);
    }
    kggml_whisper_test_on_forced_kv_failure(nullptr, nullptr);
    kggml_whisper_clear_abort(ctx.get());
    EXPECT_EQ(run(fast_params()), KGGML_STATUS_OK) << kggml_whisper_last_error();
}

TEST(Decoding, StateThatCannotBeRebuiltReportsOutOfMemoryUntilFreed) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = one_second();
    const auto beam = beam_params(5);
    {
        // Growth, restoration and the rebuilt state's first KV cache all fail.
        const FailKvAllocs failing(3);
        EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &beam), KGGML_STATUS_OUT_OF_MEMORY);
    }
    const auto p = fast_params();
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OUT_OF_MEMORY);
    EXPECT_NE(std::string(kggml_whisper_last_error()).find("reload the model"), std::string::npos)
        << kggml_whisper_last_error();
    int32_t n = -1;
    EXPECT_EQ(kggml_whisper_segment_count(ctx.get(), &n), KGGML_STATUS_OUT_OF_MEMORY);
    // Freeing the context with its lost state is safe (checked by ASan / the leak counters of the sanitizer runs).
    ctx.reset();

    // A fresh load works again.
    auto again = make_context();
    ASSERT_NE(again, nullptr);
    expect_decodes(again.get(), beam);
}

TEST(Decoding, AbortDuringBeamSearchCancelsAndTheNextCallSucceeds) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    // 40 s = two encoder windows, abort on the 3rd poll: inside the first window's decode.
    std::vector<float> pcm(static_cast<size_t>(16000) * 40, 0.01f);
    auto p = fast_params();
    p.decoding = KGGML_WHISPER_DECODING_BEAM_SEARCH;
    p.beam_size = 5;
    ASSERT_EQ(kggml_whisper_test_abort_after_polls(ctx.get(), 3), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_CANCELLED);
    ASSERT_EQ(kggml_whisper_test_abort_after_polls(ctx.get(), -1), KGGML_STATUS_OK);
    kggml_whisper_clear_abort(ctx.get());
    expect_decodes(ctx.get(), p);
}
#endif
