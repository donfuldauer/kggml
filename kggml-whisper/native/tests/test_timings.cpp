// Timing ABI (#413): kggml_whisper_get_timings() / kggml_whisper_state_get_timings() report the time counters of the
// last transcription on the tiny English fixture, reset at the start of every call.
#include "kggml_whisper.h"
#include "tiny_model.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <vector>

#if defined(KGGML_WHISPER_TEST_HOOKS)
#    include "kggml_whisper_testing.h"
#endif

namespace {

using ContextPtr = std::unique_ptr<kggml_whisper_context, decltype(&kggml_whisper_free)>;
using StatePtr = std::unique_ptr<kggml_whisper_state, decltype(&kggml_whisper_state_free)>;

ContextPtr english() {
    kggml_whisper_context * ctx = nullptr;
    EXPECT_EQ(kggml_whisper_init_from_file(kggml::test::tiny_model_path().c_str(), nullptr, &ctx), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    return ContextPtr(ctx, kggml_whisper_free);
}

kggml_whisper_transcribe_params fast_params() {
    kggml_whisper_transcribe_params p{};
    EXPECT_EQ(kggml_whisper_transcribe_default_params(&p), KGGML_STATUS_OK);
    p.language = "en";
    p.n_threads = 2;
    p.temperature_inc = 0.0f;
    p.max_tokens = 4;
    p.no_context = 1;
    return p;
}

std::vector<float> sawtooth(size_t n = 16000 * 2) {
    std::vector<float> pcm(n);
    for (size_t i = 0; i < n; ++i) pcm[i] = 0.1f * static_cast<float>(static_cast<double>(i % 100) / 50.0 - 1.0);
    return pcm;
}

void expect_measured(const kggml_whisper_timings & t) {
    EXPECT_GE(t.mel_ms, 0.0);
    EXPECT_GE(t.encode_ms, 0.0);
    EXPECT_GT(t.mel_ms + t.encode_ms + t.decode_ms + t.sample_ms, 0.0);
    EXPECT_GE(t.decode_ms, 0.0);
    EXPECT_GE(t.sample_ms, 0.0);
    EXPECT_GE(t.n_encode, 1);
    EXPECT_GE(t.n_decode, 1);
}

TEST(Timings, ZeroBeforeTheFirstTranscription) {
    auto ctx = english();
    ASSERT_NE(ctx, nullptr);
    kggml_whisper_timings t{-1.0, -1.0, -1.0, -1.0, -1, -1};
    ASSERT_EQ(kggml_whisper_get_timings(ctx.get(), &t), KGGML_STATUS_OK) << kggml_whisper_last_error();
    EXPECT_EQ(t.encode_ms, 0.0);
    EXPECT_EQ(t.decode_ms, 0.0);
    EXPECT_EQ(t.n_encode, 0);
    EXPECT_EQ(t.n_decode, 0);
}

TEST(Timings, TranscriptionReportsItsCountersAndResetsThemPerCall) {
    auto ctx = english();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = sawtooth();
    const auto p = fast_params();
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    kggml_whisper_timings first{};
    ASSERT_EQ(kggml_whisper_get_timings(ctx.get(), &first), KGGML_STATUS_OK);
    expect_measured(first);

    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    kggml_whisper_timings second{};
    ASSERT_EQ(kggml_whisper_get_timings(ctx.get(), &second), KGGML_STATUS_OK);
    expect_measured(second);
    // Same input, same deterministic decode: the counts are the same, not accumulated over both calls.
    EXPECT_EQ(second.n_encode, first.n_encode);
    EXPECT_EQ(second.n_decode, first.n_decode);
}

TEST(Timings, ACancelledOrRejectedCallReportsZerosNotTheLastRun) {
    auto ctx = english();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = sawtooth();
    const auto p = fast_params();
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    kggml_whisper_request_abort(ctx.get());
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_CANCELLED);
    kggml_whisper_clear_abort(ctx.get());
    kggml_whisper_timings t{};
    ASSERT_EQ(kggml_whisper_get_timings(ctx.get(), &t), KGGML_STATUS_OK);
    EXPECT_EQ(t.n_encode, 0);
    EXPECT_EQ(t.encode_ms, 0.0);

    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), nullptr, 1, &p), KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(kggml_whisper_get_timings(ctx.get(), &t), KGGML_STATUS_OK);
    EXPECT_EQ(t.n_encode, 0);
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
TEST(Timings, TheLoadTimeWarmUpIsNotATranscription) {
    kggml_whisper_test_warmup_mode(1); // warm up every context, the CPU one included
    auto ctx = english();
    kggml_whisper_test_warmup_mode(0);
    ASSERT_NE(ctx, nullptr);
    kggml_whisper_timings t{};
    ASSERT_EQ(kggml_whisper_get_timings(ctx.get(), &t), KGGML_STATUS_OK);
    EXPECT_EQ(t.n_encode, 0);
    EXPECT_EQ(t.n_decode, 0);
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

kggml_whisper_transcribe_params beam_params() {
    auto p = fast_params();
    p.decoding = KGGML_WHISPER_DECODING_BEAM_SEARCH;
    p.beam_size = 5;
    return p;
}

// A failed KV cache growth replaces the state mid-call (rebuild_state()), or loses it when the rebuild fails too
// (3 failures): the call's timings snapshot then reads the fresh state's zeros, or zeros for a lost state, never the
// freed state (a use-after-free that ASan reports).
class TimingsAfterAFailedKvCacheGrowth : public ::testing::TestWithParam<int32_t> {
protected:
    /// A rebuilt state reports the fresh state's zeros; a lost one (3 failures) reports OUT_OF_MEMORY, like every
    /// other getter on it.
    static void expect_zero_or_lost(kggml_status status, const kggml_whisper_timings & t) {
        if (GetParam() == 3) {
            EXPECT_EQ(status, KGGML_STATUS_OUT_OF_MEMORY);
            return;
        }
        ASSERT_EQ(status, KGGML_STATUS_OK) << kggml_whisper_last_error();
        EXPECT_EQ(t.n_encode, 0);
        EXPECT_EQ(t.n_decode, 0);
        EXPECT_EQ(t.encode_ms, 0.0);
    }
};

TEST_P(TimingsAfterAFailedKvCacheGrowth, OnTheContextAreZero) {
    auto ctx = english();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = sawtooth();
    const auto beam = beam_params();
    {
        const FailKvAllocs failing(GetParam());
        EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &beam), KGGML_STATUS_OUT_OF_MEMORY);
    }
    kggml_whisper_timings t{-1.0, -1.0, -1.0, -1.0, -1, -1};
    expect_zero_or_lost(kggml_whisper_get_timings(ctx.get(), &t), t);
}

TEST_P(TimingsAfterAFailedKvCacheGrowth, OnAStreamingStateAreZero) {
    auto ctx = english();
    ASSERT_NE(ctx, nullptr);
    kggml_whisper_state * raw = nullptr;
    ASSERT_EQ(kggml_whisper_state_create(ctx.get(), &raw), KGGML_STATUS_OK) << kggml_whisper_last_error();
    StatePtr state(raw, kggml_whisper_state_free);
    const auto pcm = sawtooth();
    const auto beam = beam_params();
    {
        const FailKvAllocs failing(GetParam());
        EXPECT_EQ(kggml_whisper_transcribe_with_state(ctx.get(), state.get(), pcm.data(), pcm.size(), &beam, nullptr, 0,
                                                      nullptr, nullptr),
                  KGGML_STATUS_OUT_OF_MEMORY);
    }
    kggml_whisper_timings t{-1.0, -1.0, -1.0, -1.0, -1, -1};
    expect_zero_or_lost(kggml_whisper_state_get_timings(state.get(), &t), t);
}

INSTANTIATE_TEST_SUITE_P(RebuiltAndLost, TimingsAfterAFailedKvCacheGrowth, ::testing::Values(1, 3));
#endif

// An audio_ctx above the model's window is rejected before any measured work: with language "auto" on a multilingual
// model the detection would otherwise run first and leave its encoder pass in the timings of a rejected call.
TEST(Timings, AnAudioCtxAboveTheModelWindowIsRejectedBeforeAnythingIsMeasured) {
    kggml_whisper_context * raw_ctx = nullptr;
    ASSERT_EQ(kggml_whisper_init_from_file(kggml::test::tiny_multilingual_model_path().c_str(), nullptr, &raw_ctx),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    ContextPtr ctx(raw_ctx, kggml_whisper_free);
    int32_t window = 0;
    ASSERT_EQ(kggml_whisper_n_audio_ctx(ctx.get(), &window), KGGML_STATUS_OK);
    const auto pcm = sawtooth();
    auto p = fast_params();
    p.language = "auto";
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    p.audio_ctx = window + 1;
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_INVALID_ARGUMENT);
    kggml_whisper_timings t{-1.0, -1.0, -1.0, -1.0, -1, -1};
    ASSERT_EQ(kggml_whisper_get_timings(ctx.get(), &t), KGGML_STATUS_OK);
    EXPECT_EQ(t.n_encode, 0);
    EXPECT_EQ(t.encode_ms, 0.0);

    kggml_whisper_state * raw = nullptr;
    ASSERT_EQ(kggml_whisper_state_create(ctx.get(), &raw), KGGML_STATUS_OK) << kggml_whisper_last_error();
    StatePtr state(raw, kggml_whisper_state_free);
    EXPECT_EQ(kggml_whisper_transcribe_with_state(ctx.get(), state.get(), pcm.data(), pcm.size(), &p, nullptr, 0,
                                                  nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(kggml_whisper_state_get_timings(state.get(), &t), KGGML_STATUS_OK);
    EXPECT_EQ(t.n_encode, 0);
    EXPECT_EQ(t.encode_ms, 0.0);
}

TEST(Timings, StateTranscriptionReportsItsOwnCounters) {
    auto ctx = english();
    ASSERT_NE(ctx, nullptr);
    kggml_whisper_state * raw = nullptr;
    ASSERT_EQ(kggml_whisper_state_create(ctx.get(), &raw), KGGML_STATUS_OK) << kggml_whisper_last_error();
    StatePtr state(raw, kggml_whisper_state_free);
    const auto pcm = sawtooth();
    const auto p = fast_params();
    ASSERT_EQ(kggml_whisper_transcribe_with_state(ctx.get(), state.get(), pcm.data(), pcm.size(), &p, nullptr, 0,
                                                  nullptr, nullptr),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    kggml_whisper_timings t{};
    ASSERT_EQ(kggml_whisper_state_get_timings(state.get(), &t), KGGML_STATUS_OK) << kggml_whisper_last_error();
    expect_measured(t);
    // The context's own state ran nothing.
    kggml_whisper_timings context_timings{};
    ASSERT_EQ(kggml_whisper_get_timings(ctx.get(), &context_timings), KGGML_STATUS_OK);
    EXPECT_EQ(context_timings.n_encode, 0);
}

TEST(Timings, RejectsNullArguments) {
    kggml_whisper_timings t{};
    EXPECT_EQ(kggml_whisper_get_timings(nullptr, &t), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_state_get_timings(nullptr, &t), KGGML_STATUS_INVALID_ARGUMENT);
    auto ctx = english();
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(kggml_whisper_get_timings(ctx.get(), nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    kggml_whisper_state * raw = nullptr;
    ASSERT_EQ(kggml_whisper_state_create(ctx.get(), &raw), KGGML_STATUS_OK);
    StatePtr state(raw, kggml_whisper_state_free);
    EXPECT_EQ(kggml_whisper_state_get_timings(state.get(), nullptr), KGGML_STATUS_INVALID_ARGUMENT);
}

} // namespace
