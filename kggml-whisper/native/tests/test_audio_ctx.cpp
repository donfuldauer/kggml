// Encoder window of kggml_whisper_transcribe_params.audio_ctx (#399): defaults, validation, the window whisper.cpp
// runs with (fitted to the input, read back from the state), the -5 mapping of an oversized window, streaming states,
// DTW token timestamps and language detection after a short-window decode.
#include "kggml_whisper.h"
#include "tiny_model.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#if defined(KGGML_WHISPER_TEST_HOOKS)
#    include "kggml_whisper_testing.h"
#endif

namespace {

using ContextPtr = std::unique_ptr<kggml_whisper_context, decltype(&kggml_whisper_free)>;
using StatePtr = std::unique_ptr<kggml_whisper_state, decltype(&kggml_whisper_state_free)>;

/// The tiny model's encoder window (released Whisper models' 1500 frames = 30 s).
constexpr int32_t kModelCtx = 1500;

ContextPtr make_context(const std::string & path = kggml::test::tiny_model_path(),
                        int32_t alignment_heads = KGGML_WHISPER_AHEADS_NONE) {
    kggml_whisper_context_params cp{};
    EXPECT_EQ(kggml_whisper_context_default_params(&cp), KGGML_STATUS_OK);
    cp.alignment_heads = alignment_heads;
    kggml_whisper_context * ctx = nullptr;
    EXPECT_EQ(kggml_whisper_init_from_file(path.c_str(), &cp, &ctx), KGGML_STATUS_OK) << kggml_whisper_last_error();
    return ContextPtr(ctx, kggml_whisper_free);
}

StatePtr make_state(kggml_whisper_context * ctx) {
    kggml_whisper_state * st = nullptr;
    EXPECT_EQ(kggml_whisper_state_create(ctx, &st), KGGML_STATUS_OK) << kggml_whisper_last_error();
    return StatePtr(st, kggml_whisper_state_free);
}

kggml_whisper_transcribe_params fast_params(int32_t audio_ctx) {
    kggml_whisper_transcribe_params p{};
    EXPECT_EQ(kggml_whisper_transcribe_default_params(&p), KGGML_STATUS_OK);
    p.n_threads = 2;
    p.max_tokens = 8;
    p.temperature_inc = 0.0f;
    p.language = "en";
    p.audio_ctx = audio_ctx;
    return p;
}

/// A deterministic sawtooth of `seconds`.
std::vector<float> audio(double seconds) {
    std::vector<float> pcm(static_cast<size_t>(seconds * 16000.0));
    for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = 0.2f * (static_cast<float>(i % 160) / 80.0f - 1.0f);
    }
    return pcm;
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
int32_t context_window(const kggml_whisper_context * ctx, const kggml_whisper_state * st = nullptr) {
    int32_t window = -1;
    EXPECT_EQ(kggml_whisper_test_audio_ctx(ctx, st, &window), KGGML_STATUS_OK) << kggml_whisper_last_error();
    return window;
}
#endif

} // namespace

TEST(AudioCtx, DefaultIsTheFullWindow) {
    kggml_whisper_transcribe_params p{};
    p.audio_ctx = 7;
    ASSERT_EQ(kggml_whisper_transcribe_default_params(&p), KGGML_STATUS_OK);
    EXPECT_EQ(p.audio_ctx, 0);
}

TEST(AudioCtx, ModelWindowIsReported) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    int32_t frames = -1;
    ASSERT_EQ(kggml_whisper_n_audio_ctx(ctx.get(), &frames), KGGML_STATUS_OK);
    EXPECT_EQ(frames, kModelCtx);
    EXPECT_EQ(kggml_whisper_n_audio_ctx(ctx.get(), nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_n_audio_ctx(nullptr, &frames), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(AudioCtx, NegativeWindowIsInvalid) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = audio(1.0);
    const auto p = fast_params(-1);
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(AudioCtx, WindowAboveTheModelsIsInvalidNotAnAbort) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = audio(1.0);
    const auto p = fast_params(kModelCtx + 1);
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_INVALID_ARGUMENT);
    int32_t n = -1;
    ASSERT_EQ(kggml_whisper_segment_count(ctx.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 0);

    // The context stays usable.
    const auto ok = fast_params(0);
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &ok), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
}

TEST(AudioCtx, WindowAboveTheModelsIsInvalidOnAStreamingState) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    auto st = make_state(ctx.get());
    ASSERT_NE(st, nullptr);
    const auto pcm = audio(1.0);
    const auto p = fast_params(kModelCtx + 64);
    EXPECT_EQ(kggml_whisper_transcribe_with_state(ctx.get(), st.get(), pcm.data(), pcm.size(), &p, nullptr, 0,
                                                  nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(AudioCtx, TheModelsWholeWindowIsAccepted) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = audio(1.0);
    const auto p = fast_params(kModelCtx);
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
}

#if defined(KGGML_WHISPER_TEST_HOOKS)

TEST(AudioCtx, OversizedReturnCodeMapsToInvalidArgument) {
    EXPECT_EQ(kggml_whisper_test_status_from_full_rc(-5), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(AudioCtx, FitKeepsFullAndOversizedRequests) {
    EXPECT_EQ(kggml_whisper_test_fit_audio_ctx(0, kModelCtx, 16000, 0), 0);
    EXPECT_EQ(kggml_whisper_test_fit_audio_ctx(kModelCtx + 1, kModelCtx, 16000, 0), kModelCtx + 1);
    EXPECT_EQ(kggml_whisper_test_fit_audio_ctx(-3, kModelCtx, 16000, 0), -3);
}

TEST(AudioCtx, FitWidensAWindowShorterThanTheInput) {
    // 1 s = 50 encoder frames, plus one to spare.
    EXPECT_EQ(kggml_whisper_test_fit_audio_ctx(1, kModelCtx, 16000, 0), 51);
    EXPECT_EQ(kggml_whisper_test_fit_audio_ctx(128, kModelCtx, 16000, 0), 128);
    // 10 s = 500 frames.
    EXPECT_EQ(kggml_whisper_test_fit_audio_ctx(256, kModelCtx, 160000, 0), 501);
    EXPECT_EQ(kggml_whisper_test_fit_audio_ctx(512, kModelCtx, 160000, 0), 512);
}

TEST(AudioCtx, FitRunsTheFullWindowForLongInputAndCoreMl) {
    EXPECT_EQ(kggml_whisper_test_fit_audio_ctx(64, kModelCtx, 30 * 16000, 0), 0);
    EXPECT_EQ(kggml_whisper_test_fit_audio_ctx(64, kModelCtx, 45 * 16000, 0), 0);
    EXPECT_EQ(kggml_whisper_test_fit_audio_ctx(kModelCtx, kModelCtx, 29 * 16000, 0), kModelCtx);
    EXPECT_EQ(kggml_whisper_test_fit_audio_ctx(128, kModelCtx, 16000, 1), 0);
}

TEST(AudioCtx, ReachesWhisperFullWithState) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = audio(2.0);

    const auto full = fast_params(0);
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &full), KGGML_STATUS_OK);
    EXPECT_EQ(context_window(ctx.get()), 0);

    const auto fitted = fast_params(128);
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &fitted), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    EXPECT_EQ(context_window(ctx.get()), 128);

    // Widened to the input: 2 s = 100 frames, plus one.
    const auto narrow = fast_params(16);
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &narrow), KGGML_STATUS_OK);
    EXPECT_EQ(context_window(ctx.get()), 101);

    // Back to the full window.
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &full), KGGML_STATUS_OK);
    EXPECT_EQ(context_window(ctx.get()), 0);
}

TEST(AudioCtx, ShortInputIsFittedAfterThePaddingFloor) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = audio(0.2); // padded to 1000 ms
    const auto p = fast_params(1);
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    EXPECT_EQ(context_window(ctx.get()), 51);
}

TEST(AudioCtx, StreamingStateUsesItsOwnWindow) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    auto st = make_state(ctx.get());
    ASSERT_NE(st, nullptr);
    const auto pcm = audio(1.5);
    auto p = fast_params(64);
    p.no_context = 1;
    p.single_segment = 1;
    ASSERT_EQ(kggml_whisper_transcribe_with_state(ctx.get(), st.get(), pcm.data(), pcm.size(), &p, nullptr, 0,
                                                  nullptr, nullptr),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    EXPECT_EQ(context_window(ctx.get(), st.get()), 76); // 1.5 s = 75 frames, plus one
    EXPECT_EQ(context_window(ctx.get()), 0);            // the context's own state never decoded
}

TEST(AudioCtx, DtwTokenTimestampsWithAShortWindow) {
    auto ctx = make_context(kggml::test::tiny_model_path(), KGGML_WHISPER_AHEADS_AUTO);
    ASSERT_NE(ctx, nullptr);
    const auto pcm = audio(2.0);
    auto p = fast_params(1);
    p.token_timestamps = 1;
    p.max_tokens = 16;
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    EXPECT_EQ(context_window(ctx.get()), 101);
    int32_t n = -1;
    ASSERT_EQ(kggml_whisper_segment_count(ctx.get(), &n), KGGML_STATUS_OK);
    for (int32_t i = 0; i < n; ++i) {
        int32_t count = 0;
        ASSERT_EQ(kggml_whisper_get_segment_token_data(ctx.get(), i, nullptr, 0, &count),
                  KGGML_STATUS_BUFFER_TOO_SMALL);
        std::vector<kggml_whisper_token> tokens(static_cast<size_t>(count));
        ASSERT_EQ(kggml_whisper_get_segment_token_data(ctx.get(), i, tokens.data(), count, &count), KGGML_STATUS_OK);
        for (const auto & t : tokens) {
            if ((t.flags & KGGML_WHISPER_TOKEN_SPECIAL) != 0 || t.dtw_t0_ms < 0) continue;
            EXPECT_GE(t.dtw_t1_ms, t.dtw_t0_ms);
            EXPECT_LE(t.dtw_t1_ms, 2000 + 20);
        }
    }
}

TEST(AudioCtx, LanguageDetectionAfterAShortWindowEncodesTheFullWindow) {
    auto ctx = make_context(kggml::test::tiny_multilingual_model_path());
    ASSERT_NE(ctx, nullptr);
    const auto pcm = audio(2.0);
    auto p = fast_params(64);
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    EXPECT_EQ(context_window(ctx.get()), 101);

    int32_t count = 0;
    ASSERT_EQ(kggml_whisper_lang_count(ctx.get(), &count), KGGML_STATUS_OK);
    std::vector<float> probs(static_cast<size_t>(count));
    int32_t top = -1;
    ASSERT_EQ(kggml_whisper_detect_language(ctx.get(), pcm.data(), pcm.size(), 2, probs.data(), count, &count, &top),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    EXPECT_EQ(context_window(ctx.get()), 0);

    // "auto" detects (full window) and then decodes with the fitted window.
    p.language = "auto";
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    EXPECT_EQ(context_window(ctx.get()), 101);
}

#endif
