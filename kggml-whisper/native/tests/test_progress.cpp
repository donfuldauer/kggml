// kggml_whisper_transcribe_with_callbacks (#409): segments announced as whisper.cpp finalizes them and readable from
// the callback, strictly increasing progress, results equal to kggml_whisper_transcribe(), callback-driven stops and
// abort requests.
#include "kggml_whisper.h"
#include "tiny_model.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {

using ContextPtr = std::unique_ptr<kggml_whisper_context, decltype(&kggml_whisper_free)>;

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
    p.temperature_inc = 0.0f;
    p.max_tokens = 8;
    p.no_context = 1;
    return p;
}

/// A deterministic sawtooth (`seconds` long); the tiny random model decodes text segments from it.
std::vector<float> speechlike(size_t seconds) {
    std::vector<float> pcm(16000 * seconds);
    for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = 0.1f * static_cast<float>((i % 100) / 50.0 - 1.0);
    return pcm;
}

struct Seg {
    int64_t t0;
    int64_t t1;
    std::string text;
    bool operator==(const Seg & o) const { return t0 == o.t0 && t1 == o.t1 && text == o.text; }
};

struct Log {
    std::vector<Seg> segments;
    std::vector<int32_t> progress;
    int segment_calls = 0;
    bool contiguous = true;
    bool readable = true;
    int32_t stop_segments_with = KGGML_STATUS_OK;
    int32_t stop_progress_with = KGGML_STATUS_OK;
};

int32_t on_segments(kggml_whisper_context * ctx, int32_t first, int32_t n_new, void * user_data) {
    auto * log = static_cast<Log *>(user_data);
    ++log->segment_calls;
    if (first != static_cast<int32_t>(log->segments.size()) || n_new <= 0) log->contiguous = false;
    for (int32_t i = first; i < first + n_new; ++i) {
        kggml_whisper_segment seg{};
        if (kggml_whisper_get_segment(ctx, i, &seg) != KGGML_STATUS_OK || seg.text == nullptr) {
            log->readable = false;
            continue;
        }
        int32_t tokens = 0;
        const auto q = kggml_whisper_get_segment_token_data(ctx, i, nullptr, 0, &tokens);
        if (q != KGGML_STATUS_OK && q != KGGML_STATUS_BUFFER_TOO_SMALL) log->readable = false;
        log->segments.push_back({seg.t0_ms, seg.t1_ms, seg.text});
    }
    return log->stop_segments_with;
}

int32_t on_progress(int32_t progress, void * user_data) {
    auto * log = static_cast<Log *>(user_data);
    log->progress.push_back(progress);
    return log->stop_progress_with;
}

/// The context's segment count, 0 (with a test failure) when it cannot be read.
int32_t segment_count(kggml_whisper_context * ctx) {
    int32_t n = 0;
    EXPECT_EQ(kggml_whisper_segment_count(ctx, &n), KGGML_STATUS_OK);
    return n;
}

std::vector<Seg> results(kggml_whisper_context * ctx) {
    const int32_t n = segment_count(ctx);
    std::vector<Seg> out;
    for (int32_t i = 0; i < n; ++i) {
        kggml_whisper_segment seg{};
        EXPECT_EQ(kggml_whisper_get_segment(ctx, i, &seg), KGGML_STATUS_OK);
        out.push_back({seg.t0_ms, seg.t1_ms, seg.text != nullptr ? seg.text : ""});
    }
    return out;
}

} // namespace

TEST(TranscribeWithCallbacks, ReportsSegmentsAndIncreasingProgressAndEqualsTranscribe) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = speechlike(40); // two 30 s decoder windows
    const auto p = fast_params();

    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    const auto expected = results(ctx.get());
    ASSERT_FALSE(expected.empty()) << "the tiny model is expected to decode segments from this input";

    Log log;
    ASSERT_EQ(
        kggml_whisper_transcribe_with_callbacks(ctx.get(), pcm.data(), pcm.size(), &p, on_segments, on_progress, &log),
        KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    EXPECT_TRUE(log.contiguous);
    EXPECT_TRUE(log.readable);
    EXPECT_GE(log.segment_calls, 1);
    EXPECT_EQ(results(ctx.get()), expected) << "the callbacks do not change the result";
    // Every segment is announced once, unless whisper.cpp skipped a callback (DTW only): then a prefix.
    ASSERT_LE(log.segments.size(), expected.size());
    EXPECT_EQ(log.segments,
              std::vector<Seg>(expected.begin(), expected.begin() + static_cast<long>(log.segments.size())));
    EXPECT_EQ(log.segments.size(), expected.size());

    ASSERT_GE(log.progress.size(), 2U) << "one report per decoder window";
    EXPECT_EQ(log.progress.front(), 0);
    for (size_t i = 1; i < log.progress.size(); ++i) {
        EXPECT_GT(log.progress[i], log.progress[i - 1]) << "progress strictly increases";
    }
    EXPECT_LE(log.progress.back(), 100);
}

TEST(TranscribeWithCallbacks, NullCallbacksBehaveLikeTranscribe) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = speechlike(2);
    const auto p = fast_params();
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK);
    const auto expected = results(ctx.get());
    ASSERT_EQ(kggml_whisper_transcribe_with_callbacks(ctx.get(), pcm.data(), pcm.size(), &p, nullptr, nullptr, nullptr),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    EXPECT_EQ(results(ctx.get()), expected);
}

TEST(TranscribeWithCallbacks, SegmentCallbackStatusStopsDecodingAndDiscardsTheResult) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = speechlike(40);
    const auto p = fast_params();
    Log log;
    log.stop_segments_with = KGGML_STATUS_NATIVE_FAILURE;
    EXPECT_EQ(
        kggml_whisper_transcribe_with_callbacks(ctx.get(), pcm.data(), pcm.size(), &p, on_segments, on_progress, &log),
        KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_EQ(log.segment_calls, 1) << "no further callbacks after a stop request";
    EXPECT_EQ(log.progress.size(), 1U) << "the stop also silences progress";
    EXPECT_TRUE(results(ctx.get()).empty()) << "segments of a stopped run are discarded";

    // The context is usable afterwards.
    log = Log{};
    EXPECT_EQ(
        kggml_whisper_transcribe_with_callbacks(ctx.get(), pcm.data(), pcm.size(), &p, on_segments, on_progress, &log),
        KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    EXPECT_FALSE(log.segments.empty());
}

TEST(TranscribeWithCallbacks, ProgressCallbackStatusStopsDecoding) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = speechlike(40);
    const auto p = fast_params();
    Log log;
    log.stop_progress_with = KGGML_STATUS_CANCELLED;
    EXPECT_EQ(
        kggml_whisper_transcribe_with_callbacks(ctx.get(), pcm.data(), pcm.size(), &p, on_segments, on_progress, &log),
        KGGML_STATUS_CANCELLED);
    EXPECT_EQ(log.progress.size(), 1U);
    EXPECT_EQ(log.segment_calls, 0) << "stopped before the first window was decoded";
    EXPECT_TRUE(results(ctx.get()).empty());
}

TEST(TranscribeWithCallbacks, AbortRequestCancelsWithoutCallbacks) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = speechlike(2);
    const auto p = fast_params();
    kggml_whisper_request_abort(ctx.get());
    Log log;
    EXPECT_EQ(
        kggml_whisper_transcribe_with_callbacks(ctx.get(), pcm.data(), pcm.size(), &p, on_segments, on_progress, &log),
        KGGML_STATUS_CANCELLED);
    EXPECT_EQ(log.segment_calls, 0);
    EXPECT_TRUE(log.progress.empty());
    kggml_whisper_clear_abort(ctx.get());
}

TEST(TranscribeWithCallbacks, RejectsBadArguments) {
    const auto pcm = speechlike(1);
    Log log;
    EXPECT_EQ(kggml_whisper_transcribe_with_callbacks(nullptr, pcm.data(), pcm.size(), nullptr, on_segments,
                                                      on_progress, &log),
              KGGML_STATUS_INVALID_ARGUMENT);
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(kggml_whisper_transcribe_with_callbacks(ctx.get(), nullptr, 10, nullptr, on_segments, on_progress, &log),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(log.segment_calls, 0);
    EXPECT_TRUE(log.progress.empty());
}
