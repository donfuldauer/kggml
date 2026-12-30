// Silero VAD ABI (#302): model loading and its errors, block-wise abortable detection (bitwise equal to one upstream
// call), speech regions equal to upstream's segmentation, the BUFFER_TOO_SMALL protocols, streaming probabilities,
// transcription with a VAD (spliced like whisper_full + params.vad, times mapped back, no decode without speech) and
// the whisper log filter. Models: the synthetic Silero fixtures of tiny_silero_model.hpp.
#include "kggml_whisper.h"
#include "tiny_model.hpp"
#include "tiny_silero_model.hpp"
#include "whisper.h"

#include <gtest/gtest.h>
#include <kggml/non_ascii_copy.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(KGGML_WHISPER_TEST_HOOKS)
#    include "kggml_whisper_testing.h"
#endif

namespace {

using kggml::test::SileroVariant;
using ContextPtr = std::unique_ptr<kggml_whisper_context, decltype(&kggml_whisper_free)>;
using StatePtr = std::unique_ptr<kggml_whisper_state, decltype(&kggml_whisper_state_free)>;
using VadPtr = std::unique_ptr<kggml_whisper_vad, decltype(&kggml_whisper_vad_free)>;
using UpstreamVadPtr = std::unique_ptr<whisper_vad_context, decltype(&whisper_vad_free)>;

constexpr int32_t kThreads = 1; // no ggml worker spinning: the suite runs in parallel (ctest -j)
constexpr int32_t kWindow = 512;
constexpr int32_t kBlockSamples = 960 * kWindow;

VadPtr make_vad(SileroVariant variant, int32_t threads = kThreads) {
    kggml_whisper_vad * vad = nullptr;
    EXPECT_EQ(kggml_whisper_vad_init_from_file(kggml::test::tiny_silero_model_path(variant).c_str(), threads, &vad),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    return VadPtr(vad, kggml_whisper_vad_free);
}

UpstreamVadPtr make_upstream_vad(SileroVariant variant, int32_t threads = kThreads) {
    whisper_vad_context_params p = whisper_vad_default_context_params();
    p.n_threads = threads;
    p.use_gpu = false;
    return UpstreamVadPtr(
        whisper_vad_init_from_file_with_params(kggml::test::tiny_silero_model_path(variant).c_str(), p),
        whisper_vad_free);
}

ContextPtr make_context() {
    kggml_whisper_context * ctx = nullptr;
    EXPECT_EQ(kggml_whisper_init_from_file(kggml::test::tiny_model_path().c_str(), nullptr, &ctx), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    return ContextPtr(ctx, kggml_whisper_free);
}

/// Deterministic test audio: alternating `on_ms` of loud noise + tone and `off_ms` of near silence.
std::vector<float> bursts(size_t n, int on_ms = 1200, int off_ms = 900) {
    std::vector<float> pcm(n);
    uint32_t state = 7u;
    const size_t on = static_cast<size_t>(on_ms) * 16;
    const size_t period = on + static_cast<size_t>(off_ms) * 16;
    for (size_t i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        const float noise = static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
        const bool loud = i % period < on;
        const float tone = std::sin(static_cast<float>(i) * 0.07f) + 0.5f * std::sin(static_cast<float>(i) * 0.31f);
        pcm[i] = loud ? 0.4f * tone + 0.3f * noise : 0.001f * noise;
    }
    return pcm;
}

std::vector<float> kggml_probs(kggml_whisper_vad * vad, const std::vector<float> & pcm) {
    int32_t count = 0;
    EXPECT_EQ(kggml_whisper_vad_probabilities(vad, pcm.data(), static_cast<int32_t>(pcm.size()), nullptr, 0, &count),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    std::vector<float> probs(static_cast<size_t>(count));
    EXPECT_EQ(
        kggml_whisper_vad_probabilities(vad, pcm.data(), static_cast<int32_t>(pcm.size()), probs.data(), count, &count),
        KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    probs.resize(static_cast<size_t>(count));
    return probs;
}

std::vector<kggml_whisper_speech_region> detect(kggml_whisper_vad * vad, const std::vector<float> & pcm,
                                                const kggml_whisper_vad_params * params = nullptr) {
    std::vector<kggml_whisper_speech_region> regions(4096);
    int32_t count = 0;
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad, pcm.data(), static_cast<int32_t>(pcm.size()), params, regions.data(),
                                              static_cast<int32_t>(regions.size()), &count),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    regions.resize(static_cast<size_t>(count));
    return regions;
}

std::vector<kggml_whisper_speech_region> upstream_regions(whisper_vad_context * vctx, const std::vector<float> & pcm,
                                                          const whisper_vad_params & params) {
    whisper_vad_segments * segments =
        whisper_vad_segments_from_samples(vctx, params, pcm.data(), static_cast<int>(pcm.size()));
    EXPECT_NE(segments, nullptr);
    std::vector<kggml_whisper_speech_region> out;
    if (segments == nullptr) return out;
    for (int i = 0; i < whisper_vad_segments_n_segments(segments); ++i) {
        out.push_back({static_cast<int64_t>(std::llround(whisper_vad_segments_get_segment_t0(segments, i))) * 10,
                       static_cast<int64_t>(std::llround(whisper_vad_segments_get_segment_t1(segments, i))) * 10});
    }
    whisper_vad_free_segments(segments);
    return out;
}

void expect_same_regions(const std::vector<kggml_whisper_speech_region> & a,
                         const std::vector<kggml_whisper_speech_region> & b) {
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].start_ms, b[i].start_ms) << "region " << i;
        EXPECT_EQ(a[i].end_ms, b[i].end_ms) << "region " << i;
    }
}

TEST(Vad, FixturesHaveTheirPinnedSha256) {
    EXPECT_EQ(kggml::test::sha256_hex(kggml::test::tiny_silero_bytes(SileroVariant::RANDOM)),
              kggml::test::kTinySileroSha256Random);
    EXPECT_EQ(kggml::test::sha256_hex(kggml::test::tiny_silero_bytes(SileroVariant::ALWAYS)),
              kggml::test::kTinySileroSha256Always);
    EXPECT_EQ(kggml::test::sha256_hex(kggml::test::tiny_silero_bytes(SileroVariant::NEVER)),
              kggml::test::kTinySileroSha256Never);
    // The SHA-256 implementation itself (FIPS 180-4 test vector).
    const std::string abc = "abc";
    EXPECT_EQ(kggml::test::sha256_hex(std::vector<uint8_t>(abc.begin(), abc.end())),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST(Vad, DefaultParamsAreUpstreams) {
    kggml_whisper_vad_params p{};
    ASSERT_EQ(kggml_whisper_vad_default_params(&p), KGGML_STATUS_OK);
    const whisper_vad_params u = whisper_vad_default_params();
    EXPECT_EQ(p.threshold, u.threshold);
    EXPECT_EQ(p.min_speech_ms, u.min_speech_duration_ms);
    EXPECT_EQ(p.min_silence_ms, u.min_silence_duration_ms);
    EXPECT_EQ(p.max_speech_s, 0); // FLT_MAX upstream: unlimited
    EXPECT_EQ(p.speech_pad_ms, u.speech_pad_ms);
    EXPECT_EQ(p.overlap_ms, static_cast<int32_t>(std::lround(u.samples_overlap * 1000.0f)));
    EXPECT_EQ(kggml_whisper_vad_default_params(nullptr), KGGML_STATUS_INVALID_ARGUMENT);

    kggml_whisper_transcribe_params t{};
    ASSERT_EQ(kggml_whisper_transcribe_default_params(&t), KGGML_STATUS_OK);
    EXPECT_EQ(t.vad, nullptr);
    EXPECT_EQ(t.vad_params.threshold, p.threshold);
    EXPECT_EQ(t.vad_params.overlap_ms, p.overlap_ms);
}

TEST(Vad, LoadsTheFixturesWithTheirWindow) {
    for (const auto variant : {SileroVariant::RANDOM, SileroVariant::ALWAYS, SileroVariant::NEVER}) {
        const VadPtr vad = make_vad(variant);
        ASSERT_NE(vad, nullptr);
        int32_t window = 0;
        ASSERT_EQ(kggml_whisper_vad_window_samples(vad.get(), &window), KGGML_STATUS_OK);
        EXPECT_EQ(window, kWindow);
        EXPECT_EQ(kggml_whisper_vad_reset(vad.get()), KGGML_STATUS_OK);
    }
}

TEST(Vad, LoadsFromAPathWithNonAsciiCharacters) {
    const kggml::test::NonAsciiCopy copy(kggml::test::tiny_silero_model_path(SileroVariant::ALWAYS));
    kggml_whisper_vad * vad = nullptr;
    EXPECT_EQ(kggml_whisper_vad_init_from_file(copy.path().c_str(), kThreads, &vad), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    kggml_whisper_vad_free(vad);
}

TEST(Vad, InitErrors) {
#if defined(KGGML_WHISPER_TEST_HOOKS)
    const int64_t live = kggml_whisper_test_live_vad_count();
#endif
    kggml_whisper_vad * vad = reinterpret_cast<kggml_whisper_vad *>(0x1);
    EXPECT_EQ(kggml_whisper_vad_init_from_file("/definitely/missing/ggml-silero.bin", 0, &vad),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(vad, nullptr);
    EXPECT_NE(std::string(kggml_whisper_last_error()).find("cannot open"), std::string::npos);
    EXPECT_EQ(kggml_whisper_vad_init_from_file(kggml::test::garbage_model_path().c_str(), 0, &vad),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(kggml_whisper_vad_init_from_file(kggml::test::tiny_silero_truncated_path().c_str(), 0, &vad),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(kggml_whisper_vad_init_from_file(kggml::test::tiny_silero_short_last_tensor_path().c_str(), 0, &vad),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(vad, nullptr);
    EXPECT_EQ(kggml_whisper_vad_init_from_file(kggml::test::tiny_silero_header_only_path().c_str(), 0, &vad),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(vad, nullptr);
    EXPECT_EQ(kggml_whisper_vad_init_from_file(kggml::test::tiny_silero_bad_layers_path().c_str(), 0, &vad),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(vad, nullptr);
    EXPECT_EQ(kggml_whisper_vad_init_from_file(nullptr, 0, &vad), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_vad_init_from_file("", 0, &vad), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_vad_init_from_file("x", -1, &vad), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_vad_init_from_file("x", 0, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    int32_t window = 0;
    EXPECT_EQ(kggml_whisper_vad_window_samples(nullptr, &window), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_vad_reset(nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    kggml_whisper_vad_free(nullptr);
    kggml_whisper_vad_request_abort(nullptr);
    kggml_whisper_vad_clear_abort(nullptr);
#if defined(KGGML_WHISPER_TEST_HOOKS)
    EXPECT_EQ(kggml_whisper_test_live_vad_count(), live);
#endif
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
TEST(Vad, WeightAllocationFailureIsOutOfMemory) {
    kggml_whisper_test_fail_weight_allocs(1);
    kggml_whisper_vad * vad = nullptr;
    EXPECT_EQ(
        kggml_whisper_vad_init_from_file(kggml::test::tiny_silero_model_path(SileroVariant::RANDOM).c_str(), 0, &vad),
        KGGML_STATUS_OUT_OF_MEMORY)
        << kggml_whisper_last_error();
    kggml_whisper_test_fail_weight_allocs(0);
    EXPECT_EQ(vad, nullptr);
}
#endif

TEST(Vad, RandomFixtureProbabilitiesVaryWithTheInput) {
    const VadPtr vad = make_vad(SileroVariant::RANDOM);
    const std::vector<float> probs = kggml_probs(vad.get(), bursts(16000 * 8));
    ASSERT_EQ(probs.size(), (16000 * 8 + kWindow - 1) / kWindow);
    const auto [lo, hi] = std::minmax_element(probs.begin(), probs.end());
    std::printf("random fixture probabilities: min %.3f max %.3f\n", static_cast<double>(*lo),
                static_cast<double>(*hi));
    EXPECT_LT(*lo, 0.35f);
    EXPECT_GT(*hi, 0.65f);
}

TEST(Vad, AlwaysAndNeverFixturesAreDeterministic) {
    const std::vector<float> pcm = bursts(16000 * 3);
    {
        const VadPtr vad = make_vad(SileroVariant::ALWAYS);
        for (const float p : kggml_probs(vad.get(), pcm)) EXPECT_GT(p, 0.99f);
        const auto regions = detect(vad.get(), pcm);
        ASSERT_EQ(regions.size(), 1U);
        EXPECT_EQ(regions[0].start_ms, 0);
        EXPECT_EQ(regions[0].end_ms, 3000); // clamped to the input: the padded last window does not count
    }
    {
        const VadPtr vad = make_vad(SileroVariant::NEVER);
        for (const float p : kggml_probs(vad.get(), pcm)) EXPECT_LT(p, 0.01f);
        EXPECT_TRUE(detect(vad.get(), pcm).empty());
    }
}

TEST(Vad, BlockwiseDetectionEqualsOneUpstreamCall) {
    const VadPtr vad = make_vad(SileroVariant::RANDOM);
    const UpstreamVadPtr upstream = make_upstream_vad(SileroVariant::RANDOM);
    ASSERT_NE(upstream, nullptr);
    for (const size_t n : {size_t{8000}, size_t{kBlockSamples}, size_t{kBlockSamples} + 1, size_t{16000 * 75}}) {
        const std::vector<float> pcm = bursts(n);
        ASSERT_EQ(kggml_whisper_vad_reset(vad.get()), KGGML_STATUS_OK);
        const std::vector<float> ours = kggml_probs(vad.get(), pcm);
        ASSERT_TRUE(whisper_vad_detect_speech(upstream.get(), pcm.data(), static_cast<int>(pcm.size())));
        ASSERT_EQ(ours.size(), static_cast<size_t>(whisper_vad_n_probs(upstream.get()))) << n;
        EXPECT_EQ(std::memcmp(ours.data(), whisper_vad_probs(upstream.get()), ours.size() * sizeof(float)), 0) << n;
    }
}

TEST(Vad, StreamingProbabilitiesContinueTheLstmState) {
    const VadPtr vad = make_vad(SileroVariant::RANDOM);
    const std::vector<float> pcm = bursts(16000 * 4);
    ASSERT_EQ(kggml_whisper_vad_reset(vad.get()), KGGML_STATUS_OK);
    const std::vector<float> whole = kggml_probs(vad.get(), pcm);
    ASSERT_EQ(kggml_whisper_vad_reset(vad.get()), KGGML_STATUS_OK);
    const size_t split = static_cast<size_t>(kWindow) * 37;
    std::vector<float> chunked = kggml_probs(vad.get(), std::vector<float>(pcm.begin(), pcm.begin() + split));
    const std::vector<float> rest = kggml_probs(vad.get(), std::vector<float>(pcm.begin() + split, pcm.end()));
    chunked.insert(chunked.end(), rest.begin(), rest.end());
    ASSERT_EQ(chunked.size(), whole.size());
    EXPECT_EQ(std::memcmp(chunked.data(), whole.data(), whole.size() * sizeof(float)), 0);
    // Without a reset the state differs from a fresh start: the second chunk alone does not repeat its probabilities.
    ASSERT_EQ(kggml_whisper_vad_reset(vad.get()), KGGML_STATUS_OK);
    const std::vector<float> fresh = kggml_probs(vad.get(), std::vector<float>(pcm.begin() + split, pcm.end()));
    EXPECT_NE(std::memcmp(fresh.data(), rest.data(), rest.size() * sizeof(float)), 0);
}

TEST(Vad, DetectSpeechEqualsUpstreamSegmentation) {
    const VadPtr vad = make_vad(SileroVariant::RANDOM);
    const UpstreamVadPtr upstream = make_upstream_vad(SileroVariant::RANDOM);
    ASSERT_NE(upstream, nullptr);
    const std::vector<float> pcm = bursts(16000 * 40);

    const auto ours = detect(vad.get(), pcm);
    EXPECT_FALSE(ours.empty());
    expect_same_regions(ours, upstream_regions(upstream.get(), pcm, whisper_vad_default_params()));

    kggml_whisper_vad_params p{};
    ASSERT_EQ(kggml_whisper_vad_default_params(&p), KGGML_STATUS_OK);
    p.threshold = 0.4f;
    p.min_speech_ms = 100;
    p.min_silence_ms = 300;
    p.max_speech_s = 2;
    p.speech_pad_ms = 50;
    whisper_vad_params u = whisper_vad_default_params();
    u.threshold = 0.4f;
    u.min_speech_duration_ms = 100;
    u.min_silence_duration_ms = 300;
    u.max_speech_duration_s = 2.0f;
    u.speech_pad_ms = 50;
    expect_same_regions(detect(vad.get(), pcm, &p), upstream_regions(upstream.get(), pcm, u));
}

TEST(Vad, DetectSpeechArgumentErrorsAndBufferProtocol) {
    const VadPtr vad = make_vad(SileroVariant::RANDOM);
    const std::vector<float> pcm = bursts(16000 * 20);
    const auto n = static_cast<int32_t>(pcm.size());
    int32_t count = -1;
    EXPECT_EQ(kggml_whisper_vad_detect_speech(nullptr, pcm.data(), n, nullptr, nullptr, 0, &count),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), nullptr, n, nullptr, nullptr, 0, &count),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), -1, nullptr, nullptr, 0, &count),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), n, nullptr, nullptr, 0, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    kggml_whisper_vad_params bad{};
    ASSERT_EQ(kggml_whisper_vad_default_params(&bad), KGGML_STATUS_OK);
    for (const float t : {0.0f, 1.0f, -0.5f, NAN}) {
        bad.threshold = t;
        EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), n, &bad, nullptr, 0, &count),
                  KGGML_STATUS_INVALID_ARGUMENT)
            << t;
    }
    ASSERT_EQ(kggml_whisper_vad_default_params(&bad), KGGML_STATUS_OK);
    bad.min_silence_ms = -1;
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), n, &bad, nullptr, 0, &count),
              KGGML_STATUS_INVALID_ARGUMENT);

    // Empty input: no regions.
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), nullptr, 0, nullptr, nullptr, 0, &count), KGGML_STATUS_OK);
    EXPECT_EQ(count, 0);

    // Size query, then the immediate retry returns the kept result without detecting again.
    ASSERT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), n, nullptr, nullptr, 0, &count),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    ASSERT_GT(count, 0);
    std::vector<kggml_whisper_speech_region> regions(static_cast<size_t>(count));
#if defined(KGGML_WHISPER_TEST_HOOKS)
    ASSERT_EQ(kggml_whisper_test_vad_abort_after_blocks(vad.get(), 0), KGGML_STATUS_OK); // a detection would cancel
#endif
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), n, nullptr, regions.data(), count, &count),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
#if defined(KGGML_WHISPER_TEST_HOOKS)
    ASSERT_EQ(kggml_whisper_test_vad_abort_after_blocks(vad.get(), -1), KGGML_STATUS_OK);
#endif
    expect_same_regions(regions, detect(vad.get(), pcm));

    // Probabilities: size query and argument errors.
    EXPECT_EQ(kggml_whisper_vad_probabilities(vad.get(), pcm.data(), n, nullptr, 0, &count),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(count, (n + kWindow - 1) / kWindow);
    EXPECT_EQ(kggml_whisper_vad_probabilities(vad.get(), pcm.data(), n, nullptr, -1, &count),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_vad_probabilities(vad.get(), pcm.data(), n, nullptr, 0, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    // Upstream's segmentation counts samples in int: beyond the last whole window below INT32_MAX it would overflow.
    // Rejected before any sample is read (so a small buffer is safe here).
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), INT32_MAX, nullptr, nullptr, 0, &count),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_whisper_last_error()).find("2147483136"), std::string::npos);
}

// #467: an abort between the size query and its retry cancels the retry, although the kept result needs no detection.
TEST(Vad, AbortCancelsTheRetryOfASizeQuery) {
    const VadPtr vad = make_vad(SileroVariant::ALWAYS);
    const std::vector<float> pcm = bursts(16000 * 3);
    const auto n = static_cast<int32_t>(pcm.size());
    int32_t count = 0;
    ASSERT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), n, nullptr, nullptr, 0, &count),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    const int32_t capacity = count; // a cancelled call resets `count`
    std::vector<kggml_whisper_speech_region> regions(static_cast<size_t>(capacity));
    kggml_whisper_vad_request_abort(vad.get());
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), n, nullptr, regions.data(), capacity, &count),
              KGGML_STATUS_CANCELLED);
    kggml_whisper_vad_clear_abort(vad.get());
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), n, nullptr, regions.data(), capacity, &count),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
TEST(Vad, AbortStopsBetweenBlocksAndTheHandleStaysUsable) {
    const VadPtr vad = make_vad(SileroVariant::RANDOM);
    const std::vector<float> pcm = bursts(16000 * 75); // 3 blocks
    const auto n = static_cast<int32_t>(pcm.size());
    ASSERT_EQ(kggml_whisper_test_vad_abort_after_blocks(vad.get(), 1), KGGML_STATUS_OK);
    std::vector<kggml_whisper_speech_region> regions(1024);
    int32_t count = -1;
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), n, nullptr, regions.data(), 1024, &count),
              KGGML_STATUS_CANCELLED);
    int64_t blocks = 0;
    ASSERT_EQ(kggml_whisper_test_vad_block_count(vad.get(), &blocks), KGGML_STATUS_OK);
    EXPECT_EQ(blocks, 1);
    std::vector<float> probs(static_cast<size_t>((n + kWindow - 1) / kWindow));
    EXPECT_EQ(kggml_whisper_vad_probabilities(vad.get(), pcm.data(), n, probs.data(),
                                              static_cast<int32_t>(probs.size()), &count),
              KGGML_STATUS_CANCELLED);
    ASSERT_EQ(kggml_whisper_test_vad_abort_after_blocks(vad.get(), -1), KGGML_STATUS_OK);

    // A request stays latched (also one made before a call starts) until it is cleared; the handle works afterwards.
    kggml_whisper_vad_clear_abort(vad.get());
    kggml_whisper_vad_request_abort(vad.get());
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), n, nullptr, regions.data(), 1024, &count),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(kggml_whisper_vad_probabilities(vad.get(), pcm.data(), n, probs.data(),
                                              static_cast<int32_t>(probs.size()), &count),
              KGGML_STATUS_CANCELLED);
    kggml_whisper_vad_clear_abort(vad.get());
    EXPECT_EQ(kggml_whisper_vad_detect_speech(vad.get(), pcm.data(), n, nullptr, regions.data(), 1024, &count),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    ASSERT_EQ(kggml_whisper_test_vad_block_count(vad.get(), &blocks), KGGML_STATUS_OK);
    EXPECT_EQ(blocks, 3);
}
#endif

// ---- Transcription with a VAD ---------------------------------------------------------------------------------

kggml_whisper_transcribe_params vad_params(kggml_whisper_vad * vad) {
    kggml_whisper_transcribe_params p{};
    EXPECT_EQ(kggml_whisper_transcribe_default_params(&p), KGGML_STATUS_OK);
    p.language = "en";
    p.n_threads = kThreads;
    p.vad = vad;
    return p;
}

struct Segment {
    int64_t t0;
    int64_t t1;
    std::string text;
};

std::vector<Segment> segments(const kggml_whisper_context * ctx) {
    int32_t n = 0;
    EXPECT_EQ(kggml_whisper_segment_count(ctx, &n), KGGML_STATUS_OK);
    std::vector<Segment> out;
    for (int32_t i = 0; i < n; ++i) {
        kggml_whisper_segment s{};
        EXPECT_EQ(kggml_whisper_get_segment(ctx, i, &s), KGGML_STATUS_OK);
        out.push_back({s.t0_ms, s.t1_ms, s.text});
    }
    return out;
}

std::vector<kggml_whisper_speech_region> context_regions(const kggml_whisper_context * ctx) {
    int32_t n = -1;
    EXPECT_EQ(kggml_whisper_speech_region_count(ctx, &n), KGGML_STATUS_OK);
    std::vector<kggml_whisper_speech_region> out(static_cast<size_t>(std::max(n, 0)));
    for (int32_t i = 0; i < n; ++i) {
        EXPECT_EQ(kggml_whisper_get_speech_region(ctx, i, &out[static_cast<size_t>(i)]), KGGML_STATUS_OK);
    }
    return out;
}

TEST(VadTranscribe, NoSpeechDecodesNothing) {
    const ContextPtr ctx = make_context();
    const VadPtr vad = make_vad(SileroVariant::NEVER);
    const auto params = vad_params(vad.get());
    const std::vector<float> pcm = bursts(16000 * 3);
#if defined(KGGML_WHISPER_TEST_HOOKS)
    const int64_t calls = kggml_whisper_test_full_call_count();
#endif
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &params), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
#if defined(KGGML_WHISPER_TEST_HOOKS)
    EXPECT_EQ(kggml_whisper_test_full_call_count(), calls);
#endif
    EXPECT_TRUE(segments(ctx.get()).empty());
    EXPECT_TRUE(context_regions(ctx.get()).empty());
    int32_t lang = -2;
    float prob = 0.0f;
    ASSERT_EQ(kggml_whisper_result_language(ctx.get(), &lang, &prob), KGGML_STATUS_OK);
    EXPECT_EQ(lang, 0); // the explicit "en"
}

// #467: a kept size-query result does not outlive a transcription with the same VAD.
TEST(VadTranscribe, ATranscriptionDropsTheKeptSizeQueryResult) {
    const ContextPtr ctx = make_context();
    const VadPtr vad = make_vad(SileroVariant::RANDOM);
    const auto params = vad_params(vad.get());
    std::vector<float> buffer = bursts(16000 * 12);
    const auto n = static_cast<int32_t>(buffer.size());
    int32_t count = 0;
    ASSERT_EQ(kggml_whisper_vad_detect_speech(vad.get(), buffer.data(), n, nullptr, nullptr, 0, &count),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    const auto first = detect(make_vad(SileroVariant::RANDOM).get(), buffer);
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), buffer.data(), buffer.size(), &params), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    // The app refills the same buffer with other audio.
    const std::vector<float> other = bursts(buffer.size(), 500, 2500);
    std::copy(other.begin(), other.end(), buffer.begin());
    const auto expected = detect(make_vad(SileroVariant::RANDOM).get(), other);
    const auto same = [](const kggml_whisper_speech_region & a, const kggml_whisper_speech_region & b) {
        return a.start_ms == b.start_ms && a.end_ms == b.end_ms;
    };
    ASSERT_FALSE(std::equal(first.begin(), first.end(), expected.begin(), expected.end(), same));
    expect_same_regions(detect(vad.get(), buffer), expected);
}

TEST(VadTranscribe, SpeechEverywhereDecodesTheWholeInput) {
    const ContextPtr ctx = make_context();
    const VadPtr vad = make_vad(SileroVariant::ALWAYS);
    const auto params = vad_params(vad.get());
    const std::vector<float> pcm = bursts(16000 * 3);
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &params), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    const auto regions = context_regions(ctx.get());
    ASSERT_EQ(regions.size(), 1U);
    EXPECT_EQ(regions[0].start_ms, 0);
#if defined(KGGML_WHISPER_TEST_HOOKS)
    int64_t spliced = 0;
    ASSERT_EQ(kggml_whisper_test_spliced_samples(ctx.get(), nullptr, &spliced), KGGML_STATUS_OK);
    EXPECT_EQ(spliced, static_cast<int64_t>(pcm.size()) - 1); // upstream stops at the last sample
#endif
    for (const auto & s : segments(ctx.get())) {
        EXPECT_GE(s.t0, 0);
        EXPECT_LE(s.t1, 3000);
        EXPECT_LE(s.t0, s.t1);
    }

    // A later call without a VAD has no regions, and an invalid VAD parameter is rejected before any work.
    auto plain = params;
    plain.vad = nullptr;
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &plain), KGGML_STATUS_OK);
    EXPECT_TRUE(context_regions(ctx.get()).empty());
    auto bad = params;
    bad.vad_params.threshold = 1.5f;
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &bad), KGGML_STATUS_INVALID_ARGUMENT);
    kggml_whisper_speech_region r{};
    EXPECT_EQ(kggml_whisper_get_speech_region(ctx.get(), 0, &r), KGGML_STATUS_INVALID_ARGUMENT);
}

/// The criterion of #302: kggml's VAD on a no-state context gives the same segments as upstream's whisper_full with
/// params.vad on a context with a default state (the only place upstream's VAD works), same model and parameters.
TEST(VadTranscribe, MatchesUpstreamWhisperFullWithVad) {
    for (const auto variant : {SileroVariant::RANDOM, SileroVariant::ALWAYS}) {
        const std::vector<float> pcm = bursts(16000 * 12);
        whisper_context_params cparams = whisper_context_default_params();
        cparams.use_gpu = false;
        cparams.flash_attn = true; // kggml's default
        std::unique_ptr<whisper_context, decltype(&whisper_free)> upstream(
            whisper_init_from_file_with_params(kggml::test::tiny_model_path().c_str(), cparams), whisper_free);
        ASSERT_NE(upstream, nullptr);
        whisper_full_params w = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        w.language = "en";
        w.n_threads = kThreads;
        w.print_progress = false;
        w.print_realtime = false;
        w.print_special = false;
        w.print_timestamps = false;
        w.vad = true;
        const std::string vad_path = kggml::test::tiny_silero_model_path(variant);
        w.vad_model_path = vad_path.c_str();
        w.vad_params = whisper_vad_default_params();
        ASSERT_EQ(whisper_full(upstream.get(), w, pcm.data(), static_cast<int>(pcm.size())), 0);

        const ContextPtr ctx = make_context();
        const VadPtr vad = make_vad(variant, whisper_vad_default_context_params().n_threads);
        const auto params = vad_params(vad.get());
        ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &params), KGGML_STATUS_OK)
            << kggml_whisper_last_error();

        const auto ours = segments(ctx.get());
        ASSERT_EQ(static_cast<int>(ours.size()), whisper_full_n_segments(upstream.get()));
        for (int i = 0; i < whisper_full_n_segments(upstream.get()); ++i) {
            const auto idx = static_cast<size_t>(i);
            EXPECT_EQ(ours[idx].t0, std::min<int64_t>(whisper_full_get_segment_t0(upstream.get(), i) * 10, 12000));
            EXPECT_EQ(ours[idx].t1, std::min<int64_t>(whisper_full_get_segment_t1(upstream.get(), i) * 10, 12000));
            EXPECT_EQ(ours[idx].text, whisper_full_get_segment_text(upstream.get(), i));
        }
        const auto regions = context_regions(ctx.get());
        EXPECT_EQ(static_cast<int>(regions.size()), whisper_full_n_vad_segments(upstream.get()));
        if (variant == SileroVariant::RANDOM) {
            EXPECT_GE(regions.size(), 2U); // a real splice: gaps and mapping
        }
        EXPECT_FALSE(ours.empty());
    }
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
TEST(VadTranscribe, CancellationDuringDetectionSkipsTheDecode) {
    const ContextPtr ctx = make_context();
    const VadPtr vad = make_vad(SileroVariant::ALWAYS);
    const auto params = vad_params(vad.get());
    const std::vector<float> pcm = bursts(16000 * 75);
    const int64_t calls = kggml_whisper_test_full_call_count();
    ASSERT_EQ(kggml_whisper_test_vad_abort_after_blocks(vad.get(), 1), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &params), KGGML_STATUS_CANCELLED);
    EXPECT_EQ(kggml_whisper_test_full_call_count(), calls);
    EXPECT_TRUE(context_regions(ctx.get()).empty());
    ASSERT_EQ(kggml_whisper_test_vad_abort_after_blocks(vad.get(), -1), KGGML_STATUS_OK);
    kggml_whisper_clear_abort(ctx.get());
    const std::vector<float> short_pcm = bursts(16000 * 2);
    EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), short_pcm.data(), short_pcm.size(), &params), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
}
#endif

TEST(VadTranscribe, StreamingStatesCarryTheirOwnRegions) {
    const ContextPtr ctx = make_context();
    kggml_whisper_state * raw = nullptr;
    ASSERT_EQ(kggml_whisper_state_create(ctx.get(), &raw), KGGML_STATUS_OK);
    const StatePtr state(raw, kggml_whisper_state_free);
    const VadPtr vad = make_vad(SileroVariant::ALWAYS);
    const auto params = vad_params(vad.get());
    const std::vector<float> pcm = bursts(16000 * 2);
    ASSERT_EQ(kggml_whisper_transcribe_with_state(ctx.get(), state.get(), pcm.data(), pcm.size(), &params, nullptr, 0,
                                                  nullptr, nullptr),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    int32_t n = 0;
    ASSERT_EQ(kggml_whisper_state_speech_region_count(state.get(), &n), KGGML_STATUS_OK);
    ASSERT_EQ(n, 1);
    kggml_whisper_speech_region r{};
    ASSERT_EQ(kggml_whisper_state_get_speech_region(state.get(), 0, &r), KGGML_STATUS_OK);
    EXPECT_EQ(r.start_ms, 0);
    EXPECT_EQ(kggml_whisper_state_get_speech_region(state.get(), 1, &r), KGGML_STATUS_INVALID_ARGUMENT);
    // The context's own results are untouched.
    ASSERT_EQ(kggml_whisper_speech_region_count(ctx.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 0);
}

// ---- Log filter ---------------------------------------------------------------------------------------------

#if defined(KGGML_WHISPER_TEST_HOOKS)
struct CapturedLog {
    std::vector<std::pair<int32_t, std::string>> lines;
};

void capture(int32_t level, const char * text, void * user_data) {
    static_cast<CapturedLog *>(user_data)->lines.emplace_back(level, text != nullptr ? text : "");
}

TEST(VadLog, PerCallVadInfoLinesAreDroppedEverythingElsePasses) {
    const VadPtr vad = make_vad(SileroVariant::RANDOM);
    CapturedLog log;
    kggml_whisper_test_capture_log(capture, &log);
    const std::vector<float> pcm = bursts(16000 * 5);
    static_cast<void>(detect(vad.get(), pcm));
    static_cast<void>(kggml_probs(vad.get(), pcm));
    for (const auto & [level, text] : log.lines) {
        EXPECT_NE(text.rfind("whisper_vad", 0), 0U) << text;
    }

    // ggml's logger is the filter now: warnings of the VAD and other lines pass, VAD INFO lines and their CONT do not.
    ggml_log_callback callback = nullptr;
    void * user_data = nullptr;
    ggml_log_get(&callback, &user_data);
    ASSERT_NE(callback, nullptr);
    log.lines.clear();
    callback(GGML_LOG_LEVEL_INFO, "whisper_vad_test: dropped\n", user_data);
    callback(GGML_LOG_LEVEL_CONT, "dropped continuation\n", user_data);
    callback(GGML_LOG_LEVEL_WARN, "whisper_vad_test: a warning\n", user_data);
    callback(GGML_LOG_LEVEL_CONT, "kept continuation\n", user_data);
    callback(GGML_LOG_LEVEL_INFO, "whisper_init: kept\n", user_data);
    callback(GGML_LOG_LEVEL_ERROR, "whisper_vad_test: an error\n", user_data);
    kggml_whisper_test_capture_log(nullptr, nullptr);
    ASSERT_EQ(log.lines.size(), 4U);
    EXPECT_EQ(log.lines[0].second, "whisper_vad_test: a warning\n");
    EXPECT_EQ(log.lines[1].second, "kept continuation\n");
    EXPECT_EQ(log.lines[2].second, "whisper_init: kept\n");
    EXPECT_EQ(log.lines[3].first, static_cast<int32_t>(GGML_LOG_LEVEL_ERROR));
}
#endif

} // namespace
