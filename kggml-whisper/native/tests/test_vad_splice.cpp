// vad_splice (#302): splicing of the detected speech regions and the mapping of decoded times back to the input, the
// port of whisper.cpp's whisper_vad() splice and of its segment / token time maps.
#include "vad_splice.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {

using kggml::whisper::vad::kGapSamples;
using kggml::whisper::vad::Mapping;
using kggml::whisper::vad::Region;

std::vector<float> ramp(int n) {
    std::vector<float> pcm(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) pcm[static_cast<size_t>(i)] = static_cast<float>(i + 1);
    return pcm;
}

TEST(VadSplice, TimeConversionsRoundLikeUpstream) {
    using kggml::whisper::vad::cs_to_samples;
    using kggml::whisper::vad::samples_to_cs;
    EXPECT_EQ(cs_to_samples(0), 0);
    EXPECT_EQ(cs_to_samples(1), 160);
    EXPECT_EQ(cs_to_samples(250), 40000);
    EXPECT_EQ(samples_to_cs(0), 0);
    EXPECT_EQ(samples_to_cs(79), 0);
    EXPECT_EQ(samples_to_cs(80), 1);
    EXPECT_EQ(samples_to_cs(16000), 100);
}

TEST(VadSplice, NoRegionsOrNoAudioGiveNothing) {
    const std::vector<float> pcm = ramp(16000);
    std::vector<float> out = {1.0f};
    Mapping m;
    m.segments.push_back({});
    EXPECT_TRUE(kggml::whisper::vad::splice(pcm.data(), 16000, {}, 1600, out, m));
    EXPECT_TRUE(out.empty());
    EXPECT_FALSE(m.active());
    EXPECT_TRUE(kggml::whisper::vad::splice(pcm.data(), 0, {{0, 100}}, 1600, out, m));
    EXPECT_TRUE(out.empty());
    EXPECT_TRUE(kggml::whisper::vad::splice(nullptr, 16000, {{0, 100}}, 1600, out, m));
    EXPECT_TRUE(out.empty());
    // An inactive mapping passes every time through.
    EXPECT_EQ(kggml::whisper::vad::map_segment_t0(123, m), 123);
    EXPECT_EQ(kggml::whisper::vad::map_segment_t1(5, 4, m), 5);
    EXPECT_EQ(kggml::whisper::vad::map_token_time(77, m), 77);
}

TEST(VadSplice, OneRegionIsCopiedWithoutGapOrOverlap) {
    const std::vector<float> pcm = ramp(48000);
    std::vector<float> out;
    Mapping m;
    EXPECT_TRUE(kggml::whisper::vad::splice(pcm.data(), 48000, {{50, 150}}, 1600, out, m)); // 0.5 s .. 1.5 s
    ASSERT_EQ(out.size(), 16000U);
    EXPECT_EQ(out.front(), pcm[8000]);
    EXPECT_EQ(out.back(), pcm[23999]);
    ASSERT_EQ(m.segments.size(), 1U);
    EXPECT_EQ(m.segments[0].vad_start, 0);
    EXPECT_EQ(m.segments[0].vad_end, 100);
    EXPECT_EQ(m.segments[0].orig_start, 50);
    EXPECT_EQ(m.segments[0].orig_end, 150);
    // Segment times interpolate linearly and clamp at the table's ends.
    EXPECT_EQ(kggml::whisper::vad::map_segment_t0(0, m), 50);
    EXPECT_EQ(kggml::whisper::vad::map_segment_t0(40, m), 90);
    EXPECT_EQ(kggml::whisper::vad::map_segment_t0(500, m), 150);
    // A segment end keeps at least 10 cs after its start.
    EXPECT_EQ(kggml::whisper::vad::map_segment_t1(100, 145, m), 155);
}

TEST(VadSplice, TwoRegionsGetOverlapAndAZeroGap) {
    const std::vector<float> pcm = ramp(16000 * 10);
    std::vector<float> out;
    Mapping m;
    // 1 s .. 2 s and 5 s .. 6 s, 100 ms overlap.
    EXPECT_TRUE(kggml::whisper::vad::splice(pcm.data(), 160000, {{100, 200}, {500, 600}}, 1600, out, m));
    ASSERT_EQ(out.size(), static_cast<size_t>(16000 + 1600 + kGapSamples + 16000));
    EXPECT_EQ(out[0], pcm[16000]);
    EXPECT_EQ(out[17599], pcm[33599]); // the overlap continues the first region
    for (size_t i = 17600; i < 17600 + kGapSamples; ++i) ASSERT_EQ(out[i], 0.0f) << i;
    EXPECT_EQ(out[17600 + kGapSamples], pcm[80000]);
    ASSERT_EQ(m.segments.size(), 2U);
    EXPECT_EQ(m.segments[1].vad_start, 120); // 1.0 s + 0.1 s overlap + 0.1 s gap
    EXPECT_EQ(m.segments[1].vad_end, 220);
    // Table: {0,100} {100,200} {110,200} {120,500} {120,500} {220,600}: the duplicate spliced time is removed.
    ASSERT_EQ(m.table.size(), 5U);
    EXPECT_EQ(m.table[2].processed, 110);
    EXPECT_EQ(m.table[2].original, 200);

    // Tokens: inside a region interpolated within it, inside the overlap / gap snapped to the nearer boundary.
    EXPECT_EQ(kggml::whisper::vad::map_token_time(50, m), 150);
    EXPECT_EQ(kggml::whisper::vad::map_token_time(105, m), 200);
    EXPECT_EQ(kggml::whisper::vad::map_token_time(118, m), 500);
    EXPECT_EQ(kggml::whisper::vad::map_token_time(170, m), 550);
    EXPECT_EQ(kggml::whisper::vad::map_token_time(400, m), 600);
    EXPECT_EQ(kggml::whisper::vad::map_token_time(-1, m), -1); // not computed (e.g. DTW off) passes through
    // Segments interpolate over the whole table, gaps included.
    EXPECT_EQ(kggml::whisper::vad::map_segment_t0(115, m), 350);
}

TEST(VadSplice, AdjacentRegionsAndRegionsAtTheEdges) {
    const std::vector<float> pcm = ramp(32000);
    std::vector<float> out;
    Mapping m;
    // Starts at sample 0, ends exactly where the next begins, which runs past the end of the audio.
    EXPECT_TRUE(kggml::whisper::vad::splice(pcm.data(), 32000, {{0, 100}, {100, 250}}, 1600, out, m));
    ASSERT_EQ(m.segments.size(), 2U);
    EXPECT_EQ(out[0], pcm[0]);
    // The first region's overlap reads into the second; the last region stops at the last sample (upstream's n - 1).
    EXPECT_EQ(out.size(), static_cast<size_t>(17600 + kGapSamples + 15999));
    EXPECT_EQ(out.back(), pcm[31998]);
    EXPECT_EQ(m.segments[1].orig_end, 250);
}

TEST(VadSplice, AnOverlapNeverReachesPastTheNextRegionsEnd) {
    // 1 s of audio, regions of 10 ms every 50 ms, a 134 s overlap: each region's overlap stops at the next region's
    // end instead of copying the rest of the audio again (upstream would splice ~20 x 1 s here).
    const std::vector<float> pcm = ramp(16000);
    std::vector<Region> regions;
    for (int64_t cs = 0; cs + 1 <= 95; cs += 5) regions.push_back({cs, cs + 1});
    std::vector<float> out;
    Mapping m;
    EXPECT_TRUE(kggml::whisper::vad::splice(pcm.data(), 16000, regions, 134217 * 16, out, m));
    ASSERT_EQ(m.segments.size(), regions.size());
    // Every region but the last copies its start .. the next region's end (6 cs = 960 samples).
    EXPECT_EQ(out.size(), (regions.size() - 1) * (960 + static_cast<size_t>(kGapSamples)) + 160);
    EXPECT_EQ(out[0], pcm[0]);
    EXPECT_EQ(out[959], pcm[959]);
    EXPECT_EQ(out[960], 0.0f); // the gap
    EXPECT_EQ(out[960 + static_cast<size_t>(kGapSamples)], pcm[800]);
}

TEST(VadSplice, RegionsPastTheAudioAreSkippedSafely) {
    const std::vector<float> pcm = ramp(16000);
    std::vector<float> out;
    Mapping m;
    // The second region starts after the audio: its clamped length is 0 and it is skipped like upstream does.
    EXPECT_TRUE(kggml::whisper::vad::splice(pcm.data(), 16000, {{10, 50}, {200, 300}}, 0, out, m));
    ASSERT_EQ(m.segments.size(), 1U);
    EXPECT_GE(out.size(), 6400U);
    EXPECT_EQ(out[0], pcm[1600]);
}

TEST(VadSplice, NegativeRegionTimesNeverReadBeforeTheAudio) {
    // Found by fuzz_vad_splice: upstream only clamps to the last sample.
    const std::vector<float> pcm = ramp(16000);
    std::vector<float> out;
    Mapping m;
    EXPECT_TRUE(kggml::whisper::vad::splice(pcm.data(), 16000, {{-50, 20}}, 0, out, m));
    ASSERT_FALSE(out.empty());
    EXPECT_EQ(out[0], pcm[0]);
}

TEST(VadSplice, TokenTimeInAGapSnapsToTheNearerBoundary) {
    Mapping m;
    m.segments = {{100, 200, 50, 50}, {300, 400, 60, 160}};
    m.table = {{50, 100}, {60, 300}, {160, 400}};
    EXPECT_EQ(kggml::whisper::vad::map_token_time(50, m), 100);
    EXPECT_EQ(kggml::whisper::vad::map_token_time(55, m), 200);
    EXPECT_EQ(kggml::whisper::vad::map_token_time(56, m), 300);
}

} // namespace
