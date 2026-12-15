// vad_splice.hpp - INTERNAL: splicing of the detected speech and mapping of decoded times back to the caller's audio
// (#302). A port of whisper.cpp's whisper_vad() splicing and of its two time-mapping functions
// (map_processed_to_original_time, whisper_map_token_time_segment_aware), which upstream only runs inside
// whisper_full() on the context's default state. Pure arithmetic: no whisper.cpp or ggml dependency.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kggml::whisper::vad {

/// 16 kHz: every sample / time conversion below is upstream's (WHISPER_SAMPLE_RATE).
constexpr int kSampleRate = 16000;

/// Samples of the zero gap upstream puts between two spliced speech regions (0.1 s).
constexpr int kGapSamples = kSampleRate / 10;

/// A detected speech region in centiseconds of the original audio (upstream's whisper_vad_segment).
struct Region {
    int64_t start = 0;
    int64_t end = 0;
};

/// One spliced region: its place in the original audio and in the spliced audio, in centiseconds.
struct SegmentInfo {
    int64_t orig_start = 0;
    int64_t orig_end = 0;
    int64_t vad_start = 0;
    int64_t vad_end = 0;
};

/// A point of the piecewise-linear spliced -> original time map, in centiseconds.
struct TimeMapping {
    int64_t processed = 0;
    int64_t original = 0;
};

/// The time mapping of one spliced transcription (empty = no VAD: times pass through unchanged).
struct Mapping {
    std::vector<SegmentInfo> segments;
    std::vector<TimeMapping> table;

    [[nodiscard]] bool active() const { return !segments.empty() && !table.empty(); }
    void clear() {
        segments.clear();
        table.clear();
    }
};

/// Upstream's cs_to_samples(): centiseconds to 16 kHz samples, rounded.
int cs_to_samples(int64_t cs);

/// Upstream's samples_to_cs(): 16 kHz samples to centiseconds, rounded.
int64_t samples_to_cs(int samples);

/**
 * Splices `regions` of `samples` (n_samples, 16 kHz mono) like upstream's whisper_vad(): each region followed by
 * `overlap_samples` of the audio after it (except the last), regions separated by kGapSamples zeros. Writes the spliced
 * audio to `out` (resized; upstream's length, which counts a gap for every region but the last) and the time map to
 * `mapping`. With no regions (or n_samples == 0) `out` and `mapping` are emptied. An overlap never extends past the
 * next region's end (a bound upstream lacks; it never binds with sane settings). Returns false, with `out` and
 * `mapping` empty, when the spliced audio would exceed INT32_MAX samples.
 */
[[nodiscard]] bool splice(const float * samples, int n_samples, const std::vector<Region> & regions,
                          int overlap_samples, std::vector<float> & out, Mapping & mapping);

/// A segment start time (centiseconds of the spliced audio) mapped to the original audio (whisper_full_get_segment_t0).
int64_t map_segment_t0(int64_t t, const Mapping & mapping);

/// A segment end time mapped to the original audio, at least 10 cs after the mapped start `orig_t0`
/// (whisper_full_get_segment_t1).
int64_t map_segment_t1(int64_t t, int64_t orig_t0, const Mapping & mapping);

/// A token time (centiseconds) mapped segment-aware: inside a region interpolated within it, inside a gap snapped to the
/// nearer region boundary (whisper_map_token_time_segment_aware). Negative times (not computed) pass through.
int64_t map_token_time(int64_t t, const Mapping & mapping);

} // namespace kggml::whisper::vad
