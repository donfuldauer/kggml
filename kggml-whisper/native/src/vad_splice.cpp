// vad_splice.cpp - see vad_splice.hpp. Every function mirrors the upstream code named in its comment
// (kggml-whisper/native/third_party/whisper.cpp/src/whisper.cpp at the pinned commit) so that a transcription with
// kggml's VAD maps times exactly like whisper_full() with params.vad does.
#include "vad_splice.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace kggml::whisper::vad {

// Upstream rounds by adding 0.5 and truncating (also for negative values); a different rounding would move the
// spliced boundaries away from whisper_full()'s.
int cs_to_samples(int64_t cs) {
    // NOLINTNEXTLINE(bugprone-incorrect-roundings): bit-exact port of whisper.cpp's cs_to_samples()
    return static_cast<int>((static_cast<double>(cs) / 100.0) * kSampleRate + 0.5);
}

int64_t samples_to_cs(int samples) {
    // NOLINTNEXTLINE(bugprone-incorrect-roundings): bit-exact port of whisper.cpp's samples_to_cs()
    return static_cast<int64_t>((samples / static_cast<double>(kSampleRate)) * 100.0 + 0.5);
}

namespace {

/// The sample range of region `i` that whisper_vad()'s copy loop takes: start / end clamped to the last sample, the
/// end extended by the overlap for every region but the last. `original_end` is the end before the overlap.
///
/// Unlike upstream, the overlap never extends past the next region's end: with the default 100 ms overlap and 250 ms
/// minimum speech this never binds, but a huge overlap (up to 134 s is accepted) over many short regions would
/// otherwise copy the same audio again and again (gigabytes from minutes of input).
struct SampleRange {
    int start;
    int original_end;
    int end;
};

SampleRange sample_range(const std::vector<Region> & regions, size_t i, int n_samples, int overlap_samples) {
    const int last = n_samples - 1;
    SampleRange r{};
    // Upstream clamps to the last sample only; a negative time (never produced by its detector) is clamped to 0 here
    // so that no region can read before the audio.
    r.start = std::clamp(cs_to_samples(regions[i].start), 0, last);
    r.original_end = std::clamp(cs_to_samples(regions[i].end), 0, last);
    r.end = r.original_end;
    if (i + 1 < regions.size()) {
        const int next_end = std::max(r.original_end, std::clamp(cs_to_samples(regions[i + 1].end), 0, last));
        r.end = std::min({static_cast<int>(std::min<int64_t>(int64_t{r.end} + overlap_samples, last)), next_end});
    }
    return r;
}

} // namespace

bool splice(const float * samples, int n_samples, const std::vector<Region> & regions, int overlap_samples,
            std::vector<float> & out, Mapping & mapping) {
    out.clear();
    mapping.clear();
    if (regions.empty() || n_samples <= 0 || samples == nullptr) {
        return true;
    }
    overlap_samples = std::max(overlap_samples, 0);
    const size_t n_regions = regions.size();

    // whisper_vad()'s size: the sum of every region's length (start not clamped, end clamped after the overlap) plus
    // a gap after every region but the last. Upstream copies with the clamped start, which can only make a region
    // longer when a start lies past the audio; the buffer is grown to what is actually written in that case.
    int64_t upstream_total = 0;
    int64_t written = 0;
    for (size_t i = 0; i < n_regions; ++i) {
        const SampleRange r = sample_range(regions, i, n_samples, overlap_samples);
        // Upstream's end: the unclamped end plus the overlap, clamped to the last sample (and, here, to the next
        // region's end like sample_range()).
        int64_t end = int64_t{cs_to_samples(regions[i].end)};
        if (i + 1 < n_regions) end = std::min(end + overlap_samples, int64_t{std::max(r.end, r.original_end)});
        end = std::min(end, int64_t{n_samples} - 1);
        upstream_total += end - cs_to_samples(regions[i].start);
        if (r.end - r.start > 0) {
            written += r.end - r.start;
            if (i + 1 < n_regions) written += kGapSamples;
        }
    }
    upstream_total += static_cast<int64_t>(n_regions - 1) * kGapSamples;
    // The decoder takes an int sample count.
    if (std::max(upstream_total, written) > INT32_MAX) return false;
    out.assign(static_cast<size_t>(std::max(std::max(upstream_total, written), int64_t{0})), 0.0f);

    mapping.segments.reserve(n_regions);
    mapping.table.reserve(n_regions * 4);
    int offset = 0;
    for (size_t i = 0; i < n_regions; ++i) {
        const SampleRange r = sample_range(regions, i, n_samples, overlap_samples);
        const int segment_length = r.end - r.start;
        if (segment_length <= 0) continue;
        SegmentInfo segment;
        segment.orig_start = regions[i].start;
        segment.orig_end = regions[i].end;
        segment.vad_start = samples_to_cs(offset);
        segment.vad_end = samples_to_cs(offset + (r.original_end - r.start));
        mapping.table.push_back({segment.vad_start, segment.orig_start});
        mapping.table.push_back({segment.vad_end, segment.orig_end});
        mapping.segments.push_back(segment);

        std::memcpy(out.data() + offset, samples + r.start, static_cast<size_t>(segment_length) * sizeof(float));
        offset += segment_length;
        if (i + 1 < n_regions) {
            mapping.table.push_back({samples_to_cs(offset), segment.orig_end});
            mapping.table.push_back({samples_to_cs(offset + kGapSamples), regions[i + 1].start});
            // The gap itself is already zero (out.assign).
            offset += kGapSamples;
        }
    }

    // Sorted by spliced time, duplicates of a spliced time removed (upstream's std::sort + std::unique).
    std::sort(mapping.table.begin(), mapping.table.end(),
              [](const TimeMapping & a, const TimeMapping & b) { return a.processed < b.processed; });
    const auto last =
        std::unique(mapping.table.begin(), mapping.table.end(),
                    [](const TimeMapping & a, const TimeMapping & b) { return a.processed == b.processed; });
    mapping.table.erase(last, mapping.table.end());
    return true;
}

namespace {

/// map_processed_to_original_time(): piecewise-linear interpolation over the table, clamped to its ends.
int64_t map_processed_to_original(int64_t t, const std::vector<TimeMapping> & table) {
    if (table.empty()) return t;
    if (t <= table.front().processed) return table.front().original;
    if (t >= table.back().processed) return table.back().original;
    const auto upper = std::lower_bound(table.begin(), table.end(), t,
                                        [](const TimeMapping & entry, int64_t time) { return entry.processed < time; });
    if (upper->processed == t) return upper->original;
    const auto lower = upper - 1;
    const int64_t processed_diff = upper->processed - lower->processed;
    if (processed_diff == 0) return lower->original;
    const int64_t original_diff = upper->original - lower->original;
    return lower->original + ((t - lower->processed) * original_diff) / processed_diff;
}

} // namespace

int64_t map_segment_t0(int64_t t, const Mapping & mapping) {
    if (!mapping.active()) return t;
    return map_processed_to_original(t, mapping.table);
}

int64_t map_segment_t1(int64_t t, int64_t orig_t0, const Mapping & mapping) {
    if (!mapping.active()) return t;
    int64_t orig_t1 = map_processed_to_original(t, mapping.table);
    constexpr int64_t kMinDuration = 10; // upstream's minimum segment duration
    if (orig_t1 - orig_t0 < kMinDuration) orig_t1 = orig_t0 + kMinDuration;
    return orig_t1;
}

int64_t map_token_time(int64_t t, const Mapping & mapping) {
    if (t < 0 || !mapping.active()) return t;
    const auto & segs = mapping.segments;
    if (t <= segs.front().vad_start) return segs.front().orig_start;
    if (t >= segs.back().vad_end) return segs.back().orig_end;
    for (size_t i = 0; i < segs.size(); ++i) {
        const SegmentInfo & s = segs[i];
        if (t >= s.vad_start && t <= s.vad_end) {
            const int64_t vd = s.vad_end - s.vad_start;
            if (vd <= 0) return s.orig_start;
            return s.orig_start + (t - s.vad_start) * (s.orig_end - s.orig_start) / vd;
        }
        if (i + 1 < segs.size() && t > s.vad_end && t < segs[i + 1].vad_start) {
            const int64_t mid = (s.vad_end + segs[i + 1].vad_start) / 2;
            return t <= mid ? s.orig_end : segs[i + 1].orig_start;
        }
    }
    return t;
}

} // namespace kggml::whisper::vad
