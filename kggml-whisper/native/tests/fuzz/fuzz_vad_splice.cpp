// fuzz_vad_splice.cpp - libFuzzer target for the Silero VAD splice and time mapping (#302, src/vad_splice.cpp).
//
// Random speech-region lists (sorted and non-overlapping like a detector's, or arbitrary), sample counts, overlaps and
// timestamps go through splice() and the segment / token time maps. Invariants:
//   - no crash or out-of-bounds access (ASan + UBSan), whatever the regions;
//   - the spliced buffer holds exactly the input's samples of every copied region, at its mapped place, and zeros
//     everywhere else (every input sample has its own value);
//   - the time table is strictly increasing in spliced time;
//   - for detector-like (sorted) regions: both maps are monotonic and stay within the times they map to; a negative
//     token time (not computed) passes through.
#include "fuzz_input.hpp"
#include "vad_splice.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

using kggml::whisper::fuzz::FuzzInput;
namespace vad = kggml::whisper::vad;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    FuzzInput in(data, size);
    const bool sorted = (in.u8() & 1u) == 0;
    const int n_samples = in.range(0, 16000 * 30);
    const int overlap = in.range(0, 4000);
    const int n_regions = in.range(0, 24);
    std::vector<vad::Region> regions;
    int64_t cursor = 0;
    for (int i = 0; i < n_regions; ++i) {
        if (sorted) {
            const int64_t start = cursor + in.range(0, 600);
            const int64_t end = start + in.range(1, 800);
            regions.push_back({start, end});
            cursor = end;
        } else {
            regions.push_back({in.range(-100, 4000), in.range(-100, 4000)});
        }
    }
    std::vector<float> pcm(static_cast<size_t>(n_samples));
    for (int i = 0; i < n_samples; ++i) pcm[static_cast<size_t>(i)] = static_cast<float>(i) + 1.0f;

    std::vector<float> out;
    vad::Mapping mapping;
    KGGML_FUZZ_CHECK(vad::splice(pcm.data(), n_samples, regions, overlap, out, mapping));
    // Overlaps never reach past the next region's end: with detector-like regions every input sample is copied at
    // most twice (plus the gaps).
    if (sorted) {
        KGGML_FUZZ_CHECK(out.size() <= 2 * static_cast<size_t>(n_samples) +
                                           static_cast<size_t>(n_regions) * static_cast<size_t>(vad::kGapSamples));
    }

    for (size_t i = 1; i < mapping.table.size(); ++i) {
        KGGML_FUZZ_CHECK(mapping.table[i - 1].processed < mapping.table[i].processed);
    }
    // Every region's samples are the input's at its exact offset, followed by a gap of zeros unless it is the last
    // region, and nothing else is written (#467). The ranges are recomputed here, independent of splice()'s.
    size_t offset = 0;
    size_t copied = 0;
    for (int i = 0; n_samples > 0 && i < n_regions; ++i) {
        const auto & region = regions[static_cast<size_t>(i)];
        const auto sample_at = [&](int64_t cs) { return std::clamp(vad::cs_to_samples(cs), 0, n_samples - 1); };
        const int first = sample_at(region.start);
        int end = sample_at(region.end);
        if (i + 1 < n_regions) {
            const int next_end = std::max(end, sample_at(regions[static_cast<size_t>(i) + 1].end));
            end = std::min({end + overlap, n_samples - 1, next_end});
        }
        if (end <= first) continue;
        KGGML_FUZZ_CHECK(copied < mapping.segments.size());
        KGGML_FUZZ_CHECK(mapping.segments[copied].orig_start == region.start);
        KGGML_FUZZ_CHECK(mapping.segments[copied].vad_start == vad::samples_to_cs(static_cast<int>(offset)));
        ++copied;
        const auto length = static_cast<size_t>(end - first);
        KGGML_FUZZ_CHECK(offset + length <= out.size());
        KGGML_FUZZ_CHECK(
            std::equal(pcm.begin() + first, pcm.begin() + end, out.begin() + static_cast<std::ptrdiff_t>(offset)));
        offset += length;
        if (i + 1 < n_regions) {
            const auto gap = static_cast<size_t>(vad::kGapSamples);
            KGGML_FUZZ_CHECK(offset + gap <= out.size());
            offset += gap;
            KGGML_FUZZ_CHECK(std::all_of(out.begin() + static_cast<std::ptrdiff_t>(offset - gap),
                                         out.begin() + static_cast<std::ptrdiff_t>(offset),
                                         [](float v) { return v == 0.0f; }));
        }
    }
    KGGML_FUZZ_CHECK(copied == mapping.segments.size());
    KGGML_FUZZ_CHECK(
        std::all_of(out.begin() + static_cast<std::ptrdiff_t>(offset), out.end(), [](float v) { return v == 0.0f; }));

    const int n_times = in.range(0, 32);
    std::vector<int64_t> times;
    for (int i = 0; i < n_times; ++i) times.push_back(in.range(-5, 70000));
    std::sort(times.begin(), times.end());
    int64_t prev_seg = INT64_MIN;
    int64_t prev_tok = INT64_MIN;
    for (const int64_t t : times) {
        const int64_t seg = vad::map_segment_t0(t, mapping);
        const int64_t seg1 = vad::map_segment_t1(t, seg, mapping);
        const int64_t tok = vad::map_token_time(t, mapping);
        if (t < 0) KGGML_FUZZ_CHECK(tok == t);
        if (!mapping.active()) {
            KGGML_FUZZ_CHECK(seg == t && seg1 == t && tok == t);
            continue;
        }
        KGGML_FUZZ_CHECK(seg1 >= seg);
        if (sorted && t >= 0) {
            // Segment times interpolate over the table (whose last gap may point at a region skipped for lying past
            // the audio, like upstream's), token times over the spliced regions.
            KGGML_FUZZ_CHECK(seg >= mapping.table.front().original && seg <= mapping.table.back().original);
            KGGML_FUZZ_CHECK(tok >= mapping.segments.front().orig_start && tok <= mapping.segments.back().orig_end);
            KGGML_FUZZ_CHECK(seg >= prev_seg);
            KGGML_FUZZ_CHECK(tok >= prev_tok);
            prev_seg = seg;
            prev_tok = tok;
        }
    }
    return 0;
}
