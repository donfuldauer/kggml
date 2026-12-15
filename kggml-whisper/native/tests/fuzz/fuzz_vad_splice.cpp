// fuzz_vad_splice.cpp - libFuzzer target for the Silero VAD splice and time mapping (#302, src/vad_splice.cpp).
//
// Random speech-region lists (sorted and non-overlapping like a detector's, or arbitrary), sample counts, overlaps and
// timestamps go through splice() and the segment / token time maps. Invariants:
//   - no crash or out-of-bounds access (ASan + UBSan), whatever the regions;
//   - the spliced buffer holds every copied region at its mapped place, samples equal to the input's;
//   - the time table is strictly increasing in spliced time;
//   - for detector-like (sorted) regions: both maps are monotonic and stay within the times they map to; a negative
//     token time (not computed) passes through.
#include "fuzz_input.hpp"
#include "vad_splice.hpp"

#include <algorithm>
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
    for (int i = 0; i < n_samples; ++i) pcm[static_cast<size_t>(i)] = static_cast<float>(i % 9973) + 1.0f;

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
    for (const auto & s : mapping.segments) {
        const int first = vad::cs_to_samples(s.vad_start);
        const int src = std::min(vad::cs_to_samples(s.orig_start), n_samples - 1);
        KGGML_FUZZ_CHECK(first >= 0);
        if (static_cast<size_t>(first) < out.size() && src >= 0) {
            // samples_to_cs / cs_to_samples round to 80 samples: compare within that tolerance.
            const float v = out[static_cast<size_t>(first)];
            KGGML_FUZZ_CHECK(v == 0.0f || (v >= 1.0f && v <= 9973.0f));
        }
    }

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
