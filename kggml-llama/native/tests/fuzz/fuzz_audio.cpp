// fuzz_audio.cpp - libFuzzer target for the audio clips handed to libmtmd (issue #297).
//
// LlamaEngine passes app-supplied clips to kggml_llama_mtmd_tokenize_media() in memory: interleaved PCM (F32 or S16)
// with a caller-given sample rate and channel count, converted and resampled natively, or encoded WAV / MP3 / FLAC
// bytes decoded by miniaudio. Input layout: one kind byte (value % 3: PCM F32, PCM S16, encoded), u32 sample rate and
// u8 channel count (PCM only, little-endian, taken as they are so out-of-range values are exercised), then the clip
// bytes. Invariants: tokenize never aborts and returns OK or INVALID_ARGUMENT; a rate, channel count or size libmtmd
// must not see is always rejected; on success the chunks hold one media item and at least one 30 s window of tokens.
#include "fuzz_fixture.hpp"
#include "kggml_llama_mtmd.h"

#include <cstdint>
#include <string>

namespace f = kggml::llama::fuzz;

namespace {

kggml_llama_mtmd * projector() {
    static kggml_llama_mtmd * mtmd = [] {
        kggml_llama_mtmd_params p{};
        f::require(kggml_llama_mtmd_default_params(&p), "mtmd_default_params");
        p.n_threads = 1;
        kggml_llama_mtmd * m = nullptr;
        f::require(kggml_llama_mtmd_init(f::tiny_model(), kggml::test::tiny_audio_mmproj_path().c_str(), &p, &m),
                   "mtmd_init");
        return m;
    }();
    return mtmd;
}

uint32_t u32_at(const uint8_t * data, size_t size, size_t at) {
    uint32_t v = 0;
    for (size_t i = 0; i < 4; ++i) v |= (at + i < size ? static_cast<uint32_t>(data[at + i]) : 0u) << (8 * i);
    return v;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    // Small inputs keep every run fast: an encoded clip may still declare up to KGGML_LLAMA_MAX_AUDIO_SAMPLES_PER_BYTE
    // samples per byte.
    if (size > (1u << 14)) {
        return -1;
    }
    constexpr size_t kHeader = 6;
    static constexpr int32_t kKinds[] = {KGGML_LLAMA_MEDIA_AUDIO_PCM_F32, KGGML_LLAMA_MEDIA_AUDIO_PCM_S16,
                                         KGGML_LLAMA_MEDIA_AUDIO_ENCODED};
    kggml_llama_media media{};
    media.kind = kKinds[size > 0 ? data[0] % 3 : 0];
    media.sample_rate = static_cast<int32_t>(u32_at(data, size, 1));
    media.channels = size > 5 ? static_cast<int32_t>(data[5]) : 0;
    media.data = size > kHeader ? data + kHeader : nullptr;
    media.size = size > kHeader ? size - kHeader : 0;

    const std::string prompt = std::string("listen ") + kggml_llama_mtmd_default_marker() + " please";
    kggml_llama_mtmd_chunks * chunks = nullptr;
    const kggml_status s = kggml_llama_mtmd_tokenize_media(projector(), prompt.c_str(), &media, 1, 1, 0, &chunks);
    KGGML_LLAMA_FUZZ_CHECK(s == KGGML_STATUS_OK || s == KGGML_STATUS_INVALID_ARGUMENT);
    KGGML_LLAMA_FUZZ_CHECK((s == KGGML_STATUS_OK) == (chunks != nullptr));
    if (media.kind != KGGML_LLAMA_MEDIA_AUDIO_ENCODED) {
        const size_t sample = media.kind == KGGML_LLAMA_MEDIA_AUDIO_PCM_F32 ? 4 : 2;
        const bool valid_format = media.sample_rate >= KGGML_LLAMA_MIN_AUDIO_RATE &&
                                  media.sample_rate <= KGGML_LLAMA_MAX_AUDIO_RATE && media.channels >= 1 &&
                                  media.channels <= KGGML_LLAMA_MAX_AUDIO_CHANNELS && media.size > 0 &&
                                  media.size % (sample * static_cast<size_t>(media.channels)) == 0;
        if (!valid_format) {
            KGGML_LLAMA_FUZZ_CHECK(s == KGGML_STATUS_INVALID_ARGUMENT);
        }
    }
    if (chunks != nullptr) {
        int32_t n_tokens = 0;
        int32_t n_pos = 0;
        int32_t n_media = 0;
        KGGML_LLAMA_FUZZ_CHECK(kggml_llama_mtmd_chunks_info(chunks, &n_tokens, &n_pos, &n_media) == KGGML_STATUS_OK);
        KGGML_LLAMA_FUZZ_CHECK(n_media == 1);
        KGGML_LLAMA_FUZZ_CHECK(n_tokens >= kggml::test::kTinyAudioChunkTokens && n_pos > 0);
        kggml_llama_mtmd_chunks_free(chunks);
    }
    return 0;
}
