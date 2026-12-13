// fuzz_image.cpp - libFuzzer target for the image buffers handed to libmtmd (issue #204).
//
// LlamaEngine passes app-supplied images to kggml_llama_mtmd_tokenize() in memory: raw RGB888 with a caller-given
// width / height, or encoded bytes (PNG / JPEG / BMP / GIF / ...) decoded in memory. Input layout: one format byte
// (bit 0: RGB / encoded), u16 width and u16 height (RGB only, little-endian, taken modulo 97 so allocations stay
// small), then the image bytes. Invariants: tokenize returns OK or INVALID_ARGUMENT; an RGB buffer whose size is not
// width * height * 3 is always rejected; on success the chunks hold exactly one image and at least its tokens.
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
        f::require(kggml_llama_mtmd_init(f::tiny_model(), kggml::test::tiny_mmproj_path().c_str(), &p, &m),
                   "mtmd_init");
        return m;
    }();
    return mtmd;
}

uint32_t u16_at(const uint8_t * data, size_t size, size_t at) {
    const uint32_t lo = at < size ? data[at] : 0;
    const uint32_t hi = at + 1 < size ? data[at + 1] : 0;
    return lo | (hi << 8);
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    if (size > (1u << 18)) {
        return -1;
    }
    constexpr size_t kHeader = 5;
    const bool encoded = size > 0 && (data[0] & 1) != 0;
    kggml_llama_image image{};
    image.format = encoded ? KGGML_LLAMA_IMAGE_ENCODED : KGGML_LLAMA_IMAGE_RGB;
    image.width = u16_at(data, size, 1) % 97;
    image.height = u16_at(data, size, 3) % 97;
    image.data = size > kHeader ? data + kHeader : nullptr;
    image.size = size > kHeader ? size - kHeader : 0;

    const std::string prompt = std::string("describe ") + kggml_llama_mtmd_default_marker() + " please";
    kggml_llama_mtmd_chunks * chunks = nullptr;
    const kggml_status s = kggml_llama_mtmd_tokenize(projector(), prompt.c_str(), &image, 1, 1, 0, &chunks);
    KGGML_LLAMA_FUZZ_CHECK(s == KGGML_STATUS_OK || s == KGGML_STATUS_INVALID_ARGUMENT);
    KGGML_LLAMA_FUZZ_CHECK((s == KGGML_STATUS_OK) == (chunks != nullptr));
    if (!encoded && static_cast<uint64_t>(image.width) * image.height * 3u != image.size) {
        KGGML_LLAMA_FUZZ_CHECK(s == KGGML_STATUS_INVALID_ARGUMENT);
    }
    if (chunks != nullptr) {
        int32_t n_tokens = 0;
        int32_t n_pos = 0;
        int32_t n_images = 0;
        KGGML_LLAMA_FUZZ_CHECK(kggml_llama_mtmd_chunks_info(chunks, &n_tokens, &n_pos, &n_images) == KGGML_STATUS_OK);
        KGGML_LLAMA_FUZZ_CHECK(n_images == 1);
        KGGML_LLAMA_FUZZ_CHECK(n_tokens >= kggml::test::kTinyMmprojImageTokens && n_pos > 0);
        kggml_llama_mtmd_chunks_free(chunks);
    }
    return 0;
}
