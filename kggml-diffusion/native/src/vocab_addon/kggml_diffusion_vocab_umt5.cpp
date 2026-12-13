// kggml_diffusion_vocab_umt5.cpp - libkggml_diffusion_vocab_umt5 (#450): the UMT5 tokenizer.json (Wan 2.1 / 2.2),
// as data for kggml_diffusion_register_vocab(). Links nothing; the bytes are stable-diffusion.cpp's own generated
// tokenizers/vocab/umt5.hpp at the pinned commit.
#include "kggml_diffusion_vocab_addons.h"

#include "tokenizers/vocab/umt5.hpp"

extern "C" KGGML_DIFFUSION_VOCAB_ADDON_API const kggml_diffusion_vocab_data * kggml_diffusion_vocab_umt5(void) {
    static const kggml_diffusion_vocab_data data{
        KGGML_DIFFUSION_VOCAB_ABI_VERSION,
        KGGML_DIFFUSION_VOCAB_UMT5,
        umt5_tokenizer_json_str,
        sizeof(umt5_tokenizer_json_str),
        nullptr,
        0,
    };
    return &data;
}
