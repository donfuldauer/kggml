// kggml_diffusion_vocab_t5.cpp - libkggml_diffusion_vocab_t5 (#450): the T5 tokenizer.json (SD3 / 3.5, FLUX.1, Chroma, Anima),
// as data for kggml_diffusion_register_vocab(). Links nothing; the bytes are stable-diffusion.cpp's own generated
// tokenizers/vocab/clip_t5.hpp at the pinned commit.
// clip_t5.hpp also holds the CLIP merges, which the engine embeds; unreferenced here, that static array is not emitted.
#include "kggml_diffusion_vocab_addons.h"

#include "tokenizers/vocab/clip_t5.hpp"

extern "C" KGGML_DIFFUSION_VOCAB_ADDON_API const kggml_diffusion_vocab_data * kggml_diffusion_vocab_t5(void) {
    static const kggml_diffusion_vocab_data data{
        KGGML_DIFFUSION_VOCAB_ABI_VERSION,
        KGGML_DIFFUSION_VOCAB_T5,
        t5_tokenizer_json_str,
        sizeof(t5_tokenizer_json_str),
        nullptr,
        0,
    };
    return &data;
}
