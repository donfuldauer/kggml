// kggml_diffusion_vocab_mistral.cpp - libkggml_diffusion_vocab_mistral (#450): the Mistral BPE merges and vocab.json (FLUX.2, ERNIE-Image),
// as data for kggml_diffusion_register_vocab(). Links nothing; the bytes are stable-diffusion.cpp's own generated
// tokenizers/vocab/mistral.hpp at the pinned commit.
#include "kggml_diffusion_vocab_addons.h"

#include "tokenizers/vocab/mistral.hpp"

extern "C" KGGML_DIFFUSION_VOCAB_ADDON_API const kggml_diffusion_vocab_data * kggml_diffusion_vocab_mistral(void) {
    static const kggml_diffusion_vocab_data data{
        KGGML_DIFFUSION_VOCAB_ABI_VERSION, KGGML_DIFFUSION_VOCAB_MISTRAL, mistral_merges_utf8_c_str,
        sizeof(mistral_merges_utf8_c_str), mistral_vocab_json_utf8_c_str, sizeof(mistral_vocab_json_utf8_c_str),
    };
    return &data;
}
