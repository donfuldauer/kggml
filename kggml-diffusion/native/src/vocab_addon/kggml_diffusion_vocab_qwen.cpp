// kggml_diffusion_vocab_qwen.cpp - libkggml_diffusion_vocab_qwen (#450): the Qwen2 BPE merges (Qwen-Image, Z-Image, Ovis-Image, FLUX.2 klein, HiDream-O1, Anima),
// as data for kggml_diffusion_register_vocab(). Links nothing; the bytes are stable-diffusion.cpp's own generated
// tokenizers/vocab/qwen.hpp at the pinned commit.
#include "kggml_diffusion_vocab_addons.h"

#include "tokenizers/vocab/qwen.hpp"

extern "C" KGGML_DIFFUSION_VOCAB_ADDON_API const kggml_diffusion_vocab_data * kggml_diffusion_vocab_qwen(void) {
    static const kggml_diffusion_vocab_data data{
        KGGML_DIFFUSION_VOCAB_ABI_VERSION,
        KGGML_DIFFUSION_VOCAB_QWEN2,
        qwen2_merges_utf8_c_str,
        sizeof(qwen2_merges_utf8_c_str),
        nullptr,
        0,
    };
    return &data;
}
