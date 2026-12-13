/*
 * kggml_diffusion_vocab_addons.h - the accessors of the tokenizer add-ons' libraries (#450): each
 * libkggml_diffusion_vocab_<name> exports one function returning its static kggml_diffusion_vocab_data, to pass to
 * kggml_diffusion_register_vocab(). Separate from kggml_diffusion_vocab.h so the engine's bindings never declare
 * functions its library does not define.
 */
#ifndef KGGML_DIFFUSION_VOCAB_ADDONS_H
#define KGGML_DIFFUSION_VOCAB_ADDONS_H

#include "kggml_diffusion_vocab.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(KGGML_DIFFUSION_VOCAB_ADDON_BUILD)
#        define KGGML_DIFFUSION_VOCAB_ADDON_API __declspec(dllexport)
#    else
#        define KGGML_DIFFUSION_VOCAB_ADDON_API
#    endif
#else
#    define KGGML_DIFFUSION_VOCAB_ADDON_API __attribute__((visibility("default")))
#endif

/** libkggml_diffusion_vocab_t5 (kggml-diffusion-tokenizer-t5). */
KGGML_DIFFUSION_VOCAB_ADDON_API const kggml_diffusion_vocab_data * kggml_diffusion_vocab_t5(void);
/** libkggml_diffusion_vocab_umt5 (kggml-diffusion-tokenizer-umt5). */
KGGML_DIFFUSION_VOCAB_ADDON_API const kggml_diffusion_vocab_data * kggml_diffusion_vocab_umt5(void);
/** libkggml_diffusion_vocab_qwen (kggml-diffusion-tokenizer-qwen). */
KGGML_DIFFUSION_VOCAB_ADDON_API const kggml_diffusion_vocab_data * kggml_diffusion_vocab_qwen(void);
/** libkggml_diffusion_vocab_mistral (kggml-diffusion-tokenizer-mistral). */
KGGML_DIFFUSION_VOCAB_ADDON_API const kggml_diffusion_vocab_data * kggml_diffusion_vocab_mistral(void);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_DIFFUSION_VOCAB_ADDONS_H */
