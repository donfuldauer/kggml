/*
 * kggml_diffusion_vocab.h - the tokenizer vocabularies of stable-diffusion.cpp, as data the engine registers (#450).
 *
 * libkggml_diffusion embeds only the CLIP vocabulary (every SD 1.x / 2.x / XL model needs it). The T5, UMT5, Qwen2
 * and Mistral vocabularies (~19 MB together) live in the opt-in tokenizer add-ons, one data library each
 * (libkggml_diffusion_vocab_<name>, published as com.donfuldauer:kggml-diffusion-tokenizer-<name>). An add-on's
 * library exports one accessor returning a static kggml_diffusion_vocab_data; the app hands that pointer to the
 * engine with kggml_diffusion_register_vocab() (the Kotlin add-on's install() does this). The add-ons link nothing:
 * this header holds only data types.
 *
 * A model whose text encoder needs a vocabulary that is not registered fails in kggml_diffusion_context_create()
 * with KGGML_STATUS_INVALID_ARGUMENT and a message naming the add-on to add.
 */
#ifndef KGGML_DIFFUSION_VOCAB_H
#define KGGML_DIFFUSION_VOCAB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Version of kggml_diffusion_vocab_data; the engine refuses data of another version. */
#define KGGML_DIFFUSION_VOCAB_ABI_VERSION 1

/** The vocabularies a tokenizer add-on can provide (kggml_diffusion_vocab_data.kind). */
typedef enum kggml_diffusion_vocab_kind {
    /** T5 (SentencePiece unigram, tokenizer.json): SD3 / 3.5, FLUX.1, Chroma, Anima. */
    KGGML_DIFFUSION_VOCAB_T5 = 0,
    /** UMT5 (SentencePiece unigram, tokenizer.json): Wan 2.1 / 2.2. */
    KGGML_DIFFUSION_VOCAB_UMT5 = 1,
    /** Qwen2 (byte-level BPE merges): Qwen-Image (+ Edit), Z-Image, Ovis-Image, FLUX.2 klein, HiDream-O1, Anima. */
    KGGML_DIFFUSION_VOCAB_QWEN2 = 2,
    /** Mistral (BPE merges + vocab.json): FLUX.2, ERNIE-Image. */
    KGGML_DIFFUSION_VOCAB_MISTRAL = 3,
    KGGML_DIFFUSION_VOCAB_COUNT = 4
} kggml_diffusion_vocab_kind;

/**
 * One vocabulary, as static data of the add-on's library: it must stay valid (the library loaded) for the rest of
 * the process. `primary` is the tokenizer.json (T5, UMT5) or the merges (Qwen2, Mistral); `secondary` is Mistral's
 * vocab.json and NULL / 0 for the others. Sizes are in bytes, without a terminator.
 */
typedef struct kggml_diffusion_vocab_data {
    int32_t abi_version; /* KGGML_DIFFUSION_VOCAB_ABI_VERSION */
    int32_t kind;        /* kggml_diffusion_vocab_kind */
    const unsigned char * primary;
    size_t primary_size;
    const unsigned char * secondary;
    size_t secondary_size;
} kggml_diffusion_vocab_data;

/* The accessors of the tokenizer add-ons' libraries (libkggml_diffusion_vocab_<name>): each returns its static data. */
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

#endif /* KGGML_DIFFUSION_VOCAB_H */
