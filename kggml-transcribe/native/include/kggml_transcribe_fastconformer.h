/*
 * kggml_transcribe_fastconformer.h - C ABI of libkggml_transcribe_fastconformer, the FastConformer add-on of
 * kggml-transcribe (:kggml-transcribe-fastconformer, #403).
 *
 * The library holds transcribe.cpp's `parakeet` model family (NVIDIA's FastConformer models: Parakeet TDT / RNN-T /
 * CTC, Nemotron ASR streaming) built from the same pinned transcribe.cpp as libkggml_transcribe, whose shared core (the
 * log sink and the extension checks) it links. It contains no ggml; the transcribe.cpp helpers the family uses are a
 * private (hidden) copy that exports nothing but this C ABI.
 *
 * kggml_transcribe_fastconformer_install() registers the family with libkggml_transcribe; afterwards
 * kggml_transcribe_init_from_file() loads models of the family and kggml_transcribe_families() lists it. Errors are
 * reported through libkggml_transcribe's kggml_transcribe_last_error(). Every function is thread-safe.
 */
#ifndef KGGML_TRANSCRIBE_FASTCONFORMER_H
#define KGGML_TRANSCRIBE_FASTCONFORMER_H

#include "kggml_transcribe.h"

#if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(KGGML_TRANSCRIBE_FASTCONFORMER_BUILD)
#        define KGGML_TRANSCRIBE_FASTCONFORMER_API __declspec(dllexport)
#    elif defined(KGGML_TRANSCRIBE_FASTCONFORMER_SHARED)
#        define KGGML_TRANSCRIBE_FASTCONFORMER_API __declspec(dllimport)
#    else
#        define KGGML_TRANSCRIBE_FASTCONFORMER_API
#    endif
#else
#    define KGGML_TRANSCRIBE_FASTCONFORMER_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** Kggml version this add-on was built as (must equal kggml_transcribe_version()). Static string. */
KGGML_TRANSCRIBE_FASTCONFORMER_API const char * kggml_transcribe_fastconformer_version(void);

/** The transcribe.cpp model family (GGUF general.architecture) the add-on provides: "parakeet". Static string. */
KGGML_TRANSCRIBE_FASTCONFORMER_API const char * kggml_transcribe_fastconformer_family(void);

/**
 * Registers the family with libkggml_transcribe. Idempotent. KGGML_STATUS_INVALID_ARGUMENT when libkggml_transcribe is
 * another Kggml version or add-on interface (kggml_transcribe_last_error() says which).
 */
KGGML_TRANSCRIBE_FASTCONFORMER_API kggml_status kggml_transcribe_fastconformer_install(void);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_TRANSCRIBE_FASTCONFORMER_H */
