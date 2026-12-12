/*
 * kggml_llama_mtmd.h - C ABI of the Kggml multimodal add-on (:kggml-llama-multimodal native layer, #450).
 *
 * libkggml_llama_mtmd contains libmtmd (llama.cpp's tools/mtmd: vision / audio projectors, image and audio decoders)
 * and this wrapper. It links libkggml_llama (kggml_llama.h) for llama.cpp and the model / context objects, and the
 * shared ggml from :kggml-runtime; it contains no copy of either. An app that only generates text does not ship it.
 *
 * Conventions are those of kggml_llama.h, with this library's own thread-local error: on failure read
 * kggml_llama_mtmd_last_error() (not kggml_llama_last_error()). Every function returning kggml_status is wrapped in a
 * C++ try/catch, and status codes 0..6 equal com.donfuldauer.kggml.core.NativeErrorCode.
 *
 * Object graph: kggml_llama_model -> kggml_llama_mtmd -> kggml_llama_mtmd_chunks. Free chunks before their projector
 * and every projector before its model. Threading as in kggml_llama.h: calls on a model and everything created from it
 * are serialized by the caller; kggml_llama_request_abort() on a context stops kggml_llama_mtmd_eval_chunks().
 */
#ifndef KGGML_LLAMA_MTMD_H
#define KGGML_LLAMA_MTMD_H

#include "kggml_llama.h" /* kggml_llama_model, kggml_llama_context, kggml_status */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(KGGML_LLAMA_MTMD_BUILD)
#        define KGGML_LLAMA_MTMD_API __declspec(dllexport)
#    elif defined(KGGML_LLAMA_MTMD_SHARED)
#        define KGGML_LLAMA_MTMD_API __declspec(dllimport)
#    else
#        define KGGML_LLAMA_MTMD_API
#    endif
#else
#    define KGGML_LLAMA_MTMD_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------------------------------------ */
/* Versions & errors                                                                                       */
/* ------------------------------------------------------------------------------------------------------ */

/** The add-on's version (KGGML_VERSION); it must equal kggml_llama_version() of the engine it is loaded with. Static. */
KGGML_LLAMA_MTMD_API const char * kggml_llama_mtmd_version(void);

/**
 * Message describing the most recent failing kggml_llama_mtmd_* call on the calling thread ("" after a success).
 * Valid until the next kggml_llama_mtmd_* call on the same thread.
 */
KGGML_LLAMA_MTMD_API const char * kggml_llama_mtmd_last_error(void);

/** Clears the calling thread's kggml_llama_mtmd_last_error(). */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_clear_last_error(void);

/**
 * Checks that the loaded libkggml_llama is the one this add-on was built against (same Kggml version and add-on
 * interface). INVALID_ARGUMENT with a message naming both versions otherwise; the bindings call it once when the
 * add-on is installed.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_check_engine(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Multimodal (libmtmd): in-memory images, no temporary files                                              */
/* ------------------------------------------------------------------------------------------------------ */

typedef struct kggml_llama_mtmd kggml_llama_mtmd;

typedef struct kggml_llama_mtmd_params {
    /**
     * kggml_backend_kind of the vision / audio encoder. KGGML_BACKEND_CPU sets mtmd_context_params.use_gpu =
     * false (no GPU backend is created); METAL / VULKAN let libmtmd use the first GPU device. Default: the
     * backend of the model.
     */
    int32_t backend;
    int32_t n_threads;        /* 0 = kggml_runtime_performance_thread_count()          */
    int32_t flash_attn;       /* -1 = auto (default), 0 = off, 1 = on                  */
    int32_t image_min_tokens; /* 0 = from the projector metadata                       */
    int32_t image_max_tokens; /* 0 = from the projector metadata                       */
    int32_t warmup;           /* 1 = run a warmup encode at init, default 0            */
} kggml_llama_mtmd_params;

/** Fills `params` with defaults; `backend` is KGGML_BACKEND_CPU here and resolved to the model's in init. */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_default_params(kggml_llama_mtmd_params * params);

/**
 * Loads a multimodal projector GGUF (mmproj) for `model` (mtmd_init_from_file). MODEL_LOAD_FAILED when the file
 * is missing or not a projector compatible with the model. `params` may be NULL (defaults, model backend).
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_init(kggml_llama_model * model, const char * mmproj_path,
                                                        const kggml_llama_mtmd_params * params,
                                                        kggml_llama_mtmd ** out_mtmd);

/** Frees a projector. NULL is a no-op. */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_free(kggml_llama_mtmd * mtmd);

/** Capabilities of a loaded projector: vision / audio input (1/0) and the audio sample rate (-1 if none). */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_get_caps(kggml_llama_mtmd * mtmd, int32_t * out_vision,
                                                            int32_t * out_audio, int32_t * out_audio_sample_rate);

/** The media marker ("<__media__>") that kggml_llama_mtmd_eval() replaces by each image, in order. Static. */
KGGML_LLAMA_MTMD_API const char * kggml_llama_mtmd_default_marker(void);

#define KGGML_LLAMA_IMAGE_RGB     0 /* raw packed RGB888, width * height * 3 bytes            */
#define KGGML_LLAMA_IMAGE_ENCODED 1 /* PNG / JPEG / BMP / GIF / ... bytes, decoded in memory  */

/* An encoded image whose header declares more than KGGML_LLAMA_MAX_IMAGE_SIDE pixels per side or
 * KGGML_LLAMA_MAX_IMAGE_PIXELS pixels in all is rejected with KGGML_STATUS_INVALID_ARGUMENT before it is decoded
 * (a few bytes can declare an image of gigabytes). Larger images: downscale them first, or pass them as RGB. */
#define KGGML_LLAMA_MAX_IMAGE_SIDE   16384u
#define KGGML_LLAMA_MAX_IMAGE_PIXELS (8192ull * 8192ull)

typedef struct kggml_llama_image {
    const uint8_t * data;
    size_t size;     /* bytes                                        */
    int32_t format;  /* KGGML_LLAMA_IMAGE_*                          */
    uint32_t width;  /* RGB only                                     */
    uint32_t height; /* RGB only                                     */
} kggml_llama_image;

/**
 * Tokenizes `prompt` (which contains one media marker per image) with libmtmd, encodes the images in memory
 * (no temporary files: RGB buffers are wrapped directly, encoded images are decoded from memory) and evaluates
 * all chunks into sequence `seq_id` of `context`, starting at position `n_past`. On success `out_n_past`
 * receives the next position; with `logits_last` = 1 the logits of the final prompt token are readable with
 * kggml_llama_get_logits(). Returns KGGML_STATUS_INVALID_ARGUMENT for undecodable images or a marker / image
 * count mismatch and KGGML_STATUS_CANCELLED when kggml_llama_request_abort() fired.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_eval(kggml_llama_mtmd * mtmd, kggml_llama_context * context,
                                                        const char * prompt, const kggml_llama_image * images,
                                                        int32_t n_images, int32_t n_past, int32_t seq_id,
                                                        int32_t add_special, int32_t logits_last, int32_t * out_n_past);

/**
 * Tokenized multimodal prompt: text tokens plus the *preprocessed* images (the caller's image bytes are no longer
 * referenced once kggml_llama_mtmd_tokenize() returns, so bindings only need to pin them for that call). Owned by
 * the caller; free with kggml_llama_mtmd_chunks_free() before the projector it was created with.
 */
typedef struct kggml_llama_mtmd_chunks kggml_llama_mtmd_chunks;

/**
 * First half of kggml_llama_mtmd_eval(): splits `prompt` at its media markers and preprocesses `images` (wrapped or
 * decoded in memory, never written to disk). `parse_special` = 1 parses control tokens written as text. Returns
 * KGGML_STATUS_INVALID_ARGUMENT for an undecodable / malformed image or a marker / image count mismatch.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tokenize(kggml_llama_mtmd * mtmd, const char * prompt,
                                                            const kggml_llama_image * images, int32_t n_images,
                                                            int32_t add_special, int32_t parse_special,
                                                            kggml_llama_mtmd_chunks ** out_chunks);

/** Frees tokenized chunks. NULL is a no-op. */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_chunks_free(kggml_llama_mtmd_chunks * chunks);

/**
 * Sizes of tokenized chunks: total tokens (text + image embeddings), KV positions they occupy (smaller than the
 * token count for M-RoPE models) and the number of images. Every out pointer may be NULL.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_chunks_info(const kggml_llama_mtmd_chunks * chunks,
                                                               int32_t * out_n_tokens, int32_t * out_n_pos,
                                                               int32_t * out_n_images);

/**
 * Second half of kggml_llama_mtmd_eval(): encodes the images of `chunks` and evaluates every chunk into `seq_id` of
 * `context` from position `n_past`. KGGML_STATUS_BUFFER_TOO_SMALL (nothing evaluated) when the chunks do not fit
 * the context window; KGGML_STATUS_CANCELLED after kggml_llama_request_abort() (checked inside every text decode
 * and between chunks). `chunks` stays valid and can be evaluated again.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_eval_chunks(kggml_llama_mtmd * mtmd, kggml_llama_context * context,
                                                               const kggml_llama_mtmd_chunks * chunks, int32_t n_past,
                                                               int32_t seq_id, int32_t logits_last,
                                                               int32_t * out_n_past);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_LLAMA_MTMD_H */
