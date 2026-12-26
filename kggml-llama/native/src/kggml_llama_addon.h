/*
 * kggml_llama_addon.h - INTERNAL add-on interface of libkggml_llama (#450): the functions the native add-ons of
 * :kggml-llama (libkggml_llama_mtmd, :kggml-llama-multimodal) call to work with the engine's model and context objects
 * without depending on their memory layout. Exported (an add-on is a separate shared library or prelinked archive),
 * but not public API: apps never call these, and they may change in any release together with the add-ons, which are
 * always built from the same Kggml version (kggml_llama_mtmd_check_engine() checks it at install time).
 *
 * The context accessors expect a context that passed kggml_llama_addon_check_context(); none of them sets the last
 * error except that check.
 */
#ifndef KGGML_LLAMA_ADDON_H
#define KGGML_LLAMA_ADDON_H

#include "kggml_llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llama_model;
struct llama_context;

/** Version of this interface; an add-on built against another one refuses to install. Bump on every change. */
#define KGGML_LLAMA_ADDON_INTERFACE 3

/** KGGML_LLAMA_ADDON_INTERFACE of the loaded libkggml_llama. */
KGGML_LLAMA_API int32_t kggml_llama_addon_interface(void);

/** The llama.cpp model of `model`, NULL for a NULL or unloaded model. */
KGGML_LLAMA_API struct llama_model * kggml_llama_addon_model(const kggml_llama_model * model);

/** The effective kggml_backend_kind `model` runs on (KGGML_BACKEND_CPU for NULL). */
KGGML_LLAMA_API int32_t kggml_llama_addon_model_backend(const kggml_llama_model * model);

/**
 * OK when `context` is a live context and, unless `seq_id` < 0, `seq_id` one of its sequences; INVALID_ARGUMENT
 * otherwise, with the reason in kggml_llama_last_error().
 */
KGGML_LLAMA_API kggml_status kggml_llama_addon_check_context(const kggml_llama_context * context, int32_t seq_id);

/** The llama.cpp context of `context`. */
KGGML_LLAMA_API struct llama_context * kggml_llama_addon_context(const kggml_llama_context * context);

/** The model `context` was created from. */
KGGML_LLAMA_API const kggml_llama_model * kggml_llama_addon_context_model(const kggml_llama_context * context);

/** Invalidates the logits of `context`: called before an add-on starts decoding into it. */
KGGML_LLAMA_API void kggml_llama_addon_context_begin_decode(kggml_llama_context * context);

/**
 * Records the end of an add-on's decoding into `context`: `logits_valid` = 1 when the last decode computed the logits of
 * its final token (kggml_llama_get_logits() may read them); `decoded` = 1 when at least one llama_decode() ran (which
 * applies a pending context shift).
 */
KGGML_LLAMA_API void kggml_llama_addon_context_end_decode(kggml_llama_context * context, int32_t logits_valid,
                                                          int32_t decoded);

/**
 * The lock around every use of a backend that cannot compute for several contexts at once (OpenCL, #415), held by an
 * add-on while it computes on the backend of a model or decodes into a context with llama.cpp directly. Not recursive:
 * call no kggml_llama_* function that decodes, loads or frees while holding it.
 */
typedef struct kggml_llama_addon_compute_lock kggml_llama_addon_compute_lock;

/**
 * Waits for the lock of `context`'s model, or CANCELLED once an abort is requested on `context`; with a NULL `context`
 * waits for the lock of `model` as long as it takes, which cannot fail. `*out_lock` is NULL with OK when the backend needs no lock,
 * unless `always` is 1: for work on another backend than the model's that may need it.
 */
KGGML_LLAMA_API kggml_status kggml_llama_addon_compute_lock_acquire(const kggml_llama_model * model,
                                                                    const kggml_llama_context * context, int32_t always,
                                                                    kggml_llama_addon_compute_lock ** out_lock);

/** Releases a lock on the thread that acquired it. NULL is a no-op. */
KGGML_LLAMA_API void kggml_llama_addon_compute_lock_release(kggml_llama_addon_compute_lock * lock);

/** The CPU thread count kggml_llama uses for `requested` (<= 0: kggml_runtime_performance_thread_count()). */
KGGML_LLAMA_API int32_t kggml_llama_addon_resolve_threads(int32_t requested);

/**
 * The "tts" prompt template of a speech model (GGUF key tokenizer.chat_template.tts, e.g. Kokoro's English text to
 * phonemes) with its dictionaries (tokenizer.tts_dict*), parsed once (#414). It lives in the engine library because the
 * Jinja engine and its execution budget (#335) do.
 */
typedef struct kggml_llama_addon_tts_prompt kggml_llama_addon_tts_prompt;

/**
 * Parses the "tts" template of `model`. OK with `*out_prompt` = NULL when the model has none (its prompt is the text
 * itself); INVALID_ARGUMENT for a template or dictionary that cannot be read. Errors: kggml_llama_last_error().
 */
KGGML_LLAMA_API kggml_status kggml_llama_addon_tts_prompt_init(const kggml_llama_model * model,
                                                               kggml_llama_addon_tts_prompt ** out_prompt);

/** Frees a template. NULL is a no-op. */
KGGML_LLAMA_API void kggml_llama_addon_tts_prompt_free(kggml_llama_addon_tts_prompt * prompt);

/**
 * Renders the prompt that speaks `text` (UTF-8, `text_len` bytes) with `voice` in `language` ("" = unspecified) under
 * the execution budget of #335. `*out_text` (`*out_len` bytes) is valid until the next call on `prompt`.
 * INVALID_ARGUMENT, with the template engine's message, when the template fails or exceeds its budget.
 */
KGGML_LLAMA_API kggml_status kggml_llama_addon_tts_prompt_render(kggml_llama_addon_tts_prompt * prompt,
                                                                 const char * text, size_t text_len,
                                                                 const char * language, const char * voice,
                                                                 const char ** out_text, size_t * out_len);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_LLAMA_ADDON_H */
