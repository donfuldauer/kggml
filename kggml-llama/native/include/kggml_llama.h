/*
 * kggml_llama.h - C ABI of the Kggml llama.cpp + libmtmd engine (:kggml-llama native layer).
 *
 * libkggml_llama (KggmlLlama.framework on iOS) contains llama.cpp (libllama), libmtmd (multimodal vision /
 * audio projector) and this wrapper, and links the shared ggml from :kggml-runtime dynamically. It never
 * contains a copy of ggml.
 *
 * Conventions (same as kggml_runtime.h / kggml_whisper.h):
 *   - Every function returning kggml_status is wrapped in a C++ try/catch. No exception ever crosses this
 *     boundary: std::bad_alloc -> KGGML_STATUS_OUT_OF_MEMORY, other std::exception ->
 *     KGGML_STATUS_NATIVE_FAILURE, anything else -> KGGML_STATUS_UNKNOWN.
 *   - On failure a diagnostic message is stored thread-locally; read it with kggml_llama_last_error().
 *   - Status codes 0..6 equal com.donfuldauer.kggml.core.NativeErrorCode.
 *   - Variable-size outputs use the BUFFER_TOO_SMALL protocol: when `capacity` is too small (or the buffer is
 *     NULL), KGGML_STATUS_BUFFER_TOO_SMALL is returned and the required size is stored in the `out_*` count.
 *
 * Object graph: kggml_llama_model -> kggml_llama_context / kggml_llama_sampler / kggml_llama_mtmd /
 * kggml_llama_chat_template. Free every context, sampler, mtmd and chat template object BEFORE the model it was
 * created from.
 *
 * Threading: none of these objects is thread-safe. Callers serialize every call on a model and the objects
 * created from it on one thread (the Kotlin engines use a dedicated single-threaded dispatcher per instance).
 * The only exceptions are kggml_llama_request_abort() and kggml_llama_abort_requested(), which are lock-free
 * and may be called from any thread at any time while the context is alive. Different models are independent.
 */
#ifndef KGGML_LLAMA_H
#define KGGML_LLAMA_H

#include "kggml_runtime.h" /* kggml_status, kggml_backend_kind */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(KGGML_LLAMA_BUILD)
#        define KGGML_LLAMA_API __declspec(dllexport)
#    elif defined(KGGML_LLAMA_SHARED)
#        define KGGML_LLAMA_API __declspec(dllimport)
#    else
#        define KGGML_LLAMA_API
#    endif
#else
#    define KGGML_LLAMA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t kggml_llama_token;

/* ------------------------------------------------------------------------------------------------------ */
/* Versions & errors                                                                                       */
/* ------------------------------------------------------------------------------------------------------ */

/** Kggml llama module version (KGGML_VERSION, from VERSION_NAME in gradle.properties). Static string. */
KGGML_LLAMA_API const char * kggml_llama_version(void);

/** Upstream llama.cpp release tag this build was pinned to, e.g. "b12816" (libmtmd comes from the same commit). */
KGGML_LLAMA_API const char * kggml_llama_upstream_version(void);

/** Full 40-char upstream llama.cpp commit SHA (see NOTICE). Static string. */
KGGML_LLAMA_API const char * kggml_llama_upstream_commit(void);

/** llama_print_system_info() of the linked llama.cpp + ggml (CPU features etc). Never NULL. */
KGGML_LLAMA_API const char * kggml_llama_system_info(void);

/**
 * Message describing the most recent failing kggml_llama_* call on the calling thread ("" after a success).
 * Valid until the next kggml_llama_* call on the same thread.
 */
KGGML_LLAMA_API const char * kggml_llama_last_error(void);

/** Clears the calling thread's llama last error. */
KGGML_LLAMA_API void kggml_llama_clear_last_error(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Model                                                                                                   */
/* ------------------------------------------------------------------------------------------------------ */

typedef struct kggml_llama_model kggml_llama_model;

/**
 * Model-load progress callback (0.0 .. 1.0), invoked on the loading thread. Return 1 to continue, 0 to abort
 * the load; kggml_llama_model_load() then returns KGGML_STATUS_CANCELLED.
 */
typedef int32_t (*kggml_llama_progress_callback)(float progress, void * user_data);

typedef struct kggml_llama_model_params {
    /**
     * kggml_backend_kind. KGGML_BACKEND_CPU hands llama.cpp an EMPTY device list, so no GPU backend is ever
     * created for the model or its contexts (weights, KV cache and compute stay on the CPU / Accelerate /
     * NEON; on iOS this stays legal in the background). KGGML_BACKEND_METAL / KGGML_BACKEND_VULKAN offload to
     * the `gpu_device`-th GPU device of that kind. KGGML_BACKEND_COREML is not supported by llama.cpp and
     * returns KGGML_STATUS_BACKEND_UNAVAILABLE. Default: KGGML_BACKEND_CPU.
     */
    int32_t backend;
    int32_t gpu_layers; /* layers offloaded to the GPU, -1 = all (ignored for CPU), default -1          */
    int32_t gpu_device; /* index among the GPU devices of the requested kind, default 0                 */
    int32_t use_mmap;   /* 1 = mmap the GGUF file (default), 0 = read it into memory                    */
    int32_t use_mlock;  /* 1 = mlock the weights, default 0                                              */
    int32_t vocab_only; /* 1 = load only the vocabulary (tokenizer), no weights, default 0               */
    kggml_llama_progress_callback progress_callback; /* optional, NULL = none                            */
    void * progress_user_data;
} kggml_llama_model_params;

/** Fills `params` with defaults (CPU, all layers if a GPU is requested, device 0, mmap on). */
KGGML_LLAMA_API kggml_status kggml_llama_model_default_params(kggml_llama_model_params * params);

/**
 * Loads a GGUF model from `model_path`. Returns KGGML_STATUS_MODEL_LOAD_FAILED when the file is missing or not
 * a loadable GGUF model, KGGML_STATUS_BACKEND_UNAVAILABLE when the requested backend is not compiled into the
 * runtime / not present on this device, KGGML_STATUS_CANCELLED when the progress callback aborted the load.
 * `params` may be NULL for defaults. Holds one kggml_runtime_init() reference until kggml_llama_model_free().
 */
KGGML_LLAMA_API kggml_status kggml_llama_model_load(const char * model_path, const kggml_llama_model_params * params,
                                                    kggml_llama_model ** out_model);

/** Frees a model. NULL is a no-op. Every context / sampler / mtmd object created from it must be freed first. */
KGGML_LLAMA_API void kggml_llama_model_free(kggml_llama_model * model);

typedef struct kggml_llama_model_info {
    int32_t n_vocab;       /* vocabulary size                                     */
    int32_t n_ctx_train;   /* training context length                             */
    int32_t n_embd;        /* embedding width (output embedding size)             */
    int32_t n_layer;       /* transformer blocks                                  */
    int32_t has_encoder;   /* 1 for encoder-decoder models (T5 etc)               */
    int32_t has_decoder;   /* 1 if the model can generate                         */
    int32_t backend;       /* effective kggml_backend_kind                        */
    int32_t uses_gpu;      /* 1 if at least one GPU device was handed to llama.cpp */
    uint64_t size_bytes;   /* total tensor size                                   */
    uint64_t n_params;     /* total parameter count                               */
    kggml_llama_token bos; /* -1 if the vocabulary has none                       */
    kggml_llama_token eos; /* -1 if the vocabulary has none                       */
} kggml_llama_model_info;

KGGML_LLAMA_API kggml_status kggml_llama_model_get_info(const kggml_llama_model * model,
                                                        kggml_llama_model_info * out_info);

/** llama_model_desc() into `buffer` (NUL-terminated, truncated to `capacity`). `out_length` = full length. */
KGGML_LLAMA_API kggml_status kggml_llama_model_desc(const kggml_llama_model * model, char * buffer, size_t capacity,
                                                    size_t * out_length);

/** 1 if `token` is an end-of-generation token (EOS, EOT, ...), 0 otherwise (also for out-of-range ids). */
KGGML_LLAMA_API int32_t kggml_llama_token_is_eog(const kggml_llama_model * model, kggml_llama_token token);

/**
 * Tokenizes `text_len` bytes of UTF-8 `text`. `add_special` = 1 adds BOS/EOS as the model requires,
 * `parse_special` = 1 parses control tokens written as text. BUFFER_TOO_SMALL protocol on `out_count`.
 */
KGGML_LLAMA_API kggml_status kggml_llama_tokenize(const kggml_llama_model * model, const char * text, size_t text_len,
                                                  int32_t add_special, int32_t parse_special,
                                                  kggml_llama_token * out_tokens, int32_t capacity,
                                                  int32_t * out_count);

/**
 * UTF-8 bytes of one token (NOT NUL-terminated; a piece may end in the middle of a multi-byte character, so
 * streaming callers must buffer incomplete sequences). `special` = 1 renders control tokens. BUFFER_TOO_SMALL
 * protocol on `out_length`.
 */
KGGML_LLAMA_API kggml_status kggml_llama_token_to_piece(const kggml_llama_model * model, kggml_llama_token token,
                                                        int32_t special, char * buffer, int32_t capacity,
                                                        int32_t * out_length);

/* ------------------------------------------------------------------------------------------------------ */
/* Context (KV cache + compute)                                                                            */
/* ------------------------------------------------------------------------------------------------------ */

typedef struct kggml_llama_context kggml_llama_context;

/** llama_pooling_type values for kggml_llama_context_params.pooling. */
#define KGGML_LLAMA_POOLING_UNSPECIFIED (-1)
#define KGGML_LLAMA_POOLING_NONE        0
#define KGGML_LLAMA_POOLING_MEAN        1
#define KGGML_LLAMA_POOLING_CLS         2
#define KGGML_LLAMA_POOLING_LAST        3

/** ggml_type values for kggml_llama_context_params.type_k / type_v (the KV cache storage types, #295). */
#define KGGML_LLAMA_KV_CACHE_F16  1
#define KGGML_LLAMA_KV_CACHE_Q4_0 2
#define KGGML_LLAMA_KV_CACHE_Q8_0 8

/**
 * Context parameters. type_k / type_v (#295) and n_outputs_max (#395) were appended in 0.4.0, which changed the
 * struct size: a C ABI break accepted before 1.0 (docs/RELEASING.md); always fill the struct with
 * kggml_llama_context_default_params().
 */
typedef struct kggml_llama_context_params {
    uint32_t n_ctx;          /* context length in tokens, 0 = model training length                   */
    uint32_t n_batch;        /* max tokens per llama_decode() call (kggml_llama_decode splits), def 512 */
    uint32_t n_ubatch;       /* physical micro-batch, 0 = n_batch                                     */
    uint32_t n_seq_max;      /* max distinct sequences (seq ids 0 .. n_seq_max-1), default 1          */
    int32_t n_threads;       /* generation threads, 0 = kggml_runtime_performance_thread_count()     */
    int32_t n_threads_batch; /* prompt-processing threads, 0 = n_threads                              */
    int32_t flash_attn;      /* -1 = auto (default), 0 = off, 1 = on                                  */
    int32_t embeddings;      /* 1 = embedding mode (kggml_llama_get_embeddings), default 0            */
    int32_t pooling;         /* KGGML_LLAMA_POOLING_*, default UNSPECIFIED (model default)            */
    int32_t type_k;          /* KV cache key type (ggml_type): KGGML_LLAMA_KV_CACHE_F16 (default),    */
                             /* KGGML_LLAMA_KV_CACHE_Q8_0 or KGGML_LLAMA_KV_CACHE_Q4_0                */
    int32_t type_v;          /* KV cache value type, same values; a quantized type needs flash_attn  */
                             /* != 0 (-1 turns flash attention on)                                    */
    uint32_t n_outputs_max;  /* max output rows (logits) per llama_decode() call, 0 = n_batch (default): */
                             /* sizes the compute buffer's n_vocab x rows logits. >= n_seq_max, and 0  */
                             /* or >= n_batch with embeddings = 1 (every token is an output there)     */
} kggml_llama_context_params;

/** Fills `params` with defaults. */
KGGML_LLAMA_API kggml_status kggml_llama_context_default_params(kggml_llama_context_params * params);

/**
 * Creates a context on `model` (llama_init_from_model). The context's abort callback is installed here
 * (llama_set_abort_callback) and polls the flag set by kggml_llama_request_abort(). On a CPU model the KV cache
 * and every op stay on the CPU (offload_kqv / op_offload off). On a GPU model the new context runs a load-time
 * warm-up (short decodes at the batch widths generation and prompt processing use, memory cleared afterwards), so a
 * compute pipeline the driver cannot build returns KGGML_STATUS_BACKEND_UNAVAILABLE here (reason logged) instead of
 * failing the first decode. `params` may be NULL for defaults.
 *
 * KV cache types (type_k / type_v) are validated before llama.cpp sees them; each case returns
 * KGGML_STATUS_INVALID_ARGUMENT with a message: a value other than the KGGML_LLAMA_KV_CACHE_* types, a quantized
 * type_v with flash_attn == 0 or on a model llama.cpp runs without flash attention (Grok), unequal types on an MLA
 * model, or a quantized type whose block size (32) does not
 * divide the model's key / value head size (GGUF `<arch>.attention.key_length` / `value_length` and their `_swa`
 * variants, else n_embd / n_head). Models without attention heads skip the head-size check.
 *
 * n_outputs_max (#395) caps the output rows llama.cpp reserves per llama_decode() call (llama_context_params
 * .n_outputs_max; ignored by encoder-decoder models, which keep n_batch). kggml never asks for more rows than the cap
 * in one call: kggml_llama_decode() and multimodal evaluation output one row (the last token), the load-time warm-up
 * one per decode, and kggml_llama_score() splits its llama_decode() calls to at most n_outputs_max scored rows each
 * (llama.cpp would abort the process on a call over the cap). A value below n_seq_max, or below n_batch with
 * embeddings = 1, returns KGGML_STATUS_INVALID_ARGUMENT.
 */
KGGML_LLAMA_API kggml_status kggml_llama_context_create(kggml_llama_model * model,
                                                        const kggml_llama_context_params * params,
                                                        kggml_llama_context ** out_context);

/** Frees a context. NULL is a no-op. Must not race with any other call on the same context. */
KGGML_LLAMA_API void kggml_llama_context_free(kggml_llama_context * context);

/** Effective context length (may be rounded up by llama.cpp). */
KGGML_LLAMA_API kggml_status kggml_llama_context_n_ctx(const kggml_llama_context * context, uint32_t * out_n_ctx);

/* ------------------------------------------------------------------------------------------------------ */
/* Abort (any thread)                                                                                      */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Atomically requests cancellation of the decode / multimodal evaluation running (or next started) on
 * `context`. Lock-free and safe from any thread, e.g. a Kotlin Job.invokeOnCompletion handler. llama.cpp polls
 * it through llama_set_abort_callback() inside every ggml graph compute, kggml_llama_decode() also checks it
 * between batches, and the interrupted call returns KGGML_STATUS_CANCELLED. The request stays latched until
 * kggml_llama_clear_abort().
 */
KGGML_LLAMA_API void kggml_llama_request_abort(kggml_llama_context * context);

/** Clears a latched abort request. Call it before starting a new generation. */
KGGML_LLAMA_API void kggml_llama_clear_abort(kggml_llama_context * context);

/** 1 if an abort is currently requested, otherwise 0 (0 for NULL). */
KGGML_LLAMA_API int32_t kggml_llama_abort_requested(const kggml_llama_context * context);

/* ------------------------------------------------------------------------------------------------------ */
/* Decoding                                                                                                */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Evaluates `n_tokens` tokens of sequence `seq_id` at positions pos0 .. pos0 + n_tokens - 1 (zero-copy: the
 * token array is read in place), split into n_batch-sized llama_decode() calls. When `logits_last` = 1, logits
 * (or embeddings) are computed for the final token and readable with kggml_llama_get_logits() /
 * kggml_llama_get_embeddings(). Returns KGGML_STATUS_CANCELLED if an abort was requested before or during the
 * call (the KV cache then holds a partial batch: remove it with kggml_llama_memory_seq_rm()),
 * KGGML_STATUS_INVALID_ARGUMENT for out-of-vocabulary tokens / invalid positions or sequence ids (and, in a
 * pooled embeddings context, for more than n_batch tokens: the pooled embedding covers one batch), and
 * KGGML_STATUS_BUFFER_TOO_SMALL when the KV cache has no room left for the batch (context full). On any other
 * failure than CANCELLED the positions of this batch that the sequence did not hold before the call are removed
 * again, so no partial batch stays in the KV cache (except in memories without partial removal, such as recurrent
 * models: remove the sequence there).
 */
KGGML_LLAMA_API kggml_status kggml_llama_decode(kggml_llama_context * context, const kggml_llama_token * tokens,
                                                int32_t n_tokens, int32_t pos0, int32_t seq_id, int32_t logits_last);

/**
 * Logits of the last token evaluated with logits_last = 1: `*out_logits` points to n_vocab floats owned by the
 * context, valid until the next decode / free.
 */
KGGML_LLAMA_API kggml_status kggml_llama_get_logits(kggml_llama_context * context, const float ** out_logits,
                                                    int32_t * out_n_vocab);

/**
 * Teacher-forced scoring (#347): evaluates `tokens` as sequence `seq_id` from position 0 (positions already stored
 * for `seq_id` are removed first) and reports the model's next-token distribution after each prefix
 * tokens[0, i) for i = first_scored .. n_tokens: n_rows = n_tokens - first_scored + 1 rows, row r describing the
 * distribution at position first_scored + r. Log-probabilities are natural-log softmax values of the raw logits
 * (no sampler, temperature or grammar).
 *
 * Per row, written when the pointer is non-NULL (row-major, capacities are the caller's):
 *   - out_token_logprobs[n_rows]: log p(tokens[first_scored + r]); NaN in the last row, which has no next token;
 *   - out_top_tokens / out_top_logprobs[n_rows * top_k]: the `top_k` most likely tokens, most likely first (equal
 *     logits: lower id first);
 *   - out_query_logprobs[n_rows * n_queries]: log p of queries[r * n_queries + q], token ids the caller asks about
 *     (e.g. another run's top tokens).
 *
 * Requires 1 <= first_scored <= n_tokens, 0 <= top_k <= n_vocab, n_queries >= 0 (queries non-NULL when > 0), valid
 * token ids, and output pointers for every array the arguments size above 0 (out_top_* when top_k > 0,
 * out_query_logprobs when n_queries > 0). Afterwards the KV cache of `seq_id` holds `tokens` and the logits of the
 * last token are readable with kggml_llama_get_logits(). Returns KGGML_STATUS_CANCELLED on an abort (as
 * kggml_llama_decode(); `seq_id` then holds a partial batch), KGGML_STATUS_BUFFER_TOO_SMALL when the tokens do not
 * fit in the KV cache, and KGGML_STATUS_INVALID_ARGUMENT for invalid arguments or an embeddings = 1 context.
 * Each llama_decode() call holds at most n_batch tokens and at most the context's n_outputs_max scored rows: a small
 * n_outputs_max costs more calls over the scored span, with the rows a context of that n_batch would give.
 */
KGGML_LLAMA_API kggml_status kggml_llama_score(kggml_llama_context * context, const kggml_llama_token * tokens,
                                               int32_t n_tokens, int32_t seq_id, int32_t first_scored, int32_t top_k,
                                               const kggml_llama_token * queries, int32_t n_queries,
                                               float * out_token_logprobs, kggml_llama_token * out_top_tokens,
                                               float * out_top_logprobs, float * out_query_logprobs);

/** Removes positions [p0, p1) of `seq_id` from the KV cache (p1 < 0 = to the end, seq_id < 0 = all sequences). */
KGGML_LLAMA_API kggml_status kggml_llama_memory_seq_rm(kggml_llama_context * context, int32_t seq_id, int32_t p0,
                                                       int32_t p1);

/** Clears the whole KV cache (all sequences). */
KGGML_LLAMA_API kggml_status kggml_llama_memory_clear(kggml_llama_context * context);

/** Largest position stored for `seq_id` in the KV cache, -1 when the sequence is empty. */
KGGML_LLAMA_API kggml_status kggml_llama_memory_seq_pos_max(kggml_llama_context * context, int32_t seq_id,
                                                            int32_t * out_pos);

/**
 * `*out_can_shift` = 1 if kggml_llama_memory_seq_shift() is supported on `context` (#290): llama_memory_can_shift()
 * and the model is neither recurrent nor hybrid (their partial removal fails). M-RoPE models (Qwen2-VL and later)
 * cannot shift. Computed once when the context is created.
 */
KGGML_LLAMA_API kggml_status kggml_llama_context_can_shift(const kggml_llama_context * context,
                                                           int32_t * out_can_shift);

/**
 * Context shift of sequence `seq_id` (#290): removes positions [n_keep, n_keep + n_discard) and moves every later
 * position down by n_discard (llama_memory_seq_rm + llama_memory_seq_add; the K rotation runs in the next decode).
 * A sequence that occupied [0, old_pos_max + 1) then holds [0, old_pos_max + 1 - n_discard); in general the stored
 * positions >= n_keep + n_discard move down by n_discard. Invalidates the logits. Until the next successful
 * kggml_llama_decode() (or kggml_llama_memory_clear()) the rotation is pending and kggml_llama_state_save() returns
 * KGGML_STATUS_INVALID_ARGUMENT, since llama.cpp would save the moved positions with keys rotated for the old ones.
 * KGGML_STATUS_INVALID_ARGUMENT, with nothing changed: the context cannot shift (kggml_llama_context_can_shift() = 0),
 * n_keep < 0, n_discard < 1, or n_keep + n_discard > kggml_llama_memory_seq_pos_max() + 1.
 */
KGGML_LLAMA_API kggml_status kggml_llama_memory_seq_shift(kggml_llama_context * context, int32_t seq_id, int32_t n_keep,
                                                          int32_t n_discard);

/* ------------------------------------------------------------------------------------------------------ */
/* Embeddings                                                                                              */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Copies the embedding of sequence `seq_id` from the last decode of an embeddings = 1 context: the pooled
 * sequence embedding when pooling != NONE, otherwise the last token's embedding. `normalize` = 1 L2-normalizes
 * the copy. BUFFER_TOO_SMALL protocol on `out_count` (= n_embd). With RANK pooling (a reranker) the copy is the
 * sequence's n_cls_out rank scores instead, never normalized.
 */
KGGML_LLAMA_API kggml_status kggml_llama_get_embeddings(kggml_llama_context * context, int32_t seq_id,
                                                        int32_t normalize, float * out, int32_t capacity,
                                                        int32_t * out_count);

/* ------------------------------------------------------------------------------------------------------ */
/* KV-cache state serialization (llama_state_* / llama_state_seq_*)                                       */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Bytes needed to serialize the context state: the whole context (KV cache of every sequence) when `seq_id` < 0,
 * otherwise only that sequence's KV cache.
 */
KGGML_LLAMA_API kggml_status kggml_llama_state_size(kggml_llama_context * context, int32_t seq_id, size_t * out_size);

/**
 * Serializes the state (see kggml_llama_state_size()) into `buffer`. If `capacity` is smaller than the current
 * size, returns BUFFER_TOO_SMALL with the required size in `out_written`.
 */
KGGML_LLAMA_API kggml_status kggml_llama_state_save(kggml_llama_context * context, int32_t seq_id, uint8_t * buffer,
                                                    size_t capacity, size_t * out_written);

/**
 * Restores a state written by kggml_llama_state_save() with the same `seq_id` scope (for a sequence, into
 * `seq_id`, which may differ from the saved one). The context must use the same model and a compatible
 * configuration. Logits / embeddings of the decode that preceded the save are not restored: decode the next token
 * (at position kggml_llama_memory_seq_pos_max() + 1) before sampling. Returns KGGML_STATUS_INVALID_ARGUMENT when
 * llama.cpp rejects the data; a rejected whole-context state (seq_id < 0) leaves the KV cache empty, never partly
 * restored.
 */
KGGML_LLAMA_API kggml_status kggml_llama_state_load(kggml_llama_context * context, int32_t seq_id, const uint8_t * data,
                                                    size_t size);

/* ------------------------------------------------------------------------------------------------------ */
/* Sampling (+ GBNF grammar constraints)                                                                   */
/* ------------------------------------------------------------------------------------------------------ */

typedef struct kggml_llama_sampler kggml_llama_sampler;

typedef struct kggml_llama_logit_bias {
    kggml_llama_token token; /* vocabulary id in [0, n_vocab)                                         */
    float bias;              /* added to the token's logit; -INFINITY bans it (not NaN, not +INFINITY)  */
} kggml_llama_logit_bias;

#define KGGML_LLAMA_MIROSTAT_OFF              0
#define KGGML_LLAMA_MIROSTAT_V1               1
#define KGGML_LLAMA_MIROSTAT_V2               2
/** Largest kggml_llama_sampler_params.n_top_logprobs. */
#define KGGML_LLAMA_MAX_TOP_LOGPROBS          20
/**
 * Longest repetition window: a larger repeat_last_n or dry_penalty_last_n is clamped to it, since llama.cpp allocates
 * the whole window when the sampler is created (#298).
 */
#define KGGML_LLAMA_MAX_PENALTY_LAST_N        (1 << 20)
/**
 * Largest finite logit-bias magnitude: finite biases are clamped to [-1e4, 1e4] (a -INFINITY ban is kept), since
 * llama.cpp's bucket sort cannot place a huge logit (#298). 1e4 already forces or excludes a token.
 */
#define KGGML_LLAMA_MAX_LOGIT_BIAS            1e4f
/**
 * Smallest effective repeat_penalty: smaller values are clamped to it (#298). A repeat penalty below 1 divides the
 * positive logits of repeated tokens by it, so a tiny one would produce logits llama.cpp's bucket sort cannot place.
 */
#define KGGML_LLAMA_MIN_REPEAT_PENALTY        0.01f
/**
 * Largest |frequency_penalty| / |presence_penalty| (#298): a negative penalty raises a logit, and llama.cpp's bucket sort
 * cannot place a huge one; 100 times the longest window stays representable.
 */
#define KGGML_LLAMA_MAX_PENALTY               100.0f
/** Largest kggml_llama_sampler_params.n_dry_sequence_breakers (llama.cpp's LLAMA_DRY_MAX_SEQ_BREAKERS). */
#define KGGML_LLAMA_MAX_DRY_SEQUENCE_BREAKERS 64

/**
 * Sampler configuration. Append-only (#298): fields are only ever added at the end, and every consumer (the JNI
 * library, the Kotlin/Native cinterop bindings) ships in the same artifact, so the struct size may grow. Fill it
 * with kggml_llama_sampler_default_params() first, so fields added later keep their neutral defaults.
 */
typedef struct kggml_llama_sampler_params {
    float temperature;         /* <= 0 = greedy (argmax), default 0.8                                   */
    int32_t top_k;             /* <= 0 = disabled, default 40                                           */
    float top_p;               /* >= 1 = disabled, default 0.95                                         */
    float min_p;               /* <= 0 = disabled, default 0.05                                         */
    float repeat_penalty;      /* 1 = disabled (default); > 0, below 0.01 clamped to 0.01               */
    int32_t repeat_last_n;     /* >= 0 window of the repeat / frequency / presence penalties, 64 (clamped) */
    uint32_t seed;             /* RNG seed of dist / XTC / mirostat, default 0xFFFFFFFF = random        */
    const char * grammar;      /* GBNF grammar constraining every sampled token, NULL = none            */
    const char * grammar_root; /* start symbol, NULL = "root"                                           */
    /* ---- #298 ---- */
    float frequency_penalty;                    /* per occurrence in the window, [-100, 100], 0 = off     */
    float presence_penalty;                     /* once if present in the window, [-100, 100], 0 = off    */
    const kggml_llama_logit_bias * logit_bias;  /* copied at create; may be NULL when n_logit_bias = 0    */
    int32_t n_logit_bias;                       /* >= 0                                                   */
    float dry_multiplier;                       /* DRY penalty multiplier, 0 = off                        */
    float dry_base;                             /* >= 1 when DRY is on, default 1.75                      */
    int32_t dry_allowed_length;                 /* >= 0, default 2                                        */
    int32_t dry_penalty_last_n;                 /* >= 0 (0 = off), default 64; clamped like repeat_last_n */
    const char * const * dry_sequence_breakers; /* UTF-8, copied; NULL = llama.cpp's defaults, non-NULL with 0 = none */
    int32_t n_dry_sequence_breakers;            /* 0..KGGML_LLAMA_MAX_DRY_SEQUENCE_BREAKERS               */
    float xtc_probability;                      /* XTC probability, 0 = off                               */
    float xtc_threshold;                        /* (0, 0.5] when XTC is on, default 0.1                   */
    float typical_p;                            /* (0, 1], 1 = off (default)                              */
    float top_n_sigma;                          /* <= 0 = off (default 0)                                 */
    float dynatemp_range;                       /* dynamic temperature range, 0 = off (default)           */
    float dynatemp_exponent;                    /* > 0, default 1                                         */
    int32_t mirostat;                           /* KGGML_LLAMA_MIROSTAT_*, default OFF                    */
    float mirostat_tau;                         /* > 0 when mirostat is on, default 5                     */
    float mirostat_eta;                         /* > 0 when mirostat is on, default 0.1                   */
    int32_t n_top_logprobs;                     /* 0..KGGML_LLAMA_MAX_TOP_LOGPROBS, 0 = no logprobs       */
} kggml_llama_sampler_params;

/** Fills `params` with defaults. */
KGGML_LLAMA_API kggml_status kggml_llama_sampler_default_params(kggml_llama_sampler_params * params);

/**
 * Builds a llama_sampler chain (#298). The GBNF grammar is a separate sampler applied first. Then, each stage only
 * when enabled:
 * - sampling (temperature > 0, no mirostat): logit_bias -> penalties -> dry -> top_n_sigma -> top_k -> typical ->
 *   top_p -> min_p -> xtc -> temp | temp_ext (dynatemp_range != 0) -> dist(seed);
 * - mirostat (temperature > 0): logit_bias -> penalties -> dry -> temp -> mirostat(n_vocab, seed, tau, eta, 100) |
 *   mirostat_v2(seed, tau, eta); the truncation samplers (top-k, typical, top-p, min-p, XTC, top-n-sigma) are ignored;
 * - greedy (temperature <= 0): logit_bias -> penalties -> dry -> greedy; mirostat is rejected, the truncation
 *   samplers and the dynamic temperature are ignored.
 * With the defaults the chain is [penalties] -> top_k -> top_p -> min_p -> temp -> dist (or [penalties] -> greedy).
 * The grammar, logit biases and DRY breakers are copied. Returns KGGML_STATUS_INVALID_ARGUMENT (with a
 * kggml_llama_last_error() message) when the GBNF fails to parse or does not define the root symbol, or a field is
 * out of range: non-finite floats (a logit bias may be -INFINITY), |frequency_penalty| or |presence_penalty| > 100, a logit-bias token outside [0, n_vocab) or listed twice, an
 * end-of-generation token banned with -INFINITY while a grammar is set, dry_base < 1 / dry_allowed_length < 0 /
 * dry_penalty_last_n < 0 / a NULL or empty breaker / more than 64 breakers, an xtc_threshold outside (0, 0.5] while
 * XTC is on, typical_p outside (0, 1], dynatemp_exponent <= 0, mirostat outside 0..2 (or with temperature <= 0),
 * mirostat_tau / mirostat_eta <= 0 while mirostat is on, n_top_logprobs outside 0..20. `params` may be NULL for
 * defaults.
 */
KGGML_LLAMA_API kggml_status kggml_llama_sampler_create(const kggml_llama_model * model,
                                                        const kggml_llama_sampler_params * params,
                                                        kggml_llama_sampler ** out_sampler);

/** Frees a sampler. NULL is a no-op. */
KGGML_LLAMA_API void kggml_llama_sampler_free(kggml_llama_sampler * sampler);

/**
 * Samples a token from the logits of output `idx` of the last decode (-1 = last output) and accepts it into
 * the chain (grammar state, repetition history). Returns KGGML_STATUS_NATIVE_FAILURE when a grammar, or logit biases
 * of -INFINITY, leave no admissible token. With n_top_logprobs > 0 it also records the log-probabilities of this sample (one record,
 * kggml_llama_sampler_get_logprobs()), computed from the raw logits before any sampler changes them.
 */
KGGML_LLAMA_API kggml_status kggml_llama_sampler_sample(kggml_llama_sampler * sampler, kggml_llama_context * context,
                                                        int32_t idx, kggml_llama_token * out_token);

/**
 * Accepts `token` into the chain without sampling: always into the repetition history, and into the grammar
 * state when `apply_grammar` = 1 (use 0 for prompt tokens, 1 to force-feed generated text). Returns
 * KGGML_STATUS_INVALID_ARGUMENT, leaving every state unchanged, when the grammar does not admit `token`.
 */
KGGML_LLAMA_API kggml_status kggml_llama_sampler_accept(kggml_llama_sampler * sampler, kggml_llama_token token,
                                                        int32_t apply_grammar);

/**
 * Accepts `n` tokens into the chain, in order, as `n` calls of kggml_llama_sampler_accept() with the same
 * `apply_grammar` would (#298: the prompt's repetition / DRY history in one call). Same validation: on an error,
 * the tokens before the failing one stay accepted. `tokens` may be NULL when `n` = 0.
 */
KGGML_LLAMA_API kggml_status kggml_llama_sampler_accept_tokens(kggml_llama_sampler * sampler,
                                                               const kggml_llama_token * tokens, int32_t n,
                                                               int32_t apply_grammar);

/**
 * Log-probabilities of the `record`-th sample of the most recent sampling call (#298; record 0 after
 * kggml_llama_sampler_sample()): `*out_logprob` = the sampled token's natural-log probability under the raw model
 * distribution (log-softmax of the logits, before grammar, biases, penalties and temperature), and the
 * min(n_top_logprobs, n_vocab) most likely tokens with theirs, by logit descending, then token id ascending.
 * INVALID_ARGUMENT when the sampler was created with n_top_logprobs = 0 or `record` is out of range (no sample
 * yet). BUFFER_TOO_SMALL protocol on `out_count`: `out_top_tokens` / `out_top_logprobs` may be NULL when
 * `capacity` = 0.
 */
KGGML_LLAMA_API kggml_status kggml_llama_sampler_get_logprobs(const kggml_llama_sampler * sampler, int32_t record,
                                                              float * out_logprob, kggml_llama_token * out_top_tokens,
                                                              float * out_top_logprobs, int32_t capacity,
                                                              int32_t * out_count);

/** Resets grammar and repetition state (start of a new generation). */
KGGML_LLAMA_API kggml_status kggml_llama_sampler_reset(kggml_llama_sampler * sampler);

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
KGGML_LLAMA_API kggml_status kggml_llama_mtmd_default_params(kggml_llama_mtmd_params * params);

/**
 * Loads a multimodal projector GGUF (mmproj) for `model` (mtmd_init_from_file). MODEL_LOAD_FAILED when the file
 * is missing or not a projector compatible with the model. `params` may be NULL (defaults, model backend).
 */
KGGML_LLAMA_API kggml_status kggml_llama_mtmd_init(kggml_llama_model * model, const char * mmproj_path,
                                                   const kggml_llama_mtmd_params * params,
                                                   kggml_llama_mtmd ** out_mtmd);

/** Frees a projector. NULL is a no-op. */
KGGML_LLAMA_API void kggml_llama_mtmd_free(kggml_llama_mtmd * mtmd);

/** Capabilities of a loaded projector: vision / audio input (1/0) and the audio sample rate (-1 if none). */
KGGML_LLAMA_API kggml_status kggml_llama_mtmd_get_caps(kggml_llama_mtmd * mtmd, int32_t * out_vision,
                                                       int32_t * out_audio, int32_t * out_audio_sample_rate);

/** The media marker ("<__media__>") that kggml_llama_mtmd_eval() replaces by each image, in order. Static. */
KGGML_LLAMA_API const char * kggml_llama_mtmd_default_marker(void);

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
KGGML_LLAMA_API kggml_status kggml_llama_mtmd_eval(kggml_llama_mtmd * mtmd, kggml_llama_context * context,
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
KGGML_LLAMA_API kggml_status kggml_llama_mtmd_tokenize(kggml_llama_mtmd * mtmd, const char * prompt,
                                                       const kggml_llama_image * images, int32_t n_images,
                                                       int32_t add_special, int32_t parse_special,
                                                       kggml_llama_mtmd_chunks ** out_chunks);

/** Frees tokenized chunks. NULL is a no-op. */
KGGML_LLAMA_API void kggml_llama_mtmd_chunks_free(kggml_llama_mtmd_chunks * chunks);

/**
 * Sizes of tokenized chunks: total tokens (text + image embeddings), KV positions they occupy (smaller than the
 * token count for M-RoPE models) and the number of images. Every out pointer may be NULL.
 */
KGGML_LLAMA_API kggml_status kggml_llama_mtmd_chunks_info(const kggml_llama_mtmd_chunks * chunks,
                                                          int32_t * out_n_tokens, int32_t * out_n_pos,
                                                          int32_t * out_n_images);

/**
 * Second half of kggml_llama_mtmd_eval(): encodes the images of `chunks` and evaluates every chunk into `seq_id` of
 * `context` from position `n_past`. KGGML_STATUS_BUFFER_TOO_SMALL (nothing evaluated) when the chunks do not fit
 * the context window; KGGML_STATUS_CANCELLED after kggml_llama_request_abort() (checked inside every text decode
 * and between chunks). `chunks` stays valid and can be evaluated again.
 */
KGGML_LLAMA_API kggml_status kggml_llama_mtmd_eval_chunks(kggml_llama_mtmd * mtmd, kggml_llama_context * context,
                                                          const kggml_llama_mtmd_chunks * chunks, int32_t n_past,
                                                          int32_t seq_id, int32_t logits_last, int32_t * out_n_past);

/* ------------------------------------------------------------------------------------------------------ */
/* Chat templates                                                                                          */
/* ------------------------------------------------------------------------------------------------------ */

/*
 * Renders a conversation into a prompt with a model's chat template, as llama.cpp's server does
 * (common/chat.cpp at the pinned commit; only its Jinja engine common/jinja/ and common/json.cpp /
 * common/unicode.cpp are compiled in, the rest of common/ is not):
 *
 *   - Jinja templates (the GGUF's tokenizer.chat_template, or any template text) run in llama.cpp's Jinja engine
 *     with the variables `messages` (a list of {"role", "content"} objects, roles "system" / "user" /
 *     "assistant"), `bos_token` / `eos_token` (the model's BOS / EOS token texts, "" when the vocabulary has none),
 *     `add_generation_prompt`, `enable_thinking` (only when requested) and the caller's extra variables. Built-in
 *     functions such as raise_exception() and strftime_now() work; recursion depth is bounded.
 *   - A template that never renders a system message (the engine's capability probe, jinja::caps) gets the leading
 *     system message(s) merged into the next message as "<system>\n<content>"; a lone system message is dropped.
 *   - A template that only accepts typed content gets each content as [{"type": "text", "text": <content>}].
 *   - A template text that is exactly one of llama.cpp's builtin format names (kggml_llama_chat_builtin_templates(),
 *     e.g. "chatml", or "mistral-v7-tekken", which llama.cpp reports for some GGUFs without a template) is rendered
 *     by llama_chat_apply_template() instead. Builtin formats ignore `enable_thinking` and extra variables, and
 *     their message contents end at an embedded NUL byte.
 *   - In both cases one leading BOS text is removed when the vocabulary adds BOS while tokenizing
 *     (llama_vocab_get_add_bos), and one trailing EOS text when it adds EOS, so tokenizing the result with
 *     add_special = 1 gives exactly one BOS. Tokenize it with parse_special = 1, so the template's control tokens
 *     (and any control-token text inside a message) become control tokens.
 *
 * Media markers (kggml_llama_mtmd_default_marker()) inside a message are plain text here: the result can go to
 * kggml_llama_mtmd_tokenize() unchanged. Rendering is not abortable, and a template can be untrusted input (a GGUF
 * from the internet): every engine error is reported as KGGML_STATUS_INVALID_ARGUMENT with the engine's message.
 */

#define KGGML_LLAMA_CHAT_ROLE_SYSTEM    0
#define KGGML_LLAMA_CHAT_ROLE_USER      1
#define KGGML_LLAMA_CHAT_ROLE_ASSISTANT 2

/** One message of a conversation. */
typedef struct kggml_llama_chat_message {
    int32_t role;         /* KGGML_LLAMA_CHAT_ROLE_*                                   */
    const char * content; /* UTF-8, `content_len` bytes, need not be NUL-terminated    */
    size_t content_len;
} kggml_llama_chat_message;

/** A parsed chat template (Jinja program or builtin format) plus the model's BOS / EOS texts. */
typedef struct kggml_llama_chat_template kggml_llama_chat_template;

#define KGGML_LLAMA_CHAT_TEMPLATE_AUTO    0 /* builtin if `source` is a builtin name, otherwise Jinja */
#define KGGML_LLAMA_CHAT_TEMPLATE_BUILTIN 1 /* `source` must be a builtin name                      */

/**
 * The model's tokenizer.chat_template (llama_model_chat_template(model, NULL)): Jinja source or a builtin name.
 * `*out_present` = 0 (and `*out_length` = 0) when the GGUF has none. BUFFER_TOO_SMALL protocol on `out_length`
 * (bytes, no NUL; when `capacity` exceeds the length a NUL is written after the text).
 */
KGGML_LLAMA_API kggml_status kggml_llama_model_chat_template(const kggml_llama_model * model, char * buffer,
                                                             size_t capacity, size_t * out_length,
                                                             int32_t * out_present);

/**
 * Parses a chat template for `model`: `source` = NULL uses the model's own template, otherwise `source_len` bytes of
 * template text or a builtin name. A Jinja template is tokenized, parsed and probed for its capabilities here, once.
 * Captures the model's BOS / EOS texts and add-BOS / add-EOS flags, so the template does not reference the model
 * afterwards (still free it first, like every object created from a model). INVALID_ARGUMENT: the model has no
 * template, `source` is empty, the Jinja source does not parse (the message gives the position), or `kind` =
 * KGGML_LLAMA_CHAT_TEMPLATE_BUILTIN and the name is unknown (the message lists the builtin names).
 */
KGGML_LLAMA_API kggml_status kggml_llama_chat_template_init(const kggml_llama_model * model, const char * source,
                                                            size_t source_len, int32_t kind,
                                                            kggml_llama_chat_template ** out_template);

/** Frees a chat template. NULL is a no-op. */
KGGML_LLAMA_API void kggml_llama_chat_template_free(kggml_llama_chat_template * tmpl);

/** `*out_is_jinja` = 1 if the template is rendered by the Jinja engine, 0 for a llama.cpp builtin format. */
KGGML_LLAMA_API kggml_status kggml_llama_chat_template_is_jinja(const kggml_llama_chat_template * tmpl,
                                                                int32_t * out_is_jinja);

/**
 * Renders `n_messages` `messages` (any order of roles; the template decides what it accepts) and keeps the result in
 * `tmpl` until the next apply / free; `*out_length` = its size in bytes. Read it with
 * kggml_llama_chat_template_result(). `add_generation_prompt` = 1 ends the prompt with the opening of an assistant
 * turn. `enable_thinking` -1 = leave the variable undefined (the template's default), 0 / 1 = false / true.
 * `variables_json` (may be NULL; `variables_json_len` bytes) is a JSON object whose keys become extra template
 * variables, like llama-server's chat_template_kwargs; `messages`, `bos_token`, `eos_token`, `add_generation_prompt`
 * and a requested `enable_thinking` always take precedence over keys of the same name. Applies the system-role merge,
 * typed-content normalisation and BOS / EOS stripping described above. INVALID_ARGUMENT for an invalid role, a NULL
 * content with a non-zero length, `enable_thinking` outside -1..1, JSON that does not parse or is not an object, or a
 * template error (raise_exception(), an invalid operation), with the template's message; the stored result is then
 * empty.
 */
KGGML_LLAMA_API kggml_status kggml_llama_chat_template_apply(kggml_llama_chat_template * tmpl,
                                                             const kggml_llama_chat_message * messages,
                                                             int32_t n_messages, int32_t add_generation_prompt,
                                                             int32_t enable_thinking, const char * variables_json,
                                                             size_t variables_json_len, size_t * out_length);

/**
 * Copies the last kggml_llama_chat_template_apply() result (UTF-8 as rendered, may contain NUL bytes from the
 * messages). BUFFER_TOO_SMALL protocol on `out_length` (bytes, no NUL; when `capacity` exceeds the length a NUL is
 * written after the text).
 */
KGGML_LLAMA_API kggml_status kggml_llama_chat_template_result(const kggml_llama_chat_template * tmpl, char * buffer,
                                                              size_t capacity, size_t * out_length);

/**
 * Names of llama.cpp's builtin templates (llama_chat_builtin_templates(); static strings, valid for the life of the
 * process), in llama.cpp's order. BUFFER_TOO_SMALL protocol on `out_count`.
 */
KGGML_LLAMA_API kggml_status kggml_llama_chat_builtin_templates(const char ** out_names, int32_t capacity,
                                                                int32_t * out_count);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_LLAMA_H */
