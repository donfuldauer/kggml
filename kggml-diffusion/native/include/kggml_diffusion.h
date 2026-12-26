/*
 * kggml_diffusion.h - C ABI of the Kggml stable-diffusion.cpp engine (:kggml-diffusion native layer).
 *
 * libkggml_diffusion (KggmlDiffusion.framework on iOS) contains stable-diffusion.cpp and this wrapper, and links the
 * shared ggml from :kggml-runtime dynamically. It never contains a copy of ggml.
 *
 * Conventions (same as kggml_runtime.h / kggml_whisper.h / kggml_llama.h):
 *   - Every function returning kggml_status is wrapped in a C++ try/catch. No exception ever crosses this
 *     boundary: std::bad_alloc -> KGGML_STATUS_OUT_OF_MEMORY, other std::exception ->
 *     KGGML_STATUS_NATIVE_FAILURE, anything else -> KGGML_STATUS_UNKNOWN.
 *   - On failure a diagnostic message is stored thread-locally; read it with kggml_diffusion_last_error().
 *   - Status codes 0..6 equal com.donfuldauer.kggml.core.NativeErrorCode. In particular a generation stopped by
 *     the abort callback or kggml_diffusion_request_abort() returns KGGML_STATUS_CANCELLED, a model that cannot be
 *     opened / parsed returns KGGML_STATUS_MODEL_LOAD_FAILED.
 *
 * Threading: a context is not thread-safe. Callers serialize every call on one context on one thread (the Kotlin
 * DiffusionEngine uses a dedicated single-threaded dispatcher per instance). The exceptions are
 * kggml_diffusion_request_abort() / kggml_diffusion_abort_requested(), which are lock-free and may be called from
 * any thread while the context is alive. Different contexts may generate concurrently on different threads: the
 * progress / abort callbacks of one generation are only ever invoked for that generation (see
 * kggml_diffusion_generate()).
 *
 * Process-wide effects of stable-diffusion.cpp (documented limitations, not per-context):
 *   - Its log and progress hooks are global. This library installs its own dispatchers once per process; do not
 *     call sd_set_log_callback() / sd_set_progress_callback() yourself while kggml_diffusion is in use.
 *   - new_sd_ctx() replaces the process-wide ggml logger with ggml's stderr default; kggml_diffusion_context_create()
 *     saves and restores the previous ggml logger around it, so other engines' ggml log routing is preserved.
 */
#ifndef KGGML_DIFFUSION_H
#define KGGML_DIFFUSION_H

#include "kggml_diffusion_vocab.h" /* kggml_diffusion_vocab_data */
#include "kggml_runtime.h"         /* kggml_status, kggml_backend_kind */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(KGGML_DIFFUSION_BUILD)
#        define KGGML_DIFFUSION_API __declspec(dllexport)
#    elif defined(KGGML_DIFFUSION_SHARED)
#        define KGGML_DIFFUSION_API __declspec(dllimport)
#    else
#        define KGGML_DIFFUSION_API
#    endif
#else
#    define KGGML_DIFFUSION_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------------------------------------ */
/* Versions & errors                                                                                       */
/* ------------------------------------------------------------------------------------------------------ */

/** Kggml diffusion module version (KGGML_VERSION, from VERSION_NAME in gradle.properties). Static string. */
KGGML_DIFFUSION_API const char * kggml_diffusion_version(void);

/** Upstream stable-diffusion.cpp `git describe` of the pin, e.g. "master-612-d7ecbe1-2-g3b4d26f". Static string. */
KGGML_DIFFUSION_API const char * kggml_diffusion_upstream_version(void);

/** Full 40-char upstream stable-diffusion.cpp commit SHA (see NOTICE). Static string. */
KGGML_DIFFUSION_API const char * kggml_diffusion_upstream_commit(void);

/** sd_get_system_info() of the linked stable-diffusion.cpp + ggml (CPU features etc). Never NULL. */
KGGML_DIFFUSION_API const char * kggml_diffusion_system_info(void);

/**
 * Message describing the most recent failing kggml_diffusion_* call on the calling thread ("" after a success).
 * When stable-diffusion.cpp logged an error during the failing call, its first error line is appended. Valid until
 * the next kggml_diffusion_* call on the same thread.
 */
KGGML_DIFFUSION_API const char * kggml_diffusion_last_error(void);

/** Clears the calling thread's diffusion last error. */
KGGML_DIFFUSION_API void kggml_diffusion_clear_last_error(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Tokenizer vocabularies (#450, kggml_diffusion_vocab.h)                                                  */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Registers a tokenizer vocabulary provided by a tokenizer add-on's library, for every later
 * kggml_diffusion_context_create() of the process. `data` and what it points to must stay valid for the rest of
 * the process (it is the add-on's static data; the engine copies nothing until a model needs it). Registering the
 * same kind again replaces the earlier data. Thread-safe. Returns KGGML_STATUS_INVALID_ARGUMENT for NULL, another
 * KGGML_DIFFUSION_VOCAB_ABI_VERSION, an unknown kind, empty data or Mistral data without its vocab.json.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_register_vocab(const kggml_diffusion_vocab_data * data);

/** 1 if a vocabulary of `kind` (kggml_diffusion_vocab_kind) is registered, else 0 (also for an unknown kind). */
KGGML_DIFFUSION_API int32_t kggml_diffusion_vocab_registered(int32_t kind);

/* ------------------------------------------------------------------------------------------------------ */
/* Context (model weights + backends)                                                                     */
/* ------------------------------------------------------------------------------------------------------ */

typedef struct kggml_diffusion_context kggml_diffusion_context;

typedef struct kggml_diffusion_context_params {
    /* Model files (UTF-8 paths; .gguf, .safetensors or .ckpt). Either `model_path` (a full checkpoint) or
       `diffusion_model_path` (a standalone diffusion model, e.g. Flux / SD3.5 / Z-Image, plus the component files
       below) is required. Unused components are NULL or "". */
    const char * model_path;
    const char * diffusion_model_path;
    const char * vae_path;    /* optional VAE override                                     */
    const char * taesd_path;  /* optional tiny autoencoder (faster, lower-quality decode)  */
    const char * clip_l_path; /* optional text encoders (SD3 / Flux)                       */
    const char * clip_g_path;
    const char * t5xxl_path;
    const char * llm_path; /* optional LLM text encoder (Qwen-Image, Z-Image, ...)      */

    /**
     * kggml_backend_kind (BackendConfig.backend). KGGML_BACKEND_CPU pins every stable-diffusion.cpp module to the
     * ggml CPU device, so no GPU backend is ever created (Accelerate / NEON only; on iOS this stays legal in the
     * background). KGGML_BACKEND_METAL / KGGML_BACKEND_VULKAN / KGGML_BACKEND_OPENCL run on the `gpu_device`-th GPU
     * device of that kind.
     * KGGML_BACKEND_COREML is not supported by stable-diffusion.cpp and returns KGGML_STATUS_BACKEND_UNAVAILABLE.
     * Default: KGGML_BACKEND_CPU.
     */
    int32_t backend;
    int32_t gpu_device; /* index among the GPU devices of the requested kind, default 0              */
    int32_t n_threads;  /* CPU threads (BackendConfig.cpuThreads), <= 0 = performance cores, default 0 */
    int32_t use_mmap;   /* 1 = mmap weight files (BackendConfig.useMmap), default 1                    */
    int32_t flash_attn; /* 1 = flash attention everywhere (BackendConfig.useFlashAttention), default 0 */
    /**
     * 1 = keep the weights in host memory and stream them to the GPU per graph (stable-diffusion.cpp
     * offload_params_to_cpu). The closest equivalent of BackendConfig.gpuLayers = 0 with a GPU backend; ignored
     * for CPU. Default 0.
     */
    int32_t offload_params_to_cpu;
    int32_t keep_clip_on_cpu; /* 1 = run the text encoders on the CPU even with a GPU backend, default 0    */
    int32_t keep_vae_on_cpu;  /* 1 = run the VAE on the CPU even with a GPU backend, default 0             */
    /**
     * 1 = txt2img only: the VAE encoder weights are not loaded (default). 0 = also load the VAE encoder, which
     * image-to-image / inpainting (kggml_diffusion_generate_params.init_image) needs; it costs the encoder's weights
     * in memory (about 34M parameters for SD 1.x). An init image on a context created with 1 returns
     * KGGML_STATUS_INVALID_ARGUMENT.
     */
    int32_t vae_decode_only;
    /** Weight type to convert to at load time (stable-diffusion.cpp sd_type_t / ggml_type), -1 = as stored (default). */
    int32_t weight_type;
    /**
     * How generations apply their LoRAs (kggml_diffusion_generate_params.loras, #411), KGGML_DIFFUSION_LORA_APPLY_*.
     * Always start from kggml_diffusion_context_default_params(): fields appended here are defaulted there.
     * Default: KGGML_DIFFUSION_LORA_APPLY_AUTO.
     */
    int32_t lora_apply_mode;
    /**
     * Live previews (#410). 1 = load the TAESD of `taesd_path` for KGGML_DIFFUSION_PREVIEW_TAE previews only, while the
     * final image still uses the full VAE (stable-diffusion.cpp tae_preview_only); 0 = a `taesd_path` replaces the VAE
     * for the final decode too (default). Ignored without `taesd_path`. Always start from
     * kggml_diffusion_context_default_params(): fields appended here are defaulted there.
     */
    int32_t tae_preview_only;
    /**
     * ControlNet (#419). `control_net_path`: UTF-8 path of a ControlNet for this model in the original layout (ldm /
     * ComfyUI, `.safetensors`, `.ckpt`, `.pth` or `.gguf`; the diffusers layout is not supported), NULL = none
     * (default). Only full SD 1.x / 2.x / SDXL UNets take one, of their own generation; anything else is
     * KGGML_STATUS_MODEL_LOAD_FAILED. Generations then accept a kggml_diffusion_generate_params.control_image.
     */
    const char * control_net_path;
    /** 1 = the ControlNet's weights and compute stay on the CPU while the rest uses the GPU, 0 (default) = same backend
        as the model. No effect on a CPU context or without `control_net_path`. */
    int32_t keep_control_net_on_cpu;
} kggml_diffusion_context_params;

/* LoRA apply modes (kggml_diffusion_context_params.lora_apply_mode, stable-diffusion.cpp lora_apply_mode_t). */
/** MERGE for models whose weights are all unquantized (F32 / F16 / BF16), RUNTIME as soon as one is quantized. */
#define KGGML_DIFFUSION_LORA_APPLY_AUTO    0
/**
 * Merges the LoRAs into the model's weights before sampling: no extra cost per step, but a generation whose LoRA set
 * or weights differ from the previous one first subtracts the old and adds the new deltas (one pass over every
 * patched weight per changed LoRA). With mmap the patched pages become private copies (extra resident memory), and
 * quantized weights are re-quantized each time (a loss of precision that accumulates across changes); a weight type the
 * backend cannot quantize to is KGGML_STATUS_INVALID_ARGUMENT.
 */
#define KGGML_DIFFUSION_LORA_APPLY_MERGE   1
/**
 * Keeps the weights untouched and adds each LoRA's contribution in every forward pass: extra compute and memory for
 * the LoRA tensors on every step, but exact with quantized weights and free to change between generations.
 */
#define KGGML_DIFFUSION_LORA_APPLY_RUNTIME 2

/** Fills `params` with defaults (CPU, performance-core threads, mmap on, flash attention off, txt2img only, LoRA apply
    mode AUTO). */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_context_default_params(kggml_diffusion_context_params * params);

/**
 * Loads the model files and creates a context (new_sd_ctx). Returns KGGML_STATUS_INVALID_ARGUMENT for NULL /
 * empty arguments or out-of-range values, KGGML_STATUS_MODEL_LOAD_FAILED when a model file is missing, empty, not a
 * supported format or not a loadable diffusion model, and for a model whose text encoder needs a tokenizer vocabulary
 * that is not registered (kggml_diffusion_register_vocab(); the message names the add-on to add), KGGML_STATUS_BACKEND_UNAVAILABLE when the requested
 * backend is not compiled into the runtime / not present on this device. Holds one kggml_runtime_init()
 * reference until kggml_diffusion_context_free().
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_context_create(const kggml_diffusion_context_params * params,
                                                                kggml_diffusion_context ** out_context);

/** Frees a context and its weights. NULL is a no-op. Must not race a running kggml_diffusion_generate(). */
KGGML_DIFFUSION_API void kggml_diffusion_context_free(kggml_diffusion_context * context);

typedef struct kggml_diffusion_context_info {
    int32_t backend;                   /* effective kggml_backend_kind                                    */
    int32_t uses_gpu;                  /* 1 if a GPU device was handed to stable-diffusion.cpp            */
    int32_t n_threads;                 /* resolved CPU thread count                                       */
    int32_t supports_image_generation; /* sd_ctx_supports_image_generation()                             */
    int32_t default_sample_method;     /* sd_get_default_sample_method() (sample_method_t)               */
    int32_t spatial_multiple;          /* width / height must be multiples of this (64 for SD 1.x / 2.x /
                                          XL; 8 or 16 for DiT models; 8 for test stubs), see generate()  */
    int32_t vae_encoder;               /* 1 if created with vae_decode_only = 0: init images are accepted */
    int32_t cache_modes;               /* step cache modes the model supports (#423): bit mask of
                                          (1 << KGGML_DIFFUSION_CACHE_*), 0 = none or a test stub         */
} kggml_diffusion_context_info;

KGGML_DIFFUSION_API kggml_status kggml_diffusion_context_get_info(const kggml_diffusion_context * context,
                                                                  kggml_diffusion_context_info * out_info);

/* ------------------------------------------------------------------------------------------------------ */
/* Abort                                                                                                   */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Latches an abort request on `context` (lock-free; any thread, any time while the context is alive; NULL is a
 * no-op). A running kggml_diffusion_generate() stops at its next step boundary and returns
 * KGGML_STATUS_CANCELLED; a later generate() returns KGGML_STATUS_CANCELLED immediately until
 * kggml_diffusion_clear_abort() is called.
 */
KGGML_DIFFUSION_API void kggml_diffusion_request_abort(kggml_diffusion_context * context);

/** Clears a latched abort request. Call it before starting a new generation. */
KGGML_DIFFUSION_API void kggml_diffusion_clear_abort(kggml_diffusion_context * context);

/** 1 if an abort is currently requested, otherwise 0 (0 for NULL). */
KGGML_DIFFUSION_API int32_t kggml_diffusion_abort_requested(const kggml_diffusion_context * context);

/* ------------------------------------------------------------------------------------------------------ */
/* Generation (txt2img, image-to-image, inpainting)                                                        */
/* ------------------------------------------------------------------------------------------------------ */

/** Sampler / scheduler "let the model decide" value (stable-diffusion.cpp's per-model default). */
#define KGGML_DIFFUSION_DEFAULT (-1)

/**
 * A borrowed, read-only 8-bit image (row-major, no row padding, width * height * channels bytes). data == NULL means
 * "absent". The caller keeps the memory alive and unchanged for the whole kggml_diffusion_generate() call; nothing is
 * copied by the wrapper.
 */
typedef struct kggml_diffusion_image_view {
    const uint8_t * data;
    uint32_t width;
    uint32_t height;
    uint32_t channels;
} kggml_diffusion_image_view;

/** Most LoRAs one generation accepts (kggml_diffusion_generate_params.lora_count). */
#define KGGML_DIFFUSION_MAX_LORAS 16

/** Largest LoRA file accepted, in bytes (8 GiB). */
#define KGGML_DIFFUSION_MAX_LORA_FILE_BYTES (8ULL * 1024ULL * 1024ULL * 1024ULL)

/**
 * A LoRA adapter applied by one generation (#411): a `.safetensors`, `.ckpt` or `.gguf` file in a layout
 * stable-diffusion.cpp converts on load (kohya, diffusers / PEFT, ComfyUI; LoRA, LoHa, LoKr and full-difference
 * tensors). The caller keeps `path` alive for the whole kggml_diffusion_generate() call.
 */
typedef struct kggml_diffusion_lora {
    const char * path; /* UTF-8, required                                                              */
    float weight;      /* multiplier of the LoRA's delta, finite (0 = no effect, negative subtracts it) */
} kggml_diffusion_lora;
/* Live preview modes (#410), stable-diffusion.cpp preview_t. */
#define KGGML_DIFFUSION_PREVIEW_NONE (0) /* no previews (default)                                                 */
#define KGGML_DIFFUSION_PREVIEW_PROJ (1) /* cheap linear latent-to-RGB projection (no extra weights)               */
#define KGGML_DIFFUSION_PREVIEW_TAE  (2) /* TAESD decode; needs a context created with taesd_path                  */
#define KGGML_DIFFUSION_PREVIEW_VAE  (3) /* full VAE decode (slow: about one final decode per preview)              */

/**
 * Live preview callback (#410), invoked on the thread that called kggml_diffusion_generate(), only for THIS call:
 * `step` is the denoising step (1..`total_steps`) the preview shows, `frame` the borrowed RGB8 picture, valid only
 * during the callback (copy it out). The frame is always `width` x `height` of the request: a projection preview
 * (computed at latent resolution) is scaled up with nearest-neighbour sampling. `is_noisy` is 1 for the noisy input
 * of the step (preview_noisy = 1), 0 for its denoised estimate. Must not throw: a throwing callback is treated as an
 * abort request (the generation stops at its next progress point).
 */
typedef void (*kggml_diffusion_preview_callback)(int32_t step, int32_t total_steps,
                                                 const kggml_diffusion_image_view * frame, int32_t is_noisy,
                                                 void * user_data);

/** Most images one generation makes (kggml_diffusion_generate_params.batch_count, #422). */
#define KGGML_DIFFUSION_MAX_BATCH 16

/**
 * Image callback (#422), invoked on the thread that called kggml_diffusion_generate(), only for THIS call, once per
 * image of the batch as soon as its VAE decode finished: `index` is 0..batch_count - 1 in order, `seed` the seed that
 * image was sampled with (the request's seed + index, resolved when it was random), `image` the borrowed RGB8 result,
 * valid only during the callback (copy it out). Must not throw: a throwing callback is treated as an abort request.
 */
typedef void (*kggml_diffusion_image_callback)(int32_t index, int64_t seed, const kggml_diffusion_image_view * image,
                                               void * user_data);

/* Step caches (#423), stable-diffusion.cpp sd_cache_mode_t. The values 4 (TaylorSeer) and 5 (Cache-DiT) are rejected: at
   the pinned commit they never use their predictor and compute exactly what KGGML_DIFFUSION_CACHE_DBCACHE does. */
#define KGGML_DIFFUSION_CACHE_NONE      (0) /* every step runs the model (default)                                  */
#define KGGML_DIFFUSION_CACHE_EASYCACHE (1) /* DiT models: reuse while the estimated output change stays small      */
#define KGGML_DIFFUSION_CACHE_UCACHE    (2) /* UNet models (SD 1.x / 2.x / XL): the same idea with an adaptive limit */
#define KGGML_DIFFUSION_CACHE_DBCACHE   (3) /* DiT models: reuse while the model's input hardly changed             */
#define KGGML_DIFFUSION_CACHE_SPECTRUM  (6) /* UNet and DiT models: predict steps from the previous ones            */

/**
 * Step cache of a generation (#423): some denoising steps reuse or predict the model's output instead of running it.
 * Every field but `mode` has a default from kggml_diffusion_generate_default_params() (stable-diffusion.cpp's own).
 */
typedef struct kggml_diffusion_cache_params {
    int32_t mode;    /* KGGML_DIFFUSION_CACHE_*                                                                   */
    float threshold; /* EASYCACHE / UCACHE / DBCACHE: how much change a reused step may have; higher = more reuse,
                        lower quality; 0 = never reuse. Finite; < 0 (default) = the mode's 0.2 / 1.0 / 0.08       */
    float start_fraction; /* EASYCACHE / UCACHE: no reuse before this part of the schedule, [0, 1), default 0.15   */
    float end_fraction;   /* EASYCACHE / UCACHE / SPECTRUM: no reuse after it, (0, 1] and > start_fraction for the first
                             two; < 0 (default) = 0.95, SPECTRUM 0.9                                              */
    /* UCACHE */
    float error_decay;          /* [0, 1]: how much of the accumulated error carries over to the next step, default 1 */
    int32_t relative_threshold; /* 1 = threshold is relative to the output's magnitude, default 1             */
    int32_t reset_error_on_compute; /* 1 = a computed step resets the accumulated error, default 1                */
    /* SPECTRUM */
    float spectrum_blend;          /* [0, 1]: 0 = Taylor, 1 = Chebyshev prediction, default 0.4                   */
    int32_t spectrum_degree;       /* degree of the Chebyshev polynomial, 1..8, default 3                         */
    float spectrum_regularization; /* ridge regularization of its fit, > 0, default 1                             */
    int32_t spectrum_window;       /* the model runs every this many steps after the warm-up, 1..10000, default 2 */
    float spectrum_window_growth;  /* added to the window after each computed step, 0..1000, default 0.5          */
    int32_t spectrum_warmup_steps; /* steps that always run the model first, 0..10000, default 4                  */
} kggml_diffusion_cache_params;

typedef struct kggml_diffusion_generate_params {
    const char * prompt;          /* required, UTF-8 (may be "")                                               */
    const char * negative_prompt; /* NULL = ""                                                                  */
    int32_t width;                /* pixels, > 0 and a multiple of 8, default 512                              */
    int32_t height;               /* pixels, > 0 and a multiple of 8, default 512                              */
    int32_t sample_steps;         /* > 0, default 20                                                            */
    float cfg_scale;              /* classifier-free guidance (txt_cfg), finite and >= 0, default 7.0          */
    float distilled_guidance;     /* Flux-style distilled guidance, finite and >= 0, default 3.5               */
    int32_t sample_method;        /* stable-diffusion.cpp sample_method_t, KGGML_DIFFUSION_DEFAULT = per model */
    int32_t scheduler;            /* stable-diffusion.cpp scheduler_t,    KGGML_DIFFUSION_DEFAULT = per model */
    int64_t seed;                 /* < 0 = random, default -1                                                  */
    int32_t clip_skip;            /* <= 0 = model default, default -1                                          */
    int32_t vae_tiling;           /* 1 = tiled VAE encode + decode (lower peak memory), default 0              */
    /* Image-to-image (#291). Always start from kggml_diffusion_generate_default_params(): fields appended here
       are zeroed / defaulted there, so callers built against an older header must re-initialise this way. */
    kggml_diffusion_image_view init_image; /* data NULL = txt2img (default); RGB8 (3 channels), width x height */
    kggml_diffusion_image_view mask_image; /* data NULL = no mask; needs init_image; 1 channel, same size;
                                              byte >= 128 = repaint, <= 127 = keep                            */
    float strength;                        /* (0, 1], default 0.75; only read with init_image                 */
    /* LoRAs (#411): `lora_count` entries at `loras` (NULL / 0 = none, the default), at most KGGML_DIFFUSION_MAX_LORAS,
       distinct paths. Applied as the context's lora_apply_mode says; see kggml_diffusion_generate(). */
    const kggml_diffusion_lora * loras;
    uint32_t lora_count;
    /* Live previews (#410). preview_cb == NULL or preview_mode == KGGML_DIFFUSION_PREVIEW_NONE: none (default).
       preview_cb receives kggml_diffusion_generate()'s user_data. */
    int32_t preview_mode;     /* KGGML_DIFFUSION_PREVIEW_*                                              */
    int32_t preview_interval; /* a preview every this many denoising steps (1..10000), default 1        */
    int32_t preview_noisy;    /* 1 = preview the noisy input of a step, 0 = its denoised estimate (default) */
    kggml_diffusion_preview_callback preview_cb;
    /* Batches (#422). `batch_count` images (1..KGGML_DIFFUSION_MAX_BATCH, default 1), image i sampled with seed + i.
       With `image_cb` (NULL by default, required for batch_count > 1; receives kggml_diffusion_generate()'s user_data)
       every image goes to the callback and *out_image stays zeroed. */
    int32_t batch_count;
    kggml_diffusion_image_callback image_cb;
    /* ControlNet (#419). `control_image` (data NULL = none, the default): RGB8 (3 channels) of any size, stretched to
       width x height with nearest-neighbour sampling; needs a context created with control_net_path.
       `control_strength`: how strongly the ControlNet steers every step, finite and >= 0, default 0.9; 0 = exactly as
       without a control image. */
    kggml_diffusion_image_view control_image;
    float control_strength;
    /* Step cache (#423), mode KGGML_DIFFUSION_CACHE_NONE by default. */
    kggml_diffusion_cache_params cache;
} kggml_diffusion_generate_params;

/** Fills `params` with defaults (512x512, 20 steps, cfg 7.0, per-model sampler / scheduler, random seed, txt2img,
    strength 0.75, no LoRAs, no previews, one image, no control image, no step cache). */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_generate_default_params(kggml_diffusion_generate_params * params);

/**
 * Progress callback, invoked on the thread that called kggml_diffusion_generate(): `step` = 0 when sampling
 * starts, then 1..`total_steps` after each completed denoising step. With vae_tiling = 1 the VAE reports its tiles
 * the same way: an image-to-image request first reports the tiles of each VAE encode (one per encoded image, two for
 * dedicated inpainting checkpoints), then the denoising steps, then the tiles of the decode. Call
 * kggml_diffusion_progress_phase() inside the callback to tell them apart.
 * `seconds_per_step` is upstream's timing estimate. Must not throw (a throwing callback is treated as an abort).
 */
typedef void (*kggml_diffusion_progress_callback)(int32_t step, int32_t total_steps, float seconds_per_step,
                                                  void * user_data);

/* Phases reported by kggml_diffusion_progress_phase(). */
#define KGGML_DIFFUSION_PHASE_NONE       (-1) /* not inside a progress callback                */
#define KGGML_DIFFUSION_PHASE_DENOISING  0    /* denoising steps of the sampler                */
#define KGGML_DIFFUSION_PHASE_VAE_DECODE 1    /* tiles of a tiled VAE decode (vae_tiling = 1) */
#define KGGML_DIFFUSION_PHASE_VAE_ENCODE 2    /* tiles of a tiled VAE encode (vae_tiling = 1) */

/**
 * Phase of the progress point being reported (KGGML_DIFFUSION_PHASE_*). Only meaningful inside a progress callback,
 * on the generating thread; KGGML_DIFFUSION_PHASE_NONE anywhere else. Lock-free, never fails. Unknown future values
 * should be treated as KGGML_DIFFUSION_PHASE_DENOISING.
 */
KGGML_DIFFUSION_API int32_t kggml_diffusion_progress_phase(void);

/**
 * Index (0..batch_count - 1) of the image the generation running on the calling thread is working on (#422). Meant for
 * progress and preview callbacks: a batch samples every image first, then decodes them in the same order, so the index
 * goes through 0..batch_count - 1 twice. The VAE encode of an init image reports 0. -1 when the calling thread runs no
 * generation. Lock-free, never fails.
 */
KGGML_DIFFUSION_API int32_t kggml_diffusion_progress_image_index(void);

/**
 * Abort callback (BackendConfig / coroutine cancellation): polled before generation starts and at every progress
 * point (each denoising step / VAE tile). Return non-zero to stop; kggml_diffusion_generate() then returns
 * KGGML_STATUS_CANCELLED. Invoked on the generating thread. Must not throw (a throwing callback aborts).
 */
typedef int32_t (*kggml_diffusion_abort_callback)(void * user_data);

/** An 8-bit RGB image (channels = 3, row-major, width * height * 3 bytes, no row padding). */
typedef struct kggml_diffusion_image {
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    uint8_t * data; /* owned; release with kggml_diffusion_image_free() */
} kggml_diffusion_image;

/**
 * Generates one image, or a batch (below), from `params` (generate_image). Without `init_image` this is txt2img. With `init_image` it is
 * image-to-image: the init image is VAE-encoded, noised according to `strength` and denoised; the sampler then runs
 * floor(sample_steps * strength) + 1 steps for strength < 1 (sample_steps at 1). With `mask_image` too it is
 * inpainting: only the white (>= 128) region is repainted, the black (<= 127) region keeps the init image.
 * `progress_cb` / `abort_cb` may be NULL; both receive
 * `user_data` and are only ever invoked for THIS call, on the calling thread (concurrent generations on other
 * contexts never see them).
 *
 * Abort granularity is one denoising step (or one VAE tile): stable-diffusion.cpp has no per-graph abort hook at
 * the pinned commit, so the wrapper stops the sampler at its next progress point and unwinds it. The step that is
 * computing when the abort arrives finishes first.
 *
 * On KGGML_STATUS_OK `*out_image` holds the RGB8 result (free it with kggml_diffusion_image_free()), unless
 * `params->image_cb` is set and received it; on any other status it is zeroed. Returns KGGML_STATUS_INVALID_ARGUMENT for NULL / out-of-range arguments, including a
 * width / height that is not a multiple of the model's kggml_diffusion_context_info.spatial_multiple (checked before
 * any work, since stable-diffusion.cpp would otherwise round the size up and return a larger image), and for an
 * image-to-image request that is not well-formed: an init image on a context without the VAE encoder
 * (vae_decode_only = 1), an init image that is not 3 channels or not exactly width x height, a mask without an init
 * image, a mask that is not 1 channel or not the init image's size, or a strength outside (0, 1] (NaN included).
 * A non-tiled VAE encode is one graph and cannot be aborted midway, like a non-tiled decode.
 * Live previews (#410): `params->preview_cb` receives a frame every `preview_interval` denoising steps, on the calling
 * thread and only for this call (stable-diffusion.cpp's preview hook is process-wide; the wrapper routes it per thread
 * like the progress hook). Also KGGML_STATUS_INVALID_ARGUMENT for a preview_mode outside KGGML_DIFFUSION_PREVIEW_*, a
 * preview_interval outside [1, 10000] with previews on, and KGGML_DIFFUSION_PREVIEW_TAE on a context created without
 * taesd_path. A TAE / VAE preview decode is one graph (several with vae_tiling) and cannot be aborted midway.
 * KGGML_STATUS_CANCELLED when aborted, KGGML_STATUS_NATIVE_FAILURE when stable-diffusion.cpp fails to generate.
 *
 * Batches (#422): `params->batch_count` images share one text encoding, one LoRA application and one VAE encode of the init
 * image. All are sampled, then decoded one by one, each handed to `params->image_cb` right after its decode. An abort or
 * a failure after the first images were delivered still ends the call with its error; the delivered images are complete.
 * Without an init image, image i equals a single generation with seed + i; with one, a VAE that samples its encoding
 * (SD 1.x / 2.x / XL) draws it once from the batch's first seed, so images after the first differ slightly from it.
 * KGGML_STATUS_INVALID_ARGUMENT for a batch_count outside [1, KGGML_DIFFUSION_MAX_BATCH], more than one image without an
 * image_cb, and a seed whose last seed + i would overflow.
 *
 * ControlNet (#419): with `control_image` the context's ControlNet runs once per model evaluation next to the model and
 * steers it towards the image's structure; it combines with everything above. KGGML_STATUS_INVALID_ARGUMENT for a control
 * image on a context without control_net_path, one that is empty or not 3 channels, and a control_strength that is
 * negative or not finite.
 *
 * Step cache (#423): with `cache.mode` set, some steps reuse or predict the model's output; progress, previews and aborts
 * work as before, and kggml_diffusion_cached_steps() says how many evaluations were replaced. Each image of a batch has a
 * cache of its own. With a ControlNet, a step EASYCACHE / UCACHE / DBCACHE reuses still runs the ControlNet once; SPECTRUM
 * skips it too. KGGML_STATUS_INVALID_ARGUMENT for an unknown mode, a mode the model does not support
 * (kggml_diffusion_context_info.cache_modes), SPECTRUM with a CFG++ sampler (upstream would silently sample without a
 * cache in both cases) and a parameter of the chosen mode that is out of range.
 *
 * LoRAs (#411): every entry of `loras` is checked before any stable-diffusion.cpp work. KGGML_STATUS_INVALID_ARGUMENT
 * (the message names the file) for more than KGGML_DIFFUSION_MAX_LORAS entries, a NULL / empty path, a path given
 * twice, a weight that is not finite, and a file that does not exist, is a directory, cannot be read, is empty or is
 * larger than KGGML_DIFFUSION_MAX_LORA_FILE_BYTES. The first generation that uses a file (identified by path, size and
 * modification time) also loads it once on the CPU and checks it against the model, still before sampling:
 * INVALID_ARGUMENT when stable-diffusion.cpp cannot read it as a LoRA, it holds no tensors, none of its tensors applies
 * to this model (a LoRA for another architecture), one of its deltas does not have the shape of the weight it patches
 * (e.g. an SDXL LoRA on an SD 1.5 model), or its up / down matrices disagree on the rank. A file that passed is not
 * checked again on this context while its size and modification time stay the same. Tensors of a LoRA that match no
 * weight of the model (e.g. text-encoder parts the model does not have) are ignored, as upstream does.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_generate(kggml_diffusion_context * context,
                                                          const kggml_diffusion_generate_params * params,
                                                          kggml_diffusion_progress_callback progress_cb,
                                                          kggml_diffusion_abort_callback abort_cb, void * user_data,
                                                          kggml_diffusion_image * out_image);

/**
 * How many model evaluations the step cache (#423) replaced in the last successful kggml_diffusion_generate() of `context`,
 * summed over the images of a batch: 0 without a cache, after a failed or aborted generation, and for NULL. Most samplers
 * evaluate the model once per step. Call it on the thread that generates.
 */
KGGML_DIFFUSION_API int32_t kggml_diffusion_cached_steps(const kggml_diffusion_context * context);

/**
 * Canny edge detection (#419), e.g. to make the control image of a Canny ControlNet from a photo: writes the edges of
 * the RGB8 `image` (3 channels) to `out_pixels` as an RGB8 image of the same size (`out_size` must be width * height * 3
 * bytes; it may be `image->data` itself). White lines on black, with `inverse` != 0 black lines on white; the outer 3
 * pixels are always background. `high_threshold` (0..1) is the gradient, relative to the strongest one in the image,
 * from which a pixel is an edge; `low_threshold` (0..1), relative to the high one, the gradient from which it is an edge
 * only next to such a pixel. `strong` is the brightness of the edges and `weak` marks the undecided pixels while
 * computing: 0 < weak < strong <= 1. The usual values are 0.08, 0.08, weak 0.8, strong 1.
 *
 * Plain CPU code, needs no context, deterministic, any thread. Takes about 40 bytes of memory per pixel. Returns
 * KGGML_STATUS_INVALID_ARGUMENT for a NULL, empty or non-RGB image, a wrong `out_size` or an out-of-range parameter.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_canny_edges(const kggml_diffusion_image_view * image,
                                                             float high_threshold, float low_threshold, float weak,
                                                             float strong, int32_t inverse, uint8_t * out_pixels,
                                                             size_t out_size);

/** Frees `image->data` and zeroes `*image`. NULL and already-freed (zeroed) images are no-ops. */
KGGML_DIFFUSION_API void kggml_diffusion_image_free(kggml_diffusion_image * image);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_DIFFUSION_H */
