/*
 * kggml_upscaler.h - C ABI of the Kggml ESRGAN image upscaler (:kggml-upscaler native layer, #292).
 *
 * libkggml_upscaler contains the ESRGAN upscaler of the pinned stable-diffusion.cpp (src/upscaler.cpp, src/esrgan.hpp
 * and the model loading / tensor support code they need; never the diffusion models or the tokenizer vocabularies) and
 * this wrapper, and links the shared ggml from :kggml-runtime dynamically (Apple: statically through the klibs, ggml
 * left unresolved in the prelinked archive). It never contains a copy of ggml, and it exports only the kggml_upscaler_*
 * functions below, so an app may load it next to libkggml_diffusion (built from the same upstream sources) without a
 * symbol clash.
 *
 * Conventions (same as kggml_runtime.h / kggml_diffusion.h):
 *   - Every function returning kggml_status is wrapped in a C++ try/catch. No exception ever crosses this
 *     boundary: std::bad_alloc -> KGGML_STATUS_OUT_OF_MEMORY, other std::exception ->
 *     KGGML_STATUS_NATIVE_FAILURE, anything else -> KGGML_STATUS_UNKNOWN.
 *   - On failure a diagnostic message is stored thread-locally; read it with kggml_upscaler_last_error().
 *   - Status codes 0..6 equal com.donfuldauer.kggml.core.NativeErrorCode.
 *
 * Threading: an upscaler is not thread-safe. Callers serialize every call on one upscaler on one thread (the Kotlin
 * ImageUpscaler uses a dedicated single-threaded dispatcher per instance). The exceptions are
 * kggml_upscaler_request_abort() / kggml_upscaler_abort_requested(), which are lock-free and may be called from any
 * thread while the upscaler is alive. Different upscalers may upscale concurrently on different threads: the progress /
 * abort callbacks of one call are only ever invoked for that call.
 *
 * Process-wide effects of stable-diffusion.cpp (documented limitations, not per-upscaler):
 *   - Its log and progress hooks are global within this library. It installs its own dispatchers once per process.
 *   - Loading an ESRGAN model may replace the process-wide ggml logger (upstream resets it; the patched copy of
 *     src/upscaler.cpp no longer does, but a backend created while loading may); kggml_upscaler_create() saves and
 *     restores the previous ggml logger around the load, so other engines' ggml log routing is preserved.
 */
#ifndef KGGML_UPSCALER_H
#define KGGML_UPSCALER_H

#include "kggml_runtime.h" /* kggml_status, kggml_backend_kind */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(KGGML_UPSCALER_BUILD)
#        define KGGML_UPSCALER_API __declspec(dllexport)
#    elif defined(KGGML_UPSCALER_SHARED)
#        define KGGML_UPSCALER_API __declspec(dllimport)
#    else
#        define KGGML_UPSCALER_API
#    endif
#else
#    define KGGML_UPSCALER_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------------------------------------ */
/* Versions & errors                                                                                       */
/* ------------------------------------------------------------------------------------------------------ */

/** Kggml upscaler module version (KGGML_VERSION, from VERSION_NAME in gradle.properties). Static string. */
KGGML_UPSCALER_API const char * kggml_upscaler_version(void);

/** Upstream stable-diffusion.cpp `git describe` of the pin, e.g. "master-612-d7ecbe1-2-g3b4d26f". Static string. */
KGGML_UPSCALER_API const char * kggml_upscaler_upstream_version(void);

/** Full 40-char upstream stable-diffusion.cpp commit SHA (see NOTICE). Static string. */
KGGML_UPSCALER_API const char * kggml_upscaler_upstream_commit(void);

/**
 * Message describing the most recent failing kggml_upscaler_* call on the calling thread ("" after a success). When
 * stable-diffusion.cpp logged an error during the failing call, its first error line is appended. Valid until the
 * next kggml_upscaler_* call on the same thread.
 */
KGGML_UPSCALER_API const char * kggml_upscaler_last_error(void);

/** Clears the calling thread's upscaler last error. */
KGGML_UPSCALER_API void kggml_upscaler_clear_last_error(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Upscaler (ESRGAN weights + backend)                                                                      */
/* ------------------------------------------------------------------------------------------------------ */

typedef struct kggml_upscaler kggml_upscaler;

/** Largest output width / height in pixels (input size times the model's scale). */
#define KGGML_UPSCALER_MAX_DIMENSION     16384
/** tile_size bounds (input pixels per tile edge); KGGML_UPSCALER_NO_TILING runs the whole image as one graph. */
#define KGGML_UPSCALER_NO_TILING         0
#define KGGML_UPSCALER_MIN_TILE_SIZE     16
#define KGGML_UPSCALER_MAX_TILE_SIZE     2048
#define KGGML_UPSCALER_DEFAULT_TILE_SIZE 128

typedef struct kggml_upscaler_params {
    /** Required: an ESRGAN / Real-ESRGAN model (UTF-8 path; .pth, .safetensors or .gguf). */
    const char * model_path;
    /**
     * kggml_backend_kind (BackendConfig.backend). KGGML_BACKEND_CPU pins the upscaler to the ggml CPU device, so no
     * GPU backend is ever created. KGGML_BACKEND_METAL / KGGML_BACKEND_VULKAN / KGGML_BACKEND_OPENCL run on the
     * `gpu_device`-th GPU device of that kind. KGGML_BACKEND_COREML returns KGGML_STATUS_BACKEND_UNAVAILABLE.
     * Default: KGGML_BACKEND_CPU.
     */
    int32_t backend;
    int32_t gpu_device; /* index among the GPU devices of the requested kind, default 0              */
    int32_t n_threads;  /* CPU threads (BackendConfig.cpuThreads), <= 0 = performance cores, default 0 */
    /** KGGML_UPSCALER_NO_TILING (0) or KGGML_UPSCALER_MIN_TILE_SIZE..MAX_TILE_SIZE; default 128. */
    int32_t tile_size;
    /**
     * 1 = keep the weights in host memory and stream them to the GPU per graph (BackendConfig.gpuLayers = 0 with a
     * GPU backend); ignored for CPU. Default 0.
     */
    int32_t offload_params_to_cpu;
} kggml_upscaler_params;

/** Fills `params` with defaults (no model, CPU, performance-core threads, 128-pixel tiles). */
KGGML_UPSCALER_API kggml_status kggml_upscaler_default_params(kggml_upscaler_params * params);

/**
 * Loads an ESRGAN model and creates an upscaler (new_upscaler_ctx). Returns KGGML_STATUS_INVALID_ARGUMENT for NULL /
 * empty arguments or out-of-range values; KGGML_STATUS_MODEL_LOAD_FAILED when the file is missing, empty, not a
 * supported format or not an ESRGAN model; KGGML_STATUS_BACKEND_UNAVAILABLE when the requested backend is not
 * compiled into the runtime / not present on this device / has too little memory (Metal), or refused a weight buffer;
 * KGGML_STATUS_OUT_OF_MEMORY when the CPU refused one. Nothing is left allocated on failure. Holds one
 * kggml_runtime_init() reference until kggml_upscaler_free().
 */
KGGML_UPSCALER_API kggml_status kggml_upscaler_create(const kggml_upscaler_params * params,
                                                      kggml_upscaler ** out_upscaler);

/** Frees an upscaler and its weights. NULL is a no-op. Must not race a running kggml_upscaler_upscale(). */
KGGML_UPSCALER_API void kggml_upscaler_free(kggml_upscaler * upscaler);

typedef struct kggml_upscaler_info {
    int32_t backend;   /* effective kggml_backend_kind                                         */
    int32_t uses_gpu;  /* 1 if a GPU device was handed to stable-diffusion.cpp                 */
    int32_t n_threads; /* resolved CPU thread count                                            */
    int32_t scale;     /* the model's factor (1, 2 or 4): output = input x scale               */
    int32_t tile_size; /* the tile edge in input pixels (KGGML_UPSCALER_NO_TILING: one graph) */
} kggml_upscaler_info;

KGGML_UPSCALER_API kggml_status kggml_upscaler_get_info(const kggml_upscaler * upscaler,
                                                        kggml_upscaler_info * out_info);

/* ------------------------------------------------------------------------------------------------------ */
/* Abort                                                                                                   */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Latches an abort request on `upscaler` (lock-free; any thread, any time while the upscaler is alive; NULL is a
 * no-op). A running kggml_upscaler_upscale() stops at its next tile boundary and returns KGGML_STATUS_CANCELLED; a
 * later upscale() returns KGGML_STATUS_CANCELLED immediately until kggml_upscaler_clear_abort() is called.
 */
KGGML_UPSCALER_API void kggml_upscaler_request_abort(kggml_upscaler * upscaler);

/** Clears a latched abort request. Call it before starting a new upscale. */
KGGML_UPSCALER_API void kggml_upscaler_clear_abort(kggml_upscaler * upscaler);

/** 1 if an abort is currently requested, otherwise 0 (0 for NULL). */
KGGML_UPSCALER_API int32_t kggml_upscaler_abort_requested(const kggml_upscaler * upscaler);

/* ------------------------------------------------------------------------------------------------------ */
/* Upscaling                                                                                               */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * A borrowed, read-only 8-bit image (row-major, no row padding, width * height * channels bytes). The caller keeps
 * the memory alive and unchanged for the whole kggml_upscaler_upscale() call; nothing is copied by the wrapper.
 */
typedef struct kggml_upscaler_image_view {
    const uint8_t * data;
    uint32_t width;
    uint32_t height;
    uint32_t channels;
} kggml_upscaler_image_view;

/** An image allocated by this library; release it with kggml_upscaler_image_free(). */
typedef struct kggml_upscaler_image {
    uint8_t * data; /* width * height * channels bytes, row-major RGB8 */
    uint32_t width;
    uint32_t height;
    uint32_t channels; /* always 3 */
} kggml_upscaler_image;

/**
 * Progress callback, invoked on the thread that called kggml_upscaler_upscale() for a tiled upscale only (an image
 * larger than one tile): `tile` = 0 when the first tile starts, then 1..`total_tiles` after each completed tile.
 * `seconds_per_tile` is upstream's timing estimate. Must not throw (a throwing callback is treated as an abort).
 */
typedef void (*kggml_upscaler_progress_callback)(int32_t tile, int32_t total_tiles, float seconds_per_tile,
                                                 void * user_data);

/** Abort callback, polled at every tile boundary: return non-zero to stop the upscale (KGGML_STATUS_CANCELLED). */
typedef int32_t (*kggml_upscaler_abort_callback)(void * user_data);

/**
 * Upscales `input` (RGB8, 3 channels) by the model's scale (kggml_upscaler_info.scale) into `out_image` (RGB8,
 * width * scale x height * scale), which the caller releases with kggml_upscaler_image_free(). Returns
 * KGGML_STATUS_INVALID_ARGUMENT for NULL arguments, an empty image, channels != 3 or an output larger than
 * KGGML_UPSCALER_MAX_DIMENSION, KGGML_STATUS_CANCELLED when aborted (kggml_upscaler_request_abort() or `abort_cb`)
 * at a tile boundary, KGGML_STATUS_OUT_OF_MEMORY / KGGML_STATUS_BACKEND_UNAVAILABLE when a compute buffer cannot be
 * allocated (the upscaler is then retired: every later call fails with KGGML_STATUS_NATIVE_FAILURE), and
 * KGGML_STATUS_NATIVE_FAILURE when stable-diffusion.cpp fails. `out_image` is zeroed on failure. The upscaler stays
 * usable after an abort.
 */
KGGML_UPSCALER_API kggml_status kggml_upscaler_upscale(kggml_upscaler * upscaler,
                                                       const kggml_upscaler_image_view * input,
                                                       kggml_upscaler_progress_callback progress_cb,
                                                       kggml_upscaler_abort_callback abort_cb, void * user_data,
                                                       kggml_upscaler_image * out_image);

/** Releases the pixels of an image returned by kggml_upscaler_upscale() and zeroes it. NULL is a no-op. */
KGGML_UPSCALER_API void kggml_upscaler_image_free(kggml_upscaler_image * image);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_UPSCALER_H */
