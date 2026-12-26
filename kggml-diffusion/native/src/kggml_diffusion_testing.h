/*
 * kggml_diffusion_testing.h - INTERNAL fault-injection and introspection hooks for the kggml_diffusion test suite.
 *
 * Only compiled in when KGGML_DIFFUSION_TEST_HOOKS is ON (implied by KGGML_DIFFUSION_BUILD_TESTS). Release and
 * packaging builds never export these symbols. Not part of the public include/ directory.
 */
#ifndef KGGML_DIFFUSION_TESTING_H
#define KGGML_DIFFUSION_TESTING_H

#include "kggml_diffusion.h"

#include "ggml.h" /* ggml_log_callback */

#ifdef __cplusplus
extern "C" {
#endif

typedef enum kggml_diffusion_test_fault {
    KGGML_DIFFUSION_TEST_FAULT_NONE = 0,
    KGGML_DIFFUSION_TEST_FAULT_BAD_ALLOC = 1,     /* std::bad_alloc     -> OUT_OF_MEMORY  */
    KGGML_DIFFUSION_TEST_FAULT_RUNTIME_ERROR = 2, /* std::runtime_error -> NATIVE_FAILURE */
    KGGML_DIFFUSION_TEST_FAULT_LOGIC_ERROR = 3,   /* std::out_of_range  -> NATIVE_FAILURE */
    KGGML_DIFFUSION_TEST_FAULT_NON_STD = 4,       /* throw 42           -> UNKNOWN        */
    /* Emits ggml-metal's "tensor '...' buffer is nil" ERROR line through ggml's process-wide logger (no throw), as
     * ggml_metal_buffer_get_id() does when a graph reads an unallocated tensor (#239). Only meaningful as the
     * `fault` of kggml_diffusion_test_simulate_generate(): the generation then fails with NATIVE_FAILURE. */
    KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER = 5,
    /* The nil-buffer line, then std::runtime_error (a graph that ran on nil buffers and then failed, #238). */
    KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER_THEN_THROW = 6,
    /* ggml_log_set(NULL, NULL) (ggml's stderr default), as another engine's backend creation does (no throw). */
    KGGML_DIFFUSION_TEST_FAULT_REPLACE_GGML_LOGGER = 7,
    /* A tensor buffer a GPU (8) / the CPU (9) refused, as src/tensor_alloc.cpp throws it (#276): a generation then
     * fails with BACKEND_UNAVAILABLE (8) / OUT_OF_MEMORY (9) and retires the context. */
    KGGML_DIFFUSION_TEST_FAULT_GPU_ALLOC_FAILURE = 8,
    KGGML_DIFFUSION_TEST_FAULT_CPU_ALLOC_FAILURE = 9
} kggml_diffusion_test_fault;

/** Arms a one-shot fault: the next guarded kggml_diffusion_* call on this thread throws it inside its guard. */
KGGML_DIFFUSION_API void kggml_diffusion_test_inject_fault(int32_t fault);

/**
 * Creates a context WITHOUT a model (no stable-diffusion.cpp sd_ctx, no runtime reference) so the abort flag and
 * kggml_diffusion_test_simulate_generate() can be exercised without weights. Free with
 * kggml_diffusion_context_free(). kggml_diffusion_generate() on it returns KGGML_STATUS_INVALID_ARGUMENT.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_context_create_stub(kggml_diffusion_context ** out_context);

/**
 * Runs the exact generation machinery of kggml_diffusion_generate() (argument checks, latched-abort check, the
 * per-thread progress / abort dispatch, the AbortSignal unwind and the guard) with stable-diffusion.cpp's sampler
 * replaced by a loop that reports steps 0..`steps` through upstream's own pretty_progress() -- i.e. through the
 * process-wide sd_set_progress_callback() hook exactly as a real sampler does. On success `*out_image` receives a
 * deterministic `width` x `height` RGB8 gradient (pixel (x, y) = {x & 255, y & 255, (x + y) & 255}).
 *
 * `fault_at_step` >= 0 with `fault` != NONE throws that fault from inside the progress dispatch when that step is
 * reported (it unwinds through upstream frames like an abort would). `ctx` may be a stub or a real context.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_simulate_generate(
    kggml_diffusion_context * context, int32_t steps, int32_t width, int32_t height,
    kggml_diffusion_progress_callback progress_cb, kggml_diffusion_abort_callback abort_cb, void * user_data,
    int32_t fault_at_step, int32_t fault, kggml_diffusion_image * out_image);

/**
 * kggml_diffusion_test_simulate_generate() with the VAE phases of a tiled image-to-image run (#291): reports tiles
 * 0..`encode_tiles` inside a KGGML_DIFFUSION_PHASE_VAE_ENCODE scope (the one cmake/kggml-sd-patch.cmake opens in
 * encode_to_vae_latents()), then steps 0..`steps`, then tiles 0..`decode_tiles` inside a VAE_DECODE scope, all through
 * upstream's pretty_progress(). 0 tiles = no such phase. `fault_at_step` matches the step value of any phase.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_simulate_generate_phases(
    kggml_diffusion_context * context, int32_t encode_tiles, int32_t steps, int32_t decode_tiles, int32_t width,
    int32_t height, kggml_diffusion_progress_callback progress_cb, kggml_diffusion_abort_callback abort_cb,
    void * user_data, int32_t fault_at_step, int32_t fault, kggml_diffusion_image * out_image);

/**
 * kggml_diffusion_test_simulate_generate_phases() driven by a full request (#410): reads `params->sample_steps`, width,
 * height and the live-preview fields (validated like kggml_diffusion_generate() does, including PREVIEW_TAE on a
 * context without TAESD). Before reporting each denoising step it asks the per-thread preview hooks of src/sd_preview.hpp
 * exactly as the patched sampler does (noisy input first, then the denoised estimate) and hands a latent-resolution
 * (width / 8 x height / 8) frame with pixel (x, y) = {step & 255, x & 255, y & 255} to upstream's preview path; the
 * dispatcher scales it up to width x height. `params->preview_cb` receives `user_data`.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_simulate_generate_params(
    kggml_diffusion_context * context, const kggml_diffusion_generate_params * params, int32_t encode_tiles,
    int32_t decode_tiles, kggml_diffusion_progress_callback progress_cb, kggml_diffusion_abort_callback abort_cb,
    void * user_data, kggml_diffusion_image * out_image);

/**
 * Makes a STUB context (no model) accept init images as a context created with vae_decode_only = 0 does
 * (`vae_encoder` != 0), or reject them again (0, the default), and report it in kggml_diffusion_context_info (#291).
 * Returns KGGML_STATUS_INVALID_ARGUMENT for a context with a model.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_set_vae_encoder(kggml_diffusion_context * context,
                                                                      int32_t vae_encoder);

/**
 * Emits `text` through stable-diffusion.cpp's own logger (log_printf) at `level` (sd_log_level_t) on this thread,
 * so the test can observe the wrapper's log routing (ERROR lines are captured for last_error).
 */
KGGML_DIFFUSION_API void kggml_diffusion_test_emit_sd_log(int32_t level, const char * text);

/** The first stable-diffusion.cpp ERROR line captured on this thread since the last guarded kggml_diffusion_* call ("" if none). */
KGGML_DIFFUSION_API const char * kggml_diffusion_test_captured_sd_error(void);

/**
 * The load-time GPU memory budget check of kggml_diffusion_context_create() (#239), on given numbers: returns 1 and
 * writes the reason into `buffer` (NUL-terminated, truncated to `capacity`) when `weight_bytes` plus the compute
 * reserve does not fit in `free_bytes`; returns 0 (and writes "") when it fits or `total_bytes` is 0 (unknown).
 */
KGGML_DIFFUSION_API int32_t kggml_diffusion_test_gpu_budget_shortfall(uint64_t weight_bytes, uint64_t free_bytes,
                                                                      uint64_t total_bytes, char * buffer,
                                                                      size_t capacity);

/**
 * Makes `context` watch ggml's log for its whole generation as a Metal context does (#239): a generation during which
 * the nil-buffer log tap was out of ggml's logger then fails with NATIVE_FAILURE (without retiring the context).
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_set_watch_gpu_log(kggml_diffusion_context * context,
                                                                        int32_t watch);

/**
 * Sets the spatial multiple a STUB context (no model) reports in kggml_diffusion_context_info and checks
 * kggml_diffusion_generate() sizes against (#304; 8 by default). Returns KGGML_STATUS_INVALID_ARGUMENT for a context
 * with a model.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_set_stub_spatial_multiple(kggml_diffusion_context * context,
                                                                                int32_t multiple);

/**
 * Opens (`open` != 0) or closes the logger swap window kggml_diffusion_context_create() puts around new_sd_ctx(),
 * replacing ggml's logger with ggml's default while it is open (as new_sd_ctx() does) and restoring it on close, so a
 * test can start or end a generation at any point of a context creation (#239). Opening an open window is a no-op.
 */
KGGML_DIFFUSION_API void kggml_diffusion_test_logger_swap_window(int32_t open);

/** The logger the nil-buffer log tap forwards every ggml log line to (NULL: stderr). Either out-pointer may be NULL. */
KGGML_DIFFUSION_API void kggml_diffusion_test_get_ggml_log_tap_target(ggml_log_callback * callback, void ** user_data);

/** Sets the logger the tap forwards to, e.g. to put back the target a test logger replaced before it is destroyed. */
KGGML_DIFFUSION_API void kggml_diffusion_test_set_ggml_log_tap_target(ggml_log_callback callback, void * user_data);

/**
 * Makes the next kggml_diffusion_context_create() on this thread that reaches new_sd_ctx() replace ggml's logger (as
 * new_sd_ctx() does) and then throw std::runtime_error from where new_sd_ctx() would run (-> MODEL_LOAD_FAILED).
 */
KGGML_DIFFUSION_API void kggml_diffusion_test_throw_in_next_sd_ctx(void);

/** Kinds of exception kggml_diffusion_test_throw_in_next_sd_ctx_as() throws. */
#define KGGML_DIFFUSION_TEST_SD_CTX_THROW_RUNTIME_ERROR      1 /* std::runtime_error                                */
#define KGGML_DIFFUSION_TEST_SD_CTX_THROW_JSON_PARSE_ERROR   2 /* nlohmann::json::parse_error (a malformed header) */
#define KGGML_DIFFUSION_TEST_SD_CTX_THROW_SYSTEM_ERROR       3 /* std::system_error, as ggml-vulkan's vk::SystemError   */
#define KGGML_DIFFUSION_TEST_SD_CTX_THROW_VOCABULARY_MISSING 4 /* the T5 vocabulary is not registered (#450)          */

/**
 * Like kggml_diffusion_test_throw_in_next_sd_ctx(), throwing a `kind` (KGGML_DIFFUSION_TEST_SD_CTX_THROW_*; 0
 * disarms) and classifying it as if the context ran on `gpu_backend` (a kggml_backend_kind; KGGML_BACKEND_CPU: as
 * resolved), so a GPU-side load failure (#318) can be tested on a host without that GPU.
 */
KGGML_DIFFUSION_API void kggml_diffusion_test_throw_in_next_sd_ctx_as(int32_t kind, int32_t gpu_backend);

/**
 * Makes the next `n` stable-diffusion.cpp tensor-buffer allocations (with tensors to allocate) fail as if ggml could
 * not allocate them (#276), process-wide; 0 disarms. A context create then fails with OUT_OF_MEMORY on the CPU
 * (BACKEND_UNAVAILABLE on a GPU) instead of aborting.
 */
KGGML_DIFFUSION_API void kggml_diffusion_test_fail_tensor_allocs(int32_t n);

/**
 * Makes the next kggml_diffusion_context_create() on this thread that reaches new_sd_ctx() fail as if a GPU backend
 * had failed a weight upload (#317) -> BACKEND_UNAVAILABLE (the engine may fall back to the CPU).
 */
KGGML_DIFFUSION_API void kggml_diffusion_test_upload_error_in_next_sd_ctx(void);

/** Number of kggml_diffusion contexts currently alive in this process. */
KGGML_DIFFUSION_API int64_t kggml_diffusion_test_live_objects(void);

/**
 * Resolves the stable-diffusion.cpp backend spec kggml_diffusion_context_create() would pass for `params` into
 * `buffer` (NUL-terminated, e.g. "CPU" or "Vulkan0"), without loading anything. `out_uses_gpu` (optional) = 1 for
 * a GPU device. Requires nothing but the runtime (it takes and releases a runtime reference itself).
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_resolve_backend(const kggml_diffusion_context_params * params,
                                                                      char * buffer, size_t capacity,
                                                                      int32_t * out_uses_gpu);

/** The backend spec of a GPU context for `params` on the device `device_name`, which need not exist (#549). */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_gpu_backend_spec(const kggml_diffusion_context_params * params,
                                                                       const char * device_name, char * buffer,
                                                                       size_t capacity);

/* Modules of kggml_diffusion_test_module_device(). */
#define KGGML_DIFFUSION_TEST_MODULE_DIFFUSION    0
#define KGGML_DIFFUSION_TEST_MODULE_TEXT_ENCODER 1
#define KGGML_DIFFUSION_TEST_MODULE_VAE          2
#define KGGML_DIFFUSION_TEST_MODULE_CONTROL_NET  3

/**
 * Creates the backends of `spec` with stable-diffusion.cpp's own SDBackendManager and copies the name of the ggml device
 * `module` runs on to `buffer` (#549). A spec stable-diffusion.cpp rejects, or a backend it cannot create, is
 * KGGML_STATUS_NATIVE_FAILURE. The caller holds a runtime reference.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_module_device(const char * spec, int32_t module, char * buffer,
                                                                    size_t capacity);

/** Forgets every registered tokenizer vocabulary (#450), so a test can start without them. */
KGGML_DIFFUSION_API void kggml_diffusion_test_unregister_vocabs(void);

/**
 * Reads the vocabulary of `kind` the way stable-diffusion.cpp's tokenizers do (tokenizers/vocab/vocab.h; for Mistral
 * the merges, with `secondary` = 1 its vocab.json). `*out_size` = its size in bytes. KGGML_STATUS_MODEL_LOAD_FAILED
 * with the add-on message when it is not registered, as a model load would get. KGGML_DIFFUSION_VOCAB_COUNT reads
 * the embedded CLIP merges.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_read_vocab(int32_t kind, int32_t secondary, size_t * out_size);

/*
 * LoRA checks and merges on a fixed fake model (#411), without a diffusion model: two F32 weights,
 * "model.diffusion_model.kggml_test.linear.weight" (ne = [16, 8]) and "model.diffusion_model.kggml_test.square.weight"
 * (ne = [16, 16]), with deterministic values, in a CPU buffer; names are converted as for an unknown model version.
 */
#define KGGML_DIFFUSION_TEST_LORA_LINEAR_FLOATS 128

/**
 * Runs the check kggml_diffusion_generate() runs on a LoRA (kggml_sd_check_lora()) against the fake model:
 * KGGML_STATUS_OK when it fits, KGGML_STATUS_INVALID_ARGUMENT (with the message) when it does not.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_check_lora(const char * lora_path);

/**
 * Merges the LoRA at `lora_path` with `multiplier` into a fresh fake model as the MERGE mode does and copies the merged
 * "linear" weight (KGGML_DIFFUSION_TEST_LORA_LINEAR_FLOATS floats) to `out`; `lora_path` NULL copies the unmerged one.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_merge_lora(const char * lora_path, float multiplier, float * out,
                                                                 size_t n_floats);

/* Values of the weight of kggml_diffusion_test_context_create_merge_model(). */
#define KGGML_DIFFUSION_TEST_MODEL_WEIGHT_FLOATS 2048

/**
 * Creates a CPU context in KGGML_DIFFUSION_LORA_APPLY_MERGE mode around a fake model run by stable-diffusion.cpp's real
 * code: one weight "model.diffusion_model.kggml.test.linear.weight" (ne = [256, 8]) of ggml type `weight_type`, a fake
 * diffusion model and the TAESD decoder with zero weights. Free with kggml_diffusion_context_free().
 */
KGGML_DIFFUSION_API kggml_status
kggml_diffusion_test_context_create_merge_model(int32_t weight_type, kggml_diffusion_context ** out_context);

/**
 * Like kggml_diffusion_test_context_create_merge_model(GGML_TYPE_F32), but complete enough for a real
 * kggml_diffusion_generate() (txt2img, #422): a text encoder returning a constant, SD 1.x's noise schedule and a VAE
 * whose decode enlarges the latent, so the pixels depend on the seed. Sizes are multiples of 64, as for SD 1.x.
 */
KGGML_DIFFUSION_API kggml_status
kggml_diffusion_test_context_create_image_model(kggml_diffusion_context ** out_context);

/* Files kggml_diffusion_test_write_control_net() writes. */
#define KGGML_DIFFUSION_TEST_CONTROL_NET_SD1            0 /* fits an SD 1.x model                                    */
#define KGGML_DIFFUSION_TEST_CONTROL_NET_SD2            1 /* fits an SD 2.x model: other sizes, linear projections   */
#define KGGML_DIFFUSION_TEST_CONTROL_NET_MISSING_TENSOR 2 /* the SD 1.x one without its last block                   */
#define KGGML_DIFFUSION_TEST_CONTROL_NET_DIFFUSERS      3 /* a tensor name of the diffusers layout                   */

/**
 * Writes a tiny ControlNet (#419) with deterministic weights to the GGUF file `path`: stable-diffusion.cpp's own network
 * with 32 (SD 2.x: 64) instead of 320 base channels. Only kggml_diffusion_test_load_control_net() can load it.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_write_control_net(const char * path, int32_t variant);

/* Models kggml_diffusion_test_load_control_net() can pretend the context has. */
#define KGGML_DIFFUSION_TEST_MODEL_SD1      0
#define KGGML_DIFFUSION_TEST_MODEL_SD2      1
#define KGGML_DIFFUSION_TEST_MODEL_SD1_TINY 2 /* a distilled UNet, which takes no ControlNet */
#define KGGML_DIFFUSION_TEST_MODEL_FLUX     3 /* a DiT, which takes no ControlNet            */

/**
 * Loads the ControlNet at `path` into a context of kggml_diffusion_test_context_create_image_model() with the code
 * kggml_diffusion_context_create() runs, for a tiny `model`. The fake diffusion model then adds the ControlNet's first
 * output, scaled by control_strength, to its own.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_load_control_net(kggml_diffusion_context * context,
                                                                       const char * path, int32_t model);

/**
 * Turns a context of kggml_diffusion_test_context_create_image_model() into an SD 3 one (#423): a DiT with a flow
 * schedule and 16 latent channels, for the step caches of DiT models.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_make_dit_model(kggml_diffusion_context * context);

/** The sigma of timestep `t` in the noise schedule of such a context (#567). */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_t_to_sigma(const kggml_diffusion_context * context, float t,
                                                                 float * out_sigma);

/** The `steps` + 1 sigmas (`n_floats`) of stable-diffusion.cpp's `scheduler` (scheduler_t) for such a context (#569). */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_schedule(const kggml_diffusion_context * context,
                                                               int32_t scheduler, int32_t steps, float * out,
                                                               size_t n_floats);

/** How often the fake diffusion model of such a context ran (#423), over its lifetime. */
KGGML_DIFFUSION_API int32_t kggml_diffusion_test_model_computes(const kggml_diffusion_context * context);

/** Makes every graph compute of the context's CPU backend fail (`fail_all` != 0) or work again (0). */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_fail_computes(kggml_diffusion_context * context,
                                                                    int32_t fail_all);

/** Copies that weight, dequantized (KGGML_DIFFUSION_TEST_MODEL_WEIGHT_FLOATS floats), to `out`. */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_merge_model_weight(const kggml_diffusion_context * context,
                                                                         float * out, size_t n_floats);

/**
 * The LoRA part of kggml_diffusion_generate() on such a context: validates and checks `loras`, then applies them inside
 * the generation machinery. `remove_file` (may be NULL) is deleted between the check and the merge; `fail_compute` != 0
 * makes every graph compute of the merge fail.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_generate_with_loras(kggml_diffusion_context * context,
                                                                          const kggml_diffusion_lora * loras,
                                                                          uint32_t lora_count, const char * remove_file,
                                                                          int32_t fail_compute);

/**
 * The seed the calling thread's last kggml_diffusion_generate() passed to stable-diffusion.cpp (set before the
 * generation starts, so also for one that is then cancelled); -1 before the first.
 */
KGGML_DIFFUSION_API int64_t kggml_diffusion_test_last_seed(void);

/**
 * Runs stable-diffusion.cpp's sampler (KGGML_DIFFUSION_PHASE_DENOISING, 3 steps) or a tiled VAE decode
 * (KGGML_DIFFUSION_PHASE_VAE_DECODE) of such a context inside the generation machinery; `abort_cb` as for
 * kggml_diffusion_generate(). `*out_held_buffers` = how many compute buffers the models hold afterwards.
 */
KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_run_model_phase(kggml_diffusion_context * context, int32_t phase,
                                                                      kggml_diffusion_abort_callback abort_cb,
                                                                      void * user_data, int32_t * out_held_buffers);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_DIFFUSION_TESTING_H */
