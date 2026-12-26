// sd_test_model.hpp - INTERNAL, KGGML_DIFFUSION_TEST_HOOKS builds only: a stable-diffusion.cpp context without a model
// file, for tests that need StableDiffusionGGML's real code paths (LoRA merging, sampling, a tiled VAE decode) but no
// real weights. Defined by sd_test_model.inl, which cmake/kggml-sd-patch.cmake appends to the patched copy of
// stable-diffusion.cpp, where StableDiffusionGGML is visible. Not exported.
#pragma once

#include "stable-diffusion.h"

#include <cstdint>
#include <string>
#include <vector>

/// A CPU context in MERGE mode (LORA_APPLY_IMMEDIATELY) with one weight of ggml type `weight_type`,
/// "model.diffusion_model.kggml.test.linear.weight" (ne = [256, 8]), a fake diffusion model that only records whether it
/// holds a compute buffer, and stable-diffusion.cpp's TAESD decoder with zero weights as its VAE. Freed with
/// free_sd_ctx().
sd_ctx_t * kggml_sd_test_model_create(int32_t weight_type);

/// Completes `sd_ctx` for generate_image() (txt2img): a text encoder returning a constant, SD 1.x's noise schedule and a
/// VAE whose decode enlarges the first three latent channels 8 times, so the image depends on the seed.
void kggml_sd_test_model_make_image_model(sd_ctx_t * sd_ctx);

/// kggml_diffusion_test_make_dit_model() (#423).
void kggml_sd_test_model_make_dit(sd_ctx_t * sd_ctx);

/// kggml_diffusion_test_t_to_sigma() (#567).
float kggml_sd_test_model_t_to_sigma(const sd_ctx_t * sd_ctx, float t);

/// kggml_diffusion_test_schedule() (#569).
std::vector<float> kggml_sd_test_model_schedule(const sd_ctx_t * sd_ctx, int32_t scheduler, int32_t steps);

/// kggml_diffusion_test_model_computes() (#423).
int32_t kggml_sd_test_model_computes(const sd_ctx_t * sd_ctx);

/// kggml_diffusion_test_write_control_net() (#419).
void kggml_sd_test_write_control_net(const char * path, int32_t variant);

/// kggml_diffusion_test_load_control_net() (#419): the ControlNet loading of StableDiffusionGGML::init().
void kggml_sd_test_model_load_control_net(sd_ctx_t * sd_ctx, const char * path, int32_t model);

/// Makes every graph compute of the diffusion backend fail (GGML_STATUS_ABORTED) or work again.
void kggml_sd_test_model_fail_computes(sd_ctx_t * sd_ctx, bool fail_all);

/// The weight's 2048 values, dequantized.
std::vector<float> kggml_sd_test_model_weight(const sd_ctx_t * sd_ctx);

/// StableDiffusionGGML::apply_loras(), as generate_image() calls it; with `fail_compute` every graph compute of the
/// diffusion backend fails meanwhile (GGML_STATUS_ABORTED).
void kggml_sd_test_model_apply_loras(sd_ctx_t * sd_ctx, const sd_lora_t * loras, uint32_t lora_count,
                                     bool fail_compute);

/// Runs StableDiffusionGGML::sample() for 3 steps (KGGML_DIFFUSION_PHASE_DENOISING) or a tiled decode_first_stage()
/// (KGGML_DIFFUSION_PHASE_VAE_DECODE).
void kggml_sd_test_model_run(sd_ctx_t * sd_ctx, int32_t phase);

/// kggml_diffusion_test_module_device() (#549); throws std::runtime_error when stable-diffusion.cpp rejects `spec`.
std::string kggml_sd_test_module_device(const char * spec, int32_t module);

/// How many of the fake diffusion model and the VAE hold a compute buffer.
int32_t kggml_sd_test_model_held_compute_buffers(const sd_ctx_t * sd_ctx);
