// sd_cache.hpp - INTERNAL: step caching (#423) as the wrapper sees it.
//
// stable-diffusion.cpp only logs a warning and samples without a cache when a mode does not support the model, and only
// logs how many steps a cache replaced. cmake/kggml-sd-patch.cmake therefore appends kggml_sd_cache_modes() to the
// patched copy of src/stable-diffusion.cpp, where sd_ctx_t is visible, and makes the sampler call
// kggml_sd_steps_cached() after each image. Not exported: the library's sources are compiled with hidden visibility.
#pragma once

#include "stable-diffusion.h"

#include <cstdint>

/// The cache modes `sd_ctx`'s model supports, as a bit mask of (1 << sd_cache_mode_t); 0 for NULL, an empty context or a
/// model that is neither a UNet nor a DiT.
int32_t kggml_sd_cache_modes(const sd_ctx_t * sd_ctx) noexcept;

/// An image of the generation running on the calling thread was sampled with `steps` model evaluations replaced by the
/// cache. Implemented in kggml_diffusion.cpp.
void kggml_sd_steps_cached(int steps) noexcept;
