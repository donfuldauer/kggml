// sd_spatial.hpp - INTERNAL: the size multiple stable-diffusion.cpp needs for a generation request (#304).
//
// stable-diffusion.cpp rounds a requested width / height up to a multiple of the VAE scale factor times the diffusion
// model's down factor (align_image_size(): 64 for SD 1.x / 2.x / XL, 8 or 16 for Flux, SD3 and other DiT models) and
// returns the larger image. sd_ctx_t is opaque in stable-diffusion.h, so cmake/kggml-sd-patch.cmake appends the
// definition below to the patched copy of src/stable-diffusion.cpp. Not exported: the library's sources are compiled
// with hidden visibility, and only the kggml_diffusion_* C ABI and SD_API are exported.
#pragma once

#include "stable-diffusion.h"

/// The multiple a generation's width and height must have for `sd_ctx`'s model; 0 for NULL or an empty context.
int kggml_sd_spatial_multiple(const sd_ctx_t * sd_ctx);
