// sd_batch.hpp - INTERNAL: the images of a batch as stable-diffusion.cpp works on them (#422).
//
// generate_image() samples batch_count latents, decodes them all and only then returns the images, reporting progress
// without saying which image it belongs to. cmake/kggml-sd-patch.cmake therefore makes the patched copy of
// src/stable-diffusion.cpp call these functions: kggml_sd_image_begin() at the top of the sampling and of the decoding
// loop, and, when the generation has an image callback, kggml_sd_image_ready() after each decode instead of collecting
// the decoded images until the end.
// All of them act on the generation running on the CALLING thread. Implemented in kggml_diffusion.cpp. Not exported: the
// library's sources are compiled with hidden visibility.
#pragma once

#include "stable-diffusion.h"

/// Image `index` of the batch is being sampled / decoded from now on.
void kggml_sd_image_begin(int index) noexcept;

/// Whether the generation takes its images through kggml_sd_image_ready() (kggml_diffusion_generate_params.image_cb).
bool kggml_sd_wants_images() noexcept;

/// Hands decoded image `index` to the generation's image callback. Takes ownership of `image.data` (malloc'd). Throws
/// to stop the generation (an abort request, or an image that is not RGB8).
void kggml_sd_image_ready(int index, sd_image_t image);
