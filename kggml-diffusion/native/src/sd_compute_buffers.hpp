// sd_compute_buffers.hpp - INTERNAL: releasing the compute buffers of a generation that was left by an exception.
//
// stable-diffusion.cpp frees the compute buffers of its diffusion model, ControlNet and VAE only where sample() and the
// VAE's encode() / decode() return, so an abort (AbortSignal, thrown from the progress hook) or any other exception
// would keep them (hundreds of MB and more) until the next completed generation. Defined at the end of the patched copy
// of stable-diffusion.cpp (cmake/kggml-sd-patch.cmake), where StableDiffusionGGML is visible. Not exported.
#pragma once

#include "stable-diffusion.h"

/// Frees every compute buffer `sd_ctx`'s models hold (none is fine); the next generation allocates them again, as after
/// a completed one. Nothing of the context may be running. `sd_ctx` may be NULL.
void kggml_sd_free_compute_buffers(sd_ctx_t * sd_ctx) noexcept;
