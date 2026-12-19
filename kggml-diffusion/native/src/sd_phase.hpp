// sd_phase.hpp - INTERNAL: which part of a generation stable-diffusion.cpp is reporting progress for (#291).
//
// stable-diffusion.cpp reports denoising steps and VAE tiles through the same process-wide progress hook
// (pretty_progress()), with nothing telling them apart. cmake/kggml-sd-patch.cmake therefore opens a
// kggml_sd_phase_scope as the first statement of StableDiffusionGGML::encode_to_vae_latents() (VAE encode) and
// decode_first_stage() (VAE decode) in the patched copy of src/stable-diffusion.cpp; everything outside them is
// denoising. kggml_diffusion_progress_phase() reads the calling thread's phase while a progress callback runs.
//
// The phase is per thread (like the active generation in kggml_diffusion.cpp), so concurrent generations on other
// contexts / threads never see it. Not exported: the library's sources are compiled with hidden visibility.
#pragma once

#include "kggml_diffusion.h"

#include <cstdint>

namespace kggml::diffusion {

/// The calling thread's current generation phase (KGGML_DIFFUSION_PHASE_*). Denoising outside any scope.
inline thread_local int32_t t_sd_phase = KGGML_DIFFUSION_PHASE_DENOISING;

/// Internal phase (never reported): stable-diffusion.cpp is loading / applying a generation's LoRAs (#411,
/// StableDiffusionGGML::apply_loras()). Its model loader reports its progress through the same hook while its worker
/// threads are still running, so the progress dispatch ignores these points: they are not denoising steps, and an
/// abort thrown there would std::terminate on the joinable workers.
inline constexpr int32_t kSdPhaseLoadingLoras = 100;

} // namespace kggml::diffusion

/// Sets the calling thread's phase for its lifetime and restores the previous one when it ends (also while an
/// exception, e.g. an abort, unwinds through it), so scopes nest.
class kggml_sd_phase_scope {
public:
    explicit kggml_sd_phase_scope(int32_t phase) noexcept : saved_(kggml::diffusion::t_sd_phase) {
        kggml::diffusion::t_sd_phase = phase;
    }
    ~kggml_sd_phase_scope() { kggml::diffusion::t_sd_phase = saved_; }
    kggml_sd_phase_scope(const kggml_sd_phase_scope &) = delete;
    kggml_sd_phase_scope & operator=(const kggml_sd_phase_scope &) = delete;
    kggml_sd_phase_scope(kggml_sd_phase_scope &&) = delete;
    kggml_sd_phase_scope & operator=(kggml_sd_phase_scope &&) = delete;

private:
    int32_t saved_;
};
