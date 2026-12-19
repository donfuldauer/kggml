// sd_preview.hpp - INTERNAL: per-thread routing of stable-diffusion.cpp's live previews (#410).
//
// stable-diffusion.cpp's preview hook (sd_set_preview_callback()) is process-wide like its progress hook: one callback,
// mode, interval and denoised / noisy choice for every generation of the process. cmake/kggml-sd-patch.cmake therefore
// makes the patched copy of src/stable-diffusion.cpp ask these functions instead of upstream's globals:
//   - StableDiffusionGGML::prepare_sample_preview_context() takes kggml_sd_preview_callback() / kggml_sd_preview_mode(),
//     which describe the generation running on the CALLING thread (no callback outside kggml_diffusion_generate());
//   - every `sd_should_preview_denoised()` / `sd_should_preview_noisy()` test becomes kggml_sd_preview_due(step, noisy),
//     which also applies the generation's interval, so a preview that is not wanted is never computed;
//   - preview_image() opens a kggml_sd_preview_scope, so progress points reported by a preview's own (tiled) VAE decode
//     are not reported as denoising progress (abort requests are still honoured there).
// Implemented in kggml_diffusion.cpp. Not exported: the library's sources are compiled with hidden visibility.
#pragma once

#include "stable-diffusion.h"

/// The preview callback of the generation running on the calling thread, or NULL (no previews / no generation).
sd_preview_cb_t kggml_sd_preview_callback() noexcept;

/// The preview mode of the generation running on the calling thread (PREVIEW_NONE without one).
preview_t kggml_sd_preview_mode() noexcept;

/// Whether the sampler should compute a preview of `step` (upstream's denoise-callback step: 1-based, negative for the
/// first evaluation of a second-order step) for the calling thread's generation. `noisy` selects the noisy input
/// (true) or the denoised estimate (false). At most one preview per step.
bool kggml_sd_preview_due(int step, bool noisy) noexcept;

/// Marks the calling thread as computing a preview for the lifetime of the scope (scopes nest).
class kggml_sd_preview_scope {
public:
    kggml_sd_preview_scope() noexcept;
    ~kggml_sd_preview_scope();
    kggml_sd_preview_scope(const kggml_sd_preview_scope &) = delete;
    kggml_sd_preview_scope & operator=(const kggml_sd_preview_scope &) = delete;
    kggml_sd_preview_scope(kggml_sd_preview_scope &&) = delete;
    kggml_sd_preview_scope & operator=(kggml_sd_preview_scope &&) = delete;

private:
    bool saved_;
};
