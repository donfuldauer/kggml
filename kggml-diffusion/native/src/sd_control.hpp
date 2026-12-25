// sd_control.hpp - INTERNAL: loading a ControlNet that fits the model, for the patched copies of stable-diffusion.cpp's
// src/control.hpp and src/stable-diffusion.cpp (#419).
//
// stable-diffusion.cpp builds the ControlNet from the MODEL's tensor map: it always expects 1x1 convolution projections
// (SD 2.x / SDXL ControlNets have linear ones, so none of them load) and widens every linear weight to F32. It accepts a
// ControlNet for any model, although only the full SD 1.x / 2.x / SDXL UNets read its output, and drops the control image
// from a step whose ControlNet compute failed. cmake/kggml-sd-patch.cmake therefore makes init() call
// kggml_sd_create_control_net() / kggml_sd_load_control_net() (src/sd_control.inl, included at the end of the patched
// control.hpp), and a failed compute throw.
#pragma once

#include <stdexcept>

namespace kggml::diffusion {

/// A ControlNet file that cannot be used with the model: unreadable, another layout, for another architecture, or a
/// model without ControlNet support. Maps to KGGML_STATUS_MODEL_LOAD_FAILED.
class ControlNetMismatch : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Base channel count of a ControlNet: that of the SD 1.x / 2.x / SDXL UNets.
inline constexpr int kControlNetChannels = 320;

} // namespace kggml::diffusion

#if defined(KGGML_DIFFUSION_TEST_HOOKS)
/// Base channel count of the ControlNets this thread creates: the test hooks lower it, so a generated ControlNet is a
/// few MB instead of 700.
inline thread_local int kggml_sd_test_control_channels = kggml::diffusion::kControlNetChannels;

inline int kggml_sd_control_channels() noexcept {
    return kggml_sd_test_control_channels;
}
#else
inline int kggml_sd_control_channels() noexcept {
    return kggml::diffusion::kControlNetChannels;
}
#endif
