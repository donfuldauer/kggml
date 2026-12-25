// sd_control.inl - INTERNAL: see sd_control.hpp. Included at the end of the patched copy of stable-diffusion.cpp's
// src/control.hpp by cmake/kggml-sd-patch.cmake (#419). Not compiled on its own.

#include "json.hpp"

#include <memory>
#include <string>

/// Whether the UNet of `version` adds a ControlNet's output: the full SD 1.x / 2.x / SDXL ones. The distilled UNets have
/// fewer blocks than a ControlNet, and every other model ignores it.
inline bool kggml_sd_takes_control_net(SDVersion version) {
    switch (version) {
        case VERSION_SD1:
        case VERSION_SD1_INPAINT:
        case VERSION_SD1_PIX2PIX:
        case VERSION_SD2:
        case VERSION_SD2_INPAINT:
        case VERSION_SDXL:
        case VERSION_SDXL_INPAINT:
        case VERSION_SDXL_PIX2PIX: return true;
        default: return false;
    }
}

/// The ControlNet of the file at `path` for a model of `version`, its weights not loaded yet. Built from the file's own
/// tensor map, so it has the file's kind of projections and keeps the types of its linear weights.
inline std::shared_ptr<ControlNet> kggml_sd_create_control_net(ggml_backend_t backend, ggml_backend_t params_backend,
                                                               const std::string & path, SDVersion version) {
    using kggml::diffusion::ControlNetMismatch;
    if (!kggml_sd_takes_control_net(version)) {
        throw ControlNetMismatch("ControlNet '" + path +
                                 "' cannot be used: only Stable Diffusion 1.x, 2.x and SDXL models with a full UNet "
                                 "take a ControlNet, and this model is not one");
    }
    ModelLoader loader;
    try {
        if (!loader.init_from_file_and_convert_name(path)) {
            throw ControlNetMismatch("cannot read ControlNet '" + path + "'");
        }
    } catch (const nlohmann::json::exception & e) {
        throw ControlNetMismatch("cannot parse ControlNet '" + path + "': " + e.what());
    }
    const String2TensorStorage & tensors = loader.get_tensor_storage_map();
    for (const auto & entry : tensors) {
        if (entry.first.find("controlnet_cond_embedding.") != std::string::npos) {
            throw ControlNetMismatch("ControlNet '" + path +
                                     "' is in the diffusers layout, which stable-diffusion.cpp cannot read; use the "
                                     "original (ldm / ComfyUI) layout, e.g. control_v11p_sd15_canny");
        }
    }
    return std::make_shared<ControlNet>(backend, params_backend, tensors, version);
}

/// Loads the weights of `control_net` from `path`.
inline void kggml_sd_load_control_net(ControlNet & control_net, const std::string & path, int n_threads) {
    if (!control_net.load_from_file(path, n_threads)) {
        throw kggml::diffusion::ControlNetMismatch(
            "ControlNet '" + path +
            "' does not fit this model (a Stable Diffusion 1.x model needs an SD 1.x ControlNet, 2.x an SD 2.x one, "
            "SDXL an SDXL one)");
    }
}
