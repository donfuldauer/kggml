// sd_lora.hpp - INTERNAL: checking a LoRA file against a loaded model before stable-diffusion.cpp applies it (#411).
//
// stable-diffusion.cpp skips a LoRA it cannot read with a warning, silently ignores one whose tensors match no weight
// of the model, and GGML_ASSERTs (aborting the process) when a LoRA delta does not have the shape of the weight it
// patches. cmake/kggml-sd-patch.cmake therefore
//   - makes that assert in a patched copy of src/lora.hpp throw kggml::diffusion::LoraMismatch,
//   - makes that copy cast quantized tensors to F32 with an op every backend has (upstream's ggml_mul_mat() trick aborts
//     the process on the CPU), so LoRAs merge into quantized weights,
//   - makes StableDiffusionGGML::apply_loras_immediately() (MERGE mode) skip LoRAs whose weight did not change, record
//     each merged LoRA as soon as it is merged and fail on a LoRA it cannot load or merge, and
//   - appends the definitions below to the patched copy of src/stable-diffusion.cpp, where LoraModel and
//     StableDiffusionGGML are visible.
// kggml_diffusion_generate() calls kggml_sd_check_lora() for each LoRA before generate_image(), so a LoRA that does
// not fit the model fails with KGGML_STATUS_INVALID_ARGUMENT before any weight is touched. Not exported: the library's
// sources are compiled with hidden visibility.
#pragma once

#include "ggml-backend.h"
#include "stable-diffusion.h"

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>

struct ggml_tensor;

namespace kggml::diffusion {

/// A LoRA that cannot be applied to the model: unreadable, empty, for another architecture, or with a delta whose
/// shape does not match the weight it patches. Maps to KGGML_STATUS_INVALID_ARGUMENT.
class LoraMismatch : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// `version` of kggml_sd_check_lora_tensors() / kggml_sd_merge_lora_tensors() for a model of unknown version.
inline constexpr int kSdVersionUnknown = -1;

} // namespace kggml::diffusion

/// Loads the LoRA at `path` on the CPU (never on the context's GPU) and checks it against `sd_ctx`'s model (see
/// kggml_sd_check_lora_tensors()). Throws kggml::diffusion::LoraMismatch when it does not fit. At `weight` 0 nothing is
/// merged, so whether the backend could merge it is not checked: that pass does not hold for other weights.
void kggml_sd_check_lora(sd_ctx_t * sd_ctx, const char * path, float weight);

/// The LoRAs stable-diffusion.cpp has merged into `sd_ctx`'s weights (path -> weight): its current state in MERGE
/// mode (LORA_APPLY_IMMEDIATELY) without those at weight 0, always empty in RUNTIME mode. A generation whose LoRAs
/// differ un-merges the others by loading their files again.
std::map<std::string, float> kggml_sd_merged_loras(const sd_ctx_t * sd_ctx);

/// Whether a merge into `sd_ctx`'s weights failed after it may have changed some of them: they then hold an unknown part
/// of a LoRA, so the context must not generate again. A LoRA that fails before that leaves the weights, and
/// kggml_sd_merged_loras(), at the LoRAs merged so far.
bool kggml_sd_lora_merge_incomplete(const sd_ctx_t * sd_ctx);

/// The check behind kggml_sd_check_lora(), on any set of model tensors: `model_tensors` maps stable-diffusion.cpp's
/// tensor names to the model's tensors (only their names and shapes are read), `version` is the model's SDVersion
/// (for upstream's name conversion; kSdVersionUnknown: none). Throws kggml::diffusion::LoraMismatch when the file cannot be read as a LoRA, holds
/// no tensors, none of its tensors applies to a model tensor, an up / down pair disagrees on the rank, or a delta's
/// element count differs from its model tensor's. With `merge_backend` (MERGE mode: the backend that merges) also when
/// that backend cannot write a merged weight back in its quantized type.
void kggml_sd_check_lora_tensors(const std::map<std::string, ggml_tensor *> & model_tensors, int version, int n_threads,
                                 const char * path, ggml_backend_t merge_backend = nullptr);

/// Merges the LoRA at `path` with `multiplier` into `model_tensors` (allocated in a CPU backend buffer) exactly as
/// stable-diffusion.cpp's MERGE mode does (LoraModel::apply()). Test support for the merge path (#411).
void kggml_sd_merge_lora_tensors(const std::map<std::string, ggml_tensor *> & model_tensors, int version, int n_threads,
                                 const char * path, float multiplier);
