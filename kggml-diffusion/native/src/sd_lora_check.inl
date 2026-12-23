// sd_lora_check.inl - INTERNAL: definitions of sd_lora.hpp (#411), included at the end of the patched copy of
// stable-diffusion.cpp's src/stable-diffusion.cpp by cmake/kggml-sd-patch.cmake, where LoraModel (src/lora.hpp, patched
// so a delta of the wrong size throws kggml::diffusion::LoraMismatch) and StableDiffusionGGML are visible. Not compiled
// on its own.

#include "ggml-backend.h"
#include "ggml.h"

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>

namespace kggml::diffusion::lora_check {
namespace {

struct BackendFree {
    void operator()(ggml_backend_t backend) const noexcept { ggml_backend_free(backend); }
};
using BackendPtr = std::unique_ptr<std::remove_pointer_t<ggml_backend_t>, BackendFree>;

struct ContextFree {
    void operator()(ggml_context * ctx) const noexcept { ggml_free(ctx); }
};
using ContextPtr = std::unique_ptr<ggml_context, ContextFree>;

/// A CPU backend for the check (the LoRA is never loaded on the context's GPU just to be checked).
BackendPtr cpu_backend() {
    BackendPtr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (backend == nullptr) {
        throw std::runtime_error("kggml: no ggml CPU backend to check a LoRA with");
    }
    return backend;
}

/// stable-diffusion.cpp's SDVersion for a kggml_sd_*_lora_tensors() `version`.
SDVersion sd_version(int version) {
    return version < 0 || version >= static_cast<int>(VERSION_COUNT) ? VERSION_COUNT : static_cast<SDVersion>(version);
}

/// "<file>: <what>" for LoraMismatch messages.
std::string describe(const std::string & path, const std::string & what) {
    return "LoRA '" + path + "' " + what;
}

/// Whether `backend` runs the ops LoraModel::build_lora_graph() casts `weight` to F32 and writes it back with. F32 and
/// F16 weights are added to in place.
bool can_merge(ggml_backend_t backend, ggml_context * ctx, ggml_tensor * weight) {
    if (weight->type == GGML_TYPE_F32 || weight->type == GGML_TYPE_F16) {
        return true;
    }
    ggml_set_name(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1), "ggml_runner_build_in_tensor:zero_int"); // Vulkan's cast
    ggml_tensor * f32 = kggml_sd_cast_f32(ctx, backend, weight);
    const ggml_tensor * cast = f32->op == GGML_OP_RESHAPE ? f32->src[0] : f32;
    return ggml_backend_supports_op(backend, cast) &&
           ggml_backend_supports_op(backend, ggml_cpy(ctx, f32, weight));
}

/// The rank an up matrix offers and a down matrix expects, as ggml_ext_merge_lora() reshapes them: a mismatch makes its
/// ggml_mul_mat() abort the process, so it is rejected first (#411). LoRAs with a Tucker `lora_mid` are left to
/// upstream.
void check_up_down_ranks(const LoraModel & lora, const std::string & path) {
    static const std::string kUp = ".lora_up";
    for (const auto & [name, up] : lora.lora_tensors) {
        if (name.size() <= kUp.size() || name.compare(name.size() - kUp.size(), kUp.size(), kUp) != 0) {
            continue;
        }
        const std::string stem = name.substr(0, name.size() - kUp.size());
        const auto down_it = lora.lora_tensors.find(stem + ".lora_down");
        if (down_it == lora.lora_tensors.end() || lora.lora_tensors.count(stem + ".lora_mid") != 0) {
            continue;
        }
        const ggml_tensor * down = down_it->second;
        const int64_t up_rows = up->ne[ggml_n_dims(up) - 1];
        int down_dims = ggml_n_dims(down);
        down_dims += down_dims % 2;
        const int64_t down_rows = down->ne[down_dims - 1];
        if (up_rows <= 0 || down_rows <= 0 || ggml_nelements(up) % up_rows != 0 ||
            ggml_nelements(up) / up_rows != down_rows) {
            throw LoraMismatch(describe(path, "is malformed: '" + stem + "' has an up matrix of rank " +
                                                  std::to_string(up_rows > 0 ? ggml_nelements(up) / up_rows : 0) +
                                                  " and a down matrix of rank " + std::to_string(down_rows)));
        }
    }
}

} // namespace
} // namespace kggml::diffusion::lora_check

void kggml_sd_check_lora_tensors(const std::map<std::string, ggml_tensor *> & model_tensors, int version,
                                 int n_threads, const char * path, ggml_backend_t merge_backend) {
    namespace lc = kggml::diffusion::lora_check;
    using kggml::diffusion::LoraMismatch;
    const std::string file = path != nullptr ? path : "";
    auto backend = lc::cpu_backend();
    LoraModel lora("kggml-lora-check", backend.get(), backend.get(), file, "", lc::sd_version(version));
    if (lora.load_failed || !lora.load_from_file(n_threads)) {
        throw LoraMismatch(lc::describe(file, "is not a LoRA file stable-diffusion.cpp can read (.safetensors, .ckpt "
                                              "or .gguf in a kohya / diffusers / ComfyUI layout)"));
    }
    if (lora.lora_tensors.empty()) {
        throw LoraMismatch(lc::describe(file, "contains no tensors"));
    }
    lc::check_up_down_ranks(lora, file);
    lora.preprocess_lora_tensors(model_tensors);

    // Builds (never computes) each model tensor's delta, as MERGE and RUNTIME do, in a metadata-only context: the patched
    // lora.hpp throws LoraMismatch for a delta whose element count differs from the weight's, and every tensor that
    // took part lands in applied_lora_tensors. ggml_ext_cast_f32() reads the context's built-in `one` tensor.
    const size_t per_tensor_nodes = 64 * lora.lora_tensors.size() + 256;
    ggml_init_params params{};
    params.mem_size = ggml_tensor_overhead() * per_tensor_nodes;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    const lc::ContextPtr ctx(ggml_init(params));
    if (ctx == nullptr) {
        throw std::bad_alloc();
    }
    for (const auto & [name, model_tensor] : model_tensors) {
        ggml_reset(ctx.get());
        ggml_tensor * one = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        ggml_set_name(one, "ggml_runner_build_in_tensor:one");
        const ggml_tensor * diff = nullptr;
        try {
            diff = lora.get_weight_diff(name, backend.get(), ctx.get(), model_tensor);
        } catch (const LoraMismatch & e) {
            throw LoraMismatch(lc::describe(file, std::string("does not fit this model (") + e.what() +
                                                      "); is it a LoRA for another model architecture?"));
        }
        if (diff != nullptr && merge_backend != nullptr && !lc::can_merge(merge_backend, ctx.get(), model_tensor)) {
            throw LoraMismatch(lc::describe(
                file, "cannot be merged into this model: the " + std::string(ggml_backend_name(merge_backend)) +
                          " backend cannot re-quantize its " + ggml_type_name(model_tensor->type) +
                          " weights ('" + name + "'); use the RUNTIME (or AUTO) LoRA apply mode"));
        }
    }
    if (lora.applied_lora_tensors.empty()) {
        throw LoraMismatch(lc::describe(file, "matches none of this model's weights (" +
                                                  std::to_string(lora.lora_tensors.size()) +
                                                  " tensors); it is probably a LoRA for another model architecture"));
    }
}

void kggml_sd_check_lora(sd_ctx_t * sd_ctx, const char * path, float weight) {
    if (sd_ctx == nullptr || sd_ctx->sd == nullptr) {
        throw std::invalid_argument("kggml_sd_check_lora: no model");
    }
    StableDiffusionGGML & sd = *sd_ctx->sd;
    const bool merges = sd.apply_lora_immediately && weight != 0.0f; // weight 0 writes no weight back
    kggml_sd_check_lora_tensors(sd.tensors, static_cast<int>(sd.version), sd.n_threads, path,
                                merges ? sd.backend_for(SDBackendModule::DIFFUSION) : nullptr);
}

bool kggml_sd_lora_merge_incomplete(const sd_ctx_t * sd_ctx) {
    return sd_ctx != nullptr && sd_ctx->sd != nullptr && sd_ctx->sd->kggml_lora_merge_incomplete;
}

std::map<std::string, float> kggml_sd_merged_loras(const sd_ctx_t * sd_ctx) {
    std::map<std::string, float> merged;
    if (sd_ctx == nullptr || sd_ctx->sd == nullptr || !sd_ctx->sd->apply_lora_immediately) {
        return merged;
    }
    for (const auto & [path, weight] : sd_ctx->sd->curr_lora_state) {
        if (weight != 0.0f) { // upstream also records LoRAs applied at weight 0, which left the weights as they were
            merged.emplace(path, weight);
        }
    }
    return merged;
}

void kggml_sd_merge_lora_tensors(const std::map<std::string, ggml_tensor *> & model_tensors, int version,
                                 int n_threads, const char * path, float multiplier) {
    namespace lc = kggml::diffusion::lora_check;
    auto backend = lc::cpu_backend();
    LoraModel lora("kggml-lora-merge", backend.get(), backend.get(), path != nullptr ? path : "", "",
                   lc::sd_version(version));
    if (lora.load_failed || !lora.load_from_file(n_threads)) {
        throw kggml::diffusion::LoraMismatch("cannot load LoRA");
    }
    lora.multiplier = multiplier;
    lora.apply(model_tensors, lc::sd_version(version), n_threads);
    lora.free_params_buffer();
}
