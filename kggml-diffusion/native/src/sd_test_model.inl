// sd_test_model.inl - INTERNAL: definitions of sd_test_model.hpp, included at the end of the patched copy of
// stable-diffusion.cpp's src/stable-diffusion.cpp by cmake/kggml-sd-patch.cmake in KGGML_DIFFUSION_TEST_HOOKS builds.
// Not compiled on its own.

#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace kggml::diffusion::test_model {
namespace {

constexpr int64_t kWeightIn = 256;
constexpr int64_t kWeightOut = 8;
/// "kggml_test.linear" of the test LoRAs after stable-diffusion.cpp's SD 1.x LoRA name conversion.
constexpr const char * kWeightName = "model.diffusion_model.kggml.test.linear.weight";

/// Owns the fake weight and records whether its "compute buffer" is held, as a real runner would after compute().
struct FakeDiffusionModel : public DiffusionModel {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * weight = nullptr;
    bool holds_compute_buffer = false;

    FakeDiffusionModel(ggml_backend_t backend, ggml_type type) {
        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead() * 2;
        params.no_alloc = true;
        ctx = ggml_init(params);
        if (ctx == nullptr) throw std::bad_alloc();
        weight = ggml_new_tensor_2d(ctx, type, kWeightIn, kWeightOut);
        ggml_set_name(weight, kWeightName);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        std::vector<float> values(static_cast<size_t>(kWeightIn * kWeightOut));
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = std::cos(0.37f * static_cast<float>(i));
        }
        std::vector<uint8_t> data(ggml_nbytes(weight));
        ggml_quantize_chunk(type, values.data(), data.data(), 0, kWeightOut, kWeightIn, nullptr);
        ggml_backend_tensor_set(weight, data.data(), 0, data.size());
    }
    virtual ~FakeDiffusionModel() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    FakeDiffusionModel(const FakeDiffusionModel &) = delete;
    FakeDiffusionModel & operator=(const FakeDiffusionModel &) = delete;

    std::string get_desc() override { return "kggml-test"; }
    sd::Tensor<float> compute(int, const DiffusionParams & params) override {
        holds_compute_buffer = true;
        return *params.x * 0.1f;
    }
    void alloc_params_buffer() override {}
    void free_params_buffer() override {}
    void free_compute_buffer() override { holds_compute_buffer = false; }
    void get_param_tensors(std::map<std::string, ggml_tensor *> & tensors) override { tensors[kWeightName] = weight; }
    size_t get_params_buffer_size() override { return ggml_backend_buffer_get_size(buffer); }
    int64_t get_adm_in_channels() override { return 0; }
    void set_flash_attention_enabled(bool) override {}
    void set_max_graph_vram_bytes(size_t) override {}
    void set_circular_axes(bool, bool) override {}
};

/// stable-diffusion.cpp's TAESD decoder with zero weights.
struct ZeroTaesd : public TinyImageAutoEncoder {
    explicit ZeroTaesd(ggml_backend_t backend)
        : TinyImageAutoEncoder(backend, backend, String2TensorStorage{}, "decoder", true, VERSION_SD1) {
        if (!alloc_params_buffer()) throw std::bad_alloc();
        ggml_backend_buffer_clear(params_buffer, 0);
    }
    bool holds_compute_buffer() const { return compute_allocr != nullptr; }
};

/// A text encoder whose embedding is the same for every prompt.
struct ConstantConditioner : public Conditioner {
    SDCondition get_learned_condition(int, const ConditionerParams &) override {
        SDCondition cond;
        cond.c_crossattn = sd::Tensor<float>({4, 1}, std::vector<float>(4, 1.0f));
        return cond;
    }
    void alloc_params_buffer() override {}
    void free_params_buffer() override {}
    void get_param_tensors(std::map<std::string, ggml_tensor *> &) override {}
    size_t get_params_buffer_size() override { return 0; }
    void set_flash_attention_enabled(bool) override {}
};

/// A VAE whose decode enlarges the first three latent channels 8 times (nearest neighbour).
struct EnlargingVae : public FakeVAE {
    explicit EnlargingVae(ggml_backend_t backend) : FakeVAE(VERSION_SD1, backend, backend) {}
    sd::Tensor<float> _compute(const int, const sd::Tensor<float> & z, bool decode_graph) override {
        if (!decode_graph) return z;
        const int64_t scale = get_scale_factor();
        const int64_t w = z.shape()[0];
        const int64_t h = z.shape()[1];
        std::vector<float> pixels;
        pixels.reserve(static_cast<size_t>(w * scale * h * scale * 3));
        for (int64_t c = 0; c < 3; ++c) {
            for (int64_t y = 0; y < h * scale; ++y) {
                for (int64_t x = 0; x < w * scale; ++x) {
                    pixels.push_back(z[(c * h + y / scale) * w + x / scale]);
                }
            }
        }
        return sd::Tensor<float>({w * scale, h * scale, 3, 1}, std::move(pixels));
    }
};

FakeDiffusionModel & fake_model(const sd_ctx_t * sd_ctx) {
    return static_cast<FakeDiffusionModel &>(*sd_ctx->sd->diffusion_model);
}

} // namespace
} // namespace kggml::diffusion::test_model

sd_ctx_t * kggml_sd_test_model_create(int32_t weight_type) {
    namespace tm = kggml::diffusion::test_model;
    auto sd = std::make_unique<StableDiffusionGGML>();
    std::string error;
    if (!sd->backend_manager.init("cpu", nullptr, false, false, false, false, &error)) {
        throw std::runtime_error("no CPU backend for the test model: " + error);
    }
    sd->version = VERSION_SD1;
    sd->n_threads = 2;
    sd->sampler_rng = sd->rng;
    sd->apply_lora_immediately = true;
    ggml_backend_t backend = sd->backend_for(SDBackendModule::DIFFUSION);
    sd->diffusion_model = std::make_shared<tm::FakeDiffusionModel>(backend, static_cast<ggml_type>(weight_type));
    sd->diffusion_model->get_param_tensors(sd->tensors);
    sd->first_stage_model = std::make_shared<tm::ZeroTaesd>(sd->backend_for(SDBackendModule::VAE));
    auto * sd_ctx = static_cast<sd_ctx_t *>(std::malloc(sizeof(sd_ctx_t)));
    if (sd_ctx == nullptr) throw std::bad_alloc();
    sd_ctx->sd = sd.release();
    return sd_ctx;
}

void kggml_sd_test_model_make_image_model(sd_ctx_t * sd_ctx) {
    namespace tm = kggml::diffusion::test_model;
    StableDiffusionGGML & sd = *sd_ctx->sd;
    sd.cond_stage_model = std::make_shared<tm::ConstantConditioner>();
    sd.first_stage_model = std::make_shared<tm::EnlargingVae>(sd.backend_for(SDBackendModule::VAE));
    // The schedule StableDiffusionGGML::init() computes.
    std::vector<float> alphas_cumprod(TIMESTEPS);
    calculate_alphas_cumprod(alphas_cumprod.data());
    auto denoiser = std::make_shared<CompVisDenoiser>();
    for (int i = 0; i < TIMESTEPS; ++i) {
        denoiser->sigmas[i] = std::sqrt((1 - alphas_cumprod[i]) / alphas_cumprod[i]);
        denoiser->log_sigmas[i] = std::log(denoiser->sigmas[i]);
    }
    sd.denoiser = denoiser;
}

std::vector<float> kggml_sd_test_model_weight(const sd_ctx_t * sd_ctx) {
    const ggml_tensor * weight = kggml::diffusion::test_model::fake_model(sd_ctx).weight;
    std::vector<uint8_t> data(ggml_nbytes(weight));
    ggml_backend_tensor_get(weight, data.data(), 0, data.size());
    std::vector<float> values(static_cast<size_t>(ggml_nelements(weight)));
    if (weight->type == GGML_TYPE_F32) {
        std::memcpy(values.data(), data.data(), data.size());
    } else {
        ggml_get_type_traits(weight->type)->to_float(data.data(), values.data(), ggml_nelements(weight));
    }
    return values;
}

void kggml_sd_test_model_apply_loras(sd_ctx_t * sd_ctx, const sd_lora_t * loras, uint32_t lora_count,
                                     bool fail_compute) {
    ggml_backend_t backend = sd_ctx->sd->backend_for(SDBackendModule::DIFFUSION);
    auto set_abort_callback = reinterpret_cast<ggml_backend_set_abort_callback_t>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)), "ggml_backend_set_abort_callback"));
    if (set_abort_callback == nullptr) throw std::runtime_error("the CPU backend has no abort callback");
    struct ResetAbortCallback {
        ggml_backend_set_abort_callback_t set;
        ggml_backend_t backend;
        ~ResetAbortCallback() { set(backend, nullptr, nullptr); }
    } reset{set_abort_callback, backend};
    if (fail_compute) {
        set_abort_callback(backend, [](void *) { return true; }, nullptr);
    }
    sd_ctx->sd->apply_loras(loras, lora_count);
}

void kggml_sd_test_model_run(sd_ctx_t * sd_ctx, int32_t phase) {
    StableDiffusionGGML & sd = *sd_ctx->sd;
    if (phase == KGGML_DIFFUSION_PHASE_VAE_DECODE) {
        sd.vae_tiling_params.enabled = true;
        const sd::Tensor<float> latent({48, 48, 4, 1}, std::vector<float>(48 * 48 * 4, 0.1f));
        static_cast<void>(sd.decode_first_stage(latent)); // only its compute buffer matters
        return;
    }
    SDCondition cond;
    cond.c_crossattn = sd::Tensor<float>({4, 1}, std::vector<float>(4, 1.0f));
    const SDCondition none;
    sd_guidance_params_t guidance{};
    guidance.txt_cfg = 1.0f;
    guidance.img_cfg = 1.0f;
    sd_cache_params_t cache;
    sd_cache_params_init(&cache);
    const sd::Tensor<float> x({8, 8, 4, 1}, std::vector<float>(8 * 8 * 4, 0.5f));
    static_cast<void>(sd.sample(sd.diffusion_model, true, x, x, cond, none, none, none, {}, 0.0f, guidance, 0.0f, 0,
                                EULER_SAMPLE_METHOD, false, nullptr, {10.0f, 5.0f, 2.0f, 0.0f}, -1, {}, false, {}, {},
                                0.0f, &cache)); // only its compute buffer matters
}

int32_t kggml_sd_test_model_held_compute_buffers(const sd_ctx_t * sd_ctx) {
    namespace tm = kggml::diffusion::test_model;
    const auto & vae = static_cast<const tm::ZeroTaesd &>(*sd_ctx->sd->first_stage_model);
    return (tm::fake_model(sd_ctx).holds_compute_buffer ? 1 : 0) + (vae.holds_compute_buffer() ? 1 : 0);
}
