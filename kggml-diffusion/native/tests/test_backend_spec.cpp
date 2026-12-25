// Modules kept on the CPU of a GPU context (#419, #549): the backend spec Kggml passes to stable-diffusion.cpp names them,
// and stable-diffusion.cpp puts exactly those on the CPU. The spec itself is checked on every host; the placement on every
// GPU backend of the host (Metal on macOS; Vulkan in a KGGML_ENABLE_VULKAN build, e.g. on Mesa's lavapipe).
#include "fixtures.hpp"

#include <array>
#include <string>

using namespace kggml::test;

namespace {

/// Every combination of the three options, bit by bit.
constexpr int kCombinations = 8;

struct KeepOnCpu {
    bool text_encoder;
    bool vae;
    bool control_net;

    explicit KeepOnCpu(int bits) : text_encoder((bits & 1) != 0), vae((bits & 2) != 0), control_net((bits & 4) != 0) {}

    void apply(kggml_diffusion_context_params & p) const {
        p.keep_clip_on_cpu = text_encoder ? 1 : 0;
        p.keep_vae_on_cpu = vae ? 1 : 0;
        p.keep_control_net_on_cpu = control_net ? 1 : 0;
    }
    [[nodiscard]] std::string suffix() const {
        return std::string(text_encoder ? ",te=cpu" : "") + (vae ? ",vae=cpu" : "") +
               (control_net ? ",controlnet=cpu" : "");
    }
};

kggml_diffusion_context_params params_with_control_net() {
    kggml_diffusion_context_params p{};
    EXPECT_EQ(kggml_diffusion_context_default_params(&p), KGGML_STATUS_OK);
    p.model_path = "unused";
    p.control_net_path = "control.safetensors";
    return p;
}

/// The device `module` runs on, or "" (with the last error set).
std::string device_of(const std::string & spec, int32_t module) {
    std::array<char, 128> name{};
    const kggml_status status = kggml_diffusion_test_module_device(spec.c_str(), module, name.data(), name.size());
    return status == KGGML_STATUS_OK ? name.data() : "";
}

struct RuntimeRef {
    RuntimeRef() { EXPECT_EQ(kggml_runtime_init(), KGGML_STATUS_OK); }
    ~RuntimeRef() { kggml_runtime_shutdown(); }
    RuntimeRef(const RuntimeRef &) = delete;
    RuntimeRef & operator=(const RuntimeRef &) = delete;
    RuntimeRef(RuntimeRef &&) = delete;
    RuntimeRef & operator=(RuntimeRef &&) = delete;
};

} // namespace

TEST(DiffusionBackendSpec, NamesExactlyTheModulesKeptOnTheCpu) {
    for (int bits = 0; bits < kCombinations; ++bits) {
        SCOPED_TRACE(bits);
        const KeepOnCpu keep(bits);
        auto p = params_with_control_net();
        keep.apply(p);
        std::array<char, 128> spec{};
        ASSERT_EQ(kggml_diffusion_test_gpu_backend_spec(&p, "Vulkan0", spec.data(), spec.size()), KGGML_STATUS_OK);
        EXPECT_EQ(std::string(spec.data()), "Vulkan0" + keep.suffix());
    }
    auto p = params_with_control_net();
    p.control_net_path = nullptr;
    p.keep_control_net_on_cpu = 1;
    std::array<char, 128> spec{};
    ASSERT_EQ(kggml_diffusion_test_gpu_backend_spec(&p, "Vulkan0", spec.data(), spec.size()), KGGML_STATUS_OK);
    EXPECT_STREQ(spec.data(), "Vulkan0") << "no ControlNet";
}

TEST(DiffusionBackendSpec, ACpuContextIgnoresTheOptions) {
    auto p = params_with_control_net();
    KeepOnCpu(kCombinations - 1).apply(p);
    std::array<char, 128> spec{};
    int32_t uses_gpu = -1;
    ASSERT_EQ(kggml_diffusion_test_resolve_backend(&p, spec.data(), spec.size(), &uses_gpu), KGGML_STATUS_OK);
    EXPECT_STREQ(spec.data(), "CPU");
    EXPECT_EQ(uses_gpu, 0);
}

TEST(DiffusionBackendSpec, StableDiffusionCppKnowsTheModuleNames) {
    const RuntimeRef runtime;
    EXPECT_EQ(device_of("CPU" + KeepOnCpu(kCombinations - 1).suffix(), KGGML_DIFFUSION_TEST_MODULE_DIFFUSION), "CPU")
        << kggml_diffusion_last_error();
    EXPECT_EQ(device_of("CPU,kggml=cpu", KGGML_DIFFUSION_TEST_MODULE_DIFFUSION), "");
    EXPECT_TRUE(std::string(kggml_diffusion_last_error()).find("unknown backend module") != std::string::npos)
        << kggml_diffusion_last_error();
}

TEST(DiffusionBackendSpec, StableDiffusionCppPutsExactlyThoseModulesOnTheCpu) {
    const RuntimeRef runtime;
    int checked = 0;
    for (const int32_t backend : {KGGML_BACKEND_METAL, KGGML_BACKEND_VULKAN, KGGML_BACKEND_OPENCL}) {
        SCOPED_TRACE(backend);
        auto p = params_with_control_net();
        p.backend = backend;
        std::array<char, 128> spec{};
        if (kggml_diffusion_test_resolve_backend(&p, spec.data(), spec.size(), nullptr) != KGGML_STATUS_OK) continue;
        const std::string gpu = spec.data();
        if (device_of(gpu, KGGML_DIFFUSION_TEST_MODULE_DIFFUSION).empty()) continue; // a device ggml cannot open
        ++checked;
        for (int bits = 0; bits < kCombinations; ++bits) {
            SCOPED_TRACE(bits);
            const KeepOnCpu keep(bits);
            keep.apply(p);
            int32_t uses_gpu = -1;
            ASSERT_EQ(kggml_diffusion_test_resolve_backend(&p, spec.data(), spec.size(), &uses_gpu), KGGML_STATUS_OK);
            EXPECT_EQ(uses_gpu, 1) << "still a GPU context: its load failures fall back to the CPU (#276, #318)";
            const std::string mixed = spec.data();
            EXPECT_EQ(device_of(mixed, KGGML_DIFFUSION_TEST_MODULE_DIFFUSION), gpu);
            EXPECT_EQ(device_of(mixed, KGGML_DIFFUSION_TEST_MODULE_TEXT_ENCODER), keep.text_encoder ? "CPU" : gpu);
            EXPECT_EQ(device_of(mixed, KGGML_DIFFUSION_TEST_MODULE_VAE), keep.vae ? "CPU" : gpu);
            EXPECT_EQ(device_of(mixed, KGGML_DIFFUSION_TEST_MODULE_CONTROL_NET), keep.control_net ? "CPU" : gpu);
        }
    }
    if (checked == 0) GTEST_SKIP() << "no GPU backend on this host";
}

TEST(DiffusionBackendSpec, LoadFailuresOfAMixedGpuContextStayGpuFailures) {
    const RuntimeRef runtime;
    const std::string model = write_gguf("kggml-diffusion-mixed-", "some.weight", 64);
    int checked = 0;
    for (const int32_t backend : {KGGML_BACKEND_VULKAN, KGGML_BACKEND_OPENCL, KGGML_BACKEND_METAL}) {
        SCOPED_TRACE(backend);
        kggml_diffusion_context_params p{};
        ASSERT_EQ(kggml_diffusion_context_default_params(&p), KGGML_STATUS_OK);
        p.model_path = model.c_str();
        p.backend = backend;
        KeepOnCpu(3).apply(p);
        std::array<char, 128> spec{};
        if (kggml_diffusion_test_resolve_backend(&p, spec.data(), spec.size(), nullptr) != KGGML_STATUS_OK) continue;
        ++checked;
        kggml_diffusion_context * c = nullptr;
        kggml_diffusion_test_throw_in_next_sd_ctx_as(KGGML_DIFFUSION_TEST_SD_CTX_THROW_SYSTEM_ERROR, KGGML_BACKEND_CPU);
        EXPECT_EQ(kggml_diffusion_context_create(&p, &c), KGGML_STATUS_BACKEND_UNAVAILABLE);
        EXPECT_EQ(c, nullptr);
        kggml_diffusion_test_throw_in_next_sd_ctx_as(0, KGGML_BACKEND_CPU); // a create refused earlier leaves it armed
    }
    if (checked == 0) GTEST_SKIP() << "no GPU backend on this host";
}
