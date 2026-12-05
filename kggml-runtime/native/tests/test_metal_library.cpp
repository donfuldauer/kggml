// Metal library loading (#243, cmake/kggml-ggml-metal.cmake). Registering the Metal backend and probing its devices,
// which every engine does (CPU_ONLY too), must not load the Metal library; the first Metal backend loads the library
// precompiled at build time instead of compiling the embedded shader source, and computes with it.
//
// Each test runs in its own process under CTest (gtest_discover_tests), so the ggml registry and the Metal devices are
// created inside the test and their log lines are captured here.
#include "kggml_runtime.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <mutex>
#include <regex>
#include <string>

namespace {

std::mutex g_log_mutex;
std::string g_log;

void capture_log(ggml_log_level /*level*/, const char * text, void * /*user_data*/) {
    const std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log += text;
}

std::string captured_log() {
    const std::lock_guard<std::mutex> lock(g_log_mutex);
    return g_log;
}

bool contains(const std::string & haystack, const char * needle) {
    return haystack.find(needle) != std::string::npos;
}

ggml_backend_dev_t metal_device() {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("MTL");
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) return nullptr;
    return ggml_backend_reg_dev_get(reg, 0);
}

class MetalLibraryTest : public ::testing::Test {
protected:
    void SetUp() override {
        ggml_log_set(&capture_log, nullptr);
        ASSERT_EQ(kggml_runtime_init(), KGGML_STATUS_OK);
    }
    void TearDown() override {
        EXPECT_EQ(kggml_runtime_shutdown(), KGGML_STATUS_OK);
        ggml_log_set(nullptr, nullptr); // back to ggml's default logger
    }
};

// What a CPU_ONLY engine (and the AUTO probe) does: enumerate backends, every device and its properties and memory.
TEST_F(MetalLibraryTest, RegisteringAndProbingDevicesDoesNotLoadTheLibrary) {
    std::array<kggml_backend_info, KGGML_BACKEND_KIND_COUNT> infos{};
    int32_t count = 0;
    ASSERT_EQ(kggml_runtime_get_backends(infos.data(), KGGML_BACKEND_KIND_COUNT, &count), KGGML_STATUS_OK);

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(ggml_backend_dev_get(i), &props);
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ggml_backend_dev_memory(ggml_backend_dev_get(i), &free_bytes, &total_bytes);
    }

    const std::string log = captured_log();
    EXPECT_FALSE(contains(log, "ggml_metal_library_init")) << log;
    EXPECT_FALSE(contains(log, "ggml_metal_library_compile_all")) << log;
    EXPECT_FALSE(contains(log, "kggml_metal_library_load_precompiled")) << log;
}

TEST_F(MetalLibraryTest, FirstMetalBackendLoadsThePrecompiledLibraryAndComputes) {
    ggml_backend_dev_t dev = metal_device();
    if (dev == nullptr) GTEST_SKIP() << "no Metal device";

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ASSERT_NE(backend, nullptr) << captured_log();

    const std::string log = captured_log();
    // Devices with the tensor API (M5 / A19 and later) compile its kernels from the source by design.
    const bool has_tensor = std::regex_search(log, std::regex("has tensor +=( |\t)*true"));
    if (KGGML_TEST_EXPECT_METAL_PRECOMPILED != 0 && !has_tensor) {
        EXPECT_TRUE(contains(log, "loaded the precompiled")) << log;
        EXPECT_FALSE(contains(log, "ggml_metal_library_compile_all")) << log;
        EXPECT_FALSE(contains(log, "using embedded metal library")) << log;
    }

    // a + b on the Metal backend: the loaded library has the kernels and they run. Only on a device the runtime offers:
    // excluded devices (the iOS simulator's, zero recommendedMaxWorkingSetSize; #242) may abort on buffer allocation.
    std::array<kggml_backend_info, KGGML_BACKEND_KIND_COUNT> infos{};
    int32_t count = 0;
    ASSERT_EQ(kggml_runtime_get_backends(infos.data(), KGGML_BACKEND_KIND_COUNT, &count), KGGML_STATUS_OK);
    if (infos[KGGML_BACKEND_METAL].available == 0) {
        ggml_backend_free(backend);
        GTEST_SKIP() << "the runtime does not offer this Metal device; library load checked, compute skipped";
    }

    const ggml_init_params params{
        /*.mem_size   =*/ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context * ctx = ggml_init(params);
    ASSERT_NE(ctx, nullptr);
    constexpr int64_t kN = 4;
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kN);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kN);
    ggml_tensor * sum = ggml_add(ctx, a, b);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, sum);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ASSERT_NE(buffer, nullptr);

    const std::array<float, kN> av{1.0F, 2.0F, 3.0F, 4.0F};
    const std::array<float, kN> bv{10.0F, 20.0F, 30.0F, 40.0F};
    ggml_backend_tensor_set(a, av.data(), 0, sizeof(av));
    ggml_backend_tensor_set(b, bv.data(), 0, sizeof(bv));
    EXPECT_EQ(ggml_backend_graph_compute(backend, graph), GGML_STATUS_SUCCESS) << captured_log();
    std::array<float, kN> out{};
    ggml_backend_tensor_get(sum, out.data(), 0, sizeof(out));
    for (size_t i = 0; i < out.size(); ++i) {
        EXPECT_FLOAT_EQ(out[i], av[i] + bv[i]) << "element " << i;
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

} // namespace
