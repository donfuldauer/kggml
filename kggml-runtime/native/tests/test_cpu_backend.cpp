// kggml_runtime_load_cpu_backend / kggml_runtime_cpu_backend_variant (issue #159) against the real build: with
// KGGML_CPU_BACKEND_DL the CPU backend is a module the runtime picks and registers, otherwise it is linked.
#include "kggml_runtime.h"

#include "kggml_cpu_variants.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

namespace {

TEST(CpuBackendTest, LoadIsIdempotentAndRegistersTheCpu) {
    ASSERT_EQ(kggml_runtime_load_cpu_backend(), KGGML_STATUS_OK) << kggml_runtime_last_error();
    ASSERT_EQ(kggml_runtime_load_cpu_backend(), KGGML_STATUS_OK) << kggml_runtime_last_error();
    ggml_backend_reg_t cpu = ggml_backend_reg_by_name("CPU");
    ASSERT_NE(cpu, nullptr);
    EXPECT_GE(ggml_backend_reg_dev_count(cpu), 1u);
    EXPECT_NE(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);

    // Exactly one CPU registry entry, however often it was loaded.
    size_t cpu_regs = 0;
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        if (std::string(ggml_backend_reg_name(ggml_backend_reg_get(i))) == "CPU") ++cpu_regs;
    }
    EXPECT_EQ(cpu_regs, 1u);
}

TEST(CpuBackendTest, VariantIsReported) {
    ASSERT_EQ(kggml_runtime_load_cpu_backend(), KGGML_STATUS_OK) << kggml_runtime_last_error();
    const std::string variant = kggml_runtime_cpu_backend_variant();
#if KGGML_CPU_BACKEND_DL
    EXPECT_EQ(variant.rfind("libggml-cpu", 0), 0u) << variant;
    bool listed = false;
    for (const char * name : {KGGML_CPU_VARIANT_LIBS}) listed = listed || variant == name;
    EXPECT_TRUE(listed) << variant << " is not one of the built CPU modules";
#elif KGGML_CPU_STATIC_VARIANTS
    bool listed = variant == KGGML_CPU_STATIC_BASELINE;
#    define KGGML_TEST_LISTED(tag) listed = listed || variant == #tag;
    KGGML_CPU_STATIC_VARIANT_LIST(KGGML_TEST_LISTED)
#    undef KGGML_TEST_LISTED
    EXPECT_TRUE(listed) << variant << " is neither the baseline nor a linked CPU variant";
#else
    EXPECT_EQ(variant, "");
#endif
}

// The header promises that the returned pointer stays valid for the life of the process: one taken before the CPU
// backend is chosen (CTest runs each test in its own process) must still read what it read then, not the storage the
// later choice reuses.
TEST(CpuBackendTest, VariantPointerTakenBeforeTheLoadStaysValid) {
    const char * early = kggml_runtime_cpu_backend_variant();
    ASSERT_NE(early, nullptr);
    const std::string before = early;
    ASSERT_EQ(kggml_runtime_load_cpu_backend(), KGGML_STATUS_OK) << kggml_runtime_last_error();
    EXPECT_EQ(std::string(early), before);
    const char * loaded = kggml_runtime_cpu_backend_variant();
    EXPECT_EQ(kggml_runtime_cpu_backend_variant(), loaded); // stable once chosen
}

#if KGGML_CPU_STATIC_VARIANTS
// The registered "CPU" backend is the chosen variant's copy of ggml-cpu, not the linked baseline (ggml_backend_cpu_reg
// below resolves to the baseline: a variant's copy is local to kggml_runtime), and the baseline is only kept when no
// variant beats it.
TEST(CpuBackendTest, StaticVariantReplacesTheLinkedBaseline) {
    ASSERT_EQ(kggml_runtime_load_cpu_backend(), KGGML_STATUS_OK) << kggml_runtime_last_error();
    const std::string variant = kggml_runtime_cpu_backend_variant();
    ggml_backend_reg_t registered = ggml_backend_reg_by_name("CPU");
    ASSERT_NE(registered, nullptr);
    if (variant == KGGML_CPU_STATIC_BASELINE) {
        EXPECT_EQ(registered, ggml_backend_cpu_reg());
    } else {
        EXPECT_NE(registered, ggml_backend_cpu_reg()) << variant;
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ASSERT_NE(dev, nullptr);
        EXPECT_EQ(ggml_backend_dev_backend_reg(dev), registered);
        // Buffers stay ggml-base's CPU buffer type, which engines compare against.
        EXPECT_EQ(ggml_backend_dev_buffer_type(dev), ggml_backend_cpu_buffer_type());
    }
}
#endif

// Matrix multiplication through the registered CPU backend with F16, Q8_0 and Q4_0 weights: the kernels the CPU
// variants exist for (FP16 vector arithmetic, dot product, i8mm), checked against a float reference.
class CpuBackendMatMulTest : public ::testing::TestWithParam<ggml_type> {};

TEST_P(CpuBackendMatMulTest, MatchesFloatReference) {
    const ggml_type type = GetParam();
    constexpr int K = 256; // a multiple of every block size
    constexpr int M = 16;  // weight rows
    constexpr int N = 4;   // activation columns
    ASSERT_EQ(kggml_runtime_init(), KGGML_STATUS_OK) << kggml_runtime_last_error();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ASSERT_NE(backend, nullptr);

    std::vector<float> w(static_cast<size_t>(K) * M);
    std::vector<float> x(static_cast<size_t>(K) * N);
    for (size_t i = 0; i < w.size(); ++i) w[i] = std::sin(0.37f * static_cast<float>(i)) * 0.5f;
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos(0.11f * static_cast<float>(i));
    // Weights as the backend sees them (rounded through the type), so only the kernel's own error remains.
    std::vector<uint8_t> wq(ggml_row_size(type, K) * M);
    ggml_quantize_chunk(type, w.data(), wq.data(), 0, M, K, nullptr);
    std::vector<float> wr(w.size());
    ggml_get_type_traits(type)->to_float(wq.data(), wr.data(), static_cast<int64_t>(w.size()));

    ggml_init_params params{};
    params.mem_size = 3 * ggml_tensor_overhead() + ggml_graph_overhead();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor * wt = ggml_new_tensor_2d(ctx, type, K, M);
    ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * yt = ggml_mul_mat(ctx, wt, xt); // [M, N]
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, yt);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ASSERT_NE(buffer, nullptr);
    ggml_backend_tensor_set(wt, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(xt, x.data(), 0, x.size() * sizeof(float));
    ASSERT_EQ(ggml_backend_graph_compute(backend, graph), GGML_STATUS_SUCCESS);
    std::vector<float> y(static_cast<size_t>(M) * N);
    ggml_backend_tensor_get(yt, y.data(), 0, y.size() * sizeof(float));

    // F16 rounds the activations to F16; quantized types quantize them to Q8 blocks.
    const float tolerance = type == GGML_TYPE_F16 ? 0.05f : 0.25f;
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += static_cast<double>(wr[m * K + k]) * x[n * K + k];
            EXPECT_NEAR(y[n * M + m], ref, tolerance) << ggml_type_name(type) << " m=" << m << " n=" << n
                                                      << " variant=" << kggml_runtime_cpu_backend_variant();
        }
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    EXPECT_EQ(kggml_runtime_shutdown(), KGGML_STATUS_OK);
}

INSTANTIATE_TEST_SUITE_P(WeightTypes, CpuBackendMatMulTest,
                         ::testing::Values(GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0),
                         [](const ::testing::TestParamInfo<ggml_type> & param_info) {
                             return std::string(ggml_type_name(param_info.param));
                         });

TEST(CpuBackendTest, CpuBackendComputes) {
    ASSERT_EQ(kggml_runtime_init(), KGGML_STATUS_OK) << kggml_runtime_last_error();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ASSERT_NE(backend, nullptr);

    ggml_init_params params{};
    params.mem_size = 2 * ggml_tensor_overhead() + ggml_graph_overhead();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor * sum = ggml_add(ctx, a, a);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, sum);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ASSERT_NE(buffer, nullptr);
    const float in[4] = {1.0f, -2.0f, 3.5f, 0.25f};
    ggml_backend_tensor_set(a, in, 0, sizeof(in));
    ASSERT_EQ(ggml_backend_graph_compute(backend, graph), GGML_STATUS_SUCCESS);
    float out[4] = {};
    ggml_backend_tensor_get(sum, out, 0, sizeof(out));
    for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(out[i], 2.0f * in[i]);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    EXPECT_EQ(kggml_runtime_shutdown(), KGGML_STATUS_OK);
}

} // namespace
