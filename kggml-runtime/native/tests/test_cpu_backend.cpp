// kggml_runtime_load_cpu_backend / kggml_runtime_cpu_backend_variant (issue #159) against the real build: with
// KGGML_CPU_BACKEND_DL the CPU backend is a module the runtime picks and registers, otherwise it is linked.
#include "kggml_runtime.h"

#include "kggml_cpu_variants.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <string>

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
#else
    EXPECT_EQ(variant, "");
#endif
}

TEST(CpuBackendTest, CpuBackendComputes) {
    ASSERT_EQ(kggml_runtime_init(), KGGML_STATUS_OK) << kggml_runtime_last_error();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ASSERT_NE(backend, nullptr);

    ggml_init_params params{};
    params.mem_size   = 2 * ggml_tensor_overhead() + ggml_graph_overhead();
    params.no_alloc   = true;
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
