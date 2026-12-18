// kggml_runtime_cpu_kleidiai_active (issue #412): the feature list parser, and the answer of the real build, whose CPU
// backend carries Arm's KleidiAI kernels exactly when it was configured with GGML_CPU_KLEIDIAI (arm64 targets).
#include "kggml_runtime.h"

#include "cpu_kleidiai.hpp"

#include "ggml-backend.h"

#include <gtest/gtest.h>

namespace {

using kggml::detail::backend_has_feature;

TEST(CpuKleidiAiTest, FeatureListLookup) {
    const ggml_backend_feature features[] = {
        {"DOTPROD", "1"},
        {"KLEIDIAI", "1"},
        {"SME", "0"},
        {"SVE_CNT", "16"},
        {nullptr, nullptr},
    };
    EXPECT_TRUE(backend_has_feature(features, "KLEIDIAI"));
    EXPECT_TRUE(backend_has_feature(features, "DOTPROD"));
    EXPECT_TRUE(backend_has_feature(features, "SVE_CNT"));
    EXPECT_FALSE(backend_has_feature(features, "SME")) << "a feature reported as 0 is off";
    EXPECT_FALSE(backend_has_feature(features, "KLEIDI")) << "names match exactly";
    EXPECT_FALSE(backend_has_feature(features, "REPACK"));
    EXPECT_FALSE(backend_has_feature(features, nullptr));
    EXPECT_FALSE(backend_has_feature(nullptr, "KLEIDIAI"));
    const ggml_backend_feature empty[] = {{nullptr, nullptr}};
    EXPECT_FALSE(backend_has_feature(empty, "KLEIDIAI"));
}

TEST(CpuKleidiAiTest, NoBackendIsInactive) {
    EXPECT_FALSE(kggml::detail::kleidiai_active(nullptr));
}

TEST(CpuKleidiAiTest, ActiveExactlyWhenCompiledInAndSupportedByThisCpu) {
    ASSERT_EQ(kggml_runtime_init(), KGGML_STATUS_OK) << kggml_runtime_last_error();
    ggml_backend_reg_t cpu = ggml_backend_reg_by_name("CPU");
    ASSERT_NE(cpu, nullptr);
    auto * get_features = reinterpret_cast<ggml_backend_get_features_t>(
        ggml_backend_reg_get_proc_address(cpu, "ggml_backend_get_features"));
    ASSERT_NE(get_features, nullptr);
    const bool compiled = backend_has_feature(get_features(cpu), "KLEIDIAI");
    EXPECT_EQ(compiled, static_cast<bool>(KGGML_TEST_EXPECT_KLEIDIAI)) << "GGML_CPU_KLEIDIAI does not match the build";
#if !defined(__aarch64__) && !defined(_M_ARM64)
    EXPECT_FALSE(kggml::detail::cpu_supports_kleidiai()) << "KleidiAI is Arm-only";
#elif defined(__APPLE__)
    EXPECT_TRUE(kggml::detail::cpu_supports_kleidiai()) << "every Apple silicon core has the dot product instructions";
#endif
    const int32_t expected = compiled && kggml::detail::cpu_supports_kleidiai() ? 1 : 0;
    EXPECT_EQ(kggml_runtime_cpu_kleidiai_active(), expected);
    EXPECT_EQ(kggml_runtime_shutdown(), KGGML_STATUS_OK) << kggml_runtime_last_error();
}

} // namespace
