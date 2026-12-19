// cpu_kleidiai.cpp - whether Arm KleidiAI kernels run in the registered ggml CPU backend (#412).
#include "cpu_kleidiai.hpp"

#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
// ggml's own run-time CPU feature probe (static inline, ggml/src), the one ggml-cpu/kleidiai/kleidiai.cpp chooses its
// kernels with: getauxval on Linux / Android, sysctl on Apple, IsProcessorFeaturePresent on Windows.
#    if defined(_WIN32) && !defined(WIN32_LEAN_AND_MEAN)
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include "ggml-feats.h"
#endif

namespace kggml::detail {

bool backend_has_feature(const ggml_backend_feature * features, const char * name) noexcept {
    if (features == nullptr || name == nullptr) return false;
    for (const ggml_backend_feature * f = features; f->name != nullptr; ++f) {
        if (std::strcmp(f->name, name) == 0) {
            return f->value == nullptr || std::strcmp(f->value, "0") != 0;
        }
    }
    return false;
}

bool cpu_supports_kleidiai() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    const ggml_feats_arch64_runtime_t features = ggml_feats_get_arch64_runtime();
    // Every kernel in ggml-cpu/kleidiai/kernels.cpp requires CPU_FEATURE_DOTPROD, CPU_FEATURE_SME or CPU_FEATURE_SME2.
    return features.has_dotprod || features.has_sme || features.has_sme2;
#else
    return false;
#endif
}

bool kleidiai_active(ggml_backend_reg_t reg) noexcept {
    if (reg == nullptr) return false;
    auto * get_features = reinterpret_cast<ggml_backend_get_features_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features"));
    if (get_features == nullptr) return false;
    return backend_has_feature(get_features(reg), "KLEIDIAI") && cpu_supports_kleidiai();
}

} // namespace kggml::detail
