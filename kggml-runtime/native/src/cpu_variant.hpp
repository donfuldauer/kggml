// Which ggml CPU backend module the runtime loads (internal; not part of the C ABI). Issue #159.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace kggml::runtime {

/// Environment variable naming a CPU variant to prefer (a substring of its file name, e.g. "armv8.2_2"), for
/// benchmarks. Honored only when that variant is supported on this CPU (score > 0).
inline constexpr const char * kCpuVariantEnv = "KGGML_CPU_VARIANT";

/// One ggml CPU backend module found next to the runtime.
struct cpu_variant_candidate {
    std::string name; ///< file name, e.g. "libggml-cpu-android_armv8.6_1.so"
    int score = 0;    ///< ggml_backend_score(): 0 = not supported on this CPU (or the module failed to load)
};

/// Result of choose_cpu_variant.
struct cpu_variant_choice {
    int index = -1;                ///< chosen candidate, or -1 when none is supported
    bool override_ignored = false; ///< `override_substr` was set but matched no supported candidate
};

/// Picks the CPU backend to load: the supported candidate (score > 0) with the highest score, the first one on a
/// tie. When `override_substr` is non-empty (kCpuVariantEnv), the highest-scoring supported candidate whose name
/// contains it wins instead; if none does, the normal choice is made and `override_ignored` is set.
cpu_variant_choice choose_cpu_variant(const std::vector<cpu_variant_candidate> & candidates,
                                      const char * override_substr) noexcept;

/// Registers the candidate choose_cpu_variant picks with `load` (true = registered). When that fails, the candidate is
/// marked unsupported (score 0) and the next choice is loaded instead, so a module that cannot be registered falls
/// back to the next best supported one. `index` is the registered candidate, -1 when none is supported or every
/// supported one failed to load; `override_ignored` is that of the first choice.
/// A template so that builds which never call it (only KGGML_CPU_BACKEND_DL does) carry no code for it.
template <typename Load>
cpu_variant_choice load_cpu_variant(std::vector<cpu_variant_candidate> & candidates, const char * override_substr,
                                    const Load & load) {
    const cpu_variant_choice first = choose_cpu_variant(candidates, override_substr);
    cpu_variant_choice choice = first;
    while (choice.index >= 0 && !load(static_cast<size_t>(choice.index))) {
        candidates[static_cast<size_t>(choice.index)].score = 0; // could not be registered: no longer a candidate
        choice = choose_cpu_variant(candidates, override_substr);
    }
    choice.override_ignored = first.override_ignored;
    return choice;
}

} // namespace kggml::runtime
