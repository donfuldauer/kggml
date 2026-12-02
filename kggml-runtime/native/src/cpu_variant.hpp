// Choice of the ggml CPU backend module to load (internal; not part of the C ABI).
//
// Android builds every ggml CPU variant as a runtime-loaded backend module (libggml-cpu-android_armv8.0_1.so ...
// armv9.2_2). Each one exports ggml_backend_score(): 0 when the running CPU lacks a feature the module was compiled for,
// otherwise a value that grows with the features it uses. kggml_runtime_load_cpu_backend() scores every module and
// loads the best; this file holds the pure selection rule so host tests can check it without the modules.
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace kggml::runtime {

/// Environment variable naming a CPU variant to prefer (a substring of its file name, e.g. "armv8.2_1"), for benchmarks.
/// Honoured only when that variant scores above 0 on this device; otherwise it is ignored with a warning.
inline constexpr const char * kCpuVariantEnv = "KGGML_CPU_VARIANT";

/// Result of choose_cpu_variant.
struct cpu_variant_choice {
    int index = -1;        ///< chosen candidate, or -1 when none scores above 0
    int score = 0;         ///< its score
    bool forced = false;   ///< chosen because of the override
    std::string warning;   ///< non-empty when the override was given but could not be honoured
};

/// Picks the candidate with the highest score above 0 (the first one on ties), or the first candidate whose name
/// contains `override_substring` (nullptr / "" = none) when that one scores above 0. `score_of(i)` returns the score
/// of candidate i, or a negative value when it cannot be loaded at all; it is called once per candidate.
cpu_variant_choice choose_cpu_variant(const std::vector<std::string> & candidates,
                                      const std::function<int(size_t)> & score_of,
                                      const char * override_substring);

} // namespace kggml::runtime
