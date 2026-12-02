#include "cpu_variant.hpp"

namespace kggml::runtime {

cpu_variant_choice choose_cpu_variant(const std::vector<std::string> & candidates,
                                      const std::function<int(size_t)> & score_of,
                                      const char * override_substring) {
    const bool has_override = override_substring != nullptr && *override_substring != '\0';
    cpu_variant_choice best;
    int forced_index = -1;
    int forced_score = 0;
    bool override_matched = false;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const int score = score_of(i);
        const bool matches = has_override && candidates[i].find(override_substring) != std::string::npos;
        if (matches) override_matched = true;
        if (score <= 0) continue;
        if (matches && forced_index < 0) {
            forced_index = static_cast<int>(i);
            forced_score = score;
        }
        if (score > best.score) {
            best.index = static_cast<int>(i);
            best.score = score;
        }
    }
    if (forced_index >= 0) {
        best.index = forced_index;
        best.score = forced_score;
        best.forced = true;
    } else if (has_override) {
        best.warning = std::string(kCpuVariantEnv) + "=" + override_substring +
                       (override_matched ? " is not supported by this CPU; ignored"
                                         : " matches no ggml CPU backend module; ignored");
    }
    return best;
}

} // namespace kggml::runtime
