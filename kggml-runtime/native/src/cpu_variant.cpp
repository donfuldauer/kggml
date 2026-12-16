// CPU backend variant choice (cpu_variant.hpp).
#include "cpu_variant.hpp"

#include <cstring>

namespace kggml::runtime {

namespace {

int best_index(const std::vector<cpu_variant_candidate> & candidates, const char * must_contain) noexcept {
    int best = -1;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const cpu_variant_candidate & c = candidates[i];
        if (c.score <= 0) continue;
        if (must_contain != nullptr && std::strstr(c.name.c_str(), must_contain) == nullptr) continue;
        if (best < 0 || c.score > candidates[static_cast<size_t>(best)].score) best = static_cast<int>(i);
    }
    return best;
}

} // namespace

cpu_variant_choice choose_cpu_variant(const std::vector<cpu_variant_candidate> & candidates,
                                      const char * override_substr) noexcept {
    cpu_variant_choice choice;
    if (override_substr != nullptr && *override_substr != '\0') {
        choice.index = best_index(candidates, override_substr);
        if (choice.index >= 0) return choice;
        choice.override_ignored = true;
    }
    choice.index = best_index(candidates, nullptr);
    return choice;
}

cpu_variant_choice load_cpu_variant(std::vector<cpu_variant_candidate> & candidates, const char * override_substr,
                                    const std::function<bool(size_t)> & load) {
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
