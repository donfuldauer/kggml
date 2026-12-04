#include "device_policy.hpp"

#include <cctype>
#include <cstring>

namespace kggml::runtime {

namespace {

bool contains_ignore_case(const char * haystack, const char * needle) noexcept {
    const size_t n = std::strlen(needle);
    for (const char * p = haystack; *p != '\0'; ++p) {
        size_t i = 0;
        while (i < n && p[i] != '\0' &&
               std::tolower(static_cast<unsigned char>(p[i])) == std::tolower(static_cast<unsigned char>(needle[i]))) {
            ++i;
        }
        if (i == n) return true;
    }
    return false;
}

} // namespace

bool vulkan_device_allowed(const char * description, const char * allow_env) noexcept {
    if (description == nullptr) return true;
    const bool powervr =
        contains_ignore_case(description, "PowerVR") || contains_ignore_case(description, "Imagination");
    if (!powervr) return true;
    return allow_env != nullptr && std::strcmp(allow_env, "1") == 0;
}

const char * metal_device_exclusion(bool simulator, std::size_t recommended_max_working_set,
                                    const char * allow_env) noexcept {
    if (allow_env != nullptr && std::strcmp(allow_env, "1") == 0) return nullptr;
    if (simulator) {
        return "the iOS simulator's Metal device aborts on ggml's buffer allocations and computes wrong results";
    }
    if (recommended_max_working_set == 0) return "the Metal device reports recommendedMaxWorkingSetSize = 0";
    return nullptr;
}

} // namespace kggml::runtime
