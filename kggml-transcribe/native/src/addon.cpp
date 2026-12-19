// addon.cpp - the INTERNAL add-on interface of libkggml_transcribe (kggml_transcribe_addon.h, #403): the registry of
// the transcribe.cpp model families add-on modules registered, which the patched architecture registry
// (cmake/kggml-transcribe-patch.cmake, transcribe::find_arch) consults for a name it does not compile.
#include "addon.hpp"

#include "guard.hpp"
#include "kggml_transcribe_addon.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#include "transcribe-arch.h" // transcribe::Arch (transcribe.cpp src/)

namespace transcribe {
// Declared by the patched src/transcribe-arch.cpp.
const Arch * kggml_transcribe_find_addon_arch(const char * name);
} // namespace transcribe

namespace {

using kggml::transcribe::fail;
using kggml::transcribe::guarded;

// Fixed-size storage keeps the registry small (no allocation): family names and the family list are short.
constexpr size_t kMaxName = 32;
constexpr size_t kMaxList = 256;

/// One registered family. Slots below g_count are immutable once published, so lookups need no lock.
struct Slot {
    std::array<char, kMaxName> name{};
    const transcribe::Arch * arch = nullptr;
};

std::array<Slot, KGGML_TRANSCRIBE_ADDON_MAX_FAMILIES> g_slots{};
std::atomic<size_t> g_count{0};
std::mutex g_register_mutex; // serializes registrations (writers only)
// One family list per registration, never rewritten: a pointer families_csv() returned stays valid.
std::array<std::array<char, kMaxList>, KGGML_TRANSCRIBE_ADDON_MAX_FAMILIES> g_lists{};
std::atomic<const char *> g_families{nullptr}; // nullptr: only the compiled families

/// The Kggml add-on module that provides a transcribe.cpp family, and how it is installed.
struct KnownAddon {
    const char * family;
    const char * coordinate;
    const char * install;
};

constexpr std::array<KnownAddon, 1> kKnownAddons{{
    {"parakeet", "com.donfuldauer:kggml-transcribe-fastconformer", "FastConformer.install()"},
}};

bool compiled_in(const char * family) {
    const size_t length = std::strlen(family);
    for (const char * entry = KGGML_TRANSCRIBE_FAMILIES_STRING; *entry != '\0';) {
        const char * comma = std::strchr(entry, ',');
        const size_t entry_length = comma != nullptr ? static_cast<size_t>(comma - entry) : std::strlen(entry);
        if (entry_length == length && std::strncmp(entry, family, length) == 0) return true;
        if (comma == nullptr) break;
        entry = comma + 1;
    }
    return false;
}

// Messages are cut at the buffer size (snprintf's result is not needed).

/// Version mismatch message: both versions and the remedy.
kggml_status fail_mismatch(const char * what, const char * addon_value, const char * engine_value) {
    std::array<char, 256> message{};
    static_cast<void>(
        std::snprintf(message.data(), message.size(),
                      "the add-on was built for %s %s, this kggml-transcribe has %s: use the same Kggml version "
                      "for kggml-transcribe and its add-ons",
                      what, addon_value, engine_value));
    return fail(KGGML_STATUS_INVALID_ARGUMENT, message.data());
}

} // namespace

namespace transcribe {

const Arch * kggml_transcribe_find_addon_arch(const char * name) {
    if (name == nullptr) return nullptr;
    const size_t count = g_count.load(std::memory_order_acquire);
    for (size_t i = 0; i < count; ++i) {
        if (std::strcmp(g_slots[i].name.data(), name) == 0) return g_slots[i].arch;
    }
    return nullptr;
}

} // namespace transcribe

namespace kggml::transcribe {

const char * families_csv() noexcept {
    const char * registered = g_families.load(std::memory_order_acquire);
    return registered != nullptr ? registered : KGGML_TRANSCRIBE_FAMILIES_STRING;
}

std::string missing_addon_hint(const std::string & architecture) {
    for (const KnownAddon & addon : kKnownAddons) {
        if (architecture == addon.family) {
            return std::string("the ") + addon.family + " model family needs the add-on " + addon.coordinate +
                   " (add the dependency and call " + addon.install + " before loading the model)";
        }
    }
    return "";
}

} // namespace kggml::transcribe

extern "C" {

KGGML_TRANSCRIBE_API int32_t kggml_transcribe_addon_interface(void) {
    return KGGML_TRANSCRIBE_ADDON_INTERFACE;
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_addon_register_family(int32_t interface_version,
                                                                         const char * kggml_version,
                                                                         const char * family, const void * arch) {
    return guarded(__func__, [&]() -> kggml_status {
        if (interface_version != KGGML_TRANSCRIBE_ADDON_INTERFACE) {
            const std::string addon = std::to_string(interface_version);
            const std::string engine = std::to_string(KGGML_TRANSCRIBE_ADDON_INTERFACE);
            return fail_mismatch("add-on interface", addon.c_str(), engine.c_str());
        }
        if (kggml_version == nullptr || std::strcmp(kggml_version, kggml_transcribe_version()) != 0) {
            return fail_mismatch("Kggml", kggml_version != nullptr ? kggml_version : "(null)",
                                 kggml_transcribe_version());
        }
        if (family == nullptr || family[0] == '\0' || arch == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "family is NULL or empty, or arch is NULL");
        }
        const size_t length = std::strlen(family);
        if (length >= kMaxName) return fail(KGGML_STATUS_INVALID_ARGUMENT, "the family name is too long");
        const auto * table = static_cast<const ::transcribe::Arch *>(arch);
        std::array<char, 160> message{};
        const std::lock_guard<std::mutex> lock(g_register_mutex);
        if (const ::transcribe::Arch * known = ::transcribe::kggml_transcribe_find_addon_arch(family);
            known != nullptr) {
            if (known == table) return KGGML_STATUS_OK;
            static_cast<void>(std::snprintf(message.data(), message.size(),
                                            "another add-on already registered the model family %s", family));
            return fail(KGGML_STATUS_INVALID_ARGUMENT, message.data());
        }
        if (compiled_in(family)) {
            static_cast<void>(std::snprintf(message.data(), message.size(),
                                            "the model family %s is compiled into kggml-transcribe", family));
            return fail(KGGML_STATUS_INVALID_ARGUMENT, message.data());
        }
        const size_t count = g_count.load(std::memory_order_relaxed);
        std::array<char, kMaxList> & list = g_lists[count < g_lists.size() ? count : 0];
        const char * current = kggml::transcribe::families_csv();
        if (count >= g_slots.size() || std::strlen(current) + 1 + length >= list.size()) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "too many model families registered");
        }
        static_cast<void>(std::snprintf(list.data(), list.size(), "%s,%s", current, family));
        std::memcpy(g_slots[count].name.data(), family, length + 1);
        g_slots[count].arch = table;
        g_count.store(count + 1, std::memory_order_release);
        g_families.store(list.data(), std::memory_order_release);
        return KGGML_STATUS_OK;
    });
}

} // extern "C"
