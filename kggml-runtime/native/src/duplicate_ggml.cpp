// duplicate_ggml.cpp - see duplicate_ggml.hpp (issue #285).

#include "duplicate_ggml.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <set>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <psapi.h>
#else
#    include <dlfcn.h>
#    if defined(__APPLE__)
#        include <mach-o/dyld.h>
#    else
#        include <link.h>
#    endif
#endif

namespace kggml::runtime {

namespace {

#if defined(_WIN32)
const void * as_address(FARPROC proc) noexcept {
    const void * address = nullptr;
    static_assert(sizeof(address) == sizeof(proc), "function and object pointers differ in size");
    std::memcpy(&address, &proc, sizeof(address));
    return address;
}
#endif

template <typename F>
const void * function_address(F * function) noexcept {
    const void * address = nullptr;
    static_assert(sizeof(address) == sizeof(function), "function and object pointers differ in size");
    std::memcpy(&address, &function, sizeof(address));
    return address;
}

std::vector<std::string> loaded_images() {
    std::vector<std::string> images;
#if defined(_WIN32)
    HANDLE process = GetCurrentProcess();
    std::vector<HMODULE> modules(256);
    DWORD needed = 0;
    for (;;) {
        const auto bytes = static_cast<DWORD>(modules.size() * sizeof(HMODULE));
        if (K32EnumProcessModules(process, modules.data(), bytes, &needed) == 0) return images;
        if (needed <= bytes) break;
        modules.resize(needed / sizeof(HMODULE));
    }
    modules.resize(needed / sizeof(HMODULE));
    for (HMODULE module : modules) {
        char path[MAX_PATH] = {};
        const DWORD length = GetModuleFileNameA(module, path, MAX_PATH);
        if (length > 0 && length < MAX_PATH) images.emplace_back(path, length);
    }
#elif defined(__APPLE__)
    const uint32_t count = _dyld_image_count();
    for (uint32_t i = 0; i < count; ++i) {
        const char * name = _dyld_get_image_name(i);
        if (name == nullptr) continue;
        const std::string path(name);
        // The OS's own libraries and frameworks never carry ggml; skipping them keeps the scan to a few images.
        if (path.rfind("/usr/lib/", 0) == 0 || path.rfind("/System/", 0) == 0) continue;
        images.push_back(path);
    }
#else
    dl_iterate_phdr(
        [](dl_phdr_info * info, size_t, void * data) -> int {
            // The first entry (the executable) has an empty name; the vDSO has no file.
            if (info->dlpi_name != nullptr && info->dlpi_name[0] != '\0') {
                static_cast<std::vector<std::string> *>(data)->emplace_back(info->dlpi_name);
            }
            return 0;
        },
        &images);
#endif
    return images;
}

const void * lookup_loaded_symbol(const std::string & image, const char * symbol) {
#if defined(_WIN32)
    HMODULE module = GetModuleHandleA(image.c_str());
    if (module == nullptr) return nullptr;
    return as_address(GetProcAddress(module, symbol));
#else
    // RTLD_NOLOAD: only an image that is already loaded (this never loads anything).
    void * handle = dlopen(image.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
    if (handle == nullptr) return nullptr;
    const void * address = dlsym(handle, symbol);
    static_cast<void>(dlclose(handle)); // only drops the reference RTLD_NOLOAD took
    return address;
#endif
}

}  // namespace

std::vector<ggml_symbol> own_ggml_symbols() {
    return {
        {"ggml_init", function_address(&ggml_init)},
        {"ggml_backend_reg_count", function_address(&ggml_backend_reg_count)},
    };
}

std::vector<std::string> duplicate_ggml_images(const std::vector<std::string> & images,
                                               const std::vector<ggml_symbol> & own,
                                               const image_symbol_lookup & lookup) {
    std::vector<std::string> duplicates;
    for (const std::string & image : images) {
        const bool other = std::any_of(own.begin(), own.end(), [&](const ggml_symbol & symbol) {
            const void * address = lookup(image, symbol.name);
            return address != nullptr && address != symbol.address;
        });
        if (other) duplicates.push_back(image);
    }
    return duplicates;
}

std::vector<std::string> loaded_duplicate_ggml_images() {
    return duplicate_ggml_images(loaded_images(), own_ggml_symbols(), lookup_loaded_symbol);
}

std::size_t warn_duplicate_ggml_once(const std::function<void(const std::string &)> & warn) {
    static std::mutex mutex;
    static std::set<std::string> reported;
    const std::lock_guard<std::mutex> lock(mutex);
    std::size_t warnings = 0;
    for (const std::string & image : loaded_duplicate_ggml_images()) {
        if (!reported.insert(image).second) continue;
        warn("another copy of ggml is loaded in this process (" + image +
             "): Kggml supports one ggml per app; the second copy doubles memory and GPU runtimes (README.md, "
             "\"One ggml per app\")");
        ++warnings;
    }
    return warnings;
}

}  // namespace kggml::runtime
