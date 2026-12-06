// duplicate_ggml.hpp - detection of a second ggml loaded into the process (issue #285; internal, not part of the C ABI).
//
// Kggml ships exactly one ggml per app (README.md, "One ggml per app"). A second, dynamically loaded copy (another SDK's
// libggml, a separate llama.cpp package, ...) is isolated by two-level namespaces / RTLD_LOCAL and mostly works, but
// doubles memory and GPU runtimes, so kggml_runtime_init warns about it once: every loaded image is asked for a few
// ggml symbols (dlopen(RTLD_NOLOAD) + dlsym on Apple, Android and Linux; GetProcAddress on Windows), and an image that
// resolves one of them to another address than this runtime's own ggml holds another copy. Copies built with hidden
// visibility, and a static copy whose objects resolve against this ggml, are invisible to the scan.
#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace kggml::runtime {

/// One ggml symbol this runtime uses and the address of its own definition.
struct ggml_symbol {
    const char * name;
    const void * address;
};

/// The ggml symbols compared (ggml_init, ggml_backend_reg_count) with this runtime's own addresses.
std::vector<ggml_symbol> own_ggml_symbols();

/// Resolves a symbol in one loaded image (dlsym / GetProcAddress); nullptr when the image does not provide it.
using image_symbol_lookup = std::function<const void *(const std::string & image, const char * symbol)>;

/// The images (in `images` order) that resolve any of `own` to a non-null address other than its own one.
std::vector<std::string> duplicate_ggml_images(const std::vector<std::string> & images,
                                               const std::vector<ggml_symbol> & own,
                                               const image_symbol_lookup & lookup);

/// The images that hold another ggml among those loaded in this process right now (platform scan).
std::vector<std::string> loaded_duplicate_ggml_images();

/// Calls `warn` once per process for every image found by loaded_duplicate_ggml_images() that was not reported
/// before, with a message naming it. Returns the number of new warnings. Thread-safe.
std::size_t warn_duplicate_ggml_once(const std::function<void(const std::string &)> & warn);

}  // namespace kggml::runtime
