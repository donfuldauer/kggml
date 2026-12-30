// sd_utf8_paths.hpp - UTF-8 model paths in stable-diffusion.cpp's own sources (#524).
//
// Force-included into every stable-diffusion.cpp source by cmake/kggml-sd-shims.cmake, also for :kggml-upscaler. Upstream
// opens model files with std::ifstream(std::string), which on Windows reads the name in the process's ANSI code page:
// a UTF-8 path with other characters than ASCII names a missing file. There, `ifstream` in those sources is a stream
// that takes UTF-8 names; the Windows API calls of util.cpp are patched to their wide versions with kggml::utf8_path()
// (kggml_sd_patch_utf8_paths() in cmake/kggml-sd-patch.cmake). Everywhere else nothing changes.
#pragma once

#include <kggml/utf8_path.hpp>

#ifdef _WIN32
// Every standard header that names std::ifstream, before the macro below.
#    include <fstream>
#    include <iosfwd>
#    include <string>

namespace kggml::diffusion {

class Utf8IfStream : public std::ifstream {
public:
    Utf8IfStream() = default;
    explicit Utf8IfStream(const std::string & path, std::ios_base::openmode mode = std::ios_base::in)
        : std::ifstream(utf8_path(path), mode) {}
    void open(const std::string & path, std::ios_base::openmode mode = std::ios_base::in) {
        std::ifstream::open(utf8_path(path), mode);
    }
};

} // namespace kggml::diffusion

namespace std { // NOLINT(cert-dcl58-cpp): upstream writes `std::ifstream`, which the macro turns into this name
using kggml_utf8_ifstream = ::kggml::diffusion::Utf8IfStream;
}
#    define ifstream kggml_utf8_ifstream
#endif
