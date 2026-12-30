// utf8_path.hpp - std::filesystem paths from the UTF-8 strings of the Kggml C ABI (#524).
//
// On Windows std::filesystem::path(const char *) and std::fopen() read a narrow string in the process's ANSI code
// page, so "D:\modèles\model.gguf" in UTF-8 names another (missing) file. Build paths with utf8_path() and open
// files with ggml_fopen(), which converts UTF-8 itself. Everywhere else both take the bytes as they are.
#pragma once

#include <filesystem>
#include <string>

namespace kggml {

inline std::filesystem::path utf8_path(const std::string & utf8) {
#ifdef _WIN32
    return std::filesystem::u8path(utf8);
#else
    return {utf8};
#endif
}

} // namespace kggml
