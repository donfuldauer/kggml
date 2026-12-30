// non_ascii_copy.hpp - TESTS ONLY: a copy of a fixture under a path with non-ASCII characters (#524).
#pragma once

#include <kggml/utf8_path.hpp>

#include <chrono>
#include <filesystem>
#include <string>
#include <system_error>

namespace kggml::test {

/// Copies `source` (a path in the native narrow encoding, as gtest's TempDir() gives it) to
/// `<temp dir>/kggml-<n>/<é日>/<é日><extension>`; deleted with the object. On Windows no ANSI code page holds both
/// characters, so only code that takes the path as UTF-8 opens the copy.
class NonAsciiCopy {
public:
    explicit NonAsciiCopy(const std::string & source) {
        const std::string name = "\xC3\xA9\xE6\x97\xA5"; // é日 in UTF-8
        const std::filesystem::path from(source);
        const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
        dir_ = std::filesystem::temp_directory_path() / ("kggml-" + std::to_string(unique));
        std::filesystem::create_directories(dir_ / utf8_path(name));
        const std::filesystem::path copy = dir_ / utf8_path(name) / utf8_path(name + from.extension().string());
        std::filesystem::copy_file(from, copy);
        const auto utf8 = copy.u8string();
        path_.assign(utf8.begin(), utf8.end());
    }
    ~NonAsciiCopy() {
        std::error_code ignored;
        std::filesystem::remove_all(dir_, ignored);
    }
    NonAsciiCopy(const NonAsciiCopy &) = delete;
    NonAsciiCopy & operator=(const NonAsciiCopy &) = delete;

    /// The copy's path in UTF-8, as the C ABI takes it.
    [[nodiscard]] const std::string & path() const { return path_; }

private:
    std::filesystem::path dir_;
    std::string path_;
};

} // namespace kggml::test
