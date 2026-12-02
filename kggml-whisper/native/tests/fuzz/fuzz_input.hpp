// fuzz_input.hpp - byte consumer and invariant check shared by the kggml-whisper fuzz targets (issue #151).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace kggml::whisper::fuzz {

/// Reads fixed-size little-endian fields from the front of the fuzzer input; past the end every field reads as 0.
class FuzzInput {
public:
    FuzzInput(const uint8_t * data, size_t size) : data_(data), size_(size) {}

    uint8_t u8() { return static_cast<uint8_t>(take(1)); }
    uint16_t u16() { return static_cast<uint16_t>(take(2)); }
    uint32_t u32() { return static_cast<uint32_t>(take(4)); }

    /// A value in [lo, hi] (inclusive).
    int32_t range(int32_t lo, int32_t hi) {
        const auto span = static_cast<uint32_t>(static_cast<int64_t>(hi) - lo + 1);
        return static_cast<int32_t>(lo + static_cast<int64_t>(u32() % span));
    }

    /// The unconsumed rest of the input (the PCM payload).
    const uint8_t * rest() const { return data_ + pos_; }
    size_t remaining() const { return size_ - pos_; }

private:
    uint64_t take(size_t n) {
        uint64_t v = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t b = pos_ < size_ ? data_[pos_++] : 0;
            v |= b << (8 * i);
        }
        return v;
    }

    const uint8_t * data_;
    size_t size_;
    size_t pos_ = 0;
};

/// A violated invariant is a finding: print it and abort so libFuzzer saves the crashing input.
#define KGGML_FUZZ_CHECK(cond)                                                                                         \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::fprintf(stderr, "%s:%d: invariant failed: %s\n", __FILE__, __LINE__, #cond);                          \
            std::abort();                                                                                              \
        }                                                                                                              \
    } while (0)

} // namespace kggml::whisper::fuzz
