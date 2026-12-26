// model_source.hpp - INTERNAL, header-only random access to a model that is not a file path (#418): a byte range of an
// open file descriptor (an uncompressed Android asset, a document of the Storage Access Framework) or a caller-owned
// buffer. Used by kggml_whisper (whisper_model_loader) and kggml_llama (GGUF pre-check and FILE * adapter).
//
// A descriptor is only ever read with pread(), so its file offset - shared with every dup() of it, e.g. the
// application's own ParcelFileDescriptor - is neither used nor moved, and several loads may read one descriptor at once.
//
// NOT a public header (see ffi_guard.hpp). Everything here has hidden visibility in each library that includes it.
#pragma once

#include "kggml_runtime.h" // kggml_status

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <sys/types.h>
#    include <unistd.h>
#endif

namespace kggml::source {

/// `length` of a descriptor range that ends at the end of the file.
constexpr int64_t kToEnd = -1;

/// A file descriptor owned by this object (-1 = none).
class UniqueFd {
public:
    UniqueFd() = default;
    explicit UniqueFd(int fd) noexcept : fd_(fd) {}
    ~UniqueFd() { reset(); }
    UniqueFd(const UniqueFd &) = delete;
    UniqueFd & operator=(const UniqueFd &) = delete;
    UniqueFd(UniqueFd && other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    UniqueFd & operator=(UniqueFd && other) noexcept {
        if (this != &other) {
            reset();
            fd_ = std::exchange(other.fd_, -1);
        }
        return *this;
    }

    [[nodiscard]] int get() const noexcept { return fd_; }
    [[nodiscard]] int release() noexcept { return std::exchange(fd_, -1); }

private:
    void reset() noexcept {
#if !defined(_WIN32)
        if (fd_ >= 0) static_cast<void>(::close(fd_)); // read-only: a failing close() cannot lose data
#endif
        fd_ = -1;
    }

    int fd_ = -1;
};

/// Status and message of an opened source; `message` is empty when `status` is KGGML_STATUS_OK.
struct Result {
    kggml_status status = KGGML_STATUS_OK;
    std::string message;

    [[nodiscard]] bool ok() const noexcept { return status == KGGML_STATUS_OK; }
};

/// The text of an errno value (std::strerror() is not thread-safe).
inline std::string error_text(int error) {
    return std::generic_category().message(error);
}

/// Duplicates `fd` (close-on-exec) into `out`.
inline Result duplicate_fd(int fd, UniqueFd & out) {
    if (fd < 0) return {KGGML_STATUS_INVALID_ARGUMENT, "file descriptor " + std::to_string(fd) + " is negative"};
#if defined(_WIN32)
    static_cast<void>(out);
    return {KGGML_STATUS_INVALID_ARGUMENT, "loading a model from a file descriptor is not supported on Windows"};
#else
    UniqueFd copy(::fcntl(fd, F_DUPFD_CLOEXEC, 0)); // NOLINT(cppcoreguidelines-pro-type-vararg): POSIX API
    if (copy.get() < 0) {
        const int error = errno;
        return {KGGML_STATUS_MODEL_LOAD_FAILED,
                "cannot duplicate file descriptor " + std::to_string(fd) + ": " + error_text(error)};
    }
    out = std::move(copy);
    return {};
#endif
}

/// Read-only random access to the bytes of a model: a range of a descriptor or a buffer that outlives the reader.
class ModelReader {
public:
    /// Opens `length` bytes (kToEnd = up to the end of the file) at `offset` of `fd`, which must be a readable regular
    /// file holding the whole range. The reader keeps its own duplicate of `fd`.
    static Result open_fd(int fd, int64_t offset, int64_t length, ModelReader & out) {
        if (offset < 0) return {KGGML_STATUS_INVALID_ARGUMENT, "offset " + std::to_string(offset) + " is negative"};
        if (length != kToEnd && length <= 0) {
            return {KGGML_STATUS_INVALID_ARGUMENT, "length " + std::to_string(length) + " is not positive"};
        }
        UniqueFd copy;
        if (Result r = duplicate_fd(fd, copy); !r.ok()) return r;
#if defined(_WIN32)
        static_cast<void>(out);
        return {KGGML_STATUS_INVALID_ARGUMENT, "file descriptors are not supported on Windows"};
#else
        const std::string name = "file descriptor " + std::to_string(fd);
        struct stat info {};
        if (::fstat(copy.get(), &info) != 0) {
            const int error = errno;
            return {KGGML_STATUS_MODEL_LOAD_FAILED, "cannot inspect " + name + ": " + error_text(error)};
        }
        if (!S_ISREG(info.st_mode)) {
            return {KGGML_STATUS_MODEL_LOAD_FAILED,
                    name + " is not a regular file (a pipe or a streamed document cannot be read at an offset)"};
        }
        const int flags = ::fcntl(copy.get(), F_GETFL); // NOLINT(cppcoreguidelines-pro-type-vararg): POSIX API
        if (flags < 0 || (flags & O_ACCMODE) == O_WRONLY) {
            return {KGGML_STATUS_MODEL_LOAD_FAILED, name + " is not open for reading"};
        }
        const auto file_size = static_cast<int64_t>(info.st_size);
        const int64_t available = file_size - std::min(offset, file_size);
        if (available == 0 || length > available) {
            const std::string wanted = length == kToEnd ? std::string("a model") : std::to_string(length) + " bytes";
            return {KGGML_STATUS_MODEL_LOAD_FAILED, name + " is truncated: " + wanted + " at offset " +
                                                        std::to_string(offset) + " of a file of " +
                                                        std::to_string(file_size) + " bytes"};
        }
        out = ModelReader();
        out.fd_ = std::move(copy);
        out.offset_ = offset;
        out.size_ = static_cast<uint64_t>(length == kToEnd ? available : length);
        return {};
#endif
    }

    /// Reads from the `size` bytes at `data`, which must stay valid and unchanged while the reader is used.
    static Result open_memory(const void * data, size_t size, ModelReader & out) {
        if (data == nullptr || size == 0) return {KGGML_STATUS_INVALID_ARGUMENT, "the model buffer is NULL or empty"};
        out = ModelReader();
        out.data_ = static_cast<const char *>(data);
        out.size_ = size;
        return {};
    }

    [[nodiscard]] uint64_t size() const noexcept { return size_; }
    /// The descriptor (owned by the reader), or -1 for a buffer.
    [[nodiscard]] int fd() const noexcept { return fd_.get(); }
    /// Where the model starts in the descriptor's file.
    [[nodiscard]] int64_t offset() const noexcept { return offset_; }
    /// errno of the first failed read (0 = none). A file that shrank after it was opened reports EIO.
    [[nodiscard]] int error() const noexcept { return error_; }

    /// Copies up to `n` bytes at `position` of the model into `out`; fewer only at the end of the model or after a read
    /// error (error()).
    size_t read_at(uint64_t position, void * out, size_t n) noexcept {
        if (position >= size_) return 0;
        const auto want = static_cast<size_t>(std::min<uint64_t>(n, size_ - position));
        if (data_ != nullptr) {
            std::memcpy(out, data_ + position, want);
            return want;
        }
        return read_fd(position, static_cast<char *>(out), want);
    }

private:
    size_t read_fd(uint64_t position, char * out, size_t n) noexcept {
#if defined(_WIN32)
        static_cast<void>(position);
        static_cast<void>(out);
        static_cast<void>(n);
        return 0;
#else
        constexpr size_t kMaxRead = size_t{1} << 30; // Apple's pread() refuses more than INT_MAX bytes
        size_t done = 0;
        while (done < n) {
            const auto at = static_cast<off_t>(static_cast<uint64_t>(offset_) + position + done);
            const ssize_t got = ::pread(fd_.get(), out + done, std::min(n - done, kMaxRead), at);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) {
                if (error_ == 0) error_ = got < 0 ? errno : EIO;
                break;
            }
            done += static_cast<size_t>(got);
        }
        return done;
#endif
    }

    UniqueFd fd_;
    int64_t offset_ = 0;
    const char * data_ = nullptr;
    uint64_t size_ = 0;
    int error_ = 0;
};

/// Read-ahead in front of a ModelReader: model headers and vocabularies are read a few bytes at a time.
class BufferedReader {
public:
    explicit BufferedReader(ModelReader & reader) : reader_(&reader) {}

    [[nodiscard]] const ModelReader & source() const noexcept { return *reader_; }

    size_t read_at(uint64_t position, void * out, size_t n) {
        if (n >= kBlock) return reader_->read_at(position, out, n);
        auto * to = static_cast<char *>(out);
        size_t done = 0;
        while (done < n) {
            const uint64_t at = position + done;
            if (at < start_ || at >= start_ + filled_) {
                block_.resize(kBlock);
                start_ = at;
                filled_ = reader_->read_at(at, block_.data(), kBlock);
                if (filled_ == 0) break;
            }
            const auto from = static_cast<size_t>(at - start_);
            const size_t count = std::min(n - done, filled_ - from);
            std::memcpy(to + done, block_.data() + from, count);
            done += count;
        }
        return done;
    }

private:
    static constexpr size_t kBlock = size_t{64} * 1024;

    ModelReader * reader_;
    std::vector<char> block_;
    uint64_t start_ = 0;
    size_t filled_ = 0;
};

} // namespace kggml::source
