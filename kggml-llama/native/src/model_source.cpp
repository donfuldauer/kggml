// model_source.cpp - GGUF models from a descriptor range or a buffer (#418).
//
// llama.cpp loads such a model only from a FILE *. Two kinds are used:
//   - for a memory mapping, a FILE over the real file positioned at the model (llama.cpp maps fileno() and adds the
//     position). A FILE reads through the file offset, which a dup() shares with the application's descriptor, so the
//     file is opened again where the system allows it; where it does not (e.g. a document of another application's
//     storage), the shared offset is used under a process-wide lock and restored afterwards.
//   - to read the weights into memory, a FILE whose callbacks read the range through ModelReader (pread() / memcpy).
//     Windows has no such FILE: a buffer goes through a temporary file that is deleted when it is closed.
#include "model_source.hpp"

#include "kggml_runtime.h"

#include "ggml-backend.h"
#include "gguf.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#if !defined(_WIN32)
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif
#if defined(__APPLE__)
#    include <array>
#    include <sys/param.h>
#endif

namespace kggml::llama {

namespace {

using source::ModelReader;
using source::Result;
using source::UniqueFd;

#if defined(KGGML_LLAMA_TEST_HOOKS)
std::atomic<bool> g_no_reopen{false};
thread_local bool t_last_load_mapped = false;
#endif

struct FileCloser {
    // Read-only (or temporary) files: a failing fclose() cannot lose data.
    void operator()(std::FILE * f) const noexcept { static_cast<void>(std::fclose(f)); }
};
using FilePtr = std::unique_ptr<std::FILE, FileCloser>;

struct GgufDeleter {
    void operator()(gguf_context * g) const noexcept { gguf_free(g); }
};

Result load_failed(std::string message) {
    return {KGGML_STATUS_MODEL_LOAD_FAILED, std::move(message)};
}

#if defined(_WIN32)

/// A temporary file (deleted on close) holding the model.
Result open_for_reading(ModelReader & reader, FilePtr & out) {
    std::FILE * raw = nullptr;
    if (tmpfile_s(&raw) != 0 || raw == nullptr) return load_failed("cannot create a temporary file for the model");
    FilePtr file(raw);
    constexpr size_t kChunk = size_t{1} << 20;
    std::string chunk(kChunk, '\0');
    uint64_t position = 0;
    while (position < reader.size()) {
        const size_t n = reader.read_at(position, chunk.data(), chunk.size());
        if (n == 0 || std::fwrite(chunk.data(), 1, n, file.get()) != n) {
            return load_failed("cannot write the model to a temporary file");
        }
        position += n;
    }
    if (std::fflush(file.get()) != 0 || std::fseek(file.get(), 0, SEEK_SET) != 0) {
        return load_failed("cannot write the model to a temporary file");
    }
    out = std::move(file);
    return {};
}

#else

/// The position of a FILE over a ModelReader.
struct Cookie {
    ModelReader * reader = nullptr;
    int64_t position = 0;

    int64_t read(char * out, size_t n) noexcept {
        const size_t got = reader->read_at(static_cast<uint64_t>(position), out, n);
        if (got == 0 && reader->error() != 0) {
            errno = reader->error();
            return -1;
        }
        position += static_cast<int64_t>(got);
        return static_cast<int64_t>(got);
    }

    /// The new position, or -1 (errno EINVAL).
    int64_t seek(int64_t offset, int whence) noexcept {
        int64_t base = 0;
        if (whence == SEEK_CUR) base = position;
        if (whence == SEEK_END) base = static_cast<int64_t>(reader->size());
        if (offset < -base || offset > std::numeric_limits<int64_t>::max() - base) {
            errno = EINVAL;
            return -1;
        }
        position = base + offset;
        return position;
    }
};

/// A FILE that reads `cookie`, which must outlive it.
Result open_for_reading(Cookie & cookie, FilePtr & out) {
#    if defined(__APPLE__) || defined(__BIONIC__)
    std::FILE * file = funopen(
        &cookie,
        [](void * c, char * buf, int n) -> int {
            return static_cast<int>(static_cast<Cookie *>(c)->read(buf, static_cast<size_t>(n)));
        },
        nullptr,
        [](void * c, fpos_t offset, int whence) -> fpos_t {
            return static_cast<fpos_t>(static_cast<Cookie *>(c)->seek(static_cast<int64_t>(offset), whence));
        },
        nullptr);
#    else
    cookie_io_functions_t io{};
    io.read = [](void * c, char * buf, size_t n) -> ssize_t {
        return static_cast<ssize_t>(static_cast<Cookie *>(c)->read(buf, n));
    };
    io.seek = [](void * c, off64_t * offset, int whence) -> int {
        const int64_t position = static_cast<Cookie *>(c)->seek(*offset, whence);
        if (position < 0) return -1;
        *offset = position;
        return 0;
    };
    std::FILE * file = fopencookie(&cookie, "rb", io);
#    endif
    if (file == nullptr) return load_failed(std::string("cannot open a stream: ") + source::error_text(errno));
    out.reset(file);
    // The header is read a few bytes at a time and the tensors in large blocks.
    constexpr size_t kBuffer = size_t{256} * 1024;
    static_cast<void>(std::setvbuf(file, nullptr, _IOFBF, kBuffer)); // only an optimisation
    return {};
}

/// Opens the file behind `fd` again, with a file offset of its own; -1 when the system refuses.
UniqueFd reopen(int fd) {
#    if defined(KGGML_LLAMA_TEST_HOOKS)
    if (g_no_reopen.load(std::memory_order_relaxed)) return UniqueFd();
#    endif
#    if defined(__APPLE__)
    std::array<char, MAXPATHLEN> path{};
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg): POSIX API
    if (::fcntl(fd, F_GETPATH, path.data()) != 0) return UniqueFd();
    const std::string name = path.data();
#    else
    const std::string name = "/proc/self/fd/" + std::to_string(fd);
#    endif
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg): POSIX API
    UniqueFd again(::open(name.c_str(), O_RDONLY | O_CLOEXEC));
    struct stat before {};
    struct stat after {};
    if (again.get() < 0 || ::fstat(fd, &before) != 0 || ::fstat(again.get(), &after) != 0 ||
        before.st_dev != after.st_dev || before.st_ino != after.st_ino) {
        return UniqueFd();
    }
    return again;
}

/// Whether the file system behind `fd` supports the mapping llama.cpp makes.
bool can_map(int fd) {
    void * page = ::mmap(nullptr, 1, PROT_READ, MAP_SHARED, fd, 0);
    if (page == MAP_FAILED) return false;
    static_cast<void>(::munmap(page, 1));
    return true;
}

/// Serializes loads that move a file offset shared with the application's descriptor.
std::mutex & shared_offset_mutex() {
    static std::mutex mutex;
    return mutex;
}

/// Puts the file offset of a descriptor back when it goes out of scope.
class OffsetRestorer {
public:
    explicit OffsetRestorer(int fd) : fd_(fd), offset_(::lseek(fd, 0, SEEK_CUR)) {}
    ~OffsetRestorer() {
        if (offset_ >= 0) static_cast<void>(::lseek(fd_, offset_, SEEK_SET));
    }
    OffsetRestorer(const OffsetRestorer &) = delete;
    OffsetRestorer & operator=(const OffsetRestorer &) = delete;
    OffsetRestorer(OffsetRestorer &&) = delete;
    OffsetRestorer & operator=(OffsetRestorer &&) = delete;

private:
    int fd_;
    off_t offset_;
};

/// Loads the model through a FILE over `fd` (consumed), positioned at the model.
llama_model * load_positioned(UniqueFd fd, int64_t offset, const llama_model_params & params, Result & out) {
    FilePtr file(::fdopen(fd.get(), "rb"));
    if (!file) {
        out = load_failed(std::string("cannot open a stream: ") + source::error_text(errno));
        return nullptr;
    }
    static_cast<void>(fd.release()); // fclose() closes it
    if (::fseeko(file.get(), static_cast<off_t>(offset), SEEK_SET) != 0) {
        out = load_failed(std::string("cannot seek to the model: ") + source::error_text(errno));
        return nullptr;
    }
    return llama_model_load_from_file_ptr(file.get(), params);
}

/// Loads a memory-mapped model.
llama_model * load_mapped(const ModelReader & reader, const llama_model_params & params, Result & out) {
    if (UniqueFd own = reopen(reader.fd()); own.get() >= 0) {
        return load_positioned(std::move(own), reader.offset(), params, out);
    }
    UniqueFd shared;
    if (out = source::duplicate_fd(reader.fd(), shared); !out.ok()) return nullptr;
    const std::lock_guard<std::mutex> lock(shared_offset_mutex());
    const OffsetRestorer restorer(reader.fd()); // after the FILE is closed: fclose() may move the offset too
    return load_positioned(std::move(shared), reader.offset(), params, out);
}

/// Why the model cannot be memory-mapped as `params` ask, or "".
std::string mmap_obstacle(const ModelReader & reader, const GgufLayout & layout, const llama_model_params & params) {
    const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
    if ((static_cast<uint64_t>(reader.offset()) + layout.data_offset) % alignment != 0) {
        return "it does not start at a multiple of " + std::to_string(alignment) + " bytes in the file";
    }
    if (params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK && reader.offset() != 0) {
        return "pinning would also pin the part of the file before it";
    }
    if (!can_map(reader.fd())) return "the file cannot be mapped";
    return {};
}

#endif // !_WIN32

bool wants_mmap(const llama_model_params & params) {
    return params.load_mode == LLAMA_LOAD_MODE_MMAP || params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK;
}

} // namespace

Result check_gguf(ModelReader & reader, const std::string & name, GgufLayout & out) {
    source::BufferedReader buffered(reader);
    gguf_init_params params{};
    params.no_alloc = true;
    const std::unique_ptr<gguf_context, GgufDeleter> gguf(gguf_init_from_callback(
        [](void * self, void * output, uint64_t offset, size_t n) -> size_t {
            return static_cast<source::BufferedReader *>(self)->read_at(offset, output, n);
        },
        &buffered, 0, reader.size(), params));
    if (reader.error() != 0) return load_failed("reading " + name + " failed: " + source::error_text(reader.error()));
    if (!gguf) return load_failed(name + " is not a loadable GGUF model (invalid, unsupported or truncated header)");

    const int64_t split = gguf_find_key(gguf.get(), "split.count");
    if (split >= 0 && gguf_get_kv_type(gguf.get(), split) == GGUF_TYPE_UINT16 &&
        gguf_get_val_u16(gguf.get(), split) > 1) {
        return load_failed(name + " is one file of a split GGUF, which can only be loaded from a path");
    }
    out.data_offset = gguf_get_data_offset(gguf.get());
    const int64_t n_tensors = gguf_get_n_tensors(gguf.get());
    for (int64_t i = 0; i < n_tensors; ++i) {
        const uint64_t begin = out.data_offset + gguf_get_tensor_offset(gguf.get(), i);
        const uint64_t size = gguf_get_tensor_size(gguf.get(), i);
        if (begin > reader.size() || size > reader.size() - begin) {
            return load_failed(name + " is truncated: tensor '" + gguf_get_tensor_name(gguf.get(), i) +
                               "' ends after its " + std::to_string(reader.size()) + " bytes");
        }
    }
    return {};
}

llama_model * load_from_reader(ModelReader & reader, const std::string & name, const GgufLayout & layout,
                               llama_model_params params, Result & out) {
    out = {};
#if defined(KGGML_LLAMA_TEST_HOOKS)
    t_last_load_mapped = false;
#endif
#if !defined(_WIN32)
    if (reader.fd() >= 0 && wants_mmap(params)) {
        const std::string obstacle = mmap_obstacle(reader, layout, params);
        if (obstacle.empty()) {
#    if defined(KGGML_LLAMA_TEST_HOOKS)
            t_last_load_mapped = true;
#    endif
            return load_mapped(reader, params, out);
        }
        kggml_runtime_log(
            KGGML_LOG_WARN,
            ("kggml_llama: " + name + " is read into memory instead of memory-mapped: " + obstacle + "\n").c_str());
    }
#else
    static_cast<void>(name);
    static_cast<void>(layout);
#endif
    if (wants_mmap(params)) {
        params.load_mode =
            params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK ? LLAMA_LOAD_MODE_MLOCK : LLAMA_LOAD_MODE_NONE;
    }
    params.lazy_mode = LLAMA_LAZY_MODE_OFF; // reads tensors on demand from a mapping
    FilePtr file;
#if defined(_WIN32)
    out = open_for_reading(reader, file);
#else
    Cookie cookie{&reader};
    out = open_for_reading(cookie, file);
#endif
    if (!out.ok()) return nullptr;
    llama_model * model = llama_model_load_from_file_ptr(file.get(), params);
    if (model == nullptr && reader.error() != 0) {
        out = load_failed("reading " + name + " failed: " + source::error_text(reader.error()));
    }
    return model;
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
void test_fd_no_reopen(bool no_reopen) noexcept {
    g_no_reopen.store(no_reopen, std::memory_order_relaxed);
}

bool test_last_load_mapped() noexcept {
    return t_last_load_mapped;
}
#endif

} // namespace kggml::llama
