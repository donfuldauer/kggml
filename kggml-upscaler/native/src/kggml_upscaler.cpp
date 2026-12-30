// kggml_upscaler.cpp - extern "C" wrapper of stable-diffusion.cpp's ESRGAN upscaler (#292): upscaler lifecycle,
// backend selection, tiled upscaling with per-call progress / abort dispatch, and log routing. Every entry point that
// can fail runs behind kggml::upscaler::guarded().
//
// stable-diffusion.cpp's progress and log hooks are PROCESS-WIDE (sd_set_progress_callback / sd_set_log_callback;
// this library has its own copy of them, separate from libkggml_diffusion's) and it has no abort hook. This file
// therefore installs one dispatcher for each hook, once per process, and routes every invocation to the upscale
// running on the CALLING thread (a thread_local pointer set for the duration of kggml_upscaler_upscale()).
// process_tiles_2d() reports its tiles on the thread that called upscale(), so concurrent upscales on different
// upscalers / threads never see each other's callbacks. An abort is delivered by throwing a private AbortSignal from
// the progress dispatcher: it unwinds the tile loop (RAII-only C++ frames at the pinned commit) back into
// kggml_upscaler_upscale(), which maps it to KGGML_STATUS_CANCELLED. Abort granularity is therefore one tile; an
// image that fits one tile (or tile_size = 0) is one graph and reports no progress.

#include "guard.hpp"
#include "internal.hpp"
#include "tensor_alloc.hpp" // :kggml-diffusion's allocation errors (#276), shared source

#include <kggml/utf8_path.hpp>

#if defined(KGGML_UPSCALER_TEST_HOOKS)
#    include "kggml_upscaler_testing.h"
#endif

#include "ggml-backend.h"
#include "ggml.h"
#include "json.hpp" // nlohmann::json::exception: stable-diffusion.cpp's model-file parse errors
#include "stable-diffusion.h"

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#ifndef KGGML_UPSCALER_VERSION_STRING
#    define KGGML_UPSCALER_VERSION_STRING "0.0.0"
#endif
#ifndef KGGML_UPSCALER_UPSTREAM_VERSION
#    define KGGML_UPSCALER_UPSTREAM_VERSION "unknown"
#endif
#ifndef KGGML_UPSCALER_UPSTREAM_COMMIT
#    define KGGML_UPSCALER_UPSTREAM_COMMIT "unknown"
#endif

// stable-diffusion.cpp internals (src/util.h, C++ linkage, compiled into this library). Declared here instead of
// including util.h, which drags in the whole tensor library.
void pretty_progress(int step, int steps, float time);
void log_printf(sd_log_level_t level, const char * file, int line, const char * format, ...);

namespace kggml::upscaler {
#if defined(KGGML_UPSCALER_TEST_HOOKS)
std::atomic<int64_t> g_live_objects{0};
#endif
} // namespace kggml::upscaler

kggml_upscaler::~kggml_upscaler() {
    if (ctx != nullptr) {
        free_upscaler_ctx(ctx);
    }
    if (holds_runtime_ref) {
        kggml_runtime_shutdown();
    }
}

namespace kggml::upscaler {

namespace tensor_alloc = ::kggml::diffusion::tensor_alloc;

namespace {

// ---------------------------------------------------------------------------------------------------------
// Per-thread upscale dispatch
// ---------------------------------------------------------------------------------------------------------

struct Task {
    kggml_upscaler * upscaler = nullptr;
    kggml_upscaler_progress_callback progress_cb = nullptr;
    kggml_upscaler_abort_callback abort_cb = nullptr;
    void * user_data = nullptr;
    int32_t last_tile = -1;
    int32_t last_total = 0;
#if defined(KGGML_UPSCALER_TEST_HOOKS)
    int32_t fault_at_tile = -1;
    int32_t fault = 0;
#endif

    /// Latched upscaler flag or the per-call abort callback (a throwing callback counts as "abort").
    [[nodiscard]] bool abort_requested() const noexcept {
        if (upscaler != nullptr && upscaler->abort.load(std::memory_order_acquire)) {
            return true;
        }
        if (abort_cb != nullptr) {
            try {
                return abort_cb(user_data) != 0;
            } catch (...) {
                return true;
            }
        }
        return false;
    }
};

/// The calling thread's active upscale: `&t_task_slot` while a TaskScope is open, else nullptr. The task lives in
/// thread-local storage rather than on the caller's stack, so no stack address is ever published to a thread-local.
thread_local Task t_task_slot;
thread_local Task * t_task = nullptr;

/// Makes a copy of `task` the calling thread's active upscale for the lifetime of the scope, and copies the state the
/// callbacks recorded (last tile) back into `task` when it closes, also during an exception unwind. Scopes never nest:
/// run_upscale() rejects a re-entrant call before opening one.
class TaskScope {
public:
    explicit TaskScope(Task & task) noexcept : task_(&task) {
        t_task_slot = task;
        t_task = &t_task_slot;
    }
    ~TaskScope() {
        t_task = nullptr;
        *task_ = t_task_slot;
        t_task_slot = Task{};
    }
    TaskScope(const TaskScope &) = delete;
    TaskScope & operator=(const TaskScope &) = delete;
    TaskScope(TaskScope &&) = delete;
    TaskScope & operator=(TaskScope &&) = delete;

private:
    Task * task_;
};

/// Brackets a call that may replace ggml's process-wide logger (a backend created while loading the model): saves the
/// logger and restores it on every exit path.
class LoggerSwapWindow {
public:
    LoggerSwapWindow() { ggml_log_get(&saved_, &saved_user_data_); }
    ~LoggerSwapWindow() { ggml_log_set(saved_, saved_user_data_); }
    LoggerSwapWindow(const LoggerSwapWindow &) = delete;
    LoggerSwapWindow & operator=(const LoggerSwapWindow &) = delete;
    LoggerSwapWindow(LoggerSwapWindow &&) = delete;
    LoggerSwapWindow & operator=(LoggerSwapWindow &&) = delete;

private:
    ggml_log_callback saved_ = nullptr;
    void * saved_user_data_ = nullptr;
};

/// Sends `text` to ggml's current logger (the engines' routing, logcat on Android, stderr elsewhere).
void emit_ggml_log(enum ggml_log_level level, const char * text) {
    ggml_log_callback callback = nullptr;
    void * user_data = nullptr;
    ggml_log_get(&callback, &user_data);
    if (callback != nullptr) {
        callback(level, text, user_data);
    }
}

/// The process-wide sd_progress_cb_t. Called by upstream's pretty_progress() on the thread that runs the tile loop or
/// the model loader. Outside kggml_upscaler_upscale() (e.g. weight loading inside new_upscaler_ctx(), where the
/// loader's worker threads are still joinable) there is no active upscale and the call is ignored, so nothing is ever
/// thrown there.
void progress_dispatch(int step, int steps, float time, void * /*data*/) {
    Task * task = t_task;
    if (task == nullptr) {
        return;
    }
    task->last_tile = step;
    task->last_total = steps;
#if defined(KGGML_UPSCALER_TEST_HOOKS)
    if (task->fault != 0 && step == task->fault_at_tile) {
        throw_fault(task->fault);
    }
#endif
    if (task->progress_cb != nullptr) {
        try {
            task->progress_cb(step, steps, time, task->user_data);
        } catch (...) {
            throw AbortSignal{}; // a C callback must not throw; treat it as a request to stop
        }
    }
    if (task->abort_requested()) {
        throw AbortSignal{};
    }
}

/// Optional stderr echo of stable-diffusion.cpp's log (KGGML_UPSCALER_LOG=1|debug), off by default.
int log_echo_level() noexcept {
    static const int level = [] {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): read once; Kggml never modifies the environment (no setenv).
        const char * env = std::getenv("KGGML_UPSCALER_LOG");
        if (env == nullptr || env[0] == '\0' || std::strcmp(env, "0") == 0) return -1;
        if (std::strcmp(env, "debug") == 0) return static_cast<int>(SD_LOG_DEBUG);
        return static_cast<int>(SD_LOG_INFO);
    }();
    return level;
}

/// The process-wide sd_log_cb_t: silences stable-diffusion.cpp and keeps the first ERROR line of the calling thread
/// for last_error.
void log_dispatch(enum sd_log_level_t level, const char * text, void * /*data*/) {
    try {
        if (text == nullptr) return;
        if (level == SD_LOG_ERROR) {
            record_sd_error_line(text);
        }
        const int echo = log_echo_level();
        if (echo >= 0 && static_cast<int>(level) >= echo) {
            static_cast<void>(std::fputs(text, stderr)); // best-effort debug echo
        }
    } catch (...) { // NOLINT(bugprone-empty-catch): a logger callback must never unwind into stable-diffusion.cpp
        // never unwind into stable-diffusion.cpp's logger
    }
}

/// Installs both dispatchers exactly once per process. They never change afterwards.
void install_hooks() {
    static std::once_flag once;
    std::call_once(once, [] {
        sd_set_log_callback(log_dispatch, nullptr);
        sd_set_progress_callback(progress_dispatch, nullptr);
    });
}

// ---------------------------------------------------------------------------------------------------------
// Parameters & backend
// ---------------------------------------------------------------------------------------------------------

kggml_upscaler_params default_params() {
    kggml_upscaler_params p{};
    p.model_path = nullptr;
    p.backend = KGGML_BACKEND_CPU;
    p.gpu_device = 0;
    p.n_threads = 0;
    p.tile_size = KGGML_UPSCALER_DEFAULT_TILE_SIZE;
    p.offload_params_to_cpu = 0;
    return p;
}

bool is_set(const char * s) noexcept {
    return s != nullptr && s[0] != '\0';
}

const char * backend_name(int32_t backend) {
    switch (backend) {
        case KGGML_BACKEND_CPU: return "CPU";
        case KGGML_BACKEND_METAL: return "Metal";
        case KGGML_BACKEND_VULKAN: return "Vulkan";
        case KGGML_BACKEND_COREML: return "CoreML";
        case KGGML_BACKEND_OPENCL: return "OpenCL";
        default: return "unknown";
    }
}

kggml_status validate_params(const kggml_upscaler_params & p) {
    if (!is_set(p.model_path)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "model_path is required");
    }
    if (p.backend < KGGML_BACKEND_CPU || p.backend >= KGGML_BACKEND_KIND_COUNT) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("unknown backend kind " + std::to_string(p.backend)).c_str());
    }
    if (p.gpu_device < 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "gpu_device must be >= 0");
    }
    if (p.tile_size != KGGML_UPSCALER_NO_TILING &&
        (p.tile_size < KGGML_UPSCALER_MIN_TILE_SIZE || p.tile_size > KGGML_UPSCALER_MAX_TILE_SIZE)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("tile_size must be 0 or in [" + std::to_string(KGGML_UPSCALER_MIN_TILE_SIZE) + ", " +
                     std::to_string(KGGML_UPSCALER_MAX_TILE_SIZE) + "], got " + std::to_string(p.tile_size))
                        .c_str());
    }
    return KGGML_STATUS_OK;
}

/// Distinguishes a missing / unreadable / empty file from a corrupt one (stable-diffusion.cpp reports all as NULL).
kggml_status check_model_file(const char * path) {
    std::error_code ec;
    if (std::filesystem::is_directory(utf8_path(path), ec)) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED, (std::string("model path '") + path + "' is a directory").c_str());
    }
    std::FILE * f = ggml_fopen(path, "rb");
    if (f == nullptr) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED, (std::string("cannot open model file '") + path + "'").c_str());
    }
    unsigned char probe = 0;
    const size_t n = std::fread(&probe, 1, 1, f);
    static_cast<void>(std::fclose(f)); // read-only probe: a failing fclose() cannot lose data
    if (n != 1) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED, (std::string("model file '") + path + "' is empty").c_str());
    }
    return KGGML_STATUS_OK;
}

bool iequals_prefix(const char * s, const char * prefix) {
    if (s == nullptr) return false;
    for (; *prefix != '\0'; ++s, ++prefix) {
        if (*s == '\0' ||
            std::tolower(static_cast<unsigned char>(*s)) != std::tolower(static_cast<unsigned char>(*prefix))) {
            return false;
        }
    }
    return true;
}

/// True if ggml device `dev` belongs to the GPU backend `kind` (Metal registers as "MTL", Vulkan as "Vulkan", OpenCL
/// as "OpenCL").
bool device_matches(ggml_backend_dev_t dev, int32_t kind) {
    const auto type = ggml_backend_dev_type(dev);
    if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * reg_name = reg != nullptr ? ggml_backend_reg_name(reg) : ggml_backend_dev_name(dev);
    switch (kind) {
        case KGGML_BACKEND_METAL: return iequals_prefix(reg_name, "MTL") || iequals_prefix(reg_name, "Metal");
        case KGGML_BACKEND_VULKAN: return iequals_prefix(reg_name, "Vulkan");
        case KGGML_BACKEND_OPENCL: return iequals_prefix(reg_name, "OpenCL");
        default: return false;
    }
}

struct ResolvedBackend {
    std::string spec; // stable-diffusion.cpp backend assignment
    bool uses_gpu = false;
    ggml_backend_dev_t device = nullptr; // the GPU device (NULL for the CPU)
};

/// Maps kggml_backend_kind to stable-diffusion.cpp's backend spec (as :kggml-diffusion does). CPU pins the upscaler to
/// the ggml "CPU" device (no GPU backend is ever created). Requires the runtime to be initialized.
kggml_status resolve_backend(int32_t backend, int32_t gpu_device, ResolvedBackend & out) {
    out = ResolvedBackend{};
    if (backend == KGGML_BACKEND_CPU) {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu == nullptr) {
            return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, "the kggml runtime has no ggml CPU device");
        }
        out.spec = ggml_backend_dev_name(cpu);
        return KGGML_STATUS_OK;
    }
    if (backend == KGGML_BACKEND_COREML) {
        return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, "stable-diffusion.cpp has no CoreML backend (use Metal or CPU)");
    }
    int32_t available = 0;
    if (kggml_runtime_backend_available(backend, &available) != KGGML_STATUS_OK || available != 1) {
        return fail(
            KGGML_STATUS_BACKEND_UNAVAILABLE,
            (std::string(backend_name(backend)) + " backend is not available in this kggml runtime / on this device")
                .c_str());
    }
    int32_t seen = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!device_matches(dev, backend)) continue;
        if (seen++ == gpu_device) {
            out.spec = ggml_backend_dev_name(dev);
            out.uses_gpu = true;
            out.device = dev;
            return KGGML_STATUS_OK;
        }
    }
    return fail(KGGML_STATUS_BACKEND_UNAVAILABLE,
                (std::string(backend_name(backend)) + " device " + std::to_string(gpu_device) + " not found (" +
                 std::to_string(seen) + " device(s) of that kind)")
                    .c_str());
}

/// GPU memory an upscale needs on top of the weights: one tile's compute buffer. A 128-pixel tile at x4 with 64
/// features peaks at roughly 100 MiB; this reserve leaves headroom for larger tiles.
constexpr uint64_t kGpuComputeReserveBytes = uint64_t{256} << 20;

/// Why `weight_bytes` + kGpuComputeReserveBytes does not fit in `free_bytes`, or "" when it does or `total_bytes` is 0
/// (the device reports no memory figures). ggml-metal computes on unallocated (nil) buffers instead of failing when a
/// model does not fit its working set (#239), so the Metal backend is refused up front.
std::string gpu_budget_shortfall(uint64_t weight_bytes, uint64_t free_bytes, uint64_t total_bytes) {
    if (total_bytes == 0) {
        return {};
    }
    const uint64_t need = weight_bytes + kGpuComputeReserveBytes;
    if (need >= weight_bytes && need <= free_bytes) { // need < weight_bytes: overflow, never fits
        return {};
    }
    const auto mib = [](uint64_t bytes) { return std::to_string(bytes / (uint64_t{1} << 20)); };
    return "the upscaler needs about " + mib(need) + " MiB of GPU memory (" + mib(weight_bytes) + " MiB of weights + " +
           mib(kGpuComputeReserveBytes) + " MiB of compute buffers) but the GPU has " + mib(free_bytes) +
           " MiB available of " + mib(total_bytes) + " MiB (recommendedMaxWorkingSetSize on Apple GPUs)";
}

/// Size of the file at `path` in bytes (0 when unreadable).
uint64_t file_bytes(const char * path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(utf8_path(path), ec);
    return ec ? 0 : static_cast<uint64_t>(size);
}

int32_t resolve_threads(int32_t requested) noexcept {
    if (requested > 0) {
        return requested;
    }
    int32_t n = 0;
    if (kggml_runtime_performance_thread_count(&n) != KGGML_STATUS_OK || n <= 0) {
        n = 4;
    }
    return n;
}

/// The status for an exception (other than a JSON parse error or a refused weight buffer) thrown while loading: on a
/// GPU the backend failed (the engine may fall back), on the CPU the model could not be loaded.
kggml_status fail_load_exception(bool uses_gpu, int32_t backend, const char * what) {
    const std::string detail = what != nullptr ? what : "unknown error";
    if (uses_gpu) {
        return fail(
            KGGML_STATUS_BACKEND_UNAVAILABLE,
            (std::string(backend_name(backend)) + " backend failed while loading the ESRGAN model: " + detail).c_str());
    }
    return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                ("stable-diffusion.cpp failed while loading the ESRGAN model: " + detail).c_str());
}

kggml_status check_upscaler(const kggml_upscaler * upscaler) noexcept {
    if (upscaler == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "upscaler is NULL");
    }
    return KGGML_STATUS_OK;
}

/// Rejects an input upscale() cannot take for `upscaler` (before any stable-diffusion.cpp call).
kggml_status validate_input(const kggml_upscaler & upscaler, const kggml_upscaler_image_view * input) {
    if (input == nullptr || input->data == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "input image is NULL");
    }
    if (input->width == 0 || input->height == 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "input image is empty");
    }
    if (input->channels != 3) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("input image must have 3 channels (RGB8; drop the alpha channel first), got " +
                     std::to_string(input->channels))
                        .c_str());
    }
    const auto scale = static_cast<uint64_t>(upscaler.scale);
    if (static_cast<uint64_t>(input->width) * scale > KGGML_UPSCALER_MAX_DIMENSION ||
        static_cast<uint64_t>(input->height) * scale > KGGML_UPSCALER_MAX_DIMENSION) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("output " + std::to_string(static_cast<uint64_t>(input->width) * scale) + "x" +
                     std::to_string(static_cast<uint64_t>(input->height) * scale) + " exceeds " +
                     std::to_string(KGGML_UPSCALER_MAX_DIMENSION) + " pixels per side (input x scale " +
                     std::to_string(upscaler.scale) + ")")
                        .c_str());
    }
    return KGGML_STATUS_OK;
}

/// Upstream's view of the borrowed input. upscale() only reads it (sd_image_to_tensor()), so casting away const is
/// safe; nothing is copied here.
sd_image_t to_sd_image(const kggml_upscaler_image_view & view) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): upstream only reads it, see above
    return sd_image_t{view.width, view.height, view.channels, const_cast<uint8_t *>(view.data)};
}

/// Owns an sd_image_t's malloc'd pixels.
struct SdImage {
    sd_image_t image{0, 0, 0, nullptr};
    SdImage() = default;
    ~SdImage() { std::free(image.data); }
    SdImage(const SdImage &) = delete;
    SdImage & operator=(const SdImage &) = delete;
    SdImage(SdImage &&) = delete;
    SdImage & operator=(SdImage &&) = delete;
};

/// Shared by kggml_upscaler_upscale() and the simulation test hook: latched-abort / re-entrancy / retirement checks,
/// the per-thread dispatch scope, AbortSignal -> CANCELLED, and the zero-copy hand-over of the RGB8 result.
/// `body` returns the upscale()-style sd_image_t (malloc'd data, or {0, 0, 0, NULL} on failure).
template <typename Body>
kggml_status run_upscale(Task & task, const kggml_upscaler_image_view & input, kggml_upscaler_image * out_image,
                         Body && body) {
    install_hooks();
    if (t_task != nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    "kggml_upscaler_upscale() called re-entrantly from a progress / abort callback");
    }
    if (task.upscaler->abort.load(std::memory_order_acquire)) {
        return fail(KGGML_STATUS_CANCELLED,
                    "an abort is latched on this upscaler (call kggml_upscaler_clear_abort() before upscaling)");
    }
    if (task.abort_requested()) {
        return fail(KGGML_STATUS_CANCELLED, "the abort callback requested an abort before the upscale started");
    }
    if (!task.upscaler->failed_reason.empty()) {
        return fail(KGGML_STATUS_NATIVE_FAILURE,
                    ("this upscaler can no longer upscale: " + task.upscaler->failed_reason +
                     "; close it and load the model again, e.g. with the CPU backend")
                        .c_str());
    }

    SdImage result;
    try {
        TaskScope scope(task);
        result.image = std::forward<Body>(body)();
    } catch (const AbortSignal &) {
        return fail(KGGML_STATUS_CANCELLED, ("upscale aborted at tile " + std::to_string(task.last_tile) + "/" +
                                             std::to_string(task.last_total))
                                                .c_str());
    } catch (const tensor_alloc::AllocationError & e) {
        // #276: a compute buffer the backend refused mid-upscale. The unwind may have left the runner's state
        // inconsistent, so the upscaler is retired.
        task.upscaler->failed_reason =
            std::string("a tensor buffer could not be allocated during an upscale (") + e.what() + ")";
        return fail(e.gpu() ? KGGML_STATUS_BACKEND_UNAVAILABLE : KGGML_STATUS_OUT_OF_MEMORY,
                    ("upscale failed: " + task.upscaler->failed_reason).c_str());
    }

    if (result.image.data == nullptr) {
        return fail_with_sd_log(KGGML_STATUS_NATIVE_FAILURE, "stable-diffusion.cpp failed to upscale the image");
    }
    // An abort that arrived after the last tile still cancels the call.
    if (task.upscaler->abort.load(std::memory_order_acquire)) {
        return fail(KGGML_STATUS_CANCELLED, "upscale aborted after the last tile");
    }
    const auto scale = static_cast<uint32_t>(task.upscaler->scale);
    const sd_image_t & img = result.image;
    if (img.width != input.width * scale || img.height != input.height * scale || img.channel != 3) {
        return fail(KGGML_STATUS_NATIVE_FAILURE,
                    ("stable-diffusion.cpp returned an unexpected image (" + std::to_string(img.width) + "x" +
                     std::to_string(img.height) + "x" + std::to_string(img.channel) + ", expected " +
                     std::to_string(input.width * scale) + "x" + std::to_string(input.height * scale) + "x3)")
                        .c_str());
    }
    out_image->width = img.width;
    out_image->height = img.height;
    out_image->channels = img.channel;
    out_image->data = result.image.data; // zero-copy hand-over of upstream's malloc'd RGB8 buffer
    result.image.data = nullptr;
    return KGGML_STATUS_OK;
}

std::mutex & create_mutex() {
    static std::mutex m;
    return m;
}

} // namespace
} // namespace kggml::upscaler

using kggml::upscaler::fail;
using kggml::upscaler::guarded;

extern "C" {

// ---------------------------------------------------------------------------------------------------------
// Versions
// ---------------------------------------------------------------------------------------------------------

KGGML_UPSCALER_API const char * kggml_upscaler_version(void) {
    return KGGML_UPSCALER_VERSION_STRING;
}

KGGML_UPSCALER_API const char * kggml_upscaler_upstream_version(void) {
    return KGGML_UPSCALER_UPSTREAM_VERSION;
}

KGGML_UPSCALER_API const char * kggml_upscaler_upstream_commit(void) {
    return KGGML_UPSCALER_UPSTREAM_COMMIT;
}

// ---------------------------------------------------------------------------------------------------------
// Upscaler
// ---------------------------------------------------------------------------------------------------------

KGGML_UPSCALER_API kggml_status kggml_upscaler_default_params(kggml_upscaler_params * params) {
    return guarded(__func__, [&] {
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        *params = kggml::upscaler::default_params();
        return KGGML_STATUS_OK;
    });
}

KGGML_UPSCALER_API kggml_status kggml_upscaler_create(const kggml_upscaler_params * params,
                                                      kggml_upscaler ** out_upscaler) {
    return guarded(__func__, [&] {
        namespace u = kggml::upscaler;
        if (out_upscaler == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_upscaler is NULL");
        *out_upscaler = nullptr;
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        const kggml_upscaler_params p = *params;
        if (const auto s = u::validate_params(p); s != KGGML_STATUS_OK) return s;
        if (const auto s = u::check_model_file(p.model_path); s != KGGML_STATUS_OK) return s;

        auto upscaler = std::make_unique<kggml_upscaler>();
        const kggml_status rt = kggml_runtime_init();
        if (rt != KGGML_STATUS_OK) {
            return fail(rt, (std::string("kggml_runtime_init failed: ") + kggml_runtime_last_error()).c_str());
        }
        upscaler->holds_runtime_ref = true;

        u::ResolvedBackend resolved;
        if (const auto s = u::resolve_backend(p.backend, p.gpu_device, resolved); s != KGGML_STATUS_OK) return s;
        const bool offload = resolved.uses_gpu && p.offload_params_to_cpu != 0;
        if (p.backend == KGGML_BACKEND_METAL && resolved.device != nullptr) {
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            ggml_backend_dev_memory(resolved.device, &free_bytes, &total_bytes);
            const std::string shortfall =
                u::gpu_budget_shortfall(offload ? 0 : u::file_bytes(p.model_path), free_bytes, total_bytes);
            if (!shortfall.empty()) {
                const std::string message = "kggml_upscaler: Metal backend skipped: " + shortfall;
                u::emit_ggml_log(GGML_LOG_LEVEL_WARN, (message + "\n").c_str());
                return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, message.c_str());
            }
        }
        upscaler->backend = p.backend;
        upscaler->uses_gpu = resolved.uses_gpu;
        upscaler->n_threads = u::resolve_threads(p.n_threads);
        upscaler->tile_size = p.tile_size;

        u::install_hooks();
        {
            // A backend created while loading may reset the process-wide ggml logger; restore whatever was installed
            // before (other engines' routing). Serialized so concurrent creates cannot interleave the save / restore.
            std::lock_guard<std::mutex> lock(u::create_mutex());
            const u::LoggerSwapWindow window;
            try {
                upscaler->ctx = new_upscaler_ctx(p.model_path, offload, /*direct=*/false, upscaler->n_threads,
                                                 upscaler->tile_size, resolved.spec.c_str(), nullptr);
            } catch (const std::bad_alloc &) {
                throw; // new_upscaler_ctx() (patched) freed what it had built; the guard reports OUT_OF_MEMORY
            } catch (const u::tensor_alloc::AllocationError & e) {
                // #276: the backend refused the weight buffer; on a GPU the engine may fall back to the CPU.
                return fail(
                    e.gpu() ? KGGML_STATUS_BACKEND_UNAVAILABLE : KGGML_STATUS_OUT_OF_MEMORY,
                    (std::string("stable-diffusion.cpp could not allocate the ESRGAN weights: ") + e.what()).c_str());
            } catch (const u::tensor_alloc::UploadError & e) {
                // #317: a GPU backend failed a weight upload; the engine may fall back to the CPU.
                return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, e.what());
            } catch (const nlohmann::json::exception & e) {
                // A malformed safetensors JSON header: the file is bad on every backend.
                return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                            (std::string("stable-diffusion.cpp could not parse the model: ") + e.what()).c_str());
            } catch (const std::exception & e) {
                return u::fail_load_exception(upscaler->uses_gpu, upscaler->backend, e.what());
            }
        }
        if (upscaler->ctx == nullptr) {
            return kggml::upscaler::fail_with_sd_log(
                KGGML_STATUS_MODEL_LOAD_FAILED,
                (std::string("stable-diffusion.cpp could not load an ESRGAN model from '") + p.model_path + "'")
                    .c_str());
        }
        upscaler->scale = get_upscale_factor(upscaler->ctx);
        if (upscaler->scale != 1 && upscaler->scale != 2 && upscaler->scale != 4) {
            return fail(
                KGGML_STATUS_MODEL_LOAD_FAILED,
                ("unsupported ESRGAN scale " + std::to_string(upscaler->scale) + " (expected 1, 2 or 4)").c_str());
        }
        *out_upscaler = upscaler.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_UPSCALER_API void kggml_upscaler_free(kggml_upscaler * upscaler) {
    try {
        delete upscaler;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
        // destructors must not throw across the boundary; nothing else can be done here
    }
}

KGGML_UPSCALER_API kggml_status kggml_upscaler_get_info(const kggml_upscaler * upscaler,
                                                        kggml_upscaler_info * out_info) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::upscaler::check_upscaler(upscaler); s != KGGML_STATUS_OK) return s;
        if (out_info == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_info is NULL");
        kggml_upscaler_info info{};
        info.backend = upscaler->backend;
        info.uses_gpu = upscaler->uses_gpu ? 1 : 0;
        info.n_threads = upscaler->n_threads;
        info.scale = upscaler->scale;
        info.tile_size = upscaler->tile_size;
        *out_info = info;
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------
// Abort
// ---------------------------------------------------------------------------------------------------------

KGGML_UPSCALER_API void kggml_upscaler_request_abort(kggml_upscaler * upscaler) {
    if (upscaler != nullptr) {
        upscaler->abort.store(true, std::memory_order_release);
    }
}

KGGML_UPSCALER_API void kggml_upscaler_clear_abort(kggml_upscaler * upscaler) {
    if (upscaler != nullptr) {
        upscaler->abort.store(false, std::memory_order_release);
    }
}

KGGML_UPSCALER_API int32_t kggml_upscaler_abort_requested(const kggml_upscaler * upscaler) {
    return upscaler != nullptr && upscaler->abort.load(std::memory_order_acquire) ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------
// Upscaling
// ---------------------------------------------------------------------------------------------------------

KGGML_UPSCALER_API kggml_status kggml_upscaler_upscale(kggml_upscaler * upscaler,
                                                       const kggml_upscaler_image_view * input,
                                                       kggml_upscaler_progress_callback progress_cb,
                                                       kggml_upscaler_abort_callback abort_cb, void * user_data,
                                                       kggml_upscaler_image * out_image) {
    return guarded(__func__, [&] {
        namespace u = kggml::upscaler;
        if (out_image == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_image is NULL");
        *out_image = kggml_upscaler_image{};
        if (const auto s = u::check_upscaler(upscaler); s != KGGML_STATUS_OK) return s;
        if (const auto s = u::validate_input(*upscaler, input); s != KGGML_STATUS_OK) return s;
        if (upscaler->ctx == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "upscaler has no model");

        u::Task task;
        task.upscaler = upscaler;
        task.progress_cb = progress_cb;
        task.abort_cb = abort_cb;
        task.user_data = user_data;
        upscaler_ctx_t * ctx = upscaler->ctx;
        const sd_image_t in = u::to_sd_image(*input);
        const auto factor = static_cast<uint32_t>(upscaler->scale); // ignored upstream: the model decides
        return u::run_upscale(task, *input, out_image, [&]() -> sd_image_t { return upscale(ctx, in, factor); });
    });
}

KGGML_UPSCALER_API void kggml_upscaler_image_free(kggml_upscaler_image * image) {
    if (image == nullptr) return;
    std::free(image->data); // allocated with malloc by stable-diffusion.cpp inside this library
    *image = kggml_upscaler_image{};
}

// ---------------------------------------------------------------------------------------------------------
// Test hooks (KGGML_UPSCALER_TEST_HOOKS builds only)
// ---------------------------------------------------------------------------------------------------------

#if defined(KGGML_UPSCALER_TEST_HOOKS)

KGGML_UPSCALER_API int64_t kggml_upscaler_test_live_objects(void) {
    return kggml::upscaler::g_live_objects.load(std::memory_order_relaxed);
}

KGGML_UPSCALER_API kggml_status kggml_upscaler_test_create_stub(int32_t scale, kggml_upscaler ** out_upscaler) {
    return guarded(__func__, [&] {
        if (out_upscaler == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_upscaler is NULL");
        *out_upscaler = nullptr;
        if (scale != 1 && scale != 2 && scale != 4)
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "scale must be 1, 2 or 4");
        auto upscaler = std::make_unique<kggml_upscaler>();
        upscaler->scale = scale;
        *out_upscaler = upscaler.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_UPSCALER_API kggml_status kggml_upscaler_test_simulate_upscale(
    kggml_upscaler * upscaler, const kggml_upscaler_image_view * input, int32_t tiles,
    kggml_upscaler_progress_callback progress_cb, kggml_upscaler_abort_callback abort_cb, void * user_data,
    int32_t fault_at_tile, int32_t fault, kggml_upscaler_image * out_image) {
    return guarded(__func__, [&] {
        namespace u = kggml::upscaler;
        if (out_image == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_image is NULL");
        *out_image = kggml_upscaler_image{};
        if (const auto s = u::check_upscaler(upscaler); s != KGGML_STATUS_OK) return s;
        if (const auto s = u::validate_input(*upscaler, input); s != KGGML_STATUS_OK) return s;
        if (tiles < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "tiles must be >= 0");
        u::Task task;
        task.upscaler = upscaler;
        task.progress_cb = progress_cb;
        task.abort_cb = abort_cb;
        task.user_data = user_data;
        task.fault_at_tile = fault_at_tile;
        task.fault = fault;
        const kggml_upscaler_image_view in = *input;
        const auto scale = static_cast<uint32_t>(upscaler->scale);
        return u::run_upscale(task, in, out_image, [&]() -> sd_image_t {
            // Same reporting pattern as process_tiles_2d(): 0 at the start, then 1..tiles.
            if (tiles > 0) {
                for (int32_t tile = 0; tile <= tiles; ++tile) {
                    pretty_progress(tile, tiles, 0.01f);
                }
            }
            const uint32_t width = in.width * scale;
            const uint32_t height = in.height * scale;
            auto * px = static_cast<uint8_t *>(std::malloc(static_cast<size_t>(width) * height * 3u));
            if (px == nullptr) throw std::bad_alloc();
            for (uint32_t y = 0; y < height; ++y) {
                for (uint32_t x = 0; x < width; ++x) {
                    const uint8_t * src = in.data + (static_cast<size_t>(y / scale) * in.width + x / scale) * 3u;
                    uint8_t * dst = px + (static_cast<size_t>(y) * width + x) * 3u;
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                }
            }
            return sd_image_t{width, height, 3u, px};
        });
    });
}

KGGML_UPSCALER_API void kggml_upscaler_test_emit_sd_log(int32_t level, const char * text) {
    try {
        kggml::upscaler::install_hooks();
        log_printf(static_cast<sd_log_level_t>(level), __FILE__, __LINE__, "%s", text != nullptr ? text : "");
    } catch (...) { // NOLINT(bugprone-empty-catch): a void C ABI test hook must swallow everything
    }
}

KGGML_UPSCALER_API void kggml_upscaler_test_fail_tensor_allocs(int32_t n) {
    kggml::upscaler::tensor_alloc::fail_next(n);
}

KGGML_UPSCALER_API int32_t kggml_upscaler_test_gpu_budget_shortfall(uint64_t weight_bytes, uint64_t free_bytes,
                                                                    uint64_t total_bytes, char * buffer,
                                                                    size_t capacity) {
    try {
        const std::string reason = kggml::upscaler::gpu_budget_shortfall(weight_bytes, free_bytes, total_bytes);
        if (buffer != nullptr && capacity > 0) {
            const size_t n = reason.size() < capacity - 1 ? reason.size() : capacity - 1;
            std::memcpy(buffer, reason.data(), n);
            buffer[n] = '\0';
        }
        return reason.empty() ? 0 : 1;
    } catch (...) {
        return -1;
    }
}

#endif // KGGML_UPSCALER_TEST_HOOKS

} // extern "C"
