// kggml_diffusion.cpp - extern "C" stable-diffusion.cpp wrapper: context lifecycle, backend selection, txt2img and
// image-to-image generation with per-generation progress / abort dispatch, and log routing. Every entry point that can fail runs
// behind kggml::diffusion::guarded().
//
// stable-diffusion.cpp's progress and log hooks are PROCESS-WIDE (sd_set_progress_callback / sd_set_log_callback)
// and it has no abort hook. This file therefore installs one dispatcher for each hook, once per process, and routes
// every invocation to the generation running on the CALLING thread (a thread_local pointer set for the duration of
// kggml_diffusion_generate()). The sampler reports progress on the thread that called generate_image(), so
// concurrent generations on different contexts / threads never see each other's callbacks and no global callback
// is ever re-registered (no lock, no clobbering). An abort is delivered by throwing a private AbortSignal from the
// progress dispatcher: it unwinds stable-diffusion.cpp's sampler (RAII-only C++ frames at the pinned commit) back
// into kggml_diffusion_generate(), which maps it to KGGML_STATUS_CANCELLED.
//
// Live previews (#410) follow the same rule: stable-diffusion.cpp's preview hook and its settings are process-wide too,
// so the patched copy of src/stable-diffusion.cpp asks the calling thread's generation (src/sd_preview.hpp) for the
// callback, mode and interval instead, and the preview dispatcher hands each frame to that generation only.
#include "kggml_diffusion.h"

#include "guard.hpp"
#include "internal.hpp"
#include "sd_batch.hpp"
#include "sd_cache.hpp"
#include "sd_compute_buffers.hpp"
#include "sd_control.hpp"
#include "sd_lora.hpp"
#include "sd_phase.hpp"
#include "sd_preview.hpp"
#include "sd_spatial.hpp"
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
#    include "sd_test_model.hpp"
#endif
#include "tensor_alloc.hpp"
#include "vocab_registry.hpp"

#include <kggml/utf8_path.hpp>

#if defined(KGGML_DIFFUSION_TEST_HOOKS)
#    include "kggml_diffusion_testing.h"
#endif

#include "ggml-backend.h"
#include "ggml.h"
#include "json.hpp" // nlohmann::json::exception: stable-diffusion.cpp's model-file parse errors (#318)
#include "stable-diffusion.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef KGGML_DIFFUSION_VERSION_STRING
#    define KGGML_DIFFUSION_VERSION_STRING "0.0.0"
#endif
#ifndef KGGML_DIFFUSION_UPSTREAM_VERSION
#    define KGGML_DIFFUSION_UPSTREAM_VERSION "unknown"
#endif
#ifndef KGGML_DIFFUSION_UPSTREAM_COMMIT
#    define KGGML_DIFFUSION_UPSTREAM_COMMIT "unknown"
#endif

// stable-diffusion.cpp internals (src/util.h, C++ linkage, compiled into this library). Declared here instead of
// including util.h, which drags in the whole tensor library.
void pretty_progress(int step, int steps, float time);
void log_printf(sd_log_level_t level, const char * file, int line, const char * format, ...);

namespace kggml::diffusion {
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
std::atomic<int64_t> g_live_objects{0};
#endif
} // namespace kggml::diffusion

kggml_diffusion_context::~kggml_diffusion_context() {
    if (sd != nullptr) {
        free_sd_ctx(sd);
    }
    if (holds_runtime_ref) {
        kggml_runtime_shutdown();
    }
}

static_assert(KGGML_DIFFUSION_PREVIEW_NONE == PREVIEW_NONE && KGGML_DIFFUSION_PREVIEW_PROJ == PREVIEW_PROJ &&
                  KGGML_DIFFUSION_PREVIEW_TAE == PREVIEW_TAE && KGGML_DIFFUSION_PREVIEW_VAE == PREVIEW_VAE,
              "KGGML_DIFFUSION_PREVIEW_* must equal stable-diffusion.cpp's preview_t");

namespace kggml::diffusion {

namespace {

// ---------------------------------------------------------------------------------------------------------
// Per-thread generation dispatch
// ---------------------------------------------------------------------------------------------------------

struct Generation {
    kggml_diffusion_context * context = nullptr;
    kggml_diffusion_progress_callback progress_cb = nullptr;
    kggml_diffusion_abort_callback abort_cb = nullptr;
    void * user_data = nullptr;
    int32_t last_step = -1;
    int32_t last_total = 0;
    // Live previews (#410).
    kggml_diffusion_preview_callback preview_cb = nullptr;
    int32_t preview_mode = KGGML_DIFFUSION_PREVIEW_NONE;
    int32_t preview_interval = 1;
    bool preview_noisy = false;
    int32_t width = 0;             // request size: previews are scaled up to it
    int32_t height = 0;            //
    int32_t denoise_total = 0;     // total of the last denoising progress point
    int32_t last_preview_step = 0; // step of the last preview handed out (at most one per step of an image)
    // Batches (#422).
    kggml_diffusion_image_callback image_cb = nullptr;
    int32_t batch_count = 1;
    int64_t seed = 0;             // resolved seed of image 0
    int32_t image_index = 0;      // image being encoded / sampled / decoded
    int32_t images_delivered = 0; // images image_cb received
    int32_t cached_steps = 0;     // model evaluations the step cache replaced (#423), over all images
    // ggml log state when the generation started (#239), see run_generation().
    uint64_t tap_epoch = 0;
    uint64_t nil_lines_before = 0;
    /// The preview callback threw: the generation stops at its next progress point.
    bool callback_failed = false;
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
    int32_t fault_at_step = -1;
    int32_t fault = 0;
#endif

    /// Latched context flag or the per-call abort callback (a throwing callback counts as "abort").
    [[nodiscard]] bool abort_requested() const noexcept {
        if (callback_failed) {
            return true;
        }
        if (context != nullptr && context->abort.load(std::memory_order_acquire)) {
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

/// The calling thread's active generation: `&t_generation_slot` while a GenerationScope is open, else nullptr. The
/// generation lives in thread-local storage rather than on the caller's stack, so no stack address is ever published
/// to a thread-local (CodeQL cpp/stack-address-escape, #353).
thread_local Generation t_generation_slot;
thread_local Generation * t_generation = nullptr;

/// True while the calling thread runs a progress callback: kggml_diffusion_progress_phase() reports t_sd_phase only
/// then (#291).
thread_local bool t_reporting_progress = false;

/// True while the calling thread computes a live preview (kggml_sd_preview_scope, #410).
thread_local bool t_in_preview = false;

/// The calling thread's scaled preview frame (#410); released when its generation ends.
thread_local std::vector<uint8_t> t_preview_pixels;

/// Marks the calling thread as inside a progress callback for the lifetime of the scope.
class ReportingScope {
public:
    ReportingScope() noexcept { t_reporting_progress = true; }
    ~ReportingScope() { t_reporting_progress = false; }
    ReportingScope(const ReportingScope &) = delete;
    ReportingScope & operator=(const ReportingScope &) = delete;
    ReportingScope(ReportingScope &&) = delete;
    ReportingScope & operator=(ReportingScope &&) = delete;
};

/// Makes a copy of `g` the calling thread's active generation for the lifetime of the scope, and copies the state
/// the callbacks recorded (last step, test faults) back into `g` when it closes, also during an exception unwind.
/// Scopes never nest: run_generation() rejects a re-entrant call before opening one.
class GenerationScope {
public:
    explicit GenerationScope(Generation & g) noexcept : g_(&g) {
        t_generation_slot = g;
        t_generation = &t_generation_slot;
    }
    ~GenerationScope() {
        t_generation = nullptr;
        *g_ = t_generation_slot;
        t_generation_slot = Generation{};
        std::vector<uint8_t>().swap(t_preview_pixels); // a preview frame never outlives its generation
    }
    GenerationScope(const GenerationScope &) = delete;
    GenerationScope & operator=(const GenerationScope &) = delete;
    GenerationScope(GenerationScope &&) = delete;
    GenerationScope & operator=(GenerationScope &&) = delete;

private:
    Generation * g_;
};

// ---------------------------------------------------------------------------------------------------------
// ggml log tap (#239)
// ---------------------------------------------------------------------------------------------------------
//
// ggml-metal does not fail a graph that reads a tensor outside every Metal buffer: ggml_metal_buffer_get_id() logs
// "tensor '<name>' buffer is nil" through ggml's process-wide logger and encodes the kernel with a nil buffer, so the
// generation completes and returns garbage (a solid-gray image on an iPhone 13). The tap counts those lines and
// forwards every line to the logger it replaced (another engine's routing, logcat on Android, or ggml's stderr
// default). It is (re)installed at the start of every generation, since whisper.cpp / llama.cpp / stable-diffusion.cpp
// reset ggml's logger when they create a backend; a reset in the middle of a generation only loses the detection for
// that generation; a Metal generation therefore also fails when the tap was out of ggml's logger at any point while
// it ran (g_tap_epoch moved, or the tap is not installed at the end), since a nil-buffer line may have gone uncounted.
// Metal encodes graphs on GCD worker threads, so the count is process-wide, not per thread: a nil buffer seen while
// two contexts generate concurrently fails both (a spurious failure, never a garbage image).

std::atomic<uint64_t> g_gpu_nil_buffer_lines{0};
/// A seqlock over "the tap has been ggml's logger": ODD while a LoggerSwapWindow is open (new_sd_ctx() may have
/// replaced the logger; windows never nest, create_mutex() serializes them), +1 when one opens and +1 when it closes,
/// and +2 whenever ensure_ggml_log_tap() puts the tap back after something else replaced it (another engine's backend
/// creation), which keeps the parity. A generation can vouch for its log only if the epoch was even when it started
/// and is unchanged when it ends.
std::atomic<uint64_t> g_tap_epoch{0};
std::mutex g_tap_mutex;
ggml_log_callback g_tap_next = nullptr; // guarded by g_tap_mutex
void * g_tap_next_user_data = nullptr;  // guarded by g_tap_mutex

void ggml_log_tap(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (text != nullptr && std::strstr(text, "buffer is nil") != nullptr) {
        g_gpu_nil_buffer_lines.fetch_add(1, std::memory_order_acq_rel);
    }
    ggml_log_callback next = nullptr;
    void * next_user_data = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_tap_mutex);
        next = g_tap_next;
        next_user_data = g_tap_next_user_data;
    }
    if (next != nullptr) {
        next(level, text, next_user_data);
    } else if (text != nullptr) {
        static_cast<void>(std::fputs(text, stderr)); // best effort, like ggml's default logger
    }
}

/// Puts the tap in front of ggml's current logger unless it already is.
void ensure_ggml_log_tap() {
    std::lock_guard<std::mutex> lock(g_tap_mutex);
    ggml_log_callback current = nullptr;
    void * current_user_data = nullptr;
    ggml_log_get(&current, &current_user_data);
    if (current == &ggml_log_tap) {
        return;
    }
    // Bumped before the tap goes in (and under g_tap_mutex, like tap_watched_since()): a generation can never see the
    // re-installed tap together with the old epoch.
    g_tap_epoch.fetch_add(2, std::memory_order_acq_rel);
    g_tap_next = current;
    g_tap_next_user_data = current_user_data;
    ggml_log_set(&ggml_log_tap, nullptr);
}

/// True when the tap is ggml's logger now and has been since `epoch` was read (no line can have bypassed it): no swap
/// window was open then (even epoch), none opened or closed since and the tap was never put back (unchanged epoch).
bool tap_watched_since(uint64_t epoch) {
    if (epoch % 2 != 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_tap_mutex); // atomic with respect to ensure_ggml_log_tap()
    ggml_log_callback current = nullptr;
    void * current_user_data = nullptr;
    ggml_log_get(&current, &current_user_data);
    return current == &ggml_log_tap && g_tap_epoch.load(std::memory_order_acquire) == epoch;
}

/// Brackets a call that replaces ggml's process-wide logger (new_sd_ctx() installs ggml's stderr default): saves the
/// logger and makes g_tap_epoch odd BEFORE the logger can be replaced, restores it on every exit path and only then
/// makes the epoch even again. A generation that started before the window sees the epoch move; one that starts
/// inside it reads an odd epoch; so neither can vouch for its result, whatever the interleaving.
class LoggerSwapWindow {
public:
    LoggerSwapWindow() {
        ggml_log_get(&saved_, &saved_user_data_);
        g_tap_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    ~LoggerSwapWindow() {
        ggml_log_set(saved_, saved_user_data_);
        g_tap_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    LoggerSwapWindow(const LoggerSwapWindow &) = delete;
    LoggerSwapWindow & operator=(const LoggerSwapWindow &) = delete;
    LoggerSwapWindow(LoggerSwapWindow &&) = delete;
    LoggerSwapWindow & operator=(LoggerSwapWindow &&) = delete;

private:
    ggml_log_callback saved_ = nullptr;
    void * saved_user_data_ = nullptr;
};

#if defined(KGGML_DIFFUSION_TEST_HOOKS)
/// kggml_diffusion_test_throw_in_next_sd_ctx_as(): the next create on this thread replaces the logger and throws an
/// exception of this kind (KGGML_DIFFUSION_TEST_SD_CTX_THROW_*; 0: none) ...
thread_local int32_t t_throw_in_next_sd_ctx = 0;
/// ... and classifies it as if the context used this GPU backend (KGGML_BACKEND_CPU: as resolved).
thread_local int32_t t_throw_in_next_sd_ctx_gpu_backend = KGGML_BACKEND_CPU;
/// kggml_diffusion_test_upload_error_in_next_sd_ctx(): the next create on this thread fails a GPU weight upload.
thread_local bool t_upload_error_in_next_sd_ctx = false;
/// The seed this thread's last kggml_diffusion_generate() handed to stable-diffusion.cpp.
thread_local int64_t t_last_seed = -1;
#endif

/// Sends `text` to ggml's current logger (the tap, logcat on Android, stderr elsewhere).
void emit_ggml_log(enum ggml_log_level level, const char * text) {
    ggml_log_callback callback = nullptr;
    void * user_data = nullptr;
    ggml_log_get(&callback, &user_data);
    if (callback != nullptr) {
        callback(level, text, user_data);
    }
}

/// The process-wide sd_progress_cb_t. Called by upstream's pretty_progress() / pretty_bytes_progress() on the thread
/// that runs the sampler / model loader. Outside kggml_diffusion_generate() (e.g. weight loading inside
/// new_sd_ctx(), where the loader's worker threads are still joinable) there is no active generation and the call
/// is ignored, so nothing is ever thrown there.
void progress_dispatch(int step, int steps, float time, void * /*data*/) {
    Generation * g = t_generation;
    if (g == nullptr || t_sd_phase == kSdPhaseLoadingLoras) {
        return; // no generation, or the model loader inside apply_loras() (#411): ignored, never thrown from
    }
    if (t_in_preview) {
        // The tiles of a preview's own VAE decode (#410) are not progress of the generation; an abort still stops it.
        if (g->abort_requested()) {
            throw AbortSignal{};
        }
        return;
    }
    g->last_step = step;
    g->last_total = steps;
    if (t_sd_phase == KGGML_DIFFUSION_PHASE_DENOISING) {
        g->denoise_total = steps;
    }
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
    if (g->fault != 0 && step == g->fault_at_step) {
        if (g->fault == KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER ||
            g->fault == KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER_THEN_THROW) {
            emit_ggml_log(GGML_LOG_LEVEL_ERROR, "ggml_metal_buffer_get_id: error: tensor 'leaf_0 (reshaped)' buffer "
                                                "is nil\n");
            if (g->fault == KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER_THEN_THROW) {
                throw_fault(KGGML_DIFFUSION_TEST_FAULT_RUNTIME_ERROR);
            }
        } else if (g->fault == KGGML_DIFFUSION_TEST_FAULT_REPLACE_GGML_LOGGER) {
            ggml_log_set(nullptr, nullptr); // ggml's stderr default, as a backend init elsewhere would install
        } else {
            throw_fault(g->fault);
        }
    }
#endif
    if (g->progress_cb != nullptr) {
        try {
            const ReportingScope reporting;
            g->progress_cb(step, steps, time, g->user_data);
        } catch (...) {
            throw AbortSignal{}; // a C callback must not throw; treat it as a request to stop
        }
    }
    if (g->abort_requested()) {
        throw AbortSignal{};
    }
}

/// `frame` scaled up to the request size with nearest-neighbour sampling when the request is a whole multiple of it (a
/// projection preview has latent resolution), else `frame` itself. The scaled pixels live in t_preview_pixels.
kggml_diffusion_image_view scaled_preview(const sd_image_t & frame, int32_t width, int32_t height) {
    const kggml_diffusion_image_view as_is{frame.data, frame.width, frame.height, frame.channel};
    if (width <= 0 || height <= 0) {
        return as_is;
    }
    const auto w = static_cast<uint32_t>(width);
    const auto h = static_cast<uint32_t>(height);
    if ((frame.width == w && frame.height == h) || w % frame.width != 0 || h % frame.height != 0) {
        return as_is;
    }
    const uint32_t sx = w / frame.width;
    const uint32_t sy = h / frame.height;
    const size_t row = static_cast<size_t>(w) * 3u;
    const size_t src_row = static_cast<size_t>(frame.width) * 3u;
    t_preview_pixels.resize(row * h);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t * src = frame.data + static_cast<size_t>(y / sy) * src_row;
        uint8_t * dst = t_preview_pixels.data() + static_cast<size_t>(y) * row;
        for (uint32_t x = 0; x < w; ++x) {
            std::memcpy(dst + static_cast<size_t>(x) * 3u, src + static_cast<size_t>(x / sx) * 3u, 3u);
        }
    }
    return kggml_diffusion_image_view{t_preview_pixels.data(), w, h, 3u};
}

/// The sd_preview_cb_t stable-diffusion.cpp calls (through kggml_sd_preview_callback(), #410) on the sampling thread.
/// Hands the first frame (video frames are out of scope) to the calling thread's generation, scaled to the request
/// size. Never throws: upstream's preview_image() frees its frames only after the callback returns, so a throwing
/// callback latches an abort for the next progress point instead of unwinding through it.
void preview_dispatch(int step, int frame_count, sd_image_t * frames, bool is_noisy, void * /*data*/) noexcept {
    Generation * g = t_generation;
    if (g == nullptr || g->preview_cb == nullptr || frames == nullptr || frame_count < 1) {
        return;
    }
    const sd_image_t & frame = frames[0];
    if (frame.data == nullptr || frame.width == 0 || frame.height == 0 || frame.channel != 3) {
        return;
    }
    kggml_diffusion_image_view view{};
    try {
        view = scaled_preview(frame, g->width, g->height);
    } catch (...) { // NOLINT(bugprone-empty-catch): no memory for the scaled frame: skip this preview
        return;
    }
    try {
        g->preview_cb(std::abs(step), g->denoise_total, &view, is_noisy ? 1 : 0, g->user_data);
    } catch (...) {
        g->callback_failed = true; // a C callback must not throw; treat it as a request to stop
    }
}

/// Optional stderr echo of stable-diffusion.cpp's log (KGGML_DIFFUSION_LOG=1|debug), off by default.
int log_echo_level() noexcept {
    static const int level = [] {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): read once; Kggml never modifies the environment (no setenv).
        const char * env = std::getenv("KGGML_DIFFUSION_LOG");
        if (env == nullptr || env[0] == '\0' || std::strcmp(env, "0") == 0) return -1;
        if (std::strcmp(env, "debug") == 0) return static_cast<int>(SD_LOG_DEBUG);
        return static_cast<int>(SD_LOG_INFO);
    }();
    return level;
}

/// The process-wide sd_log_cb_t: silences stable-diffusion.cpp (it would otherwise log nothing, but upstream's
/// default progress printer writes to stdout) and keeps the last ERROR line of the calling thread for last_error.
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
// Parameters
// ---------------------------------------------------------------------------------------------------------

kggml_diffusion_context_params default_context_params() {
    kggml_diffusion_context_params p{};
    p.model_path = nullptr;
    p.diffusion_model_path = nullptr;
    p.vae_path = nullptr;
    p.taesd_path = nullptr;
    p.clip_l_path = nullptr;
    p.clip_g_path = nullptr;
    p.t5xxl_path = nullptr;
    p.llm_path = nullptr;
    p.backend = KGGML_BACKEND_CPU;
    p.gpu_device = 0;
    p.n_threads = 0;
    p.use_mmap = 1;
    p.flash_attn = 0;
    p.offload_params_to_cpu = 0;
    p.keep_clip_on_cpu = 0;
    p.keep_vae_on_cpu = 0;
    p.vae_decode_only = 1;
    p.weight_type = -1;
    p.lora_apply_mode = KGGML_DIFFUSION_LORA_APPLY_AUTO;
    p.tae_preview_only = 0;
    p.control_net_path = nullptr;
    p.keep_control_net_on_cpu = 0;
    return p;
}

kggml_diffusion_generate_params default_generate_params() {
    kggml_diffusion_generate_params p{};
    p.prompt = "";
    p.negative_prompt = nullptr;
    p.width = 512;
    p.height = 512;
    p.sample_steps = 20;
    p.cfg_scale = 7.0f;
    p.distilled_guidance = 3.5f;
    p.sample_method = KGGML_DIFFUSION_DEFAULT;
    p.scheduler = KGGML_DIFFUSION_DEFAULT;
    p.seed = -1;
    p.clip_skip = -1;
    p.vae_tiling = 0;
    p.init_image = kggml_diffusion_image_view{nullptr, 0, 0, 0};
    p.mask_image = kggml_diffusion_image_view{nullptr, 0, 0, 0};
    p.strength = 0.75f; // = sd_img_gen_params_init()
    p.loras = nullptr;
    p.lora_count = 0;
    p.preview_mode = KGGML_DIFFUSION_PREVIEW_NONE;
    p.preview_interval = 1;
    p.preview_noisy = 0;
    p.preview_cb = nullptr;
    p.batch_count = 1;
    p.image_cb = nullptr;
    p.control_image = kggml_diffusion_image_view{nullptr, 0, 0, 0};
    p.control_strength = 0.9f; // = sd_img_gen_params_init()
    // #423: stable-diffusion.cpp's defaults; the negative ones depend on the mode (to_sd_cache()).
    sd_cache_params_t cache;
    sd_cache_params_init(&cache);
    p.cache.mode = KGGML_DIFFUSION_CACHE_NONE;
    p.cache.threshold = -1.0f;
    p.cache.start_fraction = cache.start_percent;
    p.cache.end_fraction = -1.0f;
    p.cache.error_decay = cache.error_decay_rate;
    p.cache.relative_threshold = cache.use_relative_threshold ? 1 : 0;
    p.cache.reset_error_on_compute = cache.reset_error_on_compute ? 1 : 0;
    p.cache.spectrum_blend = cache.spectrum_w;
    p.cache.spectrum_degree = cache.spectrum_m;
    p.cache.spectrum_regularization = cache.spectrum_lam;
    p.cache.spectrum_window = cache.spectrum_window_size;
    p.cache.spectrum_window_growth = cache.spectrum_flex_window;
    p.cache.spectrum_warmup_steps = cache.spectrum_warmup_steps;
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

/// The status for an exception (other than a JSON parse error or a refused weight buffer) thrown by new_sd_ctx()
/// after every model file was checked (#318): on a GPU context the backend failed while loading (e.g. ggml-vulkan's
/// vk::SystemError from a compute pipeline the driver cannot build, during the SD 2.x v-prediction probe), so it is
/// BACKEND_UNAVAILABLE and the engine may fall back; on the CPU it is MODEL_LOAD_FAILED.
kggml_status fail_load_exception(bool uses_gpu, int32_t backend, const char * what) {
    const std::string detail = what != nullptr ? what : "unknown error";
    if (uses_gpu) {
        return fail(
            KGGML_STATUS_BACKEND_UNAVAILABLE,
            (std::string(backend_name(backend)) + " backend failed while loading the model: " + detail).c_str());
    }
    return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                ("stable-diffusion.cpp failed while loading the model: " + detail).c_str());
}

#if defined(KGGML_DIFFUSION_TEST_HOOKS)
/// Throws what kggml_diffusion_test_throw_in_next_sd_ctx_as() asked for, as new_sd_ctx() could.
[[noreturn]] void throw_injected_sd_ctx_failure(int32_t kind) {
    switch (kind) {
        case KGGML_DIFFUSION_TEST_SD_CTX_THROW_JSON_PARSE_ERROR:
            // A real parse error from the same library stable-diffusion.cpp parses headers with.
            {
                const nlohmann::json parsed = nlohmann::json::parse("{\"injected\": ");
                throw std::logic_error("nlohmann::json::parse accepted " + parsed.dump()); // unreachable
            }
        case KGGML_DIFFUSION_TEST_SD_CTX_THROW_VOCABULARY_MISSING:
            // What a tokenizer constructor throws for a vocabulary no add-on registered (#450).
            throw VocabularyMissing(KGGML_DIFFUSION_VOCAB_T5);
        case KGGML_DIFFUSION_TEST_SD_CTX_THROW_SYSTEM_ERROR:
            // The shape of ggml-vulkan's vk::SystemError (a std::system_error) on an Adreno 730 (#318).
            throw std::system_error(std::make_error_code(std::errc::io_error),
                                    "vk::Device::createComputePipeline: ErrorUnknown (test hook)");
        default: throw std::runtime_error("injected new_sd_ctx() failure (test hook)");
    }
}
#endif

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

/// True if ggml device `dev` belongs to the GPU backend `kind` (Metal registers as "MTL", Vulkan as "Vulkan",
/// OpenCL as "OpenCL").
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

kggml_status validate_context_params(const kggml_diffusion_context_params & p) {
    if (!is_set(p.model_path) && !is_set(p.diffusion_model_path)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "model_path or diffusion_model_path is required");
    }
    if (p.backend < KGGML_BACKEND_CPU || p.backend >= KGGML_BACKEND_KIND_COUNT) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("unknown backend kind " + std::to_string(p.backend)).c_str());
    }
    if (p.gpu_device < 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "gpu_device must be >= 0");
    }
    if (p.weight_type < -1 || p.weight_type >= static_cast<int32_t>(SD_TYPE_COUNT)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("weight_type " + std::to_string(p.weight_type) + " out of range [-1, " +
                     std::to_string(static_cast<int>(SD_TYPE_COUNT)) + ")")
                        .c_str());
    }
    if (p.lora_apply_mode < KGGML_DIFFUSION_LORA_APPLY_AUTO || p.lora_apply_mode > KGGML_DIFFUSION_LORA_APPLY_RUNTIME) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("unknown lora_apply_mode " + std::to_string(p.lora_apply_mode)).c_str());
    }
    return KGGML_STATUS_OK;
}

/// stable-diffusion.cpp's lora_apply_mode_t for KGGML_DIFFUSION_LORA_APPLY_* (validated).
lora_apply_mode_t to_sd_lora_apply_mode(int32_t mode) noexcept {
    switch (mode) {
        case KGGML_DIFFUSION_LORA_APPLY_MERGE: return LORA_APPLY_IMMEDIATELY;
        case KGGML_DIFFUSION_LORA_APPLY_RUNTIME: return LORA_APPLY_AT_RUNTIME;
        default: return LORA_APPLY_AUTO;
    }
}

/// Distinguishes a missing / unreadable / empty file from a corrupt one (stable-diffusion.cpp reports all as NULL).
kggml_status check_model_file(const char * what, const char * path) {
    if (!is_set(path)) {
        return KGGML_STATUS_OK;
    }
    std::error_code ec;
    if (std::filesystem::is_directory(utf8_path(path), ec)) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED, (std::string(what) + " '" + path + "' is a directory").c_str());
    }
    std::FILE * f = ggml_fopen(path, "rb");
    if (f == nullptr) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED, (std::string("cannot open ") + what + " '" + path + "'").c_str());
    }
    unsigned char probe = 0;
    const size_t n = std::fread(&probe, 1, 1, f);
    static_cast<void>(std::fclose(f)); // read-only probe: a failing fclose() cannot lose data
    if (n != 1) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED, (std::string(what) + " '" + path + "' is empty").c_str());
    }
    return KGGML_STATUS_OK;
}

struct ResolvedBackend {
    std::string spec; // stable-diffusion.cpp backend assignment: one for every module, then exceptions per module
    bool uses_gpu = false;
    ggml_backend_dev_t device = nullptr; // the GPU device (NULL for the CPU)
};

/// The backend spec of a GPU context on `device_name`: every module on that device except those the caller keeps on the
/// CPU. Upstream reads its own keep_*_on_cpu flags only without a backend spec, which Kggml always passes (#549).
/// Module names as sd_parse_backend_assignment() spells them; "vae" covers the TAESD too.
std::string gpu_backend_spec(const kggml_diffusion_context_params & p, const char * device_name) {
    std::string spec = device_name;
    if (p.keep_clip_on_cpu != 0) {
        spec += ",te=cpu";
    }
    if (p.keep_vae_on_cpu != 0) {
        spec += ",vae=cpu";
    }
    if (is_set(p.control_net_path) && p.keep_control_net_on_cpu != 0) {
        spec += ",controlnet=cpu";
    }
    return spec;
}

/// The single place that maps kggml_backend_kind to stable-diffusion.cpp's backend spec. CPU pins every module to
/// the ggml "CPU" device (no GPU backend is ever created). Requires the runtime to be initialized.
kggml_status resolve_backend(const kggml_diffusion_context_params & p, ResolvedBackend & out) {
    out = ResolvedBackend{};
    if (p.backend == KGGML_BACKEND_CPU) {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu == nullptr) {
            return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, "the kggml runtime has no ggml CPU device");
        }
        out.spec = ggml_backend_dev_name(cpu);
        return KGGML_STATUS_OK;
    }
    if (p.backend == KGGML_BACKEND_COREML) {
        return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, "stable-diffusion.cpp has no CoreML backend (use Metal or CPU)");
    }
    int32_t available = 0;
    if (kggml_runtime_backend_available(p.backend, &available) != KGGML_STATUS_OK || available != 1) {
        return fail(
            KGGML_STATUS_BACKEND_UNAVAILABLE,
            (std::string(backend_name(p.backend)) + " backend is not available in this kggml runtime / on this device")
                .c_str());
    }
    int32_t seen = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!device_matches(dev, p.backend)) continue;
        if (seen++ == p.gpu_device) {
            out.spec = gpu_backend_spec(p, ggml_backend_dev_name(dev));
            out.uses_gpu = true;
            out.device = dev;
            return KGGML_STATUS_OK;
        }
    }
    return fail(KGGML_STATUS_BACKEND_UNAVAILABLE,
                (std::string(backend_name(p.backend)) + " device " + std::to_string(p.gpu_device) + " not found (" +
                 std::to_string(seen) + " device(s) of that kind)")
                    .c_str());
}

/// GPU memory a generation needs on top of the weights (compute buffers). Heuristic: SD 1.x / 2.x / SD-Turbo at
/// 512x512 peak at roughly 1 GiB (the VAE decode); larger images need more, so this only catches clear misfits.
constexpr uint64_t kGpuComputeReserveBytes = uint64_t{1} << 30;

/// Why `weight_bytes` + kGpuComputeReserveBytes does not fit in `free_bytes`, or "" when it does or `total_bytes` is 0
/// (the device reports no memory figures).
std::string gpu_budget_shortfall(uint64_t weight_bytes, uint64_t free_bytes, uint64_t total_bytes) {
    if (total_bytes == 0) {
        return {};
    }
    const uint64_t need = weight_bytes + kGpuComputeReserveBytes;
    if (need >= weight_bytes && need <= free_bytes) { // need < weight_bytes: overflow, never fits
        return {};
    }
    const auto mib = [](uint64_t bytes) { return std::to_string(bytes / (uint64_t{1} << 20)); };
    return "the model needs about " + mib(need) + " MiB of GPU memory (" + mib(weight_bytes) + " MiB of weights + " +
           mib(kGpuComputeReserveBytes) + " MiB of compute buffers) but the GPU has " + mib(free_bytes) +
           " MiB available of " + mib(total_bytes) + " MiB (recommendedMaxWorkingSetSize on Apple GPUs)";
}

/// Size of the file at `path` in bytes (0 when unset or unreadable).
uint64_t file_bytes(const char * path) {
    if (!is_set(path)) {
        return 0;
    }
    std::error_code ec;
    const auto size = std::filesystem::file_size(utf8_path(path), ec);
    return ec ? 0 : static_cast<uint64_t>(size);
}

/// Estimated bytes of weights the GPU backend holds: every file whose module runs on the GPU (a full checkpoint in
/// model_path counts whole). Zero when the weights stay on the CPU between computes (offload_params_to_cpu).
uint64_t gpu_weight_bytes(const kggml_diffusion_context_params & p) {
    if (p.offload_params_to_cpu != 0) {
        return 0;
    }
    uint64_t total = file_bytes(p.model_path) + file_bytes(p.diffusion_model_path);
    if (p.keep_clip_on_cpu == 0) {
        total +=
            file_bytes(p.clip_l_path) + file_bytes(p.clip_g_path) + file_bytes(p.t5xxl_path) + file_bytes(p.llm_path);
    }
    if (p.keep_vae_on_cpu == 0) {
        total += file_bytes(p.vae_path) + file_bytes(p.taesd_path);
    }
    if (p.keep_control_net_on_cpu == 0) {
        total += file_bytes(p.control_net_path);
    }
    return total;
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

kggml_status validate_generate_params(const kggml_diffusion_generate_params & p) {
    if (p.prompt == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "prompt is NULL");
    }
    if (p.width <= 0 || p.height <= 0 || p.width % 8 != 0 || p.height % 8 != 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("width / height must be positive multiples of 8, got " +
                                                    std::to_string(p.width) + "x" + std::to_string(p.height))
                                                       .c_str());
    }
    if (p.width > 16384 || p.height > 16384) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "width / height must be <= 16384");
    }
    if (p.sample_steps <= 0 || p.sample_steps > 10000) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("sample_steps must be in [1, 10000], got " + std::to_string(p.sample_steps)).c_str());
    }
    // NaN / infinite guidance would only surface as a black or garbage image after the whole run (#387).
    if (!std::isfinite(p.cfg_scale) || p.cfg_scale < 0.0f) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("cfg_scale must be finite and >= 0, got " + std::to_string(p.cfg_scale)).c_str());
    }
    if (!std::isfinite(p.distilled_guidance) || p.distilled_guidance < 0.0f) {
        return fail(
            KGGML_STATUS_INVALID_ARGUMENT,
            ("distilled_guidance must be finite and >= 0, got " + std::to_string(p.distilled_guidance)).c_str());
    }
    if (p.sample_method < KGGML_DIFFUSION_DEFAULT || p.sample_method >= static_cast<int32_t>(SAMPLE_METHOD_COUNT)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("sample_method " + std::to_string(p.sample_method) + " out of range").c_str());
    }
    if (p.scheduler < KGGML_DIFFUSION_DEFAULT || p.scheduler >= static_cast<int32_t>(SCHEDULER_COUNT)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("scheduler " + std::to_string(p.scheduler) + " out of range").c_str());
    }
    return KGGML_STATUS_OK;
}

/// Rejects an image-to-image request (#291) that is not well-formed for `context`. Runs before any stable-diffusion.cpp
/// call: an init image on a context without the VAE encoder would hit upstream's GGML_ASSERT(!decode_only) and abort the
/// process, and a size mismatch would be resized silently.
kggml_status validate_image_to_image(const kggml_diffusion_context & context,
                                     const kggml_diffusion_generate_params & p) {
    const kggml_diffusion_image_view & init = p.init_image;
    const kggml_diffusion_image_view & mask = p.mask_image;
    if (init.data == nullptr) {
        if (mask.data != nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "mask_image needs an init_image");
        }
        return KGGML_STATUS_OK;
    }
    if (context.vae_decode_only) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    "init_image needs a context created with vae_decode_only = 0 (the VAE encoder is not loaded)");
    }
    if (init.channels != 3) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("init_image must have 3 channels (RGB8), got " + std::to_string(init.channels)).c_str());
    }
    if (init.width != static_cast<uint32_t>(p.width) || init.height != static_cast<uint32_t>(p.height)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("init_image must be exactly " + std::to_string(p.width) + "x" + std::to_string(p.height) +
                     " (width x height), got " + std::to_string(init.width) + "x" + std::to_string(init.height))
                        .c_str());
    }
    if (mask.data != nullptr) {
        if (mask.channels != 1) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("mask_image must have 1 channel, got " + std::to_string(mask.channels)).c_str());
        }
        if (mask.width != init.width || mask.height != init.height) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("mask_image must be the init_image's size " + std::to_string(init.width) + "x" +
                         std::to_string(init.height) + ", got " + std::to_string(mask.width) + "x" +
                         std::to_string(mask.height))
                            .c_str());
        }
    }
    if (std::isnan(p.strength) || p.strength <= 0.0f || p.strength > 1.0f) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("strength must be in (0, 1], got " + std::to_string(p.strength)).c_str());
    }
    return KGGML_STATUS_OK;
}

/// Rejects a control image (#419) that is not well-formed for `context`.
kggml_status validate_control(const kggml_diffusion_context & context, const kggml_diffusion_generate_params & p) {
    const kggml_diffusion_image_view & control = p.control_image;
    if (control.data == nullptr) {
        return KGGML_STATUS_OK;
    }
    if (!context.has_control_net) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    "control_image needs a context created with a control_net_path (no ControlNet is loaded)");
    }
    if (control.channels != 3 || control.width == 0 || control.height == 0 || control.width > 16384 ||
        control.height > 16384) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("control_image must be a non-empty RGB8 image (3 channels) of at most 16384x16384, got " +
                     std::to_string(control.width) + "x" + std::to_string(control.height) + " with " +
                     std::to_string(control.channels) + " channels")
                        .c_str());
    }
    if (!std::isfinite(p.control_strength) || p.control_strength < 0.0f) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("control_strength must be finite and >= 0, got " + std::to_string(p.control_strength)).c_str());
    }
    return KGGML_STATUS_OK;
}

/// Rejects live-preview settings (#410) that are not well-formed for `context`.
kggml_status validate_preview(const kggml_diffusion_context & context, const kggml_diffusion_generate_params & p) {
    if (p.preview_mode < KGGML_DIFFUSION_PREVIEW_NONE || p.preview_mode > KGGML_DIFFUSION_PREVIEW_VAE) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("preview_mode " + std::to_string(p.preview_mode) + " out of range").c_str());
    }
    if (p.preview_mode == KGGML_DIFFUSION_PREVIEW_NONE) {
        return KGGML_STATUS_OK;
    }
    if (p.preview_interval < 1 || p.preview_interval > 10000) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("preview_interval must be in [1, 10000], got " + std::to_string(p.preview_interval)).c_str());
    }
    if (p.preview_mode == KGGML_DIFFUSION_PREVIEW_TAE && !context.has_taesd) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    "KGGML_DIFFUSION_PREVIEW_TAE needs a context created with a taesd_path (the TAESD model)");
    }
    return KGGML_STATUS_OK;
}

/// Rejects a batch (#422) that is not well-formed.
kggml_status validate_batch(const kggml_diffusion_generate_params & p) {
    if (p.batch_count < 1 || p.batch_count > KGGML_DIFFUSION_MAX_BATCH) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("batch_count must be in [1, " + std::to_string(KGGML_DIFFUSION_MAX_BATCH) + "], got " +
                     std::to_string(p.batch_count))
                        .c_str());
    }
    if (p.batch_count > 1 && p.image_cb == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "batch_count > 1 needs an image_cb to receive the images");
    }
    if (p.seed > std::numeric_limits<int64_t>::max() - (p.batch_count - 1)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("seed " + std::to_string(p.seed) + " is too large for a batch of " +
                                                    std::to_string(p.batch_count) + " (image i uses seed + i)")
                                                       .c_str());
    }
    return KGGML_STATUS_OK;
}

/// `cache` in stable-diffusion.cpp's terms, its negative (per-mode default) values resolved (#423).
sd_cache_params_t to_sd_cache(const kggml_diffusion_cache_params & cache) {
    sd_cache_params_t sd;
    sd_cache_params_init(&sd);
    sd.mode = static_cast<sd_cache_mode_t>(cache.mode);
    if (cache.threshold >= 0.0f) { // otherwise the defaults, which sd_cache_params_init() leaves to the mode
        sd.reuse_threshold = cache.threshold;
        sd.residual_diff_threshold = cache.threshold;
    }
    sd.start_percent = cache.start_fraction;
    if (cache.end_fraction >= 0.0f) {
        sd.end_percent = cache.end_fraction;
        sd.spectrum_stop_percent = cache.end_fraction;
    }
    sd.error_decay_rate = cache.error_decay;
    sd.use_relative_threshold = cache.relative_threshold != 0;
    sd.reset_error_on_compute = cache.reset_error_on_compute != 0;
    sd.spectrum_w = cache.spectrum_blend;
    sd.spectrum_m = cache.spectrum_degree;
    sd.spectrum_lam = cache.spectrum_regularization;
    sd.spectrum_window_size = cache.spectrum_window;
    sd.spectrum_flex_window = cache.spectrum_window_growth;
    sd.spectrum_warmup_steps = cache.spectrum_warmup_steps;
    return sd;
}

const char * cache_mode_name(int32_t mode) noexcept {
    switch (mode) {
        case KGGML_DIFFUSION_CACHE_EASYCACHE: return "EASYCACHE";
        case KGGML_DIFFUSION_CACHE_UCACHE: return "UCACHE";
        case KGGML_DIFFUSION_CACHE_DBCACHE: return "DBCACHE";
        case KGGML_DIFFUSION_CACHE_SPECTRUM: return "SPECTRUM";
        default: return nullptr;
    }
}

/// The parameters `cache`'s mode reads, checked; "" when they are fine.
std::string cache_parameter_problem(const kggml_diffusion_cache_params & cache) {
    const auto within = [](float v, float low, float high) { return v >= low && v <= high; }; // false for NaN
    if (cache.mode == KGGML_DIFFUSION_CACHE_SPECTRUM) {
        if (!within(cache.spectrum_blend, 0.0f, 1.0f)) return "spectrum_blend must be in [0, 1]";
        if (cache.spectrum_degree < 1 || cache.spectrum_degree > 8) return "spectrum_degree must be in [1, 8]";
        if (!std::isfinite(cache.spectrum_regularization) || cache.spectrum_regularization <= 0.0f) {
            return "spectrum_regularization must be finite and > 0";
        }
        if (cache.spectrum_window < 1 || cache.spectrum_window > 10000) {
            return "spectrum_window must be in [1, 10000]";
        }
        if (!within(cache.spectrum_window_growth, 0.0f, 1000.0f)) {
            return "spectrum_window_growth must be in [0, 1000]";
        }
        if (cache.spectrum_warmup_steps < 0 || cache.spectrum_warmup_steps > 10000) {
            return "spectrum_warmup_steps must be in [0, 10000]";
        }
    } else if (!std::isfinite(cache.threshold)) {
        return "threshold must be finite";
    }
    if (cache.mode == KGGML_DIFFUSION_CACHE_DBCACHE) return "";
    if (std::isnan(cache.end_fraction) || cache.end_fraction == 0.0f || cache.end_fraction > 1.0f) {
        return "end_fraction must be in (0, 1]";
    }
    if (cache.mode == KGGML_DIFFUSION_CACHE_SPECTRUM) return "";
    if (!within(cache.start_fraction, 0.0f, 1.0f) || cache.start_fraction >= to_sd_cache(cache).end_percent) {
        return "start_fraction must be in [0, 1) and below end_fraction";
    }
    if (cache.mode == KGGML_DIFFUSION_CACHE_UCACHE && !within(cache.error_decay, 0.0f, 1.0f)) {
        return "error_decay must be in [0, 1]";
    }
    return "";
}

/// Rejects a step cache (#423) that is not well-formed, or that stable-diffusion.cpp would silently leave out.
kggml_status validate_cache(const kggml_diffusion_context & context, const kggml_diffusion_generate_params & p) {
    if (p.cache.mode == KGGML_DIFFUSION_CACHE_NONE) {
        return KGGML_STATUS_OK;
    }
    const char * name = cache_mode_name(p.cache.mode);
    if (name == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("cache mode " + std::to_string(p.cache.mode) + " is not supported").c_str());
    }
    if (const std::string problem = cache_parameter_problem(p.cache); !problem.empty()) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("step cache " + std::string(name) + ": " + problem).c_str());
    }
    if (context.sd != nullptr && (kggml_sd_cache_modes(context.sd) & (1 << p.cache.mode)) == 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("step cache " + std::string(name) + " does not support this model (UCACHE is for UNets, i.e. SD " +
                     "1.x / 2.x / XL; EASYCACHE and DBCACHE for DiT models; SPECTRUM for both)")
                        .c_str());
    }
    if (p.cache.mode == KGGML_DIFFUSION_CACHE_SPECTRUM &&
        (p.sample_method == EULER_CFG_PP_SAMPLE_METHOD || p.sample_method == EULER_A_CFG_PP_SAMPLE_METHOD)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "step cache SPECTRUM does not support the CFG++ samplers");
    }
    return KGGML_STATUS_OK;
}

/// The cache of request `p` for stable-diffusion.cpp. SPECTRUM treats an end that rounds down to step 0 as "no end", so a
/// range too short for a single step becomes no cache at all.
sd_cache_params_t sd_cache_for(const kggml_diffusion_generate_params & p) {
    sd_cache_params_t cache = to_sd_cache(p.cache);
    const bool partial = p.init_image.data != nullptr && p.strength < 1.0f;
    const auto requested = static_cast<float>(p.sample_steps);
    const float steps = partial ? std::floor(requested * p.strength) + 1.0f : requested;
    if (cache.mode == SD_CACHE_SPECTRUM && cache.spectrum_stop_percent * steps < 1.0f) {
        cache.mode = SD_CACHE_DISABLED;
    }
    return cache;
}

/// Copies the live-preview settings (#410) and the request size of `p` into `g`.
void set_preview(Generation & g, const kggml_diffusion_generate_params & p) {
    g.width = p.width;
    g.height = p.height;
    if (p.preview_cb != nullptr && p.preview_mode != KGGML_DIFFUSION_PREVIEW_NONE) {
        g.preview_cb = p.preview_cb;
        g.preview_mode = p.preview_mode;
        g.preview_interval = p.preview_interval;
        g.preview_noisy = p.preview_noisy != 0;
    }
}

/// Upstream's view of a borrowed image. stable-diffusion.cpp only reads init / mask / control images (sd_image_to_tensor()), so
/// casting away const is safe; nothing is copied here.
sd_image_t to_sd_image(const kggml_diffusion_image_view & view) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): upstream only reads it, see above
    return sd_image_t{view.width, view.height, view.channels, const_cast<uint8_t *>(view.data)};
}

/// The multiple a generation's width / height must have on `context` (#304).
int32_t spatial_multiple(const kggml_diffusion_context & context) {
    return context.sd != nullptr ? kggml_sd_spatial_multiple(context.sd) : context.stub_spatial_multiple;
}

/// Rejects a size stable-diffusion.cpp would round up (and return larger than requested) for this model (#304).
kggml_status validate_size_for_model(const kggml_diffusion_context & context,
                                     const kggml_diffusion_generate_params & p) {
    const int32_t multiple = spatial_multiple(context);
    if (multiple <= 0) {
        return fail(KGGML_STATUS_NATIVE_FAILURE,
                    ("unexpected spatial multiple " + std::to_string(multiple) + " for this model").c_str());
    }
    if (p.width % multiple != 0 || p.height % multiple != 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("width/height must be multiples of " + std::to_string(multiple) + " for this model, got " +
                     std::to_string(p.width) + "x" + std::to_string(p.height))
                        .c_str());
    }
    return KGGML_STATUS_OK;
}

/// Identity of a LoRA file a context already checked (#411): path, size and modification time, so a file replaced in
/// place is checked again.
std::string lora_file_key(const std::string & path, uint64_t size, const std::filesystem::file_time_type & mtime) {
    return path + '\n' + std::to_string(size) + '\n' +
           std::to_string(static_cast<long long>(mtime.time_since_epoch().count())); // libc++: __int128 ticks
}

/// Checks the LoRA entries of a request without reading them (#411): count, paths (set, distinct, an existing,
/// readable, non-empty regular file under the size cap) and finite weights. Fills `keys` with each file's
/// lora_file_key().
kggml_status validate_loras(const kggml_diffusion_generate_params & p, std::vector<std::string> & keys) {
    keys.clear();
    if (p.lora_count == 0) {
        return KGGML_STATUS_OK;
    }
    if (p.loras == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "loras is NULL but lora_count is not 0");
    }
    if (p.lora_count > KGGML_DIFFUSION_MAX_LORAS) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("at most " + std::to_string(KGGML_DIFFUSION_MAX_LORAS) +
                                                    " LoRAs per generation, got " + std::to_string(p.lora_count))
                                                       .c_str());
    }
    std::unordered_set<std::string> seen;
    for (uint32_t i = 0; i < p.lora_count; ++i) {
        const kggml_diffusion_lora & lora = p.loras[i];
        if (!is_set(lora.path)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("loras[" + std::to_string(i) + "].path is empty").c_str());
        }
        const std::string path = lora.path;
        if (!std::isfinite(lora.weight)) {
            return fail(
                KGGML_STATUS_INVALID_ARGUMENT,
                ("the weight of LoRA '" + path + "' must be finite, got " + std::to_string(lora.weight)).c_str());
        }
        if (!seen.insert(path).second) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("LoRA '" + path + "' is given more than once").c_str());
        }
        const std::filesystem::path fs_path = utf8_path(path);
        std::error_code ec;
        const auto status = std::filesystem::status(fs_path, ec);
        if (ec || !std::filesystem::exists(status)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("LoRA file '" + path + "' does not exist").c_str());
        }
        if (!std::filesystem::is_regular_file(status)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("LoRA '" + path + "' is not a regular file").c_str());
        }
        const uint64_t size = std::filesystem::file_size(fs_path, ec);
        if (ec) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("cannot read the size of LoRA file '" + path + "': " + ec.message()).c_str());
        }
        if (size == 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("LoRA file '" + path + "' is empty").c_str());
        }
        if (size > KGGML_DIFFUSION_MAX_LORA_FILE_BYTES) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("LoRA file '" + path + "' is " + std::to_string(size) + " bytes, more than the " +
                         std::to_string(KGGML_DIFFUSION_MAX_LORA_FILE_BYTES) + "-byte limit")
                            .c_str());
        }
        std::FILE * f = ggml_fopen(path.c_str(), "rb");
        if (f == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("cannot open LoRA file '" + path + "'").c_str());
        }
        static_cast<void>(std::fclose(f)); // read-only probe: a failing fclose() cannot lose data
        const auto mtime = std::filesystem::last_write_time(fs_path, ec);
        keys.push_back(lora_file_key(path, size, ec ? std::filesystem::file_time_type{} : mtime));
    }
    return KGGML_STATUS_OK;
}

/// lora_file_key() of the file at `path` now, "" when it is gone or cannot be read.
std::string current_lora_file_key(const std::string & path) {
    const std::filesystem::path fs_path = utf8_path(path);
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(fs_path, ec);
    if (ec) return {};
    const auto mtime = std::filesystem::last_write_time(fs_path, ec);
    if (ec) return {};
    return lora_file_key(path, size, mtime);
}

/// Checks each LoRA of `p` against `context`'s model (kggml_sd_check_lora()) unless this context already checked that
/// file (`keys`, from validate_loras()), before any weight is touched (#411). In MERGE mode stable-diffusion.cpp
/// un-merges a LoRA an earlier generation merged by loading its file again: a merged file that changed or disappeared
/// since cannot be taken out of the weights, so that is refused instead of corrupting them.
kggml_status check_loras_against_model(kggml_diffusion_context & context, const kggml_diffusion_generate_params & p,
                                       const std::vector<std::string> & keys) {
    for (const auto & [path, weight] : kggml_sd_merged_loras(context.sd)) {
        const auto used = context.lora_keys.find(path);
        if (used == context.lora_keys.end() || current_lora_file_key(path) != used->second) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("LoRA '" + path + "' was merged into the model's weights by an earlier generation " +
                         "(lora_apply_mode MERGE) and has been changed or deleted since, so it cannot be taken out " +
                         "of them again; restore the file or load the model again")
                            .c_str());
        }
    }
    for (uint32_t i = 0; i < p.lora_count; ++i) {
        const std::string & key = keys[i];
        // A pass at weight 0 leaves out the merge check, so it is remembered apart and only for weight 0.
        const float weight = p.loras[i].weight;
        const std::string checked = weight != 0.0f ? key : key + "\nweight 0";
        if (context.checked_loras.count(key) != 0 || context.checked_loras.count(checked) != 0) {
            continue;
        }
        try {
            kggml_sd_check_lora(context.sd, p.loras[i].path, weight);
        } catch (const LoraMismatch & e) {
            return fail_with_sd_log(KGGML_STATUS_INVALID_ARGUMENT, e.what());
        } catch (const nlohmann::json::exception & e) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("LoRA '" + std::string(p.loras[i].path) + "' could not be parsed: " + e.what()).c_str());
        }
        context.checked_loras.insert(checked);
    }
    for (uint32_t i = 0; i < p.lora_count; ++i) {
        context.lora_keys[p.loras[i].path] = keys[i];
    }
    return KGGML_STATUS_OK;
}

kggml_status check_context(const kggml_diffusion_context * context) noexcept {
    if (context == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "context is NULL");
    }
    return KGGML_STATUS_OK;
}

/// `seed`, or a random one when it is negative. Never handed to stable-diffusion.cpp negative: it would seed the
/// process-wide rand() with the current second, so generations started within it would repeat the seed.
int64_t resolve_seed(int64_t seed) {
    if (seed >= 0) {
        return seed;
    }
    std::random_device random;
    return std::uniform_int_distribution<int64_t>(0, std::numeric_limits<int32_t>::max())(random); // rand()'s range
}

/// Copies the batch (#422) of `p` into `g` and resolves its seed.
void set_batch(Generation & g, const kggml_diffusion_generate_params & p) {
    g.image_cb = p.image_cb;
    g.batch_count = p.batch_count;
    g.seed = resolve_seed(p.seed);
}

/// Owns the sd_image_t array returned by generate_image() (malloc'd array + malloc'd pixel buffers).
struct SdImages {
    sd_image_t * images = nullptr;
    int count = 0;
    ~SdImages() {
        if (images == nullptr) return;
        for (int i = 0; i < count; ++i) {
            std::free(images[i].data);
        }
        std::free(images);
    }
    SdImages() = default;
    SdImages(const SdImages &) = delete;
    SdImages & operator=(const SdImages &) = delete;
    SdImages(SdImages &&) = delete;
    SdImages & operator=(SdImages &&) = delete;
};

/// Marks `context` unusable when ggml logged a nil GPU buffer since `nil_lines_before` (#239). Returns true if it did.
/// Only a context that watches ggml's log (a Metal context, `watch_gpu_log`) is checked: the count is process-wide, so
/// on any other backend a nil-buffer line came from another engine's GPU backend and says nothing about this context.
bool poison_on_nil_buffers(kggml_diffusion_context & context, uint64_t nil_lines_before) {
    if (!context.watch_gpu_log) {
        return false;
    }
    const uint64_t nil_lines = g_gpu_nil_buffer_lines.load(std::memory_order_acquire) - nil_lines_before;
    if (nil_lines == 0) {
        return false;
    }
    context.failed_reason = "the " + std::string(backend_name(context.backend)) + " backend computed on " +
                            std::to_string(nil_lines) +
                            " unallocated (nil) GPU buffer(s) during a generation (out of GPU memory?)";
    return true;
}

/// Whether `g` may generate: not re-entrant, no abort latched or requested, and a context that is still usable.
kggml_status check_can_generate(const Generation & g) {
    if (t_generation != nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    "kggml_diffusion_generate() called re-entrantly from a progress / abort callback");
    }
    if (g.context->abort.load(std::memory_order_acquire)) {
        return fail(KGGML_STATUS_CANCELLED,
                    "an abort is latched on this context (call kggml_diffusion_clear_abort() before generating)");
    }
    if (g.abort_requested()) {
        return fail(KGGML_STATUS_CANCELLED, "the abort callback requested an abort before generation started");
    }
    if (!g.context->failed_reason.empty()) {
        return fail(KGGML_STATUS_NATIVE_FAILURE,
                    ("this diffusion context can no longer generate: " + g.context->failed_reason +
                     "; close it and load the model again, e.g. with the CPU backend")
                        .c_str());
    }
    return KGGML_STATUS_OK;
}

/// Shared by kggml_diffusion_generate() and the simulation test hook: check_can_generate(), the per-thread
/// dispatch scope, AbortSignal -> CANCELLED, and the hand-over of the RGB8 image to the caller. `body` returns the
/// generate_image()-style malloc'd array (g.batch_count images, without pixels when g.image_cb took them) or NULL on
/// failure.
template <typename Body>
kggml_status run_generation(Generation & g, kggml_diffusion_image * out_image, Body && body) {
    install_hooks();
    g.context->cached_steps = 0;
    if (const auto s = check_can_generate(g); s != KGGML_STATUS_OK) return s;

    ensure_ggml_log_tap();
    g.tap_epoch = g_tap_epoch.load(std::memory_order_acquire);
    g.nil_lines_before = g_gpu_nil_buffer_lines.load(std::memory_order_acquire);
    SdImages result;
    // An exception (abort, failed allocation, ...) skips the places where stable-diffusion.cpp frees its compute buffers.
    struct FreeComputeBuffersOnThrow {
        sd_ctx_t * sd;
        int uncaught = std::uncaught_exceptions();
        explicit FreeComputeBuffersOnThrow(sd_ctx_t * context_sd) : sd(context_sd) {}
        ~FreeComputeBuffersOnThrow() {
            if (std::uncaught_exceptions() > uncaught) kggml_sd_free_compute_buffers(sd);
        }
        FreeComputeBuffersOnThrow(const FreeComputeBuffersOnThrow &) = delete;
        FreeComputeBuffersOnThrow & operator=(const FreeComputeBuffersOnThrow &) = delete;
        FreeComputeBuffersOnThrow(FreeComputeBuffersOnThrow &&) = delete;
        FreeComputeBuffersOnThrow & operator=(FreeComputeBuffersOnThrow &&) = delete;
    };
    try {
        GenerationScope scope(g);
        const FreeComputeBuffersOnThrow free_compute_buffers(g.context->sd);
        result.images = std::forward<Body>(body)();
        result.count = result.images != nullptr ? g.batch_count : 0;
    } catch (const AbortSignal &) {
        // Still cancelled, but a context whose backend computed on nil buffers is retired all the same.
        static_cast<void>(poison_on_nil_buffers(*g.context, g.nil_lines_before));
        return fail(
            KGGML_STATUS_CANCELLED,
            ("generation aborted at progress step " + std::to_string(g.last_step) + "/" + std::to_string(g.last_total) +
             (g.batch_count > 1 ? " of image " + std::to_string(g.image_index + 1) + "/" + std::to_string(g.batch_count)
                                : std::string()))
                .c_str());
    } catch (const LoraMismatch & e) {
        // #411: a LoRA delta that does not fit its weight (kggml_sd_check_lora() rejects such files first).
        return fail(KGGML_STATUS_INVALID_ARGUMENT, e.what());
    } catch (const tensor_alloc::AllocationError & e) {
        // #276: a buffer the backend refused mid-generation (cache, control, offloaded weights). The unwind may have
        // left the runners' state inconsistent, so the context is retired.
        g.context->failed_reason =
            std::string("a tensor buffer could not be allocated during a generation (") + e.what() + ")";
        return fail(e.gpu() ? KGGML_STATUS_BACKEND_UNAVAILABLE : KGGML_STATUS_OUT_OF_MEMORY,
                    ("generation failed: " + g.context->failed_reason).c_str());
    } catch (...) {
        // e.g. #238's "a graph compute failed" from a conditioner that ran on nil buffers: still reported as thrown
        // (guarded() maps it), but the context is no longer used.
        if (!poison_on_nil_buffers(*g.context, g.nil_lines_before) && kggml_sd_lora_merge_incomplete(g.context->sd)) {
            g.context->failed_reason = "merging a LoRA into the model's weights failed part-way";
        }
        throw;
    }

    // Checked before the result, which may look complete: the graph ran on unbacked buffers, so the pixels are
    // garbage, and the backend state cannot be trusted for another generation (#239).
    if (poison_on_nil_buffers(*g.context, g.nil_lines_before)) {
        return fail(KGGML_STATUS_NATIVE_FAILURE,
                    ("generation failed: " + g.context->failed_reason + "; the result was discarded").c_str());
    }
    if (g.context->watch_gpu_log && !tap_watched_since(g.tap_epoch)) {
        // Not a retirement: nothing is known to be wrong, the result just cannot be vouched for.
        return fail(KGGML_STATUS_NATIVE_FAILURE,
                    "generation failed: ggml's logger was replaced while it ran (another model loading?), so the "
                    "Metal backend could not be checked for unallocated (nil) buffers; the result was discarded, "
                    "generate again");
    }
    if (result.images == nullptr) {
        return fail_with_sd_log(KGGML_STATUS_NATIVE_FAILURE, "stable-diffusion.cpp failed to generate an image");
    }
    // An abort that arrived after the last progress point (e.g. during the VAE decode) still cancels the call.
    if (g.context->abort.load(std::memory_order_acquire)) {
        return fail(KGGML_STATUS_CANCELLED, "generation aborted after the last denoising step");
    }
    if (g.image_cb != nullptr) { // #422: kggml_sd_image_ready() handed the images over
        if (g.images_delivered != g.batch_count) {
            return fail(KGGML_STATUS_NATIVE_FAILURE,
                        ("stable-diffusion.cpp returned " + std::to_string(g.images_delivered) + " of " +
                         std::to_string(g.batch_count) + " images")
                            .c_str());
        }
        g.context->cached_steps = g.cached_steps;
        return KGGML_STATUS_OK;
    }
    sd_image_t & img = result.images[0];
    if (img.data == nullptr || img.width == 0 || img.height == 0 || img.channel != 3) {
        return fail(KGGML_STATUS_NATIVE_FAILURE,
                    ("stable-diffusion.cpp returned an unexpected image (" + std::to_string(img.width) + "x" +
                     std::to_string(img.height) + "x" + std::to_string(img.channel) + ")")
                        .c_str());
    }
    out_image->width = img.width;
    out_image->height = img.height;
    out_image->channels = img.channel;
    out_image->data = img.data; // zero-copy hand-over of upstream's malloc'd RGB8 buffer
    img.data = nullptr;
    g.context->cached_steps = g.cached_steps;
    return KGGML_STATUS_OK;
}

std::mutex & create_mutex() {
    static std::mutex m;
    return m;
}

} // namespace

#if defined(KGGML_DIFFUSION_TEST_HOOKS)
/// The fake model of kggml_diffusion_test_check_lora() / _merge_lora() (#411): two deterministic F32 weights in a CPU
/// backend buffer, under stable-diffusion.cpp's internal names.
struct FakeLoraModel {
    ggml_context * ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * linear = nullptr;
    std::map<std::string, ggml_tensor *> tensors;

    FakeLoraModel()
        : ctx(new_metadata_context()), backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)) {
        if (ctx == nullptr || backend == nullptr) {
            release();
            throw std::runtime_error("cannot create the fake LoRA model");
        }
        linear = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 8);
        ggml_set_name(linear, "model.diffusion_model.kggml_test.linear.weight");
        ggml_tensor * square = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 16);
        ggml_set_name(square, "model.diffusion_model.kggml_test.square.weight");
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (buffer == nullptr) {
            release();
            throw std::runtime_error("cannot allocate the fake LoRA model");
        }
        for (ggml_tensor * t : {linear, square}) {
            std::vector<float> values(static_cast<size_t>(ggml_nelements(t)));
            uint32_t s = 0x2545F491u;
            for (float & v : values) {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                v = static_cast<float>(s & 0xFFFFu) / 65535.0f - 0.5f;
            }
            ggml_backend_tensor_set(t, values.data(), 0, values.size() * sizeof(float));
            tensors[ggml_get_name(t)] = t;
        }
    }
    ~FakeLoraModel() { release(); }
    FakeLoraModel(const FakeLoraModel &) = delete;
    FakeLoraModel & operator=(const FakeLoraModel &) = delete;
    FakeLoraModel(FakeLoraModel &&) = delete;
    FakeLoraModel & operator=(FakeLoraModel &&) = delete;

private:
    static ggml_context * new_metadata_context() {
        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead() * 4;
        params.no_alloc = true;
        return ggml_init(params);
    }

    void release() noexcept {
        if (buffer != nullptr) ggml_backend_buffer_free(buffer);
        if (backend != nullptr) ggml_backend_free(backend);
        if (ctx != nullptr) ggml_free(ctx);
        buffer = nullptr;
        backend = nullptr;
        ctx = nullptr;
    }
};
#endif
} // namespace kggml::diffusion

// ---------------------------------------------------------------------------------------------------------
// Live previews: the hooks the patched stable-diffusion.cpp calls (src/sd_preview.hpp, #410)
// ---------------------------------------------------------------------------------------------------------

sd_preview_cb_t kggml_sd_preview_callback() noexcept {
    const kggml::diffusion::Generation * g = kggml::diffusion::t_generation;
    if (g == nullptr || g->preview_cb == nullptr || g->preview_mode == KGGML_DIFFUSION_PREVIEW_NONE) {
        return nullptr;
    }
    return &kggml::diffusion::preview_dispatch;
}

preview_t kggml_sd_preview_mode() noexcept {
    const kggml::diffusion::Generation * g = kggml::diffusion::t_generation;
    return g != nullptr && g->preview_cb != nullptr ? static_cast<preview_t>(g->preview_mode) : PREVIEW_NONE;
}

bool kggml_sd_preview_due(int step, bool noisy) noexcept {
    kggml::diffusion::Generation * g = kggml::diffusion::t_generation;
    if (g == nullptr || g->preview_cb == nullptr || g->preview_mode == KGGML_DIFFUSION_PREVIEW_NONE ||
        noisy != g->preview_noisy || step == 0) {
        return false;
    }
    // A negative step is the first model evaluation of a second-order step (Heun, DPM2, ...); its positive evaluation
    // follows, except on the last step, which upstream then reports as -total.
    const int total = g->denoise_total;
    if (step < 0 && (total <= 0 || step != -total)) {
        return false;
    }
    const int shown = std::abs(step);
    if (shown == g->last_preview_step || shown % g->preview_interval != 0) {
        return false;
    }
    g->last_preview_step = shown;
    return true;
}

kggml_sd_preview_scope::kggml_sd_preview_scope() noexcept : saved_(kggml::diffusion::t_in_preview) {
    kggml::diffusion::t_in_preview = true;
}

kggml_sd_preview_scope::~kggml_sd_preview_scope() {
    kggml::diffusion::t_in_preview = saved_;
}

// ---------------------------------------------------------------------------------------------------------
// Batches: the hooks the patched stable-diffusion.cpp calls (src/sd_batch.hpp, #422)
// ---------------------------------------------------------------------------------------------------------

void kggml_sd_image_begin(int index) noexcept {
    kggml::diffusion::Generation * g = kggml::diffusion::t_generation;
    if (g == nullptr) {
        return;
    }
    g->image_index = index;
    g->last_preview_step = 0;
}

void kggml_sd_steps_cached(int steps) noexcept {
    if (kggml::diffusion::t_generation != nullptr) {
        kggml::diffusion::t_generation->cached_steps += steps;
    }
}

bool kggml_sd_wants_images() noexcept {
    const kggml::diffusion::Generation * g = kggml::diffusion::t_generation;
    return g != nullptr && g->image_cb != nullptr;
}

void kggml_sd_image_ready(int index, sd_image_t image) {
    namespace d = kggml::diffusion;
    struct Free {
        void operator()(uint8_t * p) const noexcept { std::free(p); }
    };
    const std::unique_ptr<uint8_t, Free> pixels(image.data);
    d::Generation * g = d::t_generation;
    if (g == nullptr || g->image_cb == nullptr) {
        return;
    }
    if (g->abort_requested()) {
        throw d::AbortSignal{};
    }
    if (g->context->watch_gpu_log &&
        (d::g_gpu_nil_buffer_lines.load(std::memory_order_acquire) != g->nil_lines_before ||
         !d::tap_watched_since(g->tap_epoch))) {
        return; // possibly garbage (#239): never delivered, and run_generation() fails the call for the same reason
    }
    if (image.data == nullptr || image.width == 0 || image.height == 0 || image.channel != 3) {
        throw std::runtime_error("stable-diffusion.cpp returned an unexpected image (" + std::to_string(image.width) +
                                 "x" + std::to_string(image.height) + "x" + std::to_string(image.channel) + ")");
    }
    const kggml_diffusion_image_view view{image.data, image.width, image.height, image.channel};
    try {
        g->image_cb(index, g->seed + index, &view, g->user_data);
    } catch (...) {
        throw d::AbortSignal{}; // a C callback must not throw; treat it as a request to stop
    }
    ++g->images_delivered;
}

#if defined(KGGML_DIFFUSION_TEST_HOOKS)
namespace kggml::diffusion {
namespace {

/// Emits a simulated preview of `step` the way StableDiffusionGGML::preview_image() does: asks kggml_sd_preview_due()
/// and kggml_sd_preview_callback(), inside a kggml_sd_preview_scope, with a latent-resolution (width / 8 x height / 8)
/// frame whose pixel (x, y) is {step & 255, x & 255, y & 255}.
void simulate_preview(int32_t step, int32_t width, int32_t height, bool noisy) {
    if (!kggml_sd_preview_due(step, noisy)) {
        return;
    }
    const sd_preview_cb_t callback = kggml_sd_preview_callback();
    if (callback == nullptr) {
        return;
    }
    const kggml_sd_preview_scope preview;
    const auto w = static_cast<uint32_t>(width / 8 > 0 ? width / 8 : 1);
    const auto h = static_cast<uint32_t>(height / 8 > 0 ? height / 8 : 1);
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            uint8_t * p = px.data() + (static_cast<size_t>(y) * w + x) * 3u;
            p[0] = static_cast<uint8_t>(step & 255);
            p[1] = static_cast<uint8_t>(x & 255u);
            p[2] = static_cast<uint8_t>(y & 255u);
        }
    }
    sd_image_t frame{w, h, 3u, px.data()};
    callback(step, 1, &frame, noisy, nullptr);
}

/// A malloc'd 1x1 image like generate_image() returns, for hooks whose pixels do not matter.
sd_image_t * blank_test_image() {
    auto * images = static_cast<sd_image_t *>(std::calloc(1, sizeof(sd_image_t)));
    auto * pixels = static_cast<uint8_t *>(std::calloc(3, 1));
    if (images == nullptr || pixels == nullptr) {
        std::free(images);
        std::free(pixels);
        throw std::bad_alloc();
    }
    images[0] = sd_image_t{1, 1, 3, pixels};
    return images;
}

/// The malloc'd width x height image `index` of a simulated batch: pixel (x, y) = {x, y, x + y + index} & 255.
sd_image_t gradient_test_image(int32_t width, int32_t height, int32_t index) {
    const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
    auto * px = static_cast<uint8_t *>(std::malloc(n));
    if (px == nullptr) throw std::bad_alloc();
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            uint8_t * p = px + (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3u;
            p[0] = static_cast<uint8_t>(x & 255);
            p[1] = static_cast<uint8_t>(y & 255);
            p[2] = static_cast<uint8_t>((x + y + index) & 255);
        }
    }
    return sd_image_t{static_cast<uint32_t>(width), static_cast<uint32_t>(height), 3u, px};
}

/// The test hooks' generation: kggml_diffusion_generate()'s machinery with stable-diffusion.cpp's sampler replaced by
/// loops reporting through upstream's own pretty_progress() (see kggml_diffusion_testing.h).
kggml_status simulate_generation(kggml_diffusion_context * context, const kggml_diffusion_generate_params & params,
                                 int32_t encode_tiles, int32_t decode_tiles,
                                 kggml_diffusion_progress_callback progress_cb, kggml_diffusion_abort_callback abort_cb,
                                 void * user_data, int32_t fault_at_step, int32_t fault,
                                 kggml_diffusion_image * out_image) {
    return guarded("kggml_diffusion_test_simulate_generate", [&] {
        if (out_image == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_image is NULL");
        *out_image = kggml_diffusion_image{};
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        const int32_t steps = params.sample_steps;
        const int32_t width = params.width;
        const int32_t height = params.height;
        if (steps <= 0 || width <= 0 || height <= 0 || encode_tiles < 0 || decode_tiles < 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "steps / width / height must be > 0 and encode_tiles / decode_tiles >= 0");
        }
        if (const auto s = validate_preview(*context, params); s != KGGML_STATUS_OK) return s;
        if (const auto s = validate_batch(params); s != KGGML_STATUS_OK) return s;
        Generation g;
        g.context = context;
        g.progress_cb = progress_cb;
        g.abort_cb = abort_cb;
        g.user_data = user_data;
        g.fault_at_step = fault_at_step;
        g.fault = fault;
        set_preview(g, params);
        set_batch(g, params);
        return run_generation(g, out_image, [&]() -> sd_image_t * {
            // Tiled VAE encode (#291): the tiles of process_tiles_2d(), inside the scope the patch opens.
            if (encode_tiles > 0) {
                const kggml_sd_phase_scope phase(KGGML_DIFFUSION_PHASE_VAE_ENCODE);
                for (int32_t tile = 0; tile <= encode_tiles; ++tile) {
                    pretty_progress(tile, encode_tiles, 0.02f);
                }
            }
            // Every image is sampled, then every image is decoded, like generate_image() (#422).
            for (int32_t image = 0; image < g.batch_count; ++image) {
                kggml_sd_image_begin(image);
                // Same reporting pattern as StableDiffusionGGML::sample(): 0 at the start, then for each step its
                // previews (noisy input first, then the denoised estimate, #410) and 1..steps.
                pretty_progress(0, steps, 0.0f);
                for (int32_t step = 1; step <= steps; ++step) {
                    simulate_preview(step, width, height, true);
                    simulate_preview(step, width, height, false);
                    pretty_progress(step, steps, 0.01f);
                }
            }
            SdImages images;
            images.images = static_cast<sd_image_t *>(std::calloc(KGGML_DIFFUSION_MAX_BATCH, sizeof(sd_image_t)));
            if (images.images == nullptr) throw std::bad_alloc();
            images.count = g.batch_count;
            for (int32_t image = 0; image < g.batch_count; ++image) {
                kggml_sd_image_begin(image);
                if (decode_tiles > 0) {
                    const kggml_sd_phase_scope phase(KGGML_DIFFUSION_PHASE_VAE_DECODE);
                    for (int32_t tile = 0; tile <= decode_tiles; ++tile) {
                        pretty_progress(tile, decode_tiles, 0.03f);
                    }
                }
                const sd_image_t decoded = gradient_test_image(width, height, image);
                if (kggml_sd_wants_images()) {
                    kggml_sd_image_ready(image, decoded);
                } else {
                    images.images[image] = decoded;
                }
            }
            return std::exchange(images.images, nullptr);
        });
    });
}

} // namespace
} // namespace kggml::diffusion
#endif // KGGML_DIFFUSION_TEST_HOOKS

using kggml::diffusion::fail;
using kggml::diffusion::guarded;

extern "C" {

// ---------------------------------------------------------------------------------------------------------
// Versions
// ---------------------------------------------------------------------------------------------------------

KGGML_DIFFUSION_API const char * kggml_diffusion_version(void) {
    return KGGML_DIFFUSION_VERSION_STRING;
}

KGGML_DIFFUSION_API const char * kggml_diffusion_upstream_version(void) {
    return KGGML_DIFFUSION_UPSTREAM_VERSION;
}

KGGML_DIFFUSION_API const char * kggml_diffusion_upstream_commit(void) {
    return KGGML_DIFFUSION_UPSTREAM_COMMIT;
}

KGGML_DIFFUSION_API const char * kggml_diffusion_system_info(void) {
    try {
        // Needs no init, but on Android the CPU backend is a module the runtime registers first (issue #159);
        // without it the CPU features are missing. No-op where the CPU backend is linked; idempotent.
        (void) kggml_runtime_load_cpu_backend();
        const char * info = sd_get_system_info();
        return info != nullptr ? info : "";
    } catch (...) {
        return "";
    }
}

// ---------------------------------------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------------------------------------

KGGML_DIFFUSION_API kggml_status kggml_diffusion_context_default_params(kggml_diffusion_context_params * params) {
    return guarded(__func__, [&] {
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        *params = kggml::diffusion::default_context_params();
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_context_create(const kggml_diffusion_context_params * params,
                                                                kggml_diffusion_context ** out_context) {
    return guarded(__func__, [&] {
        namespace d = kggml::diffusion;
        if (out_context == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_context is NULL");
        *out_context = nullptr;
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        const kggml_diffusion_context_params p = *params;
        if (const auto s = d::validate_context_params(p); s != KGGML_STATUS_OK) return s;

        // Every file is checked up front so a typo is MODEL_LOAD_FAILED naming the file, not an upstream log line.
        const std::pair<const char *, const char *> files[] = {
            {"model file", p.model_path},
            {"diffusion model file", p.diffusion_model_path},
            {"VAE file", p.vae_path},
            {"TAESD file", p.taesd_path},
            {"CLIP-L file", p.clip_l_path},
            {"CLIP-G file", p.clip_g_path},
            {"T5-XXL file", p.t5xxl_path},
            {"LLM text encoder file", p.llm_path},
            {"ControlNet file", p.control_net_path},
        };
        for (const auto & f : files) {
            if (const auto s = d::check_model_file(f.first, f.second); s != KGGML_STATUS_OK) return s;
        }

        auto context = std::make_unique<kggml_diffusion_context>();
        const kggml_status rt = kggml_runtime_init();
        if (rt != KGGML_STATUS_OK) {
            return fail(rt, (std::string("kggml_runtime_init failed: ") + kggml_runtime_last_error()).c_str());
        }
        context->holds_runtime_ref = true;

        d::ResolvedBackend resolved;
        if (const auto s = d::resolve_backend(p, resolved); s != KGGML_STATUS_OK) return s;
        if (p.backend == KGGML_BACKEND_METAL && resolved.device != nullptr) {
            // A model that does not fit the Metal working set makes ggml-metal compute on nil buffers instead of
            // failing (#239); refuse the backend so the engine falls back (ComputeBackend.fallback -> CPU).
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            ggml_backend_dev_memory(resolved.device, &free_bytes, &total_bytes);
            const std::string shortfall = d::gpu_budget_shortfall(d::gpu_weight_bytes(p), free_bytes, total_bytes);
            if (!shortfall.empty()) {
                const std::string message = "kggml_diffusion: Metal backend skipped: " + shortfall;
                d::emit_ggml_log(GGML_LOG_LEVEL_WARN, (message + "\n").c_str());
                return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, message.c_str());
            }
        }
        context->backend = p.backend;
        context->uses_gpu = resolved.uses_gpu;
        context->watch_gpu_log = p.backend == KGGML_BACKEND_METAL && resolved.uses_gpu;
        context->backend_spec = resolved.spec;
        context->n_threads = d::resolve_threads(p.n_threads);
        context->vae_decode_only = p.vae_decode_only != 0;
        context->has_taesd = d::is_set(p.taesd_path);
        context->has_control_net = d::is_set(p.control_net_path);

        d::install_hooks();

        sd_ctx_params_t sp;
        sd_ctx_params_init(&sp);
        sp.model_path = d::is_set(p.model_path) ? p.model_path : "";
        sp.diffusion_model_path = d::is_set(p.diffusion_model_path) ? p.diffusion_model_path : "";
        sp.vae_path = d::is_set(p.vae_path) ? p.vae_path : "";
        sp.taesd_path = d::is_set(p.taesd_path) ? p.taesd_path : "";
        sp.clip_l_path = d::is_set(p.clip_l_path) ? p.clip_l_path : "";
        sp.clip_g_path = d::is_set(p.clip_g_path) ? p.clip_g_path : "";
        sp.t5xxl_path = d::is_set(p.t5xxl_path) ? p.t5xxl_path : "";
        sp.llm_path = d::is_set(p.llm_path) ? p.llm_path : "";
        sp.vae_decode_only = p.vae_decode_only != 0;
        sp.free_params_immediately = false; // keep the weights resident across generations
        sp.n_threads = context->n_threads;
        sp.wtype = p.weight_type < 0 ? SD_TYPE_COUNT : static_cast<sd_type_t>(p.weight_type);
        sp.enable_mmap = p.use_mmap != 0;
        sp.flash_attn = p.flash_attn != 0;
        sp.diffusion_flash_attn = p.flash_attn != 0;
        sp.offload_params_to_cpu = resolved.uses_gpu && p.offload_params_to_cpu != 0;
        sp.lora_apply_mode = d::to_sd_lora_apply_mode(p.lora_apply_mode);
        sp.tae_preview_only = context->has_taesd && p.tae_preview_only != 0;      // #410
        sp.control_net_path = context->has_control_net ? p.control_net_path : ""; // #419
        sp.backend = context->backend_spec.c_str(); // includes the modules kept on the CPU (#549)
        sp.params_backend = nullptr; // weights live on the runtime backend (or the CPU with offload_params_to_cpu)

        {
            // Upstream new_sd_ctx() resets the process-wide ggml logger to ggml's stderr default (the patched copy no
            // longer does, #317, but a backend created inside it may); restore whatever was installed before (other
            // engines' routing). Serialized so concurrent creates cannot interleave the save / restore.
            std::lock_guard<std::mutex> lock(d::create_mutex());
            const d::LoggerSwapWindow window;
            bool classify_as_gpu = context->uses_gpu;
            int32_t classify_backend = context->backend;
            try {
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
                if (const int32_t kind = std::exchange(d::t_throw_in_next_sd_ctx, 0); kind != 0) {
                    if (const int32_t gpu = std::exchange(d::t_throw_in_next_sd_ctx_gpu_backend, KGGML_BACKEND_CPU);
                        gpu != KGGML_BACKEND_CPU) {
                        classify_as_gpu = true;
                        classify_backend = gpu;
                    }
                    ggml_log_set(nullptr, nullptr); // as new_sd_ctx() does before it can throw
                    d::throw_injected_sd_ctx_failure(kind);
                }
                if (std::exchange(d::t_upload_error_in_next_sd_ctx, false)) {
                    throw d::tensor_alloc::UploadError("injected GPU upload failure (test hook)");
                }
#endif
                context->sd = new_sd_ctx(&sp);
            } catch (const std::bad_alloc &) {
                throw; // the window restores the logger
            } catch (const kggml::diffusion::tensor_alloc::AllocationError & e) {
                // #276: the backend refused a weight buffer; new_sd_ctx() (patched) freed what it had built. On a GPU
                // the engine may fall back to the CPU.
                return fail(
                    e.gpu() ? KGGML_STATUS_BACKEND_UNAVAILABLE : KGGML_STATUS_OUT_OF_MEMORY,
                    (std::string("stable-diffusion.cpp could not allocate the model weights: ") + e.what()).c_str());
            } catch (const kggml::diffusion::tensor_alloc::UploadError & e) {
                // #317: a GPU backend failed a weight upload (e.g. an OpenCL error in ggml-opencl's weight repack,
                // thrown instead of aborting); new_sd_ctx() (patched) freed what it had built. The engine may fall
                // back to the CPU.
                return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, e.what());
            } catch (const kggml::diffusion::VocabularyMissing & e) {
                // #450: the model's text encoder needs a tokenizer vocabulary that no add-on registered; the message
                // names the add-on. The model cannot load on any backend: MODEL_LOAD_FAILED, no fallback.
                return fail(KGGML_STATUS_MODEL_LOAD_FAILED, e.what());
            } catch (const kggml::diffusion::ControlNetMismatch & e) {
                // #419: the ControlNet is unreadable or for another model; the same on every backend.
                return kggml::diffusion::fail_with_sd_log(KGGML_STATUS_MODEL_LOAD_FAILED, e.what());
            } catch (const nlohmann::json::exception & e) {
                // A malformed JSON header (safetensors, tokenizer data) inside the model loader: the file is bad on
                // every backend.
                return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                            (std::string("stable-diffusion.cpp could not parse the model: ") + e.what()).c_str());
            } catch (const std::exception & e) {
                // #318: new_sd_ctx() also computes on the backend (SD 2.x models run a UNet probe to detect
                // v-prediction), so a GPU driver failure, e.g. ggml-vulkan's vk::SystemError for a compute pipeline
                // the driver cannot build, surfaces here. The files were read and checked above: on a GPU this is
                // BACKEND_UNAVAILABLE so the engine falls back (a model that is really broken fails again on the CPU).
                return d::fail_load_exception(classify_as_gpu, classify_backend, e.what());
            }
        }
        if (context->sd == nullptr) {
            const char * path = d::is_set(p.model_path) ? p.model_path : p.diffusion_model_path;
            return kggml::diffusion::fail_with_sd_log(
                KGGML_STATUS_MODEL_LOAD_FAILED,
                (std::string("stable-diffusion.cpp could not load a diffusion model from '") + path + "'").c_str());
        }
        *out_context = context.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API void kggml_diffusion_context_free(kggml_diffusion_context * context) {
    try {
        delete context;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
        // destructors must not throw across the boundary; nothing else can be done here
    }
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_context_get_info(const kggml_diffusion_context * context,
                                                                  kggml_diffusion_context_info * out_info) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::diffusion::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_info == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_info is NULL");
        kggml_diffusion_context_info info{};
        info.backend = context->backend;
        info.uses_gpu = context->uses_gpu ? 1 : 0;
        info.n_threads = context->n_threads;
        info.supports_image_generation =
            context->sd != nullptr && sd_ctx_supports_image_generation(context->sd) ? 1 : 0;
        info.default_sample_method =
            context->sd != nullptr ? static_cast<int32_t>(sd_get_default_sample_method(context->sd)) : -1;
        info.spatial_multiple = kggml::diffusion::spatial_multiple(*context);
        info.vae_encoder = context->vae_decode_only ? 0 : 1;
        info.cache_modes = kggml_sd_cache_modes(context->sd);
        *out_info = info;
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------
// Abort
// ---------------------------------------------------------------------------------------------------------

KGGML_DIFFUSION_API void kggml_diffusion_request_abort(kggml_diffusion_context * context) {
    if (context != nullptr) {
        context->abort.store(true, std::memory_order_release);
    }
}

KGGML_DIFFUSION_API void kggml_diffusion_clear_abort(kggml_diffusion_context * context) {
    if (context != nullptr) {
        context->abort.store(false, std::memory_order_release);
    }
}

KGGML_DIFFUSION_API int32_t kggml_diffusion_abort_requested(const kggml_diffusion_context * context) {
    return context != nullptr && context->abort.load(std::memory_order_acquire) ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------------------------------------

KGGML_DIFFUSION_API kggml_status kggml_diffusion_generate_default_params(kggml_diffusion_generate_params * params) {
    return guarded(__func__, [&] {
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        *params = kggml::diffusion::default_generate_params();
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_generate(kggml_diffusion_context * context,
                                                          const kggml_diffusion_generate_params * params,
                                                          kggml_diffusion_progress_callback progress_cb,
                                                          kggml_diffusion_abort_callback abort_cb, void * user_data,
                                                          kggml_diffusion_image * out_image) {
    return guarded(__func__, [&] {
        namespace d = kggml::diffusion;
        if (context != nullptr) context->cached_steps = 0; // #423: also when the request is rejected below
        if (out_image == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_image is NULL");
        *out_image = kggml_diffusion_image{};
        if (const auto s = d::check_context(context); s != KGGML_STATUS_OK) return s;
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        const kggml_diffusion_generate_params p = *params;
        if (const auto s = d::validate_generate_params(p); s != KGGML_STATUS_OK) return s;
        if (const auto s = d::validate_size_for_model(*context, p); s != KGGML_STATUS_OK) return s;
        if (const auto s = d::validate_image_to_image(*context, p); s != KGGML_STATUS_OK) return s;
        std::vector<std::string> lora_keys;
        if (const auto s = d::validate_loras(p, lora_keys); s != KGGML_STATUS_OK) return s;
        if (const auto s = d::validate_preview(*context, p); s != KGGML_STATUS_OK) return s;
        if (const auto s = d::validate_batch(p); s != KGGML_STATUS_OK) return s;
        if (const auto s = d::validate_control(*context, p); s != KGGML_STATUS_OK) return s;
        if (const auto s = d::validate_cache(*context, p); s != KGGML_STATUS_OK) return s;
        if (context->sd == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "context has no model");

        d::Generation g;
        g.context = context;
        g.progress_cb = progress_cb;
        g.abort_cb = abort_cb;
        g.user_data = user_data;
        d::set_preview(g, p);
        d::set_batch(g, p);
        // Before the LoRA files are loaded to check them; run_generation() repeats it, so an abort during that counts too.
        if (const auto s = d::check_can_generate(g); s != KGGML_STATUS_OK) return s;
        if (const auto s = d::check_loras_against_model(*context, p, lora_keys); s != KGGML_STATUS_OK) return s;

        sd_img_gen_params_t gp;
        sd_img_gen_params_init(&gp);
        gp.prompt = p.prompt;
        gp.negative_prompt = p.negative_prompt != nullptr ? p.negative_prompt : "";
        gp.clip_skip = p.clip_skip > 0 ? p.clip_skip : -1;
        gp.width = p.width;
        gp.height = p.height;
        gp.seed = g.seed;
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
        d::t_last_seed = gp.seed;
#endif
        gp.batch_count = g.batch_count;
        gp.sample_params.sample_steps = p.sample_steps;
        gp.sample_params.guidance.txt_cfg = p.cfg_scale;
        gp.sample_params.guidance.distilled_guidance = p.distilled_guidance;
        gp.sample_params.sample_method =
            p.sample_method < 0 ? SAMPLE_METHOD_COUNT : static_cast<sample_method_t>(p.sample_method);
        gp.sample_params.scheduler = p.scheduler < 0 ? SCHEDULER_COUNT : static_cast<scheduler_t>(p.scheduler);
        gp.vae_tiling_params.enabled = p.vae_tiling != 0;
        std::vector<sd_lora_t> loras(p.lora_count);
        for (uint32_t i = 0; i < p.lora_count; ++i) {
            loras[i].is_high_noise = false;
            loras[i].multiplier = p.loras[i].weight;
            loras[i].path = p.loras[i].path;
        }
        gp.loras = loras.empty() ? nullptr : loras.data();
        gp.lora_count = p.lora_count;
        if (p.init_image.data != nullptr) {
            gp.init_image = d::to_sd_image(p.init_image);
            gp.strength = p.strength;
            if (p.mask_image.data != nullptr) {
                gp.mask_image = d::to_sd_image(p.mask_image);
            }
        }
        if (p.control_image.data != nullptr && p.control_strength > 0.0f) { // #419: at 0 the ControlNet need not run
            gp.control_image = d::to_sd_image(p.control_image);
            gp.control_strength = p.control_strength;
        }
        gp.cache = d::sd_cache_for(p);

        sd_ctx_t * sd = context->sd;
        return d::run_generation(g, out_image, [&]() -> sd_image_t * { return generate_image(sd, &gp); });
    });
}

KGGML_DIFFUSION_API int32_t kggml_diffusion_progress_phase(void) {
    return kggml::diffusion::t_reporting_progress ? kggml::diffusion::t_sd_phase : KGGML_DIFFUSION_PHASE_NONE;
}

KGGML_DIFFUSION_API int32_t kggml_diffusion_progress_image_index(void) {
    const kggml::diffusion::Generation * g = kggml::diffusion::t_generation;
    return g != nullptr ? g->image_index : -1;
}

KGGML_DIFFUSION_API int32_t kggml_diffusion_cached_steps(const kggml_diffusion_context * context) {
    return context != nullptr ? context->cached_steps : 0;
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_canny_edges(const kggml_diffusion_image_view * image,
                                                             float high_threshold, float low_threshold, float weak,
                                                             float strong, int32_t inverse, uint8_t * out_pixels,
                                                             size_t out_size) {
    return guarded(__func__, [&] {
        if (image == nullptr || image->data == nullptr || out_pixels == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "image or out_pixels is NULL");
        }
        if (image->channels != 3 || image->width == 0 || image->height == 0 || image->width > 16384 ||
            image->height > 16384) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("Canny needs a non-empty RGB8 image (3 channels) of at most 16384x16384, got " +
                         std::to_string(image->width) + "x" + std::to_string(image->height) + " with " +
                         std::to_string(image->channels) + " channels")
                            .c_str());
        }
        const size_t size = static_cast<size_t>(image->width) * image->height * 3u;
        if (out_size != size) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("out_size must be " + std::to_string(size) +
                                                        " (width x height x 3), got " + std::to_string(out_size))
                                                           .c_str());
        }
        const auto in_unit_range = [](float v) { return v >= 0.0f && v <= 1.0f; }; // false for NaN
        if (!in_unit_range(high_threshold) || !in_unit_range(low_threshold)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "high_threshold and low_threshold must be in [0, 1]");
        }
        const bool ordered = weak > 0.0f && weak < strong && strong <= 1.0f; // false for NaN
        if (!ordered) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "weak and strong must satisfy 0 < weak < strong <= 1");
        }
        // Upstream works in place, and writes the pixels only once everything is computed.
        if (out_pixels != image->data) std::memmove(out_pixels, image->data, size);
        const sd_image_t pixels{image->width, image->height, 3, out_pixels};
        if (!preprocess_canny(pixels, high_threshold, low_threshold, weak, strong, inverse != 0)) {
            return fail(KGGML_STATUS_NATIVE_FAILURE, "stable-diffusion.cpp's Canny preprocessing failed");
        }
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API void kggml_diffusion_image_free(kggml_diffusion_image * image) {
    if (image == nullptr) return;
    std::free(image->data); // allocated with malloc by stable-diffusion.cpp inside this library
    *image = kggml_diffusion_image{};
}

// ---------------------------------------------------------------------------------------------------------
// Test hooks (KGGML_DIFFUSION_TEST_HOOKS builds only)
// ---------------------------------------------------------------------------------------------------------

#if defined(KGGML_DIFFUSION_TEST_HOOKS)

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_context_create_stub(kggml_diffusion_context ** out_context) {
    return guarded(__func__, [&] {
        if (out_context == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_context is NULL");
        auto context = std::make_unique<kggml_diffusion_context>();
        context->backend_spec = "CPU";
        *out_context = context.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_simulate_generate(
    kggml_diffusion_context * context, int32_t steps, int32_t width, int32_t height,
    kggml_diffusion_progress_callback progress_cb, kggml_diffusion_abort_callback abort_cb, void * user_data,
    int32_t fault_at_step, int32_t fault, kggml_diffusion_image * out_image) {
    return kggml_diffusion_test_simulate_generate_phases(context, 0, steps, 0, width, height, progress_cb, abort_cb,
                                                         user_data, fault_at_step, fault, out_image);
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_simulate_generate_phases(
    kggml_diffusion_context * context, int32_t encode_tiles, int32_t steps, int32_t decode_tiles, int32_t width,
    int32_t height, kggml_diffusion_progress_callback progress_cb, kggml_diffusion_abort_callback abort_cb,
    void * user_data, int32_t fault_at_step, int32_t fault, kggml_diffusion_image * out_image) {
    kggml_diffusion_generate_params params = kggml::diffusion::default_generate_params();
    params.sample_steps = steps;
    params.width = width;
    params.height = height;
    return kggml::diffusion::simulate_generation(context, params, encode_tiles, decode_tiles, progress_cb, abort_cb,
                                                 user_data, fault_at_step, fault, out_image);
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_simulate_generate_params(
    kggml_diffusion_context * context, const kggml_diffusion_generate_params * params, int32_t encode_tiles,
    int32_t decode_tiles, kggml_diffusion_progress_callback progress_cb, kggml_diffusion_abort_callback abort_cb,
    void * user_data, kggml_diffusion_image * out_image) {
    if (params == nullptr) {
        if (out_image != nullptr) *out_image = kggml_diffusion_image{};
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
    }
    return kggml::diffusion::simulate_generation(context, *params, encode_tiles, decode_tiles, progress_cb, abort_cb,
                                                 user_data, -1, KGGML_DIFFUSION_TEST_FAULT_NONE, out_image);
}

KGGML_DIFFUSION_API void kggml_diffusion_test_emit_sd_log(int32_t level, const char * text) {
    try {
        kggml::diffusion::install_hooks();
        log_printf(static_cast<sd_log_level_t>(level), __FILE__, __LINE__, "%s", text != nullptr ? text : "");
    } catch (...) { // NOLINT(bugprone-empty-catch): a void C ABI test hook must swallow everything
    }
}

KGGML_DIFFUSION_API const char * kggml_diffusion_test_captured_sd_error(void) {
    return kggml::diffusion::sd_error_line();
}

KGGML_DIFFUSION_API int64_t kggml_diffusion_test_live_objects(void) {
    return kggml::diffusion::g_live_objects.load(std::memory_order_relaxed);
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_resolve_backend(const kggml_diffusion_context_params * params,
                                                                      char * buffer, size_t capacity,
                                                                      int32_t * out_uses_gpu) {
    return guarded(__func__, [&] {
        namespace d = kggml::diffusion;
        if (params == nullptr || buffer == nullptr || capacity == 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "params / buffer is NULL");
        }
        buffer[0] = '\0';
        kggml_diffusion_context_params p = *params;
        if (!d::is_set(p.model_path) && !d::is_set(p.diffusion_model_path)) p.model_path = "unused";
        if (const auto s = d::validate_context_params(p); s != KGGML_STATUS_OK) return s;
        const kggml_status rt = kggml_runtime_init();
        if (rt != KGGML_STATUS_OK) return fail(rt, "kggml_runtime_init failed");
        struct RuntimeRef {
            RuntimeRef() = default;
            ~RuntimeRef() { kggml_runtime_shutdown(); }
            RuntimeRef(const RuntimeRef &) = delete;
            RuntimeRef & operator=(const RuntimeRef &) = delete;
            RuntimeRef(RuntimeRef &&) = delete;
            RuntimeRef & operator=(RuntimeRef &&) = delete;
        } ref;
        d::ResolvedBackend resolved;
        if (const auto s = d::resolve_backend(p, resolved); s != KGGML_STATUS_OK) return s;
        if (resolved.spec.size() + 1 > capacity) return fail(KGGML_STATUS_BUFFER_TOO_SMALL, "buffer too small");
        std::memcpy(buffer, resolved.spec.c_str(), resolved.spec.size() + 1);
        if (out_uses_gpu != nullptr) *out_uses_gpu = resolved.uses_gpu ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_gpu_backend_spec(const kggml_diffusion_context_params * params,
                                                                       const char * device_name, char * buffer,
                                                                       size_t capacity) {
    return guarded(__func__, [&] {
        if (params == nullptr || device_name == nullptr || buffer == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "params / device_name / buffer is NULL");
        }
        const std::string spec = kggml::diffusion::gpu_backend_spec(*params, device_name);
        if (spec.size() + 1 > capacity) return fail(KGGML_STATUS_BUFFER_TOO_SMALL, "buffer too small");
        std::memcpy(buffer, spec.c_str(), spec.size() + 1);
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_module_device(const char * spec, int32_t module, char * buffer,
                                                                    size_t capacity) {
    return guarded(__func__, [&] {
        if (spec == nullptr || buffer == nullptr || module < KGGML_DIFFUSION_TEST_MODULE_DIFFUSION ||
            module > KGGML_DIFFUSION_TEST_MODULE_CONTROL_NET) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "spec / buffer is NULL or module is unknown");
        }
        const std::string device = kggml_sd_test_module_device(spec, module);
        if (device.size() + 1 > capacity) return fail(KGGML_STATUS_BUFFER_TOO_SMALL, "buffer too small");
        std::memcpy(buffer, device.c_str(), device.size() + 1);
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API int32_t kggml_diffusion_test_gpu_budget_shortfall(uint64_t weight_bytes, uint64_t free_bytes,
                                                                      uint64_t total_bytes, char * buffer,
                                                                      size_t capacity) {
    try {
        const std::string reason = kggml::diffusion::gpu_budget_shortfall(weight_bytes, free_bytes, total_bytes);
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

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_set_watch_gpu_log(kggml_diffusion_context * context,
                                                                        int32_t watch) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::diffusion::check_context(context); s != KGGML_STATUS_OK) return s;
        context->watch_gpu_log = watch != 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_set_stub_spatial_multiple(kggml_diffusion_context * context,
                                                                                int32_t multiple) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::diffusion::check_context(context); s != KGGML_STATUS_OK) return s;
        if (context->sd != nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "context has a model");
        context->stub_spatial_multiple = multiple;
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_set_vae_encoder(kggml_diffusion_context * context,
                                                                      int32_t vae_encoder) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::diffusion::check_context(context); s != KGGML_STATUS_OK) return s;
        if (context->sd != nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "context has a model");
        context->vae_decode_only = vae_encoder == 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API void kggml_diffusion_test_fail_tensor_allocs(int32_t n) {
    kggml::diffusion::tensor_alloc::fail_next(n);
}

KGGML_DIFFUSION_API void kggml_diffusion_test_throw_in_next_sd_ctx(void) {
    kggml_diffusion_test_throw_in_next_sd_ctx_as(KGGML_DIFFUSION_TEST_SD_CTX_THROW_RUNTIME_ERROR, KGGML_BACKEND_CPU);
}

KGGML_DIFFUSION_API void kggml_diffusion_test_throw_in_next_sd_ctx_as(int32_t kind, int32_t gpu_backend) {
    kggml::diffusion::t_throw_in_next_sd_ctx = kind;
    kggml::diffusion::t_throw_in_next_sd_ctx_gpu_backend = kind != 0 ? gpu_backend : KGGML_BACKEND_CPU;
}

KGGML_DIFFUSION_API void kggml_diffusion_test_upload_error_in_next_sd_ctx(void) {
    kggml::diffusion::t_upload_error_in_next_sd_ctx = true;
}

KGGML_DIFFUSION_API void kggml_diffusion_test_logger_swap_window(int32_t open) {
    namespace d = kggml::diffusion;
    static std::unique_ptr<d::LoggerSwapWindow> window;
    if (open != 0) {
        if (window == nullptr) {
            window = std::make_unique<d::LoggerSwapWindow>();
            ggml_log_set(nullptr, nullptr); // as new_sd_ctx() does
        }
    } else {
        window.reset();
    }
}

KGGML_DIFFUSION_API void kggml_diffusion_test_get_ggml_log_tap_target(ggml_log_callback * callback, void ** user_data) {
    namespace d = kggml::diffusion;
    std::lock_guard<std::mutex> lock(d::g_tap_mutex);
    if (callback != nullptr) *callback = d::g_tap_next;
    if (user_data != nullptr) *user_data = d::g_tap_next_user_data;
}

KGGML_DIFFUSION_API void kggml_diffusion_test_set_ggml_log_tap_target(ggml_log_callback callback, void * user_data) {
    namespace d = kggml::diffusion;
    std::lock_guard<std::mutex> lock(d::g_tap_mutex);
    d::g_tap_next = callback;
    d::g_tap_next_user_data = user_data;
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_check_lora(const char * lora_path) {
    return guarded(__func__, [&] {
        kggml::diffusion::FakeLoraModel model;
        try {
            kggml_sd_check_lora_tensors(model.tensors, kggml::diffusion::kSdVersionUnknown, 2, lora_path);
        } catch (const kggml::diffusion::LoraMismatch & e) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, e.what());
        }
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_merge_lora(const char * lora_path, float multiplier, float * out,
                                                                 size_t n_floats) {
    return guarded(__func__, [&] {
        if (out == nullptr || n_floats != KGGML_DIFFUSION_TEST_LORA_LINEAR_FLOATS) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out must hold KGGML_DIFFUSION_TEST_LORA_LINEAR_FLOATS floats");
        }
        kggml::diffusion::FakeLoraModel model;
        if (lora_path != nullptr) {
            kggml_sd_merge_lora_tensors(model.tensors, kggml::diffusion::kSdVersionUnknown, 2, lora_path, multiplier);
        }
        ggml_backend_tensor_get(model.linear, out, 0, n_floats * sizeof(float));
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status
kggml_diffusion_test_context_create_merge_model(int32_t weight_type, kggml_diffusion_context ** out_context) {
    return guarded(__func__, [&] {
        if (out_context == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_context is NULL");
        *out_context = nullptr;
        auto context = std::make_unique<kggml_diffusion_context>();
        if (const auto rt = kggml_runtime_init(); rt != KGGML_STATUS_OK) return fail(rt, "kggml_runtime_init failed");
        context->holds_runtime_ref = true;
        context->backend_spec = "CPU";
        context->sd = kggml_sd_test_model_create(weight_type);
        *out_context = context.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status
kggml_diffusion_test_context_create_image_model(kggml_diffusion_context ** out_context) {
    const kggml_status status = kggml_diffusion_test_context_create_merge_model(GGML_TYPE_F32, out_context);
    if (status != KGGML_STATUS_OK) return status;
    const kggml_status prepared = guarded(__func__, [&] {
        kggml_sd_test_model_make_image_model((*out_context)->sd);
        return KGGML_STATUS_OK;
    });
    if (prepared != KGGML_STATUS_OK) {
        kggml_diffusion_context_free(*out_context);
        *out_context = nullptr;
    }
    return prepared;
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_write_control_net(const char * path, int32_t variant) {
    return guarded(__func__, [&] {
        if (path == nullptr || variant < KGGML_DIFFUSION_TEST_CONTROL_NET_SD1 ||
            variant > KGGML_DIFFUSION_TEST_CONTROL_NET_DIFFUSERS) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "path is NULL or variant is unknown");
        }
        kggml_sd_test_write_control_net(path, variant);
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_load_control_net(kggml_diffusion_context * context,
                                                                       const char * path, int32_t model) {
    return guarded(__func__, [&] {
        namespace d = kggml::diffusion;
        if (context == nullptr || context->sd == nullptr || path == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "context has no test model or path is NULL");
        }
        d::install_hooks();
        try {
            kggml_sd_test_model_load_control_net(context->sd, path, model);
        } catch (const d::ControlNetMismatch & e) {
            return d::fail_with_sd_log(KGGML_STATUS_MODEL_LOAD_FAILED, e.what());
        }
        context->has_control_net = true;
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_make_dit_model(kggml_diffusion_context * context) {
    return guarded(__func__, [&] {
        if (context == nullptr || context->sd == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "context has no test model");
        }
        kggml_sd_test_model_make_dit(context->sd);
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_t_to_sigma(const kggml_diffusion_context * context, float t,
                                                                 float * out_sigma) {
    return guarded(__func__, [&] {
        if (context == nullptr || context->sd == nullptr || out_sigma == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "context has no test model or out_sigma is NULL");
        }
        *out_sigma = kggml_sd_test_model_t_to_sigma(context->sd, t);
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_schedule(const kggml_diffusion_context * context,
                                                               int32_t scheduler, int32_t steps, float * out,
                                                               size_t n_floats) {
    return guarded(__func__, [&] {
        if (context == nullptr || context->sd == nullptr || out == nullptr || scheduler < 0 ||
            scheduler >= static_cast<int32_t>(SCHEDULER_COUNT) || steps < 1) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "context has no test model, or an argument is out of range");
        }
        const std::vector<float> sigmas = kggml_sd_test_model_schedule(context->sd, scheduler, steps);
        if (sigmas.size() != n_floats) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("the schedule has " + std::to_string(sigmas.size()) + " sigmas").c_str());
        }
        std::copy(sigmas.begin(), sigmas.end(), out);
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API int32_t kggml_diffusion_test_model_computes(const kggml_diffusion_context * context) {
    return context != nullptr && context->sd != nullptr ? kggml_sd_test_model_computes(context->sd) : 0;
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_fail_computes(kggml_diffusion_context * context,
                                                                    int32_t fail_all) {
    return guarded(__func__, [&] {
        if (context == nullptr || context->sd == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "context has no test model");
        }
        kggml_sd_test_model_fail_computes(context->sd, fail_all != 0);
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_merge_model_weight(const kggml_diffusion_context * context,
                                                                         float * out, size_t n_floats) {
    return guarded(__func__, [&] {
        if (context == nullptr || context->sd == nullptr || out == nullptr ||
            n_floats != KGGML_DIFFUSION_TEST_MODEL_WEIGHT_FLOATS) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "context has no test model or out has the wrong size");
        }
        const std::vector<float> values = kggml_sd_test_model_weight(context->sd);
        std::copy(values.begin(), values.end(), out);
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_generate_with_loras(kggml_diffusion_context * context,
                                                                          const kggml_diffusion_lora * loras,
                                                                          uint32_t lora_count, const char * remove_file,
                                                                          int32_t fail_compute) {
    return guarded(__func__, [&] {
        namespace d = kggml::diffusion;
        if (context == nullptr || context->sd == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "context has no test model");
        }
        kggml_diffusion_generate_params p = d::default_generate_params();
        p.loras = loras;
        p.lora_count = lora_count;
        std::vector<std::string> lora_keys;
        if (const auto s = d::validate_loras(p, lora_keys); s != KGGML_STATUS_OK) return s;
        if (const auto s = d::check_loras_against_model(*context, p, lora_keys); s != KGGML_STATUS_OK) return s;
        if (remove_file != nullptr) std::filesystem::remove(kggml::utf8_path(remove_file));
        std::vector<sd_lora_t> sd_loras;
        sd_loras.reserve(lora_count);
        for (uint32_t i = 0; i < lora_count; ++i) {
            sd_loras.push_back(sd_lora_t{false, loras[i].weight, loras[i].path});
        }
        d::Generation g;
        g.context = context;
        kggml_diffusion_image image{};
        const kggml_status status = d::run_generation(g, &image, [&]() -> sd_image_t * {
            kggml_sd_test_model_apply_loras(context->sd, sd_loras.data(), lora_count, fail_compute != 0);
            return d::blank_test_image();
        });
        kggml_diffusion_image_free(&image);
        return status;
    });
}

KGGML_DIFFUSION_API int64_t kggml_diffusion_test_last_seed(void) {
    return kggml::diffusion::t_last_seed;
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_run_model_phase(kggml_diffusion_context * context, int32_t phase,
                                                                      kggml_diffusion_abort_callback abort_cb,
                                                                      void * user_data, int32_t * out_held_buffers) {
    return guarded(__func__, [&] {
        namespace d = kggml::diffusion;
        if (context == nullptr || context->sd == nullptr || out_held_buffers == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "context has no test model or out_held_buffers is NULL");
        }
        d::Generation g;
        g.context = context;
        g.abort_cb = abort_cb;
        g.user_data = user_data;
        kggml_diffusion_image image{};
        const kggml_status status = d::run_generation(g, &image, [&]() -> sd_image_t * {
            kggml_sd_test_model_run(context->sd, phase);
            return d::blank_test_image();
        });
        kggml_diffusion_image_free(&image);
        *out_held_buffers = kggml_sd_test_model_held_compute_buffers(context->sd);
        return status;
    });
}

#endif // KGGML_DIFFUSION_TEST_HOOKS

} // extern "C"
