// kggml_runtime.cpp - C ABI implementation of the Kggml shared ggml runtime.
//
// Rule: every extern "C" function either cannot throw (trivial accessors marked noexcept) or runs its body
// through kggml::detail::guarded(), so no C++ exception ever crosses the JNI / Kotlin/Native boundary.

#include "kggml_runtime.h"

#include "cpu_kleidiai.hpp"
#include "cpu_topology.hpp"
#include "cpu_variant.hpp"
#include "device_policy.hpp"
#include "duplicate_ggml.hpp"
#include "guard.hpp"
#include "native_log.hpp"
#include "kggml_cpu_variants.h" // generated: KGGML_CPU_BACKEND_DL, KGGML_CPU_VARIANT_LIBS

#if defined(KGGML_RUNTIME_TEST_HOOKS)
#    include "kggml_runtime_testing.h"
#endif

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#if KGGML_CPU_BACKEND_DL
#    include <dlfcn.h>
#endif
#if defined(__ANDROID__)
#    include <android/log.h>
#endif

#ifndef KGGML_RUNTIME_VERSION_STRING
#    error "KGGML_RUNTIME_VERSION_STRING must be defined by the build"
#endif
#ifndef KGGML_GGML_PINNED_COMMIT
#    error "KGGML_GGML_PINNED_COMMIT must be defined by the build"
#endif

// iOS devices (#161): iPadOS 16.4 still runs on A9/A10 iPads, which have no ARMv8.2 FP16 arithmetic, so the shared
// iOS code stays at the ARMv8.0 compiler default and only the CPU variants (KGGML_CPU_STATIC_VARIANTS) use newer
// instructions, after a run-time check. Fail the build if a global -mcpu / -march raises the device baseline. (The
// simulator runs on Apple silicon, where the compiler default already includes FP16.)
#if defined(__APPLE__)
#    include <TargetConditionals.h>
#    if TARGET_OS_IOS && !TARGET_OS_SIMULATOR && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#        error "iOS device code must stay ARMv8.0 (A9/A10 iPads): do not build it with -mcpu=apple-a11 or newer"
#    endif
#    if TARGET_OS_IOS && !KGGML_CPU_STATIC_VARIANTS
#        error "iOS builds need KGGML_CPU_STATIC_VARIANTS (the FP16 / dot product / i8mm CPU variants)"
#    endif
#endif

namespace kggml::detail {

#if defined(KGGML_RUNTIME_TEST_HOOKS)
namespace {
thread_local int32_t g_injected_fault = KGGML_TEST_FAULT_NONE;
} // namespace

void RuntimeTag::maybe_throw_injected_fault() {
    const int32_t fault = g_injected_fault;
    g_injected_fault = KGGML_TEST_FAULT_NONE;
    switch (fault) {
        case KGGML_TEST_FAULT_BAD_ALLOC: throw std::bad_alloc();
        case KGGML_TEST_FAULT_BAD_ARRAY_NEW: throw std::bad_array_new_length();
        case KGGML_TEST_FAULT_RUNTIME_ERROR: throw std::runtime_error("injected std::runtime_error");
        case KGGML_TEST_FAULT_LOGIC_ERROR: throw std::invalid_argument("injected std::invalid_argument");
        case KGGML_TEST_FAULT_NON_STD: throw 42;
        default: return;
    }
}
#endif

// ---------------------------------------------------------------------------------------------------------
// Runtime state
// ---------------------------------------------------------------------------------------------------------

namespace {

struct runtime_state {
    std::mutex mutex;
    int32_t ref_count = 0;
    std::array<kggml_backend_info, KGGML_BACKEND_KIND_COUNT> backends{};
    std::array<std::string, KGGML_BACKEND_KIND_COUNT> reasons;                   // why a kind is unavailable (#244)
    std::array<std::vector<std::string>, KGGML_BACKEND_KIND_COUNT> device_names; // GPU devices per kind, engine order
    std::vector<std::string> loaded_modules; // backend modules registered by kggml_runtime_load_backend
    // CPU backend chosen by load_cpu_backend_locked: module file name (KGGML_CPU_BACKEND_DL) or variant tag / baseline
    // name (KGGML_CPU_STATIC_VARIANTS); "" = the linked backend. Always a string literal, so a pointer handed out by
    // kggml_runtime_cpu_backend_variant() stays valid (and unchanged) for the life of the process.
    const char * cpu_variant = "";
};

runtime_state & state() noexcept {
    static runtime_state s; // function-local static: no static-init-order issues, never destroyed early
    return s;
}

// One "kggml" log line: logcat (tag "kggml") on Android, stderr elsewhere.
void log_info(const std::string & message) noexcept {
#if defined(__ANDROID__)
    __android_log_print(ANDROID_LOG_INFO, "kggml", "%s", message.c_str());
#else
    static_cast<void>(std::fprintf(stderr, "kggml: %s\n", message.c_str())); // best-effort diagnostics
#endif
}

void log_warning(const std::string & message) noexcept {
#if defined(__ANDROID__)
    __android_log_print(ANDROID_LOG_WARN, "kggml", "%s", message.c_str());
#else
    static_cast<void>(std::fprintf(stderr, "kggml: warning: %s\n", message.c_str())); // best-effort diagnostics
#endif
}

// Logs `message` as a warning the first time it is seen in this process (device exclusions are re-evaluated on every
// probe, but each one is logged once, #244).
void log_warning_once(const std::string & message) {
    static std::mutex mutex;
    static std::vector<std::string> seen;
    const std::lock_guard<std::mutex> lock(mutex);
    if (std::find(seen.begin(), seen.end(), message) != seen.end()) return;
    seen.push_back(message);
    log_warning(message);
}

void fill_info(kggml_backend_info & info, kggml_backend_kind kind, const char * name, bool compiled,
               int32_t device_count) noexcept {
    std::memset(&info, 0, sizeof(info));
    info.kind = kind;
    info.compiled = compiled ? 1 : 0;
    info.device_count = device_count < 0 ? 0 : device_count;
    info.available = (compiled && info.device_count > 0) ? 1 : 0;
    const size_t len = std::min(std::strlen(name), static_cast<size_t>(KGGML_BACKEND_NAME_MAX - 1));
    std::memcpy(info.name, name, len); // memset above already NUL-terminated the buffer
}

// Devices registered by the ggml backend registry (libggml) under `reg_name` ("CPU", "MTL", "Vulkan").
// A missing registry entry (e.g. no Vulkan loader / driver at runtime) simply yields 0 devices.
int32_t registry_device_count(const char * reg_name) {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name(reg_name);
    return reg == nullptr ? 0 : static_cast<int32_t>(ggml_backend_reg_dev_count(reg));
}

// Usable Vulkan devices: those vulkan_device_allowed keeps (PowerVR drivers are excluded; see device_policy.hpp). Each
// excluded device is logged once, and the last exclusion becomes `reason` when no device is left (#244).
int32_t vulkan_device_count(std::string & reason) {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
    if (reg == nullptr) return 0;
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read-only lookup; Kggml never modifies the environment (no setenv).
    const char * allow = std::getenv(kggml::runtime::kAllowPowerVrEnv);
    int32_t usable = 0;
    std::string excluded;
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
        const char * description = ggml_backend_dev_description(dev);
        if (kggml::runtime::vulkan_device_allowed(description, allow)) {
            ++usable;
            continue;
        }
        excluded = kggml::runtime::vulkan_exclusion_reason(description);
        log_warning_once("Vulkan device '" + std::string(description != nullptr ? description : "") +
                         "' is not offered: " + excluded);
    }
    if (usable == 0) reason = excluded.empty() ? std::string("no Vulkan device") : excluded;
    return usable;
}

#if defined(GGML_USE_METAL)
// TARGET_OS_SIMULATOR: <TargetConditionals.h>, included above for every Apple build (GGML_USE_METAL is Apple-only).
#    if TARGET_OS_SIMULATOR
constexpr bool kSimulator = true;
#    else
constexpr bool kSimulator = false;
#    endif

// Usable Metal devices: those metal_device_exclusion keeps (none on the iOS simulator, none reporting a zero
// recommendedMaxWorkingSetSize; see device_policy.hpp, #242). The first exclusion in the process is logged once.
int32_t metal_device_count(std::string & reason) {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("MTL");
    if (reg == nullptr) {
        reason = "no Metal device";
        return 0;
    }
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read-only lookup; Kggml never modifies the environment (no setenv).
    const char * allow = std::getenv(kggml::runtime::kAllowMetalSimulatorEnv);
    int32_t usable = 0;
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
        size_t free_bytes = 0;
        size_t total_bytes = 0; // ggml-metal: recommendedMaxWorkingSetSize
        ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
        const char * why = kggml::runtime::metal_device_exclusion(kSimulator, total_bytes, allow);
        if (why == nullptr) {
            ++usable;
            continue;
        }
        reason =
            std::string("Metal excluded: ") + why + " (set " + kggml::runtime::kAllowMetalSimulatorEnv + "=1 to allow)";
        const char * description = ggml_backend_dev_description(dev);
        log_warning_once("Metal device '" + std::string(description != nullptr ? description : "") +
                         "' is not offered: " + why + " (set " + kggml::runtime::kAllowMetalSimulatorEnv +
                         "=1 to offer it)");
    }
    if (usable > 0) {
        reason.clear();
    } else if (reason.empty()) {
        reason = "no Metal device";
    }
    return usable;
}

// Not noexcept: assigning `reason` may throw bad_alloc, which the caller's guarded() turns into a status.
int32_t probe_metal_devices(std::string & reason) {
    try {
        return metal_device_count(reason);
    } catch (...) {
        reason = "probing the Metal devices failed";
        return 0;
    }
}
#endif

// Probes one optional GPU backend; a failing driver means "unavailable", never an error.
[[maybe_unused]] int32_t probe_devices(const char * reg_name) noexcept {
    try {
        return registry_device_count(reg_name);
    } catch (...) {
        return 0;
    }
}

// Not noexcept: assigning `reason` may throw bad_alloc, which the caller's guarded() turns into a status.
int32_t probe_vulkan_devices(std::string & reason) {
    try {
        return vulkan_device_count(reason);
    } catch (...) {
        reason = "probing the Vulkan devices failed";
        return 0;
    }
}

// The GPU devices of `kind` in the order the engines count them (`gpu_device` index): every GPU / iGPU device in the
// ggml device list whose registry is that backend's, policy-excluded ones included.
std::vector<std::string> gpu_device_names(int32_t kind) {
    std::vector<std::string> names;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const char * reg_name = reg != nullptr ? ggml_backend_reg_name(reg) : ggml_backend_dev_name(dev);
        if (kggml::runtime::registry_backend_kind(reg_name) != kind) continue;
        const char * description = ggml_backend_dev_description(dev);
        names.emplace_back(description != nullptr && *description != '\0' ? description : ggml_backend_dev_name(dev));
    }
    return names;
}

// ---------------------------------------------------------------------------------------------------------
// CPU backend module (KGGML_CPU_BACKEND_DL, Android): pick the best ggml CPU variant for this CPU and register it.
// ---------------------------------------------------------------------------------------------------------

#if KGGML_CPU_BACKEND_DL
// Directory holding libkggml_runtime (with a trailing '/'), or "" when unknown. On Android this may be a path inside
// the APK ("/data/app/.../base.apk!/lib/arm64-v8a/"), which dlopen() accepts too.
std::string runtime_dir() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void *>(&kggml_runtime_init), &info) == 0 || info.dli_fname == nullptr) return "";
    const std::string self(info.dli_fname);
    const size_t slash = self.find_last_of('/');
    return slash == std::string::npos ? std::string() : self.substr(0, slash + 1);
}

// dlopen()s a CPU module next to the runtime, else by plain file name (the Android linker searches the app's
// native library path, inside the APK too, and the desktop loader searches the runtime's RUNPATH). On success `path`
// is what opened it.
void * open_cpu_module(const std::string & dir, const std::string & name, std::string & path, std::string & error) {
    for (const std::string & candidate : {dir.empty() ? std::string() : dir + name, name}) {
        if (candidate.empty()) continue;
        void * handle = dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle != nullptr) {
            path = candidate;
            return handle;
        }
        const char * why = dlerror();
        error = why != nullptr ? why : "dlopen failed";
    }
    return nullptr;
}

void load_cpu_backend_locked(runtime_state & s) {
    if (*s.cpu_variant != '\0') return; // loaded once per process; the registry keeps it for good
    static const char * const kNames[] = {KGGML_CPU_VARIANT_LIBS};
    const std::string dir = runtime_dir();

    std::vector<kggml::runtime::cpu_variant_candidate> candidates;
    std::vector<std::string> paths;
    std::string errors;
    for (const char * name : kNames) {
        kggml::runtime::cpu_variant_candidate candidate{name, 0};
        std::string path;
        std::string error;
        if (void * handle = open_cpu_module(dir, name, path, error)) {
            using score_fn = int (*)();
            auto score = reinterpret_cast<score_fn>(dlsym(handle, "ggml_backend_score"));
            candidate.score = score != nullptr ? score() : 1; // a single (non-variant) module has no score: usable
            dlclose(handle);
        } else {
            errors.append(errors.empty() ? "" : "; ").append(name).append(": ").append(error);
        }
        candidates.push_back(candidate);
        paths.push_back(path);
    }

    // NOLINTNEXTLINE(concurrency-mt-unsafe): read-only lookup; Kggml never modifies the environment (no setenv).
    const char * forced = std::getenv(kggml::runtime::kCpuVariantEnv);
    // A supported module that fails to register falls back to the next best supported one.
    std::string load_errors;
    const kggml::runtime::cpu_variant_choice choice =
        kggml::runtime::load_cpu_variant(candidates, forced, [&](size_t i) {
            if (ggml_backend_load(paths[i].c_str()) != nullptr) return true;
            log_warning("could not register the ggml CPU backend " + paths[i]);
            load_errors.append(load_errors.empty() ? "" : "; ").append(paths[i]);
            return false;
        });
    if (choice.override_ignored) {
        log_warning(std::string(kggml::runtime::kCpuVariantEnv) + "=" + forced +
                    " matches no ggml CPU backend supported on this CPU; ignored");
    }
    if (choice.index < 0 && !load_errors.empty()) {
        throw std::runtime_error("could not register the ggml CPU backend " + load_errors);
    }
    if (choice.index < 0) {
        throw std::runtime_error("no ggml CPU backend module is supported on this CPU" +
                                 (errors.empty() ? std::string() : " (" + errors + ")"));
    }
    const auto & chosen = candidates[static_cast<size_t>(choice.index)];
    s.cpu_variant = kNames[static_cast<size_t>(choice.index)];
    log_info("using ggml CPU backend " + chosen.name + " (score " + std::to_string(chosen.score) + ")");
}
#elif KGGML_CPU_STATIC_VARIANTS
} // namespace

// Entry points of the prelinked CPU variants (cmake/kggml-cpu-static-variants.cmake): ggml_backend_init and
// ggml_backend_score of each variant's ggml-cpu copy, renamed.
extern "C" {
#    define KGGML_DECLARE_CPU_VARIANT(tag)                                                                             \
        ggml_backend_reg_t kggml_cpu_##tag##_backend_init(void);                                                       \
        int kggml_cpu_##tag##_backend_score(void);
KGGML_CPU_STATIC_VARIANT_LIST(KGGML_DECLARE_CPU_VARIANT)
#    undef KGGML_DECLARE_CPU_VARIANT
}

namespace {

struct static_cpu_variant {
    const char * tag;
    ggml_backend_reg_t (*init)();
    int (*score)();
};

// The linked (baseline) ggml CPU backend stays registered unless a variant this CPU supports scores higher; then the
// baseline is unregistered and the variant registered in its place, so the registry keeps exactly one "CPU". Runs
// before any engine creates a CPU backend (kggml_runtime_init / kggml_runtime_load_cpu_backend come first).
void load_cpu_backend_locked(runtime_state & s) {
    if (*s.cpu_variant != '\0') return; // chosen once per process
    static const static_cpu_variant kVariants[] = {
#    define KGGML_CPU_VARIANT_ENTRY(tag) {#tag, &kggml_cpu_##tag##_backend_init, &kggml_cpu_##tag##_backend_score},
        KGGML_CPU_STATIC_VARIANT_LIST(KGGML_CPU_VARIANT_ENTRY)
#    undef KGGML_CPU_VARIANT_ENTRY
    };

    // Candidate 0 is the baseline: ggml's own score of a backend built without variant features is 1.
    std::vector<kggml::runtime::cpu_variant_candidate> candidates;
    candidates.push_back({KGGML_CPU_STATIC_BASELINE, 1});
    for (const static_cpu_variant & v : kVariants) {
        candidates.push_back({v.tag, v.score()}); // the score code is compiled without the variant's CPU flags
    }

    // NOLINTNEXTLINE(concurrency-mt-unsafe): read-only lookup; Kggml never modifies the environment (no setenv).
    const char * forced = std::getenv(kggml::runtime::kCpuVariantEnv);
    const kggml::runtime::cpu_variant_choice choice = kggml::runtime::choose_cpu_variant(candidates, forced);
    if (choice.override_ignored) {
        log_warning(std::string(kggml::runtime::kCpuVariantEnv) + "=" + forced +
                    " matches no CPU variant supported on this CPU; ignored");
    }
    if (choice.index < 0) {
        throw std::runtime_error("no ggml CPU backend variant is supported on this CPU");
    }
    const auto & chosen = candidates[static_cast<size_t>(choice.index)];
    if (choice.index > 0) {
        ggml_backend_reg_t baseline = ggml_backend_reg_by_name("CPU");
        ggml_backend_reg_t variant = kVariants[choice.index - 1].init();
        if (variant == nullptr) {
            throw std::runtime_error("the ggml CPU backend variant " + chosen.name + " failed to initialize");
        }
        if (baseline != nullptr && baseline != variant) {
            ggml_backend_unload(baseline); // linked: only leaves the registry (no dlclose)
        }
        ggml_backend_register(variant);
    }
    s.cpu_variant = choice.index > 0 ? kVariants[choice.index - 1].tag : KGGML_CPU_STATIC_BASELINE;
    log_info("using ggml CPU backend " + chosen.name + " (score " + std::to_string(chosen.score) + ")");
}
#else
void load_cpu_backend_locked(runtime_state &) {} // the CPU backend is linked into libggml
#endif

struct probe_result {
    std::array<kggml_backend_info, KGGML_BACKEND_KIND_COUNT> backends{};
    std::array<std::string, KGGML_BACKEND_KIND_COUNT> reasons;
    std::array<std::vector<std::string>, KGGML_BACKEND_KIND_COUNT> device_names;
};

void probe_backends(probe_result & r) {
    auto & out = r.backends;
    fill_info(out[KGGML_BACKEND_CPU], KGGML_BACKEND_CPU, "CPU", true, registry_device_count("CPU"));
    // The CPU backend is mandatory: a runtime without a CPU device is a broken build.
    if (out[KGGML_BACKEND_CPU].device_count < 1) {
        throw std::runtime_error("ggml CPU backend registered no devices");
    }

    // GGML_USE_<BACKEND> is a PUBLIC compile definition of libggml when GGML_BACKEND_DL is OFF.
#if defined(GGML_USE_METAL)
    fill_info(out[KGGML_BACKEND_METAL], KGGML_BACKEND_METAL, "Metal", true,
              probe_metal_devices(r.reasons[KGGML_BACKEND_METAL]));
#else
    fill_info(out[KGGML_BACKEND_METAL], KGGML_BACKEND_METAL, "Metal", false, 0);
    r.reasons[KGGML_BACKEND_METAL] = "Metal is not compiled into this kggml runtime";
#endif

    // Vulkan is either linked in (GGML_USE_VULKAN, desktop builds with KGGML_ENABLE_VULKAN) or registered at runtime
    // from a backend module (the Android kggml-runtime-vulkan add-on, kggml_runtime_load_backend): ask the registry.
    const bool vulkan_registered = ggml_backend_reg_by_name("Vulkan") != nullptr;
    fill_info(out[KGGML_BACKEND_VULKAN], KGGML_BACKEND_VULKAN, "Vulkan", vulkan_registered,
              vulkan_registered ? probe_vulkan_devices(r.reasons[KGGML_BACKEND_VULKAN]) : 0);
    if (!vulkan_registered) {
        r.reasons[KGGML_BACKEND_VULKAN] =
            "Vulkan is not compiled into this kggml runtime (no kggml-runtime-vulkan add-on)";
    }

    // OpenCL is only ever a registered backend module (the Android kggml-runtime-opencl add-on).
    const bool opencl_registered = ggml_backend_reg_by_name("OpenCL") != nullptr;
    fill_info(out[KGGML_BACKEND_OPENCL], KGGML_BACKEND_OPENCL, "OpenCL", opencl_registered,
              opencl_registered ? probe_devices("OpenCL") : 0);
    if (!opencl_registered) {
        r.reasons[KGGML_BACKEND_OPENCL] = "OpenCL is not available (no kggml-runtime-opencl add-on)";
    } else if (out[KGGML_BACKEND_OPENCL].device_count == 0) {
        r.reasons[KGGML_BACKEND_OPENCL] = "no OpenCL device";
    }

    // CoreML is a compile-time capability flag; the engine (whisper.cpp encoder) owns the actual model. It runs next
    // to Metal (whisper.cpp's decoder), so it is only offered where Metal is (not on the iOS simulator, #242).
#if defined(KGGML_HAS_COREML)
    fill_info(out[KGGML_BACKEND_COREML], KGGML_BACKEND_COREML, "CoreML", true, 0);
    out[KGGML_BACKEND_COREML].available = out[KGGML_BACKEND_METAL].available;
    if (out[KGGML_BACKEND_COREML].available == 0) {
        r.reasons[KGGML_BACKEND_COREML] = "CoreML needs Metal: " + r.reasons[KGGML_BACKEND_METAL];
    }
#else
    fill_info(out[KGGML_BACKEND_COREML], KGGML_BACKEND_COREML, "CoreML", false, 0);
    r.reasons[KGGML_BACKEND_COREML] = "CoreML is not compiled into this kggml runtime";
#endif

    for (int32_t kind : {KGGML_BACKEND_METAL, KGGML_BACKEND_VULKAN, KGGML_BACKEND_OPENCL}) {
        const auto k = static_cast<size_t>(kind);
        if (out[k].available != 0) r.reasons[k].clear();
        r.device_names[k] = gpu_device_names(kind);
    }
}

void store_probe(runtime_state & s, probe_result r) noexcept {
    s.backends = r.backends;
    s.reasons = std::move(r.reasons);
    s.device_names = std::move(r.device_names);
}

// Copies `text` into a caller buffer with kggml_runtime_copy_last_error()'s contract.
kggml_status copy_string(const std::string & text, char * buffer, size_t capacity, size_t * out_length) noexcept {
    if (out_length != nullptr) *out_length = text.size();
    if (buffer == nullptr && capacity > 0) return KGGML_STATUS_INVALID_ARGUMENT;
    if (capacity == 0) return KGGML_STATUS_BUFFER_TOO_SMALL;
    if (capacity <= text.size()) {
        std::memcpy(buffer, text.data(), capacity - 1);
        buffer[capacity - 1] = '\0';
        return KGGML_STATUS_BUFFER_TOO_SMALL;
    }
    std::memcpy(buffer, text.c_str(), text.size() + 1);
    return KGGML_STATUS_OK;
}

} // namespace
} // namespace kggml::detail

using namespace kggml::detail;

// =========================================================================================================
// Public C ABI
// =========================================================================================================

extern "C" {

const char * kggml_status_name(kggml_status status) {
    switch (status) {
        case KGGML_STATUS_OK: return "KGGML_STATUS_OK";
        case KGGML_STATUS_MODEL_LOAD_FAILED: return "KGGML_STATUS_MODEL_LOAD_FAILED";
        case KGGML_STATUS_INVALID_ARGUMENT: return "KGGML_STATUS_INVALID_ARGUMENT";
        case KGGML_STATUS_BACKEND_UNAVAILABLE: return "KGGML_STATUS_BACKEND_UNAVAILABLE";
        case KGGML_STATUS_OUT_OF_MEMORY: return "KGGML_STATUS_OUT_OF_MEMORY";
        case KGGML_STATUS_CANCELLED: return "KGGML_STATUS_CANCELLED";
        case KGGML_STATUS_NATIVE_FAILURE: return "KGGML_STATUS_NATIVE_FAILURE";
        case KGGML_STATUS_NOT_INITIALIZED: return "KGGML_STATUS_NOT_INITIALIZED";
        case KGGML_STATUS_BUFFER_TOO_SMALL: return "KGGML_STATUS_BUFFER_TOO_SMALL";
        case KGGML_STATUS_UNKNOWN: return "KGGML_STATUS_UNKNOWN";
    }
    return "KGGML_STATUS_<invalid>";
}

// ----- lifecycle ------------------------------------------------------------------------------------------

kggml_status kggml_runtime_init(void) {
    kggml::runtime::install_native_logging(); // Android: ggml log + stderr to logcat, before any module loads
    return guarded("kggml_runtime_init", []() -> kggml_status {
        runtime_state & s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.ref_count == 0) {
            // One ggml per app (#285): warn once per image about another ggml loaded next to this one.
            static_cast<void>(kggml::runtime::warn_duplicate_ggml_once(log_warning)); // count: tests only
            // Android: register the best CPU backend module first (no-op when it is linked, or already loaded). The
            // CPU backend's registration calls ggml_cpu_init() (fp16 lookup tables) itself. No loadable CPU module is
            // BACKEND_UNAVAILABLE here too, as from kggml_runtime_load_cpu_backend (#387).
            try {
                load_cpu_backend_locked(s);
            } catch (const std::runtime_error & e) {
                return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, e.what());
            }
            probe_result probed;
            probe_backends(probed); // may throw: ref count stays 0 on failure
            store_probe(s, std::move(probed));
        }
        if (s.ref_count == INT32_MAX) {
            return fail(KGGML_STATUS_NATIVE_FAILURE, "kggml_runtime_init: reference count overflow");
        }
        ++s.ref_count;
        return KGGML_STATUS_OK;
    });
}

kggml_status kggml_runtime_shutdown(void) {
    return guarded("kggml_runtime_shutdown", []() -> kggml_status {
        runtime_state & s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.ref_count == 0) {
            return KGGML_STATUS_OK; // idempotent
        }
        if (--s.ref_count == 0) {
            store_probe(s, probe_result{}); // ggml's backend registry is process-static; nothing else to release
        }
        return KGGML_STATUS_OK;
    });
}

int32_t kggml_runtime_is_initialized(void) {
    return kggml_runtime_ref_count() > 0 ? 1 : 0;
}

int32_t kggml_runtime_ref_count(void) {
    try {
        runtime_state & s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        return s.ref_count;
    } catch (...) { // std::mutex::lock may throw std::system_error; never let it cross the FFI boundary
        return 0;
    }
}

// ----- backends -------------------------------------------------------------------------------------------

kggml_status kggml_runtime_load_backend(const char * path) {
    kggml::runtime::install_native_logging();
    return guarded("kggml_runtime_load_backend", [&]() -> kggml_status {
        if (path == nullptr || *path == '\0') {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_runtime_load_backend: path is NULL or empty");
        }
        runtime_state & s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        const std::string module(path);
        if (std::find(s.loaded_modules.begin(), s.loaded_modules.end(), module) != s.loaded_modules.end()) {
            // Registered once per process (a second registration would duplicate its devices). Refresh the backend
            // list again, so a retry completes a refresh that failed after the registration (e.g. bad_alloc).
            if (s.ref_count > 0) {
                probe_result probed;
                probe_backends(probed);
                store_probe(s, std::move(probed));
            }
            return KGGML_STATUS_OK;
        }
        if (ggml_backend_load(path) == nullptr) {
            const std::string message = "kggml_runtime_load_backend: could not load ggml backend module '" + module +
                                        "' (missing, wrong ABI, or built against another ggml)";
            return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, message.c_str());
        }
        s.loaded_modules.push_back(module);
        if (s.ref_count > 0) {
            probe_result probed; // already initialized: report the new backend right away
            probe_backends(probed);
            store_probe(s, std::move(probed));
        }
        return KGGML_STATUS_OK;
    });
}

kggml_status kggml_runtime_load_cpu_backend(void) {
    kggml::runtime::install_native_logging(); // Android: ggml log + stderr to logcat, before any module loads
    return guarded("kggml_runtime_load_cpu_backend", []() -> kggml_status {
        runtime_state & s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        try {
            load_cpu_backend_locked(s);
        } catch (const std::runtime_error & e) {
            return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, e.what());
        }
        return KGGML_STATUS_OK;
    });
}

const char * kggml_runtime_cpu_backend_variant(void) {
    try {
        runtime_state & s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        // Set once and never changed afterwards, so the pointer stays valid for the life of the process.
        return s.cpu_variant;
    } catch (...) {
        return "";
    }
}

int32_t kggml_runtime_cpu_kleidiai_active(void) {
    try {
        runtime_state & s = state();
        std::lock_guard<std::mutex> lock(s.mutex); // the registry changes only under it (backend modules, variants)
        return kggml::detail::kleidiai_active(ggml_backend_reg_by_name("CPU")) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

kggml_status kggml_runtime_get_backends(kggml_backend_info * out, int32_t capacity, int32_t * out_count) {
    return guarded("kggml_runtime_get_backends", [&]() -> kggml_status {
        if (out_count == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_runtime_get_backends: out_count is NULL");
        }
        if (capacity < 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_runtime_get_backends: capacity is negative");
        }
        if (out == nullptr && capacity > 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_runtime_get_backends: out is NULL but capacity > 0");
        }
        runtime_state & s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.ref_count == 0) {
            return fail(KGGML_STATUS_NOT_INITIALIZED, "kggml_runtime_get_backends: runtime not initialized");
        }
        *out_count = KGGML_BACKEND_KIND_COUNT;
        if (capacity < KGGML_BACKEND_KIND_COUNT) {
            return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                        "kggml_runtime_get_backends: capacity smaller than KGGML_BACKEND_KIND_COUNT");
        }
        for (int32_t i = 0; i < KGGML_BACKEND_KIND_COUNT; ++i) {
            out[i] = s.backends[static_cast<size_t>(i)];
        }
        return KGGML_STATUS_OK;
    });
}

kggml_status kggml_runtime_backend_available(int32_t kind, int32_t * out_available) {
    return guarded("kggml_runtime_backend_available", [&]() -> kggml_status {
        if (out_available == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_runtime_backend_available: out_available is NULL");
        }
        if (kind < 0 || kind >= KGGML_BACKEND_KIND_COUNT) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_runtime_backend_available: unknown backend kind");
        }
        runtime_state & s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.ref_count == 0) {
            return fail(KGGML_STATUS_NOT_INITIALIZED, "kggml_runtime_backend_available: runtime not initialized");
        }
        *out_available = s.backends[static_cast<size_t>(kind)].available;
        return KGGML_STATUS_OK;
    });
}

kggml_status kggml_runtime_copy_backend_reason(int32_t kind, char * buffer, size_t capacity, size_t * out_length) {
    return guarded("kggml_runtime_copy_backend_reason", [&]() -> kggml_status {
        if (kind < 0 || kind >= KGGML_BACKEND_KIND_COUNT) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_runtime_copy_backend_reason: unknown backend kind");
        }
        runtime_state & s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.ref_count == 0) {
            return fail(KGGML_STATUS_NOT_INITIALIZED, "kggml_runtime_copy_backend_reason: runtime not initialized");
        }
        const kggml_status status = copy_string(s.reasons[static_cast<size_t>(kind)], buffer, capacity, out_length);
        if (status == KGGML_STATUS_INVALID_ARGUMENT) {
            return fail(status, "kggml_runtime_copy_backend_reason: buffer is NULL but capacity > 0");
        }
        return status;
    });
}

kggml_status kggml_runtime_copy_device_name(int32_t kind, int32_t index, char * buffer, size_t capacity,
                                            size_t * out_length, int32_t * out_count) {
    return guarded("kggml_runtime_copy_device_name", [&]() -> kggml_status {
        if (kind < 0 || kind >= KGGML_BACKEND_KIND_COUNT) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_runtime_copy_device_name: unknown backend kind");
        }
        runtime_state & s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.ref_count == 0) {
            return fail(KGGML_STATUS_NOT_INITIALIZED, "kggml_runtime_copy_device_name: runtime not initialized");
        }
        const auto & names = s.device_names[static_cast<size_t>(kind)];
        if (out_count != nullptr) *out_count = static_cast<int32_t>(names.size());
        if (index < 0 || static_cast<size_t>(index) >= names.size()) {
            if (out_length != nullptr) *out_length = 0;
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_runtime_copy_device_name: no such device");
        }
        const kggml_status status = copy_string(names[static_cast<size_t>(index)], buffer, capacity, out_length);
        if (status == KGGML_STATUS_INVALID_ARGUMENT) {
            return fail(status, "kggml_runtime_copy_device_name: buffer is NULL but capacity > 0");
        }
        return status;
    });
}

int32_t kggml_runtime_has_coreml(void) {
#if defined(KGGML_HAS_COREML)
    return 1;
#else
    return 0;
#endif
}

// ----- CPU topology ---------------------------------------------------------------------------------------

kggml_status kggml_runtime_performance_thread_count(int32_t * out_count) {
    return guarded("kggml_runtime_performance_thread_count", [&]() -> kggml_status {
        if (out_count == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_runtime_performance_thread_count: out_count is NULL");
        }
        *out_count = static_cast<int32_t>(performance_cores());
        return KGGML_STATUS_OK;
    });
}

int32_t kggml_runtime_hardware_thread_count(void) {
    return static_cast<int32_t>(hardware_threads());
}

// ----- versions -------------------------------------------------------------------------------------------

const char * kggml_runtime_version(void) {
    return KGGML_RUNTIME_VERSION_STRING;
}

const char * kggml_runtime_ggml_version(void) {
    return ggml_version();
}

const char * kggml_runtime_ggml_commit(void) {
    return KGGML_GGML_PINNED_COMMIT;
}

const char * kggml_runtime_ggml_build_commit(void) {
    return ggml_commit();
}

// ----- logging --------------------------------------------------------------------------------------------

void kggml_runtime_log(int32_t priority, const char * message) {
    if (message == nullptr) return;
    try {
        if (priority == KGGML_LOG_INFO) {
            log_info(message);
        } else {
            log_warning(message);
        }
    } catch (...) { // NOLINT(bugprone-empty-catch): std::string may throw bad_alloc; logging is best-effort
    }
}

// ----- errors ---------------------------------------------------------------------------------------------

const char * kggml_runtime_last_error(void) {
    return last_error_storage().c_str();
}

kggml_status kggml_runtime_copy_last_error(char * buffer, size_t capacity, size_t * out_length) {
    // Deliberately NOT routed through guarded(): it must not clear or overwrite the message it copies.
    const std::string & message = last_error_storage();
    if (out_length != nullptr) {
        *out_length = message.size();
    }
    if (buffer == nullptr && capacity > 0) {
        return KGGML_STATUS_INVALID_ARGUMENT;
    }
    if (capacity == 0) {
        return KGGML_STATUS_BUFFER_TOO_SMALL; // size query (buffer may be NULL)
    }
    if (capacity <= message.size()) {
        std::memcpy(buffer, message.data(), capacity - 1);
        buffer[capacity - 1] = '\0'; // truncated but always terminated
        return KGGML_STATUS_BUFFER_TOO_SMALL;
    }
    std::memcpy(buffer, message.c_str(), message.size() + 1);
    return KGGML_STATUS_OK;
}

void kggml_runtime_clear_last_error(void) {
    clear_last_error();
}

#if defined(KGGML_RUNTIME_TEST_HOOKS)
void kggml_runtime_test_inject_fault(int32_t fault) {
    g_injected_fault = fault;
}
#endif

} // extern "C"
