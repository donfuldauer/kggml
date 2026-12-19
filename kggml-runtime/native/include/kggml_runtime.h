/*
 * kggml_runtime.h - C ABI of the Kggml shared ggml runtime (:kggml-runtime).
 *
 * Every function is safe to call from any thread, never throws across the FFI boundary, and reports
 * failures through a kggml_status code plus a thread-local diagnostic message (kggml_runtime_last_error).
 *
 * Status codes 0..6 are numerically identical to com.donfuldauer.kggml.core.NativeErrorCode so the Kotlin
 * bridges can feed them straight into InferenceException.fromNativeError(). Runtime-specific codes live in
 * the 100+ range; Kotlin maps them to NativeFailureException, which preserves the raw code.
 */
#ifndef KGGML_RUNTIME_H
#define KGGML_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(KGGML_RUNTIME_BUILD)
#        define KGGML_API __declspec(dllexport)
#    elif defined(KGGML_RUNTIME_SHARED)
#        define KGGML_API __declspec(dllimport)
#    else
#        define KGGML_API
#    endif
#else
#    define KGGML_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------------------------------------ */
/* Status codes                                                                                            */
/* ------------------------------------------------------------------------------------------------------ */

typedef enum kggml_status {
    KGGML_STATUS_OK = 0,                  /* NativeErrorCode.OK                                     */
    KGGML_STATUS_MODEL_LOAD_FAILED = 1,   /* NativeErrorCode.MODEL_LOAD_FAILED  (engines only)      */
    KGGML_STATUS_INVALID_ARGUMENT = 2,    /* NativeErrorCode.INVALID_INPUT                          */
    KGGML_STATUS_BACKEND_UNAVAILABLE = 3, /* NativeErrorCode.BACKEND_UNAVAILABLE                    */
    KGGML_STATUS_OUT_OF_MEMORY = 4,       /* NativeErrorCode.OUT_OF_MEMORY      (std::bad_alloc)    */
    KGGML_STATUS_CANCELLED = 5,           /* NativeErrorCode.CANCELLED          (engines only)      */
    KGGML_STATUS_NATIVE_FAILURE = 6,      /* NativeErrorCode.NATIVE_FAILURE     (std::exception)    */

    /* Runtime-specific codes -> NativeFailureException(nativeCode = code) on the Kotlin side. */
    KGGML_STATUS_NOT_INITIALIZED = 100,  /* kggml_runtime_init() has not been called (or ref count hit 0) */
    KGGML_STATUS_BUFFER_TOO_SMALL = 101, /* caller buffer too small; required size is reported         */
    KGGML_STATUS_UNKNOWN = 102           /* non-std::exception thrown (catch (...))                    */
} kggml_status;

/** Static, never-NULL, human-readable name of a status code ("KGGML_STATUS_OK", ...). */
KGGML_API const char * kggml_status_name(kggml_status status);

/* ------------------------------------------------------------------------------------------------------ */
/* Lifecycle (reference counted, idempotent)                                                               */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Initializes the runtime (CPU backend module on Android, see kggml_runtime_load_cpu_backend(); backend registry).
 * Reference counted: every successful call must be balanced by one kggml_runtime_shutdown(). Safe to call
 * concurrently.
 */
KGGML_API kggml_status kggml_runtime_init(void);

/**
 * Releases one reference. Calling it when the runtime is not initialized is a no-op returning
 * KGGML_STATUS_OK (idempotent), so the ref count never goes negative.
 */
KGGML_API kggml_status kggml_runtime_shutdown(void);

/** 1 when the runtime holds at least one reference, otherwise 0. */
KGGML_API int32_t kggml_runtime_is_initialized(void);

/** Current reference count (diagnostics / tests). */
KGGML_API int32_t kggml_runtime_ref_count(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Backend enumeration                                                                                     */
/* ------------------------------------------------------------------------------------------------------ */

/** Logical compute backends. Mirrors com.donfuldauer.kggml.core.ComputeBackend (minus AUTO). */
typedef enum kggml_backend_kind {
    KGGML_BACKEND_CPU = 0,    /* ComputeBackend.CPU_ONLY   - always compiled and available */
    KGGML_BACKEND_METAL = 1,  /* ComputeBackend.GPU_METAL  - never available on the iOS simulator (#242) */
    KGGML_BACKEND_VULKAN = 2, /* ComputeBackend.GPU_VULKAN */
    KGGML_BACKEND_COREML = 3, /* ComputeBackend.NPU_COREML - compile-time capability flag, available with Metal */
    KGGML_BACKEND_OPENCL = 4  /* ComputeBackend.GPU_OPENCL - registered from the Android OpenCL add-on module */
} kggml_backend_kind;

#define KGGML_BACKEND_KIND_COUNT 5
#define KGGML_BACKEND_NAME_MAX   32

typedef struct kggml_backend_info {
    int32_t kind;                      /* kggml_backend_kind                                       */
    int32_t compiled;                  /* 1 if support was compiled into this runtime build         */
    int32_t available;                 /* 1 if usable on this device right now (compiled && device) */
    int32_t device_count;              /* ggml devices backing this kind (0 for COREML)             */
    char name[KGGML_BACKEND_NAME_MAX]; /* NUL-terminated: "CPU", "Metal", "Vulkan", "CoreML", "OpenCL"   */
} kggml_backend_info;

/**
 * Fills `out` with one entry per kggml_backend_kind (KGGML_BACKEND_KIND_COUNT entries, CPU first).
 *
 * `out_count` (required) always receives the number of entries needed. If `capacity` is smaller than that
 * number, nothing is written to `out` and KGGML_STATUS_BUFFER_TOO_SMALL is returned; pass `out = NULL`,
 * `capacity = 0` to query the size. Requires kggml_runtime_init().
 */
KGGML_API kggml_status kggml_runtime_get_backends(kggml_backend_info * out, int32_t capacity, int32_t * out_count);

/** Writes 1/0 to `out_available` for a single backend kind. Requires kggml_runtime_init(). */
KGGML_API kggml_status kggml_runtime_backend_available(int32_t kind, int32_t * out_available);

/**
 * Copies why backend `kind` is unavailable (NUL-terminated) into `buffer`, e.g. "no Vulkan device" or
 * "PowerVR excluded (set KGGML_VULKAN_ALLOW_POWERVR=1 to allow): PowerVR C-Series CXTP-48-1536"; "" when the backend
 * is available (always for the CPU). Diagnostic text for logs and UIs, not a stable format. Buffer contract as
 * kggml_runtime_copy_last_error() (`buffer = NULL, capacity = 0` is a size query; KGGML_STATUS_BUFFER_TOO_SMALL
 * writes a truncated, terminated prefix). KGGML_STATUS_INVALID_ARGUMENT for an unknown kind. Requires
 * kggml_runtime_init(). Issue #244.
 */
KGGML_API kggml_status kggml_runtime_copy_backend_reason(int32_t kind, char * buffer, size_t capacity,
                                                         size_t * out_length);

/**
 * Copies the ggml description (the driver's device name, e.g. "Adreno (TM) 730") of GPU device `index` of backend
 * `kind` into `buffer`. Devices are counted as the engines count their `gpu_device` option: every GPU / iGPU ggml
 * device of that backend, in ggml's device order, including devices the runtime does not offer (PowerVR).
 * `out_count` (optional) always receives the number of such devices, so `index = 0, buffer = NULL, capacity = 0`
 * counts them (KGGML_STATUS_INVALID_ARGUMENT when there are none). The CPU and CoreML have no GPU devices. Buffer
 * contract as kggml_runtime_copy_backend_reason(). Requires kggml_runtime_init(). Issue #244.
 */
KGGML_API kggml_status kggml_runtime_copy_device_name(int32_t kind, int32_t index, char * buffer, size_t capacity,
                                                      size_t * out_length, int32_t * out_count);

/** 1 if this build advertises the CoreML capability (compile-time KGGML_ENABLE_COREML), otherwise 0. */
KGGML_API int32_t kggml_runtime_has_coreml(void);

/* ------------------------------------------------------------------------------------------------------ */
/* CPU topology                                                                                            */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Number of performance cores, a good default for inference thread pools. Always in [1, hardware threads].
 * Linux/Android (SMT siblings counted once): with differing cpu_capacity (ARM phones), the cores with at least 75% of
 * the highest capacity (the top tiers, never the efficiency cores), at most 4 of them; otherwise the cores whose
 * cpuinfo_max_freq is at least 90% of the highest one (per-core boost reports slightly different maxima within one
 * tier). Apple: hw.perflevel0.physicalcpu (fallback hw.physicalcpu); Windows: cores of the highest EfficiencyClass.
 * Falls back to std::thread::hardware_concurrency(). Does not require init.
 */
KGGML_API kggml_status kggml_runtime_performance_thread_count(int32_t * out_count);

/** Logical hardware threads (std::thread::hardware_concurrency(), at least 1). Does not require init. */
KGGML_API int32_t kggml_runtime_hardware_thread_count(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Backend modules                                                                                         */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Loads a ggml backend module (a shared library exporting `ggml_backend_init`, built against this runtime's ggml,
 * e.g. `libggml-vulkan.so` from the Android `kggml-runtime-vulkan` add-on) and registers it with the ggml backend
 * registry, so the engines can use its devices. Each path is registered at most once per process (repeat calls return
 * KGGML_STATUS_OK). Call it before kggml_runtime_init; when the runtime is already initialized the backend list is
 * refreshed. KGGML_STATUS_BACKEND_UNAVAILABLE when the module cannot be loaded; a module whose backend finds no
 * usable device still loads and simply reports 0 devices. Does not require init.
 */
KGGML_API kggml_status kggml_runtime_load_backend(const char * path);

/**
 * Registers the ggml CPU backend when this build ships it as runtime-loaded modules (Android, issue #159): one per CPU
 * variant (libggml-cpu-android_armv8.0_1.so ... armv9.2_2.so on arm64-v8a, one module on x86_64), next to
 * libkggml_runtime. Each module's ggml_backend_score() is asked whether the CPU supports it and the highest-scoring
 * one is loaded, so a phone with i8mm gets the i8mm kernels and an ARMv8.0 core gets plain NEON instead of a SIGILL.
 * The environment variable KGGML_CPU_VARIANT=<file name substring> (benchmarks) prefers a matching variant when this
 * CPU supports it, and is otherwise ignored with a logged warning. The choice is logged and reported by
 * kggml_runtime_cpu_backend_variant().
 *
 * kggml_runtime_init() calls it, so calling it is optional; call it earlier to register the CPU before GPU backend
 * modules. Idempotent. A no-op returning KGGML_STATUS_OK when the CPU backend is linked into libggml (desktop, Apple).
 * KGGML_STATUS_BACKEND_UNAVAILABLE when no module can be loaded or none is supported. Does not require init.
 */
KGGML_API kggml_status kggml_runtime_load_cpu_backend(void);

/**
 * File name of the CPU backend module registered by kggml_runtime_load_cpu_backend(), e.g.
 * "libggml-cpu-android_armv8.6_1.so"; "" before it is loaded and in builds that link the CPU backend. The pointer
 * stays valid for the life of the process. Does not require init.
 */
KGGML_API const char * kggml_runtime_cpu_backend_variant(void);

/**
 * 1 when Arm KleidiAI kernels are active in the registered ggml CPU backend (#412): the backend was built with them
 * (GGML_CPU_KLEIDIAI, the arm64 Android, Apple and Linux builds) and this CPU has the dot product (or SME)
 * instructions they need, so ggml runs the matrix multiplications KleidiAI covers (Q4_0, Q4_K, Q8_0, Q6_K and F32
 * weights; multi-row F16 ones on SME2) with them. 0 otherwise: x86_64, an ARMv8.0 core, a build without KleidiAI,
 * and before the CPU backend is registered (kggml_runtime_load_cpu_backend(), which kggml_runtime_init() calls, on
 * Android). Does not require init.
 */
KGGML_API int32_t kggml_runtime_cpu_kleidiai_active(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Versions                                                                                                */
/* ------------------------------------------------------------------------------------------------------ */

/** Kggml runtime version (KGGML_VERSION, from VERSION_NAME in gradle.properties). Static string. */
KGGML_API const char * kggml_runtime_version(void);

/** Version reported by the linked ggml (ggml_version()), e.g. "0.9.9". Static string. */
KGGML_API const char * kggml_runtime_ggml_version(void);

/** Full 40-char upstream ggml commit SHA this runtime was pinned to (see NOTICE). Static string. */
KGGML_API const char * kggml_runtime_ggml_commit(void);

/** Commit string compiled into ggml itself (ggml_commit(); short SHA or "unknown"). Static string. */
KGGML_API const char * kggml_runtime_ggml_build_commit(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Logging                                                                                                 */
/* ------------------------------------------------------------------------------------------------------ */

/** Priorities of kggml_runtime_log(). */
typedef enum kggml_log_priority { KGGML_LOG_INFO = 0, KGGML_LOG_WARN = 1 } kggml_log_priority;

/**
 * Writes one "kggml" log line: to logcat with tag "kggml" on Android, to stderr ("kggml: ...") elsewhere. The engines
 * log every backend fallback through it (#244). Unknown priorities count as KGGML_LOG_WARN; NULL is ignored. Does not
 * require init.
 */
KGGML_API void kggml_runtime_log(int32_t priority, const char * message);

/* ------------------------------------------------------------------------------------------------------ */
/* Errors                                                                                                  */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Message describing the most recent failing call on the calling thread ("" if the last call succeeded).
 * The pointer stays valid until the next kggml_runtime_* call on the same thread; copy it immediately or
 * use kggml_runtime_copy_last_error().
 */
KGGML_API const char * kggml_runtime_last_error(void);

/**
 * Copies the thread-local last error message (NUL-terminated) into `buffer`. `out_length` (optional)
 * receives strlen(message). Returns KGGML_STATUS_BUFFER_TOO_SMALL if `capacity` <= strlen(message), in
 * which case a truncated, still NUL-terminated prefix is written (nothing when `capacity` is 0, which makes
 * `buffer = NULL, capacity = 0` a size query). `buffer = NULL` with `capacity > 0` is
 * KGGML_STATUS_INVALID_ARGUMENT. Does not modify the last error itself.
 */
KGGML_API kggml_status kggml_runtime_copy_last_error(char * buffer, size_t capacity, size_t * out_length);

/** Clears the calling thread's last error message. */
KGGML_API void kggml_runtime_clear_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_RUNTIME_H */
