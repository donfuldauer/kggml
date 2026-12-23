// kggml_upscaler_jni.cpp - JNI bridge between com.donfuldauer.kggml.upscaler.KggmlUpscalerJni (Android + JVM Desktop)
// and the kggml_upscaler C ABI (#292).
//
// Rules (AGENTS.md §2.4):
//  * Every JNI entry point is extern "C" and runs its body behind jni_guard(), so no C++ exception ever crosses
//    into the JVM. Failures are reported as kggml_status codes, which Kotlin maps onto the typed
//    InferenceException hierarchy of :kggml-core-api.
//  * The model path crosses as raw UTF-8 byte[] rather than jstring, so supplementary characters are never mangled by
//    JNI's modified UTF-8.
//  * The input image is copied into a native buffer with GetByteArrayRegion before the call: a critical region
//    (kggml::jni::PinnedArray) must never be held across inference (#218, scripts/ci/check-jni-critical.sh). That is
//    the one native-side copy; Kotlin passes the caller's array as it is.
//  * The upscaled RGB8 image is copied into a new byte[] and its native buffer is released with
//    kggml_upscaler_image_free() on every path (RAII, including exceptions and failed Java allocations).
//  * Progress is forwarded to a Kotlin UpscaleProgressListener (onProgress(int, int, float): tile, total tiles, seconds
//    per tile; looked up by name) on the upscaling thread. A Java exception thrown by the listener is cleared and
//    turned into an abort request on the upscaler, so the upscale stops at its next tile boundary; no exception is
//    ever left pending in native code.
//  * Upscalers cross as opaque jlong handles; Kotlin serializes every call on one upscaler except nativeRequestAbort /
//    nativeAbortRequested, which are lock-free.
//  * This library links kggml_upscaler (and through it the runtime's shared ggml) dynamically.

#include <jni.h>

#include "kggml_upscaler.h"

#if defined(KGGML_UPSCALER_TEST_HOOKS)
#    include "kggml_upscaler_testing.h"
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

// Version selectors for nativeVersionString(); mirrored by KggmlUpscalerJni.VERSION_* in Kotlin.
constexpr jint kVersionModule = 0;
constexpr jint kVersionUpstream = 1;
constexpr jint kVersionUpstreamCommit = 2;

// Array layouts; mirrored by KggmlUpscalerJni.*_COUNT in Kotlin.
constexpr jsize kParamCount = 5;     // backend, gpu_device, n_threads, tile_size, offload_params_to_cpu
constexpr jsize kInfoCount = 5;      // backend, uses_gpu, n_threads, scale, tile_size
constexpr jsize kImageDimsCount = 3; // width, height, channels

/// Runs `body` (returning jint status) behind the FFI exception firewall. The thread's last error is cleared first: a
/// failure of the JNI layer itself (bad arguments, no memory for the input copy) must not report an earlier call's.
template <typename Fn>
jint jni_guard(Fn && body) noexcept {
    kggml_upscaler_clear_last_error();
    try {
        return std::forward<Fn>(body)();
    } catch (const std::bad_alloc &) {
        return KGGML_STATUS_OUT_OF_MEMORY;
    } catch (const std::exception &) {
        return KGGML_STATUS_NATIVE_FAILURE;
    } catch (...) {
        return KGGML_STATUS_UNKNOWN;
    }
}

template <typename Fn>
jobject jni_guard_object(Fn && body) noexcept {
    try {
        return std::forward<Fn>(body)();
    } catch (...) {
        return nullptr;
    }
}

/// NewStringUTF expects *modified* UTF-8; diagnostics may carry arbitrary bytes, so anything outside printable
/// 7-bit ASCII (plus tab/newline) is replaced with '?'.
jstring to_ascii_jstring(JNIEnv * env, const char * text) {
    std::string ascii;
    if (text != nullptr) {
        for (const char * p = text; *p != '\0'; ++p) {
            const auto c = static_cast<unsigned char>(*p);
            ascii.push_back((c >= 0x20 && c < 0x7F) || c == '\t' || c == '\n' ? static_cast<char>(c) : '?');
        }
    }
    return env->NewStringUTF(ascii.c_str());
}

kggml_upscaler * from_handle(jlong handle) {
    return reinterpret_cast<kggml_upscaler *>(static_cast<intptr_t>(handle));
}

jlong to_handle(const void * p) {
    return static_cast<jlong>(reinterpret_cast<intptr_t>(p));
}

/// Copies a Java byte[] holding UTF-8 into a NUL-terminated std::string.
std::string utf8_bytes(JNIEnv * env, jbyteArray bytes) {
    std::string value;
    const jsize n = env->GetArrayLength(bytes);
    value.resize(static_cast<size_t>(n));
    if (n > 0) env->GetByteArrayRegion(bytes, 0, n, reinterpret_cast<jbyte *>(value.data()));
    return value;
}

bool has_length(JNIEnv * env, jarray array, jsize n) {
    return array != nullptr && env->GetArrayLength(array) >= n;
}

/// A native copy of the input byte[], taken with GetByteArrayRegion so nothing is pinned while the upscaler runs.
/// `view` describes it with the dimensions Kotlin sent.
struct ImageBytes {
    std::vector<uint8_t> bytes;
    kggml_upscaler_image_view view{nullptr, 0, 0, 0};

    /// False when the array is missing or not exactly width * height * channels bytes.
    bool load(JNIEnv * env, jbyteArray array, jintArray dims) {
        if (array == nullptr || !has_length(env, dims, kImageDimsCount)) return false;
        std::array<jint, kImageDimsCount> d{};
        env->GetIntArrayRegion(dims, 0, kImageDimsCount, d.data());
        if (d[0] <= 0 || d[1] <= 0 || d[2] <= 0) return false;
        const auto expected = static_cast<uint64_t>(d[0]) * static_cast<uint64_t>(d[1]) * static_cast<uint64_t>(d[2]);
        const jsize n = env->GetArrayLength(array);
        if (static_cast<uint64_t>(n) != expected) return false;
        bytes.resize(static_cast<size_t>(n));
        env->GetByteArrayRegion(array, 0, n, reinterpret_cast<jbyte *>(bytes.data()));
        view = kggml_upscaler_image_view{bytes.data(), static_cast<uint32_t>(d[0]), static_cast<uint32_t>(d[1]),
                                         static_cast<uint32_t>(d[2])};
        return true;
    }
};

/// Owns a kggml_upscaler_image and releases it with kggml_upscaler_image_free() on scope exit.
struct ImageGuard {
    kggml_upscaler_image image{};
    ImageGuard() = default;
    ImageGuard(const ImageGuard &) = delete;
    ImageGuard & operator=(const ImageGuard &) = delete;
    ImageGuard(ImageGuard &&) = delete;
    ImageGuard & operator=(ImageGuard &&) = delete;
    ~ImageGuard() { kggml_upscaler_image_free(&image); }
};

/// user_data of the kggml_upscaler_progress_callback that forwards to a Kotlin UpscaleProgressListener.
struct JavaProgressListener {
    JNIEnv * env = nullptr;
    jobject listener = nullptr;
    jmethodID method = nullptr; // void onProgress(int tile, int totalTiles, float secondsPerTile)
    kggml_upscaler * upscaler = nullptr;
    bool failed = false;
};

void forward_progress(int32_t tile, int32_t total_tiles, float seconds_per_tile, void * user_data) {
    auto * l = static_cast<JavaProgressListener *>(user_data);
    if (l == nullptr || l->failed) return;
    l->env->CallVoidMethod(l->listener, l->method, static_cast<jint>(tile), static_cast<jint>(total_tiles),
                           static_cast<jfloat>(seconds_per_tile));
    if (l->env->ExceptionCheck() != JNI_FALSE) {
        // Never leave a Java exception pending inside native code: clear it and stop at the next tile boundary.
        l->env->ExceptionClear();
        l->failed = true;
        kggml_upscaler_request_abort(l->upscaler);
    }
}

/// Resolves `listener.onProgress(IIF)V`. Returns false (with no exception pending) when it cannot.
bool resolve_listener(JNIEnv * env, jobject listener, jmethodID * out_method) {
    jclass cls = env->GetObjectClass(listener);
    if (cls == nullptr) {
        env->ExceptionClear();
        return false;
    }
    const jmethodID method = env->GetMethodID(cls, "onProgress", "(IIF)V");
    env->DeleteLocalRef(cls);
    if (method == nullptr) {
        env->ExceptionClear(); // NoSuchMethodError
        return false;
    }
    *out_method = method;
    return true;
}

/// Copies the RGB8 pixels of `image` into a new byte[] stored in `out_pixels[0]` and its dimensions into `out_dims`.
/// The native buffer itself is released by the caller's ImageGuard.
jint hand_over_image(JNIEnv * env, const kggml_upscaler_image & image, jintArray out_dims, jobjectArray out_pixels) {
    const size_t n =
        static_cast<size_t>(image.width) * static_cast<size_t>(image.height) * static_cast<size_t>(image.channels);
    if (image.data == nullptr || n == 0) return KGGML_STATUS_NATIVE_FAILURE;
    if (n > static_cast<size_t>(INT32_MAX)) return KGGML_STATUS_OUT_OF_MEMORY;
    jbyteArray array = env->NewByteArray(static_cast<jsize>(n));
    if (array == nullptr) {
        env->ExceptionClear(); // OutOfMemoryError
        return KGGML_STATUS_OUT_OF_MEMORY;
    }
    env->SetByteArrayRegion(array, 0, static_cast<jsize>(n), reinterpret_cast<const jbyte *>(image.data));
    env->SetObjectArrayElement(out_pixels, 0, array);
    env->DeleteLocalRef(array);
    const std::array<jint, kImageDimsCount> dims = {static_cast<jint>(image.width), static_cast<jint>(image.height),
                                                    static_cast<jint>(image.channels)};
    env->SetIntArrayRegion(out_dims, 0, kImageDimsCount, dims.data());
    return KGGML_STATUS_OK;
}

bool image_out_arrays_valid(JNIEnv * env, jintArray out_dims, jobjectArray out_pixels) {
    return has_length(env, out_dims, kImageDimsCount) && has_length(env, out_pixels, 1);
}

/// Runs `upscale(callback, user_data, &image)` with the listener wired (or not) and hands the image over.
template <typename Upscale>
jint upscale_with_listener(JNIEnv * env, kggml_upscaler * upscaler, jobject listener, jintArray out_dims,
                           jobjectArray out_pixels, Upscale && upscale) {
    ImageGuard guard;
    kggml_status status = KGGML_STATUS_NATIVE_FAILURE;
    if (listener == nullptr) {
        status = std::forward<Upscale>(upscale)(nullptr, nullptr, &guard.image);
    } else {
        JavaProgressListener forward{env, listener, nullptr, upscaler};
        if (!resolve_listener(env, listener, &forward.method)) return KGGML_STATUS_NATIVE_FAILURE;
        status = std::forward<Upscale>(upscale)(forward_progress, &forward, &guard.image);
    }
    if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
    return hand_over_image(env, guard.image, out_dims, out_pixels);
}

} // namespace

#define KGGML_JNI(name) Java_com_donfuldauer_kggml_upscaler_KggmlUpscalerJni_##name

extern "C" {

// ---------------------------------------------------------------------------------------------------------------
// Versions & errors
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT jstring JNICALL KGGML_JNI(nativeVersionString)(JNIEnv * env, jclass, jint which) {
    return static_cast<jstring>(jni_guard_object([&]() -> jobject {
        switch (which) {
            case kVersionModule: return to_ascii_jstring(env, kggml_upscaler_version());
            case kVersionUpstream: return to_ascii_jstring(env, kggml_upscaler_upstream_version());
            case kVersionUpstreamCommit: return to_ascii_jstring(env, kggml_upscaler_upstream_commit());
            default: return nullptr;
        }
    }));
}

JNIEXPORT jstring JNICALL KGGML_JNI(nativeStatusName)(JNIEnv * env, jclass, jint status) {
    return static_cast<jstring>(jni_guard_object(
        [&]() -> jobject { return to_ascii_jstring(env, kggml_status_name(static_cast<kggml_status>(status))); }));
}

JNIEXPORT jstring JNICALL KGGML_JNI(nativeLastError)(JNIEnv * env, jclass) {
    return static_cast<jstring>(
        jni_guard_object([&]() -> jobject { return to_ascii_jstring(env, kggml_upscaler_last_error()); }));
}

// ---------------------------------------------------------------------------------------------------------------
// Upscaler
// ---------------------------------------------------------------------------------------------------------------

/// `path_utf8`: the model path (INVALID_ARGUMENT when it holds a NUL). `ints`: backend, gpu_device, n_threads,
/// tile_size, offload_params_to_cpu.
JNIEXPORT jint JNICALL KGGML_JNI(nativeCreate)(JNIEnv * env, jclass, jbyteArray path_utf8, jintArray ints,
                                               jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (path_utf8 == nullptr || !has_length(env, ints, kParamCount) || !has_length(env, out_handle, 1)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const std::string path = utf8_bytes(env, path_utf8);
        // An embedded NUL would cut the C string short and load the file its prefix names.
        if (path.find('\0') != std::string::npos) return KGGML_STATUS_INVALID_ARGUMENT;
        std::array<jint, kParamCount> v{};
        env->GetIntArrayRegion(ints, 0, kParamCount, v.data());

        kggml_upscaler_params p{};
        const kggml_status defaults = kggml_upscaler_default_params(&p);
        if (defaults != KGGML_STATUS_OK) return static_cast<jint>(defaults);
        p.model_path = path.c_str();
        p.backend = v[0];
        p.gpu_device = v[1];
        p.n_threads = v[2];
        p.tile_size = v[3];
        p.offload_params_to_cpu = v[4];

        kggml_upscaler * upscaler = nullptr;
        const kggml_status status = kggml_upscaler_create(&p, &upscaler);
        const jlong handle = status == KGGML_STATUS_OK ? to_handle(upscaler) : 0;
        env->SetLongArrayRegion(out_handle, 0, 1, &handle);
        return static_cast<jint>(status);
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeFree)(JNIEnv *, jclass, jlong handle) {
    kggml_upscaler_free(from_handle(handle));
}

/// `out`: backend, uses_gpu, n_threads, scale, tile_size.
JNIEXPORT jint JNICALL KGGML_JNI(nativeInfo)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, kInfoCount)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_upscaler_info info{};
        const kggml_status status = kggml_upscaler_get_info(from_handle(handle), &info);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        const std::array<jint, kInfoCount> values = {info.backend, info.uses_gpu, info.n_threads, info.scale,
                                                     info.tile_size};
        env->SetIntArrayRegion(out, 0, kInfoCount, values.data());
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Abort (lock-free, any thread)
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT void JNICALL KGGML_JNI(nativeRequestAbort)(JNIEnv *, jclass, jlong handle) {
    kggml_upscaler_request_abort(from_handle(handle));
}

JNIEXPORT void JNICALL KGGML_JNI(nativeClearAbort)(JNIEnv *, jclass, jlong handle) {
    kggml_upscaler_clear_abort(from_handle(handle));
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeAbortRequested)(JNIEnv *, jclass, jlong handle) {
    return kggml_upscaler_abort_requested(from_handle(handle));
}

// ---------------------------------------------------------------------------------------------------------------
// Upscaling
// ---------------------------------------------------------------------------------------------------------------

/// Upscales `pixels` (`dims`: width, height, channels), copied (GetByteArrayRegion) before the call. `listener` (an
/// UpscaleProgressListener, may be null) receives every tile on this thread. On OK, `out_dims` = width, height,
/// channels and `out_pixels[0]` = a new byte[] with the RGB8 pixels.
JNIEXPORT jint JNICALL KGGML_JNI(nativeUpscale)(JNIEnv * env, jclass, jlong handle, jbyteArray pixels, jintArray dims,
                                                jobject listener, jintArray out_dims, jobjectArray out_pixels) {
    return jni_guard([&]() -> jint {
        if (!image_out_arrays_valid(env, out_dims, out_pixels)) return KGGML_STATUS_INVALID_ARGUMENT;
        ImageBytes input;
        if (!input.load(env, pixels, dims)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_upscaler * upscaler = from_handle(handle);
        return upscale_with_listener(
            env, upscaler, listener, out_dims, out_pixels,
            [&](kggml_upscaler_progress_callback cb, void * user_data, kggml_upscaler_image * out) {
                return kggml_upscaler_upscale(upscaler, &input.view, cb, nullptr, user_data, out);
            });
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Test hooks (KGGML_UPSCALER_TEST_HOOKS builds only; release libraries report "unavailable")
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT jboolean JNICALL KGGML_JNI(nativeTestHooksAvailable)(JNIEnv *, jclass) {
#if defined(KGGML_UPSCALER_TEST_HOOKS)
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

/// Live kggml_upscaler objects in this process, or -1 when unavailable.
JNIEXPORT jlong JNICALL KGGML_JNI(nativeTestLiveObjects)(JNIEnv *, jclass) {
#if defined(KGGML_UPSCALER_TEST_HOOKS)
    return static_cast<jlong>(kggml_upscaler_test_live_objects());
#else
    return -1;
#endif
}

/// Creates a model-less stub upscaler with the given scale into `out_handle[0]`.
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestCreateStub)(JNIEnv * env, jclass, jint scale, jlongArray out_handle) {
#if defined(KGGML_UPSCALER_TEST_HOOKS)
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_handle, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_upscaler * upscaler = nullptr;
        const kggml_status status = kggml_upscaler_test_create_stub(scale, &upscaler);
        const jlong handle = status == KGGML_STATUS_OK ? to_handle(upscaler) : 0;
        env->SetLongArrayRegion(out_handle, 0, 1, &handle);
        return static_cast<jint>(status);
    });
#else
    (void) env;
    (void) scale;
    (void) out_handle;
    return KGGML_STATUS_BACKEND_UNAVAILABLE;
#endif
}

/// kggml_upscaler_test_simulate_upscale(): the real upscale machinery (progress dispatch, latched abort, image
/// hand-over) with the ESRGAN graph replaced by `tiles` simulated tiles and a nearest-neighbour x scale copy.
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestSimulateUpscale)(JNIEnv * env, jclass, jlong handle, jbyteArray pixels,
                                                            jintArray dims, jint tiles, jobject listener,
                                                            jintArray out_dims, jobjectArray out_pixels) {
#if defined(KGGML_UPSCALER_TEST_HOOKS)
    return jni_guard([&]() -> jint {
        if (!image_out_arrays_valid(env, out_dims, out_pixels)) return KGGML_STATUS_INVALID_ARGUMENT;
        ImageBytes input;
        if (!input.load(env, pixels, dims)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_upscaler * upscaler = from_handle(handle);
        return upscale_with_listener(
            env, upscaler, listener, out_dims, out_pixels,
            [&](kggml_upscaler_progress_callback cb, void * user_data, kggml_upscaler_image * out) {
                return kggml_upscaler_test_simulate_upscale(upscaler, &input.view, tiles, cb, nullptr, user_data, -1,
                                                            KGGML_UPSCALER_TEST_FAULT_NONE, out);
            });
    });
#else
    (void) env;
    (void) handle;
    (void) pixels;
    (void) dims;
    (void) tiles;
    (void) listener;
    (void) out_dims;
    (void) out_pixels;
    return KGGML_STATUS_BACKEND_UNAVAILABLE;
#endif
}

} // extern "C"
