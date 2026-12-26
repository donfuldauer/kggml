// kggml_diffusion_jni.cpp - JNI bridge between com.donfuldauer.kggml.diffusion.KggmlDiffusionJni (Android + JVM
// Desktop) and the kggml_diffusion C ABI.
//
// Rules (AGENTS.md §2.4):
//  * Every JNI entry point is extern "C" and runs its body behind jni_guard(), so no C++ exception ever crosses
//    into the JVM. Failures are reported as kggml_status codes, which Kotlin maps onto the typed
//    InferenceException hierarchy of :kggml-core-api.
//  * Text (prompts, model paths) crosses as raw UTF-8 byte[] rather than jstring, so supplementary characters are
//    never mangled by JNI's modified UTF-8. Nothing is pinned while stable-diffusion.cpp runs.
//  * The generated RGB8 image is copied into a new byte[] and its native buffer is released with
//    kggml_diffusion_image_free() on every path (RAII, including exceptions and failed Java allocations).
//  * Init / mask images of an image-to-image request (#291) and control images (#419) are copied into native buffers with GetByteArrayRegion
//    before the call: a critical region (kggml::jni::PinnedArray) must never be held across inference (#218,
//    scripts/ci/check-jni-critical.sh). That is the one native-side copy; Kotlin passes the caller's arrays as they are.
//  * Progress is forwarded to a Kotlin DiffusionProgressListener (onProgress(int, int, int, float, int): phase, step,
//    total, seconds per step, image index; looked up by name) on the generating thread, and so are live previews (#410) when the request
//    asks for them (onPreview(int, int, int, int, byte[], int): step, total, width, height, RGB8 pixels copied once into
//    a new byte[], image index) and the images of a batch (#422; onImage(int, long, int, int, byte[]): index, seed, width,
//    height, RGB8 pixels copied once). A Java exception thrown by the listener is cleared and turned into an abort request on
//    the context, so the generation stops at its next step boundary; no exception is ever left pending in native
//    code.
//  * Contexts cross as opaque jlong handles; Kotlin serializes every call on one engine except nativeRequestAbort /
//    nativeAbortRequested, which are lock-free.
//  * This library links kggml_diffusion (and through it the runtime's shared ggml) dynamically.

#include <jni.h>

#include "kggml_diffusion.h"

#if defined(KGGML_DIFFUSION_TEST_HOOKS)
#    include "kggml_diffusion_testing.h"
#endif

#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <array>
#include <string>
#include <utility>
#include <vector>

namespace {

// Version selectors for nativeVersionString(); mirrored by KggmlDiffusionJni.VERSION_* in Kotlin.
constexpr jint kVersionModule = 0;
constexpr jint kVersionUpstream = 1;
constexpr jint kVersionUpstreamCommit = 2;
constexpr jint kVersionSystemInfo = 3;

// Array layouts; mirrored by KggmlDiffusionJni.*_COUNT in Kotlin.
constexpr jsize kModelPathCount = 9;     // model, diffusion_model, vae, taesd, clip_l, clip_g, t5xxl, llm, control_net
constexpr jsize kContextParamCount = 13; // backend, gpu_device, n_threads, use_mmap, flash_attn, offload_params_to_cpu,
                                         // keep_clip_on_cpu, keep_vae_on_cpu, vae_decode_only, weight_type,
                                         // lora_apply_mode, tae_preview_only, keep_control_net_on_cpu
constexpr jsize kContextInfoCount = 8;   // backend, uses_gpu, n_threads, supports_image_generation,
                                         // default_sample_method, spatial_multiple, vae_encoder, cache_modes
constexpr jsize kGenerateIntCount = 26; // width, height, sample_steps, sample_method, scheduler, clip_skip, vae_tiling,
                                        // init width / height / channels, mask width / height / channels,
                                        // preview_mode, preview_interval, preview_noisy, batch_count,
                                        // control width / height / channels, cache mode, relative_threshold,
                                        // reset_error_on_compute, spectrum_degree, spectrum_window,
                                        // spectrum_warmup_steps
constexpr jsize kGenerateFloatCount = 11; // cfg_scale, distilled_guidance, strength, control_strength, cache threshold,
                                          // start_fraction, end_fraction, error_decay, spectrum_blend,
                                          // spectrum_regularization, spectrum_window_growth
constexpr jsize kCannyFloatCount = 4;     // high_threshold, low_threshold, weak, strong
constexpr jsize kImageDimsCount = 4;      // width, height, channels, cached_steps

/// Runs `body` (returning jint status) behind the FFI exception firewall. The thread's last error is cleared first: a
/// failure of the JNI layer itself (bad arguments, no memory for the input copies) must not report an earlier call's.
template <typename Fn>
jint jni_guard(Fn && body) noexcept {
    kggml_diffusion_clear_last_error();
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

kggml_diffusion_context * from_handle(jlong handle) {
    return reinterpret_cast<kggml_diffusion_context *>(static_cast<intptr_t>(handle));
}

jlong to_handle(const void * p) {
    return static_cast<jlong>(reinterpret_cast<intptr_t>(p));
}

/// Copies a Java byte[] holding UTF-8 into a NUL-terminated std::string; `present` is false for null.
struct Utf8Bytes {
    std::string value;
    bool present = false;

    Utf8Bytes() = default;
    Utf8Bytes(JNIEnv * env, jbyteArray bytes) {
        if (bytes == nullptr) return;
        present = true;
        const jsize n = env->GetArrayLength(bytes);
        value.resize(static_cast<size_t>(n));
        if (n > 0) env->GetByteArrayRegion(bytes, 0, n, reinterpret_cast<jbyte *>(value.data()));
    }

    [[nodiscard]] const char * c_str() const { return present ? value.c_str() : nullptr; }
};

bool has_length(JNIEnv * env, jarray array, jsize n) {
    return array != nullptr && env->GetArrayLength(array) >= n;
}

/// A native copy of an optional image byte[] (init / mask, #291; control, #419), taken with GetByteArrayRegion so nothing is pinned
/// while stable-diffusion.cpp runs. `view` describes it with the dimensions Kotlin sent; data NULL when absent.
struct ImageBytes {
    std::vector<uint8_t> bytes;
    kggml_diffusion_image_view view{nullptr, 0, 0, 0};

    /// False when the array is shorter than width * height * channels (dimensions that do not describe it).
    bool load(JNIEnv * env, jbyteArray array, jint width, jint height, jint channels) {
        if (array == nullptr) return true;
        if (width <= 0 || height <= 0 || channels <= 0) return false;
        const auto expected =
            static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * static_cast<uint64_t>(channels);
        const jsize n = env->GetArrayLength(array);
        if (static_cast<uint64_t>(n) != expected) return false;
        bytes.resize(static_cast<size_t>(n));
        env->GetByteArrayRegion(array, 0, n, reinterpret_cast<jbyte *>(bytes.data()));
        view = kggml_diffusion_image_view{bytes.data(), static_cast<uint32_t>(width), static_cast<uint32_t>(height),
                                          static_cast<uint32_t>(channels)};
        return true;
    }
};

/// Owns a kggml_diffusion_image and releases it with kggml_diffusion_image_free() on scope exit.
struct ImageGuard {
    kggml_diffusion_image image{};
    ImageGuard() = default;
    ImageGuard(const ImageGuard &) = delete;
    ImageGuard & operator=(const ImageGuard &) = delete;
    ImageGuard(ImageGuard &&) = delete;
    ImageGuard & operator=(ImageGuard &&) = delete;
    ~ImageGuard() { kggml_diffusion_image_free(&image); }
};

/// user_data of the kggml_diffusion_progress_callback that forwards to a Kotlin DiffusionProgressListener.
struct JavaProgressListener {
    JNIEnv * env = nullptr;
    jobject listener = nullptr;
    jmethodID method = nullptr; // void onProgress(int phase, int step, int totalSteps, float secondsPerStep, int image)
    kggml_diffusion_context * context = nullptr;
    bool failed = false;
    // void onPreview(int step, int totalSteps, int width, int height, byte[] rgb, int image)
    jmethodID preview_method = nullptr;
    jmethodID image_method = nullptr; // void onImage(int index, long seed, int width, int height, byte[] rgb)
    bool out_of_memory = false;       // an image of a batch could not be copied into the Java heap
};

void forward_progress(int32_t step, int32_t total_steps, float seconds_per_step, void * user_data) {
    auto * l = static_cast<JavaProgressListener *>(user_data);
    if (l == nullptr || l->failed) return;
    l->env->CallVoidMethod(l->listener, l->method, static_cast<jint>(kggml_diffusion_progress_phase()),
                           static_cast<jint>(step), static_cast<jint>(total_steps),
                           static_cast<jfloat>(seconds_per_step),
                           static_cast<jint>(kggml_diffusion_progress_image_index()));
    if (l->env->ExceptionCheck() != JNI_FALSE) {
        // Never leave a Java exception pending inside native code: clear it and stop at the next step boundary.
        l->env->ExceptionClear();
        l->failed = true;
        kggml_diffusion_request_abort(l->context);
    }
}

/// kggml_diffusion_preview_callback (#410): copies the frame once into a new byte[] and hands it to
/// `listener.onPreview`. A failed allocation skips the preview; a Java exception becomes an abort request.
void forward_preview(int32_t step, int32_t total_steps, const kggml_diffusion_image_view * frame, int32_t /*is_noisy*/,
                     void * user_data) {
    auto * l = static_cast<JavaProgressListener *>(user_data);
    if (l == nullptr || l->failed || l->preview_method == nullptr || frame == nullptr || frame->data == nullptr) return;
    const size_t n =
        static_cast<size_t>(frame->width) * static_cast<size_t>(frame->height) * static_cast<size_t>(frame->channels);
    if (n == 0 || n > static_cast<size_t>(INT32_MAX) || frame->channels != 3) return;
    jbyteArray array = l->env->NewByteArray(static_cast<jsize>(n));
    if (array == nullptr) {
        l->env->ExceptionClear(); // OutOfMemoryError: a preview is never worth failing the generation for
        return;
    }
    l->env->SetByteArrayRegion(array, 0, static_cast<jsize>(n), reinterpret_cast<const jbyte *>(frame->data));
    l->env->CallVoidMethod(l->listener, l->preview_method, static_cast<jint>(step), static_cast<jint>(total_steps),
                           static_cast<jint>(frame->width), static_cast<jint>(frame->height), array,
                           static_cast<jint>(kggml_diffusion_progress_image_index()));
    l->env->DeleteLocalRef(array);
    if (l->env->ExceptionCheck() != JNI_FALSE) {
        l->env->ExceptionClear();
        l->failed = true;
        kggml_diffusion_request_abort(l->context);
    }
}

/// kggml_diffusion_image_callback (#422): copies a finished image of a batch once into a new byte[] and hands it to
/// `listener.onImage`. Unlike a preview, an image that cannot be copied fails the generation (OUT_OF_MEMORY).
void forward_image(int32_t index, int64_t seed, const kggml_diffusion_image_view * image, void * user_data) {
    auto * l = static_cast<JavaProgressListener *>(user_data);
    if (l == nullptr || l->failed) return;
    const size_t n =
        static_cast<size_t>(image->width) * static_cast<size_t>(image->height) * static_cast<size_t>(image->channels);
    jbyteArray array = n <= static_cast<size_t>(INT32_MAX) ? l->env->NewByteArray(static_cast<jsize>(n)) : nullptr;
    if (array == nullptr) {
        l->env->ExceptionClear(); // OutOfMemoryError
        l->failed = true;
        l->out_of_memory = true;
        kggml_diffusion_request_abort(l->context);
        return;
    }
    l->env->SetByteArrayRegion(array, 0, static_cast<jsize>(n), reinterpret_cast<const jbyte *>(image->data));
    l->env->CallVoidMethod(l->listener, l->image_method, static_cast<jint>(index), static_cast<jlong>(seed),
                           static_cast<jint>(image->width), static_cast<jint>(image->height), array);
    l->env->DeleteLocalRef(array);
    if (l->env->ExceptionCheck() != JNI_FALSE) {
        l->env->ExceptionClear();
        l->failed = true;
        kggml_diffusion_request_abort(l->context);
    }
}

/// Resolves `onProgress(IIIFI)V`, `onPreview(IIII[BI)V` and `onImage(IJII[B)V` of `forward.listener`. Returns false
/// (with no exception pending) when it cannot.
bool resolve_listener(JNIEnv * env, JavaProgressListener & forward) {
    jclass cls = env->GetObjectClass(forward.listener);
    if (cls == nullptr) {
        env->ExceptionClear();
        return false;
    }
    forward.method = env->GetMethodID(cls, "onProgress", "(IIIFI)V");
    if (forward.method != nullptr) forward.preview_method = env->GetMethodID(cls, "onPreview", "(IIII[BI)V");
    if (forward.preview_method != nullptr) forward.image_method = env->GetMethodID(cls, "onImage", "(IJII[B)V");
    env->DeleteLocalRef(cls);
    if (forward.image_method == nullptr) {
        env->ExceptionClear(); // NoSuchMethodError
        return false;
    }
    return true;
}

/// Copies the RGB8 pixels of `image` into a new byte[] stored in `out_pixels[0]` and its dimensions into `out_dims`.
/// The native buffer itself is released by the caller's ImageGuard.
jint hand_over_image(JNIEnv * env, const kggml_diffusion_image & image, jintArray out_dims, jobjectArray out_pixels) {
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
    const std::array<jint, 3> dims = {static_cast<jint>(image.width), static_cast<jint>(image.height),
                                      static_cast<jint>(image.channels)};
    env->SetIntArrayRegion(out_dims, 0, 3, dims.data());
    return KGGML_STATUS_OK;
}

/// The C callbacks of one generation (all null without a listener).
struct Callbacks {
    kggml_diffusion_progress_callback progress = nullptr;
    kggml_diffusion_preview_callback preview = nullptr;
    kggml_diffusion_image_callback image = nullptr;
};

bool image_out_arrays_valid(JNIEnv * env, jintArray out_dims, jobjectArray out_pixels) {
    return has_length(env, out_dims, kImageDimsCount) && has_length(env, out_pixels, 1);
}

/// Runs `generate(callbacks, user_data, &image)` with the listener wired (or not) and hands the image over. Without a
/// listener there are no previews either. The images of a batch (`batch_count` > 1, #422) go to the listener instead of
/// `out_dims` / `out_pixels`; without a listener kggml_diffusion_generate() rejects the batch.
template <typename Generate>
jint generate_with_listener(JNIEnv * env, kggml_diffusion_context * context, jobject listener, jint batch_count,
                            jintArray out_dims, jobjectArray out_pixels, Generate && generate) {
    ImageGuard guard;
    kggml_status status = KGGML_STATUS_NATIVE_FAILURE;
    if (listener == nullptr) {
        status = std::forward<Generate>(generate)(Callbacks{}, nullptr, &guard.image);
    } else {
        JavaProgressListener forward{env, listener, nullptr, context};
        if (!resolve_listener(env, forward)) {
            return KGGML_STATUS_NATIVE_FAILURE;
        }
        const Callbacks callbacks{forward_progress, forward_preview, batch_count > 1 ? forward_image : nullptr};
        status = std::forward<Generate>(generate)(callbacks, &forward, &guard.image);
        if (forward.out_of_memory) {
            kggml_diffusion_clear_last_error(); // the message of the abort that stopped the generation
            return KGGML_STATUS_OUT_OF_MEMORY;
        }
    }
    if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
    const jint cached_steps = kggml_diffusion_cached_steps(context); // #423, also for a batch
    env->SetIntArrayRegion(out_dims, 3, 1, &cached_steps);
    if (batch_count > 1) return KGGML_STATUS_OK;
    return hand_over_image(env, guard.image, out_dims, out_pixels);
}

} // namespace

#define KGGML_JNI(name) Java_com_donfuldauer_kggml_diffusion_KggmlDiffusionJni_##name

extern "C" {

// ---------------------------------------------------------------------------------------------------------------
// Versions & errors
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT jstring JNICALL KGGML_JNI(nativeVersionString)(JNIEnv * env, jclass, jint which) {
    return static_cast<jstring>(jni_guard_object([&]() -> jobject {
        switch (which) {
            case kVersionModule: return to_ascii_jstring(env, kggml_diffusion_version());
            case kVersionUpstream: return to_ascii_jstring(env, kggml_diffusion_upstream_version());
            case kVersionUpstreamCommit: return to_ascii_jstring(env, kggml_diffusion_upstream_commit());
            case kVersionSystemInfo: return to_ascii_jstring(env, kggml_diffusion_system_info());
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
        jni_guard_object([&]() -> jobject { return to_ascii_jstring(env, kggml_diffusion_last_error()); }));
}

// ---------------------------------------------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------------------------------------------

/// `paths`: 8 UTF-8 byte[] (null = unused): model, diffusion_model, vae, taesd, clip_l, clip_g, t5xxl, llm.
/// `ints`: backend, gpu_device, n_threads, use_mmap, flash_attn, offload_params_to_cpu, keep_clip_on_cpu,
/// keep_vae_on_cpu, vae_decode_only, weight_type, lora_apply_mode, tae_preview_only.
JNIEXPORT jint JNICALL KGGML_JNI(nativeContextCreate)(JNIEnv * env, jclass, jobjectArray paths, jintArray ints,
                                                      jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, paths, kModelPathCount) || !has_length(env, ints, kContextParamCount) ||
            !has_length(env, out_handle, 1)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        Utf8Bytes path[kModelPathCount];
        for (jsize i = 0; i < kModelPathCount; ++i) {
            auto * element = static_cast<jbyteArray>(env->GetObjectArrayElement(paths, i));
            path[i] = Utf8Bytes(env, element);
            if (element != nullptr) env->DeleteLocalRef(element);
        }
        jint v[kContextParamCount];
        env->GetIntArrayRegion(ints, 0, kContextParamCount, v);

        kggml_diffusion_context_params p{};
        const kggml_status defaults = kggml_diffusion_context_default_params(&p);
        if (defaults != KGGML_STATUS_OK) return static_cast<jint>(defaults);
        p.model_path = path[0].c_str();
        p.diffusion_model_path = path[1].c_str();
        p.vae_path = path[2].c_str();
        p.taesd_path = path[3].c_str();
        p.clip_l_path = path[4].c_str();
        p.clip_g_path = path[5].c_str();
        p.t5xxl_path = path[6].c_str();
        p.llm_path = path[7].c_str();
        p.control_net_path = path[8].c_str();
        p.backend = v[0];
        p.gpu_device = v[1];
        p.n_threads = v[2];
        p.use_mmap = v[3];
        p.flash_attn = v[4];
        p.offload_params_to_cpu = v[5];
        p.keep_clip_on_cpu = v[6];
        p.keep_vae_on_cpu = v[7];
        p.vae_decode_only = v[8];
        p.weight_type = v[9];
        p.lora_apply_mode = v[10];
        p.tae_preview_only = v[11];
        p.keep_control_net_on_cpu = v[12];

        kggml_diffusion_context * context = nullptr;
        const kggml_status status = kggml_diffusion_context_create(&p, &context);
        const jlong handle = status == KGGML_STATUS_OK ? to_handle(context) : 0;
        env->SetLongArrayRegion(out_handle, 0, 1, &handle);
        return static_cast<jint>(status);
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeContextFree)(JNIEnv *, jclass, jlong handle) {
    kggml_diffusion_context_free(from_handle(handle));
}

/// `out`: backend, uses_gpu, n_threads, supports_image_generation, default_sample_method, spatial_multiple,
/// vae_encoder, cache_modes.
JNIEXPORT jint JNICALL KGGML_JNI(nativeContextInfo)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, kContextInfoCount)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_diffusion_context_info info{};
        const kggml_status status = kggml_diffusion_context_get_info(from_handle(handle), &info);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        const jint values[kContextInfoCount] = {info.backend,
                                                info.uses_gpu,
                                                info.n_threads,
                                                info.supports_image_generation,
                                                info.default_sample_method,
                                                info.spatial_multiple,
                                                info.vae_encoder,
                                                info.cache_modes};
        env->SetIntArrayRegion(out, 0, kContextInfoCount, values);
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Abort (lock-free, any thread)
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT void JNICALL KGGML_JNI(nativeRequestAbort)(JNIEnv *, jclass, jlong handle) {
    kggml_diffusion_request_abort(from_handle(handle));
}

JNIEXPORT void JNICALL KGGML_JNI(nativeClearAbort)(JNIEnv *, jclass, jlong handle) {
    kggml_diffusion_clear_abort(from_handle(handle));
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeAbortRequested)(JNIEnv *, jclass, jlong handle) {
    return kggml_diffusion_abort_requested(from_handle(handle));
}

// ---------------------------------------------------------------------------------------------------------------
// Tokenizer vocabularies (#450)
// ---------------------------------------------------------------------------------------------------------------

/// `address` is the `const kggml_diffusion_vocab_data *` a tokenizer add-on's JNI library returned (its static data).
JNIEXPORT jint JNICALL KGGML_JNI(nativeRegisterVocab)(JNIEnv *, jclass, jlong address) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast,performance-no-int-to-ptr): the address crosses JNI as a jlong
    const auto * data = reinterpret_cast<const kggml_diffusion_vocab_data *>(static_cast<std::uintptr_t>(address));
    return kggml_diffusion_register_vocab(data);
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeVocabRegistered)(JNIEnv *, jclass, jint kind) {
    return kggml_diffusion_vocab_registered(kind);
}

// ---------------------------------------------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------------------------------------------

/// txt2img, or image-to-image with `init_pixels` (+ inpainting with `mask_pixels`, #291). `ints`: width, height,
/// sample_steps, sample_method, scheduler, clip_skip, vae_tiling, init width / height / channels, mask width / height /
/// channels, preview_mode, preview_interval, preview_noisy, batch_count, ... (kGenerateIntCount). `floats`: cfg_scale,
/// distilled_guidance, strength, ... (kGenerateFloatCount). The init / mask bytes are copied (GetByteArrayRegion) before the call. `lora_paths` (UTF-8 byte[] each) and
/// `lora_weights` are the request's LoRAs (#411), both null or of the same length. `listener` (a
/// DiffusionProgressListener, may be null) receives every progress point and every requested live preview (#410) on
/// this thread, and each image of a batch (batch_count > 1, #422) as it is decoded. On OK, `out_dims` = width, height,
/// channels, cached_steps (#423) and `out_pixels[0]` = a new byte[] with the RGB8 pixels (a batch only sets cached_steps).
JNIEXPORT jint JNICALL KGGML_JNI(nativeGenerate)(JNIEnv * env, jclass, jlong handle, jbyteArray prompt_utf8,
                                                 jbyteArray negative_utf8, jintArray ints, jfloatArray floats,
                                                 jlong seed, jbyteArray init_pixels, jbyteArray mask_pixels,
                                                 jbyteArray control_pixels, jobjectArray lora_paths,
                                                 jfloatArray lora_weights, jobject listener, jintArray out_dims,
                                                 jobjectArray out_pixels) {
    return jni_guard([&]() -> jint {
        if (prompt_utf8 == nullptr || !has_length(env, ints, kGenerateIntCount) ||
            !has_length(env, floats, kGenerateFloatCount) || !image_out_arrays_valid(env, out_dims, out_pixels)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const jsize lora_count = lora_paths != nullptr ? env->GetArrayLength(lora_paths) : 0;
        if ((lora_paths == nullptr) != (lora_weights == nullptr) ||
            (lora_weights != nullptr && env->GetArrayLength(lora_weights) != lora_count)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const Utf8Bytes prompt(env, prompt_utf8);
        const Utf8Bytes negative(env, negative_utf8);
        jint v[kGenerateIntCount];
        env->GetIntArrayRegion(ints, 0, kGenerateIntCount, v);
        jfloat f[kGenerateFloatCount];
        env->GetFloatArrayRegion(floats, 0, kGenerateFloatCount, f);

        kggml_diffusion_generate_params p{};
        const kggml_status defaults = kggml_diffusion_generate_default_params(&p);
        if (defaults != KGGML_STATUS_OK) return static_cast<jint>(defaults);
        p.prompt = prompt.c_str();
        p.negative_prompt = negative.c_str();
        p.width = v[0];
        p.height = v[1];
        p.sample_steps = v[2];
        p.sample_method = v[3];
        p.scheduler = v[4];
        p.clip_skip = v[5];
        p.vae_tiling = v[6];
        p.cfg_scale = f[0];
        p.distilled_guidance = f[1];
        p.strength = f[2];
        p.seed = static_cast<int64_t>(seed);
        ImageBytes init;
        ImageBytes mask;
        ImageBytes control;
        if (!init.load(env, init_pixels, v[7], v[8], v[9]) || !mask.load(env, mask_pixels, v[10], v[11], v[12]) ||
            !control.load(env, control_pixels, v[17], v[18], v[19])) {
            return KGGML_STATUS_INVALID_ARGUMENT; // the dimensions do not describe the arrays
        }
        p.init_image = init.view;
        p.mask_image = mask.view;
        p.control_image = control.view;
        p.control_strength = f[3];
        std::vector<Utf8Bytes> lora_path_bytes(static_cast<size_t>(lora_count));
        std::vector<jfloat> lora_weight_values(static_cast<size_t>(lora_count));
        std::vector<kggml_diffusion_lora> loras(static_cast<size_t>(lora_count));
        if (lora_count > 0) {
            env->GetFloatArrayRegion(lora_weights, 0, lora_count, lora_weight_values.data());
        }
        for (jsize i = 0; i < lora_count; ++i) {
            auto * element = static_cast<jbyteArray>(env->GetObjectArrayElement(lora_paths, i));
            lora_path_bytes[static_cast<size_t>(i)] = Utf8Bytes(env, element);
            if (element != nullptr) env->DeleteLocalRef(element);
            loras[static_cast<size_t>(i)] = kggml_diffusion_lora{lora_path_bytes[static_cast<size_t>(i)].c_str(),
                                                                 lora_weight_values[static_cast<size_t>(i)]};
        }
        p.loras = loras.empty() ? nullptr : loras.data();
        p.lora_count = static_cast<uint32_t>(lora_count);
        p.preview_mode = v[13];
        p.preview_interval = v[14];
        p.preview_noisy = v[15];
        p.batch_count = v[16];
        p.cache.mode = v[20]; // #423
        p.cache.relative_threshold = v[21];
        p.cache.reset_error_on_compute = v[22];
        p.cache.spectrum_degree = v[23];
        p.cache.spectrum_window = v[24];
        p.cache.spectrum_warmup_steps = v[25];
        p.cache.threshold = f[4];
        p.cache.start_fraction = f[5];
        p.cache.end_fraction = f[6];
        p.cache.error_decay = f[7];
        p.cache.spectrum_blend = f[8];
        p.cache.spectrum_regularization = f[9];
        p.cache.spectrum_window_growth = f[10];

        kggml_diffusion_context * context = from_handle(handle);
        return generate_with_listener(env, context, listener, p.batch_count, out_dims, out_pixels,
                                      [&](const Callbacks & callbacks, void * user_data, kggml_diffusion_image * out) {
                                          p.preview_cb = callbacks.preview;
                                          p.image_cb = callbacks.image;
                                          return kggml_diffusion_generate(context, &p, callbacks.progress, nullptr,
                                                                          user_data, out);
                                      });
    });
}

/// kggml_diffusion_canny_edges() of a width x height x channels image into `out` (#419). The pixels are copied in and out:
/// a photo takes too long to keep a critical region over it.
JNIEXPORT jint JNICALL KGGML_JNI(nativeCannyEdges)(JNIEnv * env, jclass, jbyteArray pixels, jint width, jint height,
                                                   jint channels, jfloatArray floats, jboolean inverse,
                                                   jbyteArray out) {
    return jni_guard([&]() -> jint {
        ImageBytes image;
        if (pixels == nullptr || !has_length(env, floats, kCannyFloatCount) ||
            !image.load(env, pixels, width, height, channels) || out == nullptr ||
            env->GetArrayLength(out) != static_cast<jsize>(image.bytes.size())) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        jfloat f[kCannyFloatCount];
        env->GetFloatArrayRegion(floats, 0, kCannyFloatCount, f);
        const kggml_status status = kggml_diffusion_canny_edges(
            &image.view, f[0], f[1], f[2], f[3], inverse == JNI_TRUE ? 1 : 0, image.bytes.data(), image.bytes.size());
        if (status == KGGML_STATUS_OK) {
            env->SetByteArrayRegion(out, 0, static_cast<jsize>(image.bytes.size()),
                                    reinterpret_cast<const jbyte *>(image.bytes.data()));
        }
        return static_cast<jint>(status);
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Test hooks (KGGML_DIFFUSION_TEST_HOOKS builds only; release libraries report "unavailable")
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT jboolean JNICALL KGGML_JNI(nativeTestHooksAvailable)(JNIEnv *, jclass) {
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

/// Live kggml_diffusion contexts in this process, or -1 when unavailable.
JNIEXPORT jlong JNICALL KGGML_JNI(nativeTestLiveObjects)(JNIEnv *, jclass) {
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
    return static_cast<jlong>(kggml_diffusion_test_live_objects());
#else
    return -1;
#endif
}

/// Creates a model-less stub context (abort flag + simulated generation only) into `out_handle[0]`.
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestContextCreateStub)(JNIEnv * env, jclass, jlongArray out_handle) {
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_handle, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_diffusion_context * context = nullptr;
        const kggml_status status = kggml_diffusion_test_context_create_stub(&context);
        const jlong handle = status == KGGML_STATUS_OK ? to_handle(context) : 0;
        env->SetLongArrayRegion(out_handle, 0, 1, &handle);
        return static_cast<jint>(status);
    });
#else
    (void) env;
    (void) out_handle;
    return KGGML_STATUS_BACKEND_UNAVAILABLE;
#endif
}

/// kggml_diffusion_test_context_create_image_model(): a context whose nativeGenerate() runs stable-diffusion.cpp's real
/// generate_image() on a fake model (#422), into `out_handle[0]`.
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestContextCreateImageModel)(JNIEnv * env, jclass, jlongArray out_handle) {
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_handle, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_diffusion_context * context = nullptr;
        const kggml_status status = kggml_diffusion_test_context_create_image_model(&context);
        const jlong handle = status == KGGML_STATUS_OK ? to_handle(context) : 0;
        env->SetLongArrayRegion(out_handle, 0, 1, &handle);
        return static_cast<jint>(status);
    });
#else
    (void) env;
    (void) out_handle;
    return KGGML_STATUS_BACKEND_UNAVAILABLE;
#endif
}

/// kggml_diffusion_test_write_control_net(): writes a tiny ControlNet file (#419).
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestWriteControlNet)(JNIEnv * env, jclass, jbyteArray path_utf8, jint variant) {
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
    return jni_guard([&]() -> jint {
        const Utf8Bytes path(env, path_utf8);
        return static_cast<jint>(kggml_diffusion_test_write_control_net(path.c_str(), variant));
    });
#else
    (void) env;
    (void) path_utf8;
    (void) variant;
    return KGGML_STATUS_BACKEND_UNAVAILABLE;
#endif
}

/// kggml_diffusion_test_load_control_net(): loads a ControlNet into an image-model context (#419).
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestLoadControlNet)(JNIEnv * env, jclass, jlong handle, jbyteArray path_utf8,
                                                           jint model) {
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
    return jni_guard([&]() -> jint {
        const Utf8Bytes path(env, path_utf8);
        return static_cast<jint>(kggml_diffusion_test_load_control_net(from_handle(handle), path.c_str(), model));
    });
#else
    (void) env;
    (void) handle;
    (void) path_utf8;
    (void) model;
    return KGGML_STATUS_BACKEND_UNAVAILABLE;
#endif
}

/// kggml_diffusion_test_set_vae_encoder(): makes a stub context accept (1) or reject (0) init images.
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestSetVaeEncoder)(JNIEnv *, jclass, jlong handle, jint vae_encoder) {
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
    return jni_guard([&]() -> jint {
        return static_cast<jint>(kggml_diffusion_test_set_vae_encoder(from_handle(handle), vae_encoder));
    });
#else
    (void) handle;
    (void) vae_encoder;
    return KGGML_STATUS_BACKEND_UNAVAILABLE;
#endif
}

/// kggml_diffusion_test_simulate_generate_params(): the real generation machinery (progress and live-preview dispatch,
/// latched abort, image hand-over) with the sampler replaced by `encode_tiles` VAE encode tiles, `steps` simulated steps
/// (with the requested previews, #410) and `decode_tiles` VAE decode tiles, and a deterministic width x height gradient.
/// `preview`: preview_mode, preview_interval, preview_noisy (null = no previews). `batch_count` images (#422), the blue
/// channel of image i raised by i.
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestSimulateGenerate)(JNIEnv * env, jclass, jlong handle, jint encode_tiles,
                                                             jint steps, jint decode_tiles, jint width, jint height,
                                                             jint batch_count, jintArray preview, jobject listener,
                                                             jintArray out_dims, jobjectArray out_pixels) {
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
    return jni_guard([&]() -> jint {
        if (!image_out_arrays_valid(env, out_dims, out_pixels)) return KGGML_STATUS_INVALID_ARGUMENT;
        if (preview != nullptr && !has_length(env, preview, 3)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_diffusion_generate_params p{};
        const kggml_status defaults = kggml_diffusion_generate_default_params(&p);
        if (defaults != KGGML_STATUS_OK) return static_cast<jint>(defaults);
        p.sample_steps = steps;
        p.width = width;
        p.height = height;
        p.batch_count = batch_count;
        if (preview != nullptr) {
            std::array<jint, 3> v{};
            env->GetIntArrayRegion(preview, 0, 3, v.data());
            p.preview_mode = v[0];
            p.preview_interval = v[1];
            p.preview_noisy = v[2];
        }
        kggml_diffusion_context * context = from_handle(handle);
        return generate_with_listener(env, context, listener, p.batch_count, out_dims, out_pixels,
                                      [&](const Callbacks & callbacks, void * user_data, kggml_diffusion_image * out) {
                                          p.preview_cb = callbacks.preview;
                                          p.image_cb = callbacks.image;
                                          return kggml_diffusion_test_simulate_generate_params(
                                              context, &p, encode_tiles, decode_tiles, callbacks.progress, nullptr,
                                              user_data, out);
                                      });
    });
#else
    (void) env;
    (void) handle;
    (void) encode_tiles;
    (void) decode_tiles;
    (void) steps;
    (void) width;
    (void) height;
    (void) batch_count;
    (void) preview;
    (void) listener;
    (void) out_dims;
    (void) out_pixels;
    return KGGML_STATUS_BACKEND_UNAVAILABLE;
#endif
}

} // extern "C"
