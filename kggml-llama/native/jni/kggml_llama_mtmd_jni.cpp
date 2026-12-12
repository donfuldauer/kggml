// kggml_llama_mtmd_jni.cpp - JNI bridge between com.donfuldauer.kggml.llama.multimodal.KggmlLlamaMtmdJni (Android +
// JVM Desktop) and the kggml_llama_mtmd C ABI of the multimodal add-on (#450).
//
// Rules (AGENTS.md §2.4), as in kggml_llama_jni.cpp:
//  * Every JNI entry point is extern "C" and runs its body behind jni_guard(), so no C++ exception ever crosses
//    into the JVM. Failures are reported as kggml_status codes (details: nativeLastError, the add-on's own last error).
//  * Image bytes are copied into native memory (GetByteArrayRegion) before libmtmd decodes them, never pinned: a JNI
//    critical region blocks the GC of the whole process on ART, so it is never held across an image decode /
//    preprocess or an encode (#218). scripts/ci/check-jni-critical.sh enforces it.
//  * Text (prompts, paths) crosses as raw UTF-8 byte[] rather than jstring.
//  * Models and contexts are the engine's (kggml_llama_jni) jlong handles; projectors and chunks are this library's.
//    Kotlin serializes every call on one engine.
//  * This library links kggml_llama_mtmd, and through it kggml_llama and the runtime's shared ggml, dynamically.

#include <jni.h>

#include "kggml_llama_mtmd.h"

#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_mtmd_testing.h"
#endif

#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

// Array layouts; mirrored by KggmlLlamaMtmdJni.*_COUNT in Kotlin.
constexpr jsize kMtmdParamCount = 6;  // backend, n_threads, flash_attn, image_min_tokens, image_max_tokens, warmup
constexpr jsize kMtmdCapsCount = 3;   // vision, audio, audio_sample_rate
constexpr jsize kImageMetaStride = 3; // per image: format, width, height
constexpr jsize kChunksInfoCount = 3; // n_tokens, n_pos, n_images

/// Runs `body` (returning jint status) behind the FFI exception firewall.
template <typename Fn>
jint jni_guard(Fn && body) noexcept {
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

template <typename T>
T * from_handle(jlong handle) {
    return reinterpret_cast<T *>(static_cast<intptr_t>(handle));
}

jlong to_handle(const void * p) {
    return static_cast<jlong>(reinterpret_cast<intptr_t>(p));
}

/// Copies a Java byte[] holding UTF-8 into a NUL-terminated std::string; `present` is false for null.
struct Utf8Bytes {
    std::string value;
    bool present = false;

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

void set_int(JNIEnv * env, jintArray out, jint value) {
    env->SetIntArrayRegion(out, 0, 1, &value);
}

void set_long(JNIEnv * env, jlongArray out, jlong value) {
    env->SetLongArrayRegion(out, 0, 1, &value);
}

} // namespace

#define KGGML_JNI(name) Java_com_donfuldauer_kggml_llama_multimodal_KggmlLlamaMtmdJni_##name

extern "C" {

// ---------------------------------------------------------------------------------------------------------------
// Versions & errors
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT jstring JNICALL KGGML_JNI(nativeVersion)(JNIEnv * env, jclass) {
    return static_cast<jstring>(
        jni_guard_object([&]() -> jobject { return to_ascii_jstring(env, kggml_llama_mtmd_version()); }));
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeCheckEngine)(JNIEnv *, jclass) {
    return jni_guard([&]() -> jint { return kggml_llama_mtmd_check_engine(); });
}

JNIEXPORT jstring JNICALL KGGML_JNI(nativeLastError)(JNIEnv * env, jclass) {
    return static_cast<jstring>(
        jni_guard_object([&]() -> jobject { return to_ascii_jstring(env, kggml_llama_mtmd_last_error()); }));
}

// ---------------------------------------------------------------------------------------------------------------
// Multimodal (libmtmd)
// ---------------------------------------------------------------------------------------------------------------

/// `ints`: backend, n_threads, flash_attn, image_min_tokens, image_max_tokens, warmup.
JNIEXPORT jint JNICALL KGGML_JNI(nativeMtmdInit)(JNIEnv * env, jclass, jlong model, jbyteArray path_utf8,
                                                 jintArray ints, jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (path_utf8 == nullptr || !has_length(env, ints, kMtmdParamCount) || !has_length(env, out_handle, 1)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const Utf8Bytes path(env, path_utf8);
        jint v[kMtmdParamCount] = {};
        env->GetIntArrayRegion(ints, 0, kMtmdParamCount, v);
        kggml_llama_mtmd_params params{};
        if (const auto s = kggml_llama_mtmd_default_params(&params); s != KGGML_STATUS_OK) return s;
        params.backend = v[0];
        params.n_threads = v[1];
        params.flash_attn = v[2];
        params.image_min_tokens = v[3];
        params.image_max_tokens = v[4];
        params.warmup = v[5];
        kggml_llama_mtmd * mtmd = nullptr;
        const kggml_status s =
            kggml_llama_mtmd_init(from_handle<kggml_llama_model>(model), path.c_str(), &params, &mtmd);
        set_long(env, out_handle, s == KGGML_STATUS_OK ? to_handle(mtmd) : 0);
        return s;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeMtmdFree)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_mtmd_free(from_handle<kggml_llama_mtmd>(handle));
}

/// `out`: vision, audio, audio_sample_rate.
JNIEXPORT jint JNICALL KGGML_JNI(nativeMtmdCaps)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, kMtmdCapsCount)) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t v[kMtmdCapsCount] = {0, 0, -1};
        const kggml_status s = kggml_llama_mtmd_get_caps(from_handle<kggml_llama_mtmd>(handle), &v[0], &v[1], &v[2]);
        if (s != KGGML_STATUS_OK) return s;
        const jint values[kMtmdCapsCount] = {v[0], v[1], v[2]};
        env->SetIntArrayRegion(out, 0, kMtmdCapsCount, values);
        return KGGML_STATUS_OK;
    });
}

JNIEXPORT jstring JNICALL KGGML_JNI(nativeMtmdDefaultMarker)(JNIEnv * env, jclass) {
    return static_cast<jstring>(
        jni_guard_object([&]() -> jobject { return to_ascii_jstring(env, kggml_llama_mtmd_default_marker()); }));
}

/**
 * Tokenizes a multimodal prompt. `images` is a byte[][] and `meta` holds (format, width, height) per image. The
 * image bytes are copied into native memory (no temporary files, no JNI critical region: #218) and only live for
 * the duration of kggml_llama_mtmd_tokenize(), which decodes and preprocesses them into the chunks.
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeMtmdTokenize)(JNIEnv * env, jclass, jlong mtmd, jbyteArray prompt_utf8,
                                                     jobjectArray images, jintArray meta, jint add_special,
                                                     jint parse_special, jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (prompt_utf8 == nullptr || images == nullptr || meta == nullptr || !has_length(env, out_handle, 1)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const jsize n = env->GetArrayLength(images);
        if (env->GetArrayLength(meta) != n * kImageMetaStride) return KGGML_STATUS_INVALID_ARGUMENT;
        const Utf8Bytes prompt(env, prompt_utf8);
        std::vector<jint> m(static_cast<size_t>(n) * kImageMetaStride);
        if (n > 0) env->GetIntArrayRegion(meta, 0, n * kImageMetaStride, m.data());
        if (env->EnsureLocalCapacity(n + 4) != JNI_OK) return KGGML_STATUS_OUT_OF_MEMORY;

        std::vector<jbyteArray> arrays(static_cast<size_t>(n), nullptr);
        std::vector<kggml_llama_image> descs(static_cast<size_t>(n));
        for (jsize i = 0; i < n; ++i) {
            const auto k = static_cast<size_t>(i);
            arrays[k] = static_cast<jbyteArray>(env->GetObjectArrayElement(images, i));
            const jint w = m[k * kImageMetaStride + 1];
            const jint h = m[k * kImageMetaStride + 2];
            descs[k].format = m[k * kImageMetaStride];
            descs[k].width = w < 0 ? 0u : static_cast<uint32_t>(w);
            descs[k].height = h < 0 ? 0u : static_cast<uint32_t>(h);
            descs[k].size = arrays[k] != nullptr ? static_cast<size_t>(env->GetArrayLength(arrays[k])) : 0;
            descs[k].data = nullptr;
        }

        // Copied, not pinned: decoding and preprocessing an image can take far longer than a JNI critical region
        // may last (#218). The copies only live for this call (the chunks hold preprocessed data).
        std::vector<std::vector<uint8_t>> bytes(static_cast<size_t>(n));
        for (size_t k = 0; k < arrays.size(); ++k) {
            if (arrays[k] == nullptr || descs[k].size == 0) continue; // reported by kggml_llama_mtmd_tokenize
            bytes[k].resize(descs[k].size);
            env->GetByteArrayRegion(arrays[k], 0, static_cast<jsize>(descs[k].size),
                                    reinterpret_cast<jbyte *>(bytes[k].data()));
            descs[k].data = bytes[k].data();
        }
        for (jbyteArray a : arrays) {
            if (a != nullptr) env->DeleteLocalRef(a);
        }
        kggml_llama_mtmd_chunks * chunks = nullptr;
        const kggml_status s =
            kggml_llama_mtmd_tokenize(from_handle<kggml_llama_mtmd>(mtmd), prompt.c_str(), descs.data(),
                                      static_cast<int32_t>(n), add_special, parse_special, &chunks);
        set_long(env, out_handle, s == KGGML_STATUS_OK ? to_handle(chunks) : 0);
        return s;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeMtmdChunksFree)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_mtmd_chunks_free(from_handle<kggml_llama_mtmd_chunks>(handle));
}

/// `out`: n_tokens, n_pos, n_images.
JNIEXPORT jint JNICALL KGGML_JNI(nativeMtmdChunksInfo)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, kChunksInfoCount)) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t v[kChunksInfoCount] = {};
        const kggml_status s =
            kggml_llama_mtmd_chunks_info(from_handle<const kggml_llama_mtmd_chunks>(handle), &v[0], &v[1], &v[2]);
        if (s != KGGML_STATUS_OK) return s;
        const jint values[kChunksInfoCount] = {v[0], v[1], v[2]};
        env->SetIntArrayRegion(out, 0, kChunksInfoCount, values);
        return KGGML_STATUS_OK;
    });
}

/// Encodes and evaluates tokenized chunks; `out[0]` receives the next position (also on failure).
JNIEXPORT jint JNICALL KGGML_JNI(nativeMtmdEvalChunks)(JNIEnv * env, jclass, jlong mtmd, jlong context, jlong chunks,
                                                       jint n_past, jint seq_id, jint logits_last, jintArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t next = n_past;
        const kggml_status s = kggml_llama_mtmd_eval_chunks(
            from_handle<kggml_llama_mtmd>(mtmd), from_handle<kggml_llama_context>(context),
            from_handle<const kggml_llama_mtmd_chunks>(chunks), n_past, seq_id, logits_last, &next);
        set_int(env, out, next);
        return s;
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Test hooks (test builds only; absent hooks report "unavailable")
// ---------------------------------------------------------------------------------------------------------------

/// Live projectors / chunks of the add-on in this process, or -1 when the library was built without test hooks.
JNIEXPORT jlong JNICALL KGGML_JNI(nativeTestLiveObjects)(JNIEnv *, jclass) {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    return static_cast<jlong>(kggml_llama_mtmd_test_live_objects());
#else
    return -1;
#endif
}

} // extern "C"
