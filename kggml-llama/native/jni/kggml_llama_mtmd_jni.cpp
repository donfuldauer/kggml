// kggml_llama_mtmd_jni.cpp - JNI bridge between com.donfuldauer.kggml.llama.multimodal.KggmlLlamaMtmdJni (Android +
// JVM Desktop) and the kggml_llama_mtmd C ABI of the multimodal add-on (#450).
//
// Rules (AGENTS.md §2.4), as in kggml_llama_jni.cpp:
//  * Every JNI entry point is extern "C" and runs its body behind jni_guard(), so no C++ exception ever crosses
//    into the JVM. Failures are reported as kggml_status codes (details: nativeLastError, the add-on's own last error).
//  * Media (image bytes, audio PCM or encoded audio, video frames) is copied into native memory
//    (Get{Byte,Float,Short}ArrayRegion) before libmtmd converts / decodes it, never pinned: a JNI critical region
//    blocks the GC of the whole process on ART, so it is never held across an image decode, an audio resample or an
//    encode (#218, #297). scripts/ci/check-jni-critical.sh enforces it.
//  * Text (prompts, paths) crosses as raw UTF-8 byte[] rather than jstring.
//  * Models and contexts are the engine's (kggml_llama_jni) jlong handles; projectors and chunks are this library's.
//    Kotlin serializes every call on one engine.
//  * This library links kggml_llama_mtmd, and through it kggml_llama and the runtime's shared ggml, dynamically.

#include <jni.h>

#include "kggml_llama_mtmd.h"
#include "kggml_llama_mtmd_tts.h"

#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_mtmd_testing.h"
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

// Array layouts; mirrored by KggmlLlamaMtmdJni.*_COUNT in Kotlin.
constexpr jsize kMtmdParamCount = 6;  // backend, n_threads, flash_attn, image_min_tokens, image_max_tokens, warmup
constexpr jsize kMtmdCapsCount = 3;   // vision, audio, audio_sample_rate
constexpr jsize kMediaMetaStride = 6; // per media item: kind, width, height, sample_rate, channels, fps (float bits)
constexpr jsize kChunksInfoCount = 3; // n_tokens, n_pos, n_media
constexpr jsize kTtsParamCount = 5;   // backend, gpu_layers, n_threads, flash_attn, use_mmap
constexpr jsize kTtsInfoCount = 3;    // sample_rate, n_voices, speaker_reference
constexpr jsize kTtsNextCount = 2;    // status, done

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

    /// An embedded NUL would silently cut the C string short.
    [[nodiscard]] bool has_nul() const { return value.find('\0') != std::string::npos; }

    [[nodiscard]] const char * c_str() const { return present ? value.c_str() : nullptr; }
};

/// Deletes a JNI local reference at scope exit (a loop over many media items must not pile them up).
class LocalRef {
public:
    LocalRef(JNIEnv * env, jobject ref) noexcept : env_(env), ref_(ref) {}
    ~LocalRef() {
        if (ref_ != nullptr) env_->DeleteLocalRef(ref_);
    }
    LocalRef(const LocalRef &) = delete;
    LocalRef & operator=(const LocalRef &) = delete;
    LocalRef(LocalRef &&) = delete;
    LocalRef & operator=(LocalRef &&) = delete;
    [[nodiscard]] jobject get() const noexcept { return ref_; }

private:
    JNIEnv * env_;
    jobject ref_;
};

/// Native copy of a video's frames (byte[][]) and the kggml_llama_video that points at them.
struct VideoFrames {
    std::vector<uint8_t> pixels; // every frame, one after the other
    std::vector<const uint8_t *> frames;
    kggml_llama_video desc{};

    /// False when a frame is null or the frames differ in size.
    bool copy(JNIEnv * env, jobjectArray source, jint fps_bits) {
        const jsize n = env->GetArrayLength(source);
        size_t size = 0;
        for (jsize i = 0; i < n; ++i) {
            const LocalRef frame(env, env->GetObjectArrayElement(source, i));
            if (frame.get() == nullptr) return false;
            auto * const bytes = static_cast<jbyteArray>(frame.get());
            const jsize len = env->GetArrayLength(bytes);
            if (i == 0) {
                size = static_cast<size_t>(len);
                pixels.resize(size * static_cast<size_t>(n));
            } else if (static_cast<size_t>(len) != size) {
                return false;
            }
            uint8_t * const to = pixels.data() + static_cast<size_t>(i) * size;
            if (len > 0) env->GetByteArrayRegion(bytes, 0, len, reinterpret_cast<jbyte *>(to));
            frames.push_back(to);
        }
        desc.frames = frames.data();
        desc.frame_size = size;
        desc.n_frames = static_cast<int32_t>(n);
        static_assert(sizeof desc.fps == sizeof fps_bits, "Float.toRawBits()");
        std::memcpy(&desc.fps, &fps_bits, sizeof desc.fps);
        return true;
    }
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
 * Tokenizes a multimodal prompt. `media` is an Object[] whose elements are byte[] (images, encoded audio), float[]
 * (F32 PCM), short[] (S16 PCM) or byte[][] (video frames of one size), and `meta` holds (kind, width, height,
 * sample_rate, channels, fps as float bits) per item, kind a KGGML_LLAMA_MEDIA_* value. Each array is copied into
 * native memory once (no temporary files, no JNI critical region: #218) and only lives for the duration of
 * kggml_llama_mtmd_tokenize_media(), which converts / decodes and preprocesses it into the chunks. An element whose
 * array type does not match its kind is INVALID_ARGUMENT.
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeMtmdTokenize)(JNIEnv * env, jclass, jlong mtmd, jbyteArray prompt_utf8,
                                                     jobjectArray media, jintArray meta, jint add_special,
                                                     jint parse_special, jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (prompt_utf8 == nullptr || media == nullptr || meta == nullptr || !has_length(env, out_handle, 1)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const jsize n = env->GetArrayLength(media);
        if (env->GetArrayLength(meta) != n * kMediaMetaStride) return KGGML_STATUS_INVALID_ARGUMENT;
        const Utf8Bytes prompt(env, prompt_utf8);
        if (prompt.has_nul()) {
            kggml_llama_mtmd_clear_last_error();
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        std::vector<jint> m(static_cast<size_t>(n) * kMediaMetaStride);
        if (n > 0) env->GetIntArrayRegion(meta, 0, n * kMediaMetaStride, m.data());
        if (env->EnsureLocalCapacity(8) != JNI_OK) return KGGML_STATUS_OUT_OF_MEMORY;

        const LocalRef byte_class(env, env->FindClass("[B"));
        const LocalRef float_class(env, env->FindClass("[F"));
        const LocalRef short_class(env, env->FindClass("[S"));
        const LocalRef frames_class(env, env->FindClass("[[B"));
        // A binding bug, not a user error: Kotlin builds the array from the media kind. No stale message
        // of an earlier call is left behind.
        const auto wrong_array_type = []() -> jint {
            kggml_llama_mtmd_clear_last_error();
            return KGGML_STATUS_INVALID_ARGUMENT;
        };
        if (byte_class.get() == nullptr || float_class.get() == nullptr || short_class.get() == nullptr ||
            frames_class.get() == nullptr) {
            env->ExceptionClear();
            return KGGML_STATUS_NATIVE_FAILURE;
        }

        // Copied, not pinned: decoding, resampling and preprocessing can take far longer than a JNI critical region
        // may last (#218). The copies only live for this call (the chunks hold preprocessed data). Each copy is typed
        // (float / int16_t vectors), so the PCM handed to the C ABI is aligned for its sample type.
        std::vector<std::vector<uint8_t>> bytes(static_cast<size_t>(n));
        std::vector<std::vector<float>> floats(static_cast<size_t>(n));
        std::vector<std::vector<int16_t>> shorts(static_cast<size_t>(n));
        std::vector<VideoFrames> videos(static_cast<size_t>(n));
        std::vector<kggml_llama_media> descs(static_cast<size_t>(n));
        for (jsize i = 0; i < n; ++i) {
            const auto k = static_cast<size_t>(i);
            const jint * item = &m[k * kMediaMetaStride];
            kggml_llama_media & d = descs[k];
            d.kind = item[0];
            d.width = item[1] < 0 ? 0u : static_cast<uint32_t>(item[1]);
            d.height = item[2] < 0 ? 0u : static_cast<uint32_t>(item[2]);
            d.sample_rate = item[3];
            d.channels = item[4];
            d.data = nullptr;
            d.size = 0;
            const LocalRef element(env, env->GetObjectArrayElement(media, i));
            if (element.get() == nullptr) continue; // NULL data: reported by kggml_llama_mtmd_tokenize_media
            if (d.kind == KGGML_LLAMA_MEDIA_VIDEO_RGB) {
                if (env->IsInstanceOf(element.get(), static_cast<jclass>(frames_class.get())) != JNI_TRUE ||
                    !videos[k].copy(env, static_cast<jobjectArray>(element.get()), item[5])) {
                    return wrong_array_type();
                }
                d.data = &videos[k].desc;
                d.size = sizeof videos[k].desc;
                continue;
            }
            auto * const array = static_cast<jarray>(element.get());
            const jsize len = env->GetArrayLength(array);
            switch (d.kind) {
                case KGGML_LLAMA_MEDIA_AUDIO_PCM_F32:
                    if (env->IsInstanceOf(element.get(), static_cast<jclass>(float_class.get())) != JNI_TRUE) {
                        return wrong_array_type();
                    }
                    floats[k].resize(static_cast<size_t>(len));
                    if (len > 0) env->GetFloatArrayRegion(static_cast<jfloatArray>(array), 0, len, floats[k].data());
                    d.data = floats[k].data();
                    d.size = floats[k].size() * sizeof(float);
                    break;
                case KGGML_LLAMA_MEDIA_AUDIO_PCM_S16:
                    if (env->IsInstanceOf(element.get(), static_cast<jclass>(short_class.get())) != JNI_TRUE) {
                        return wrong_array_type();
                    }
                    shorts[k].resize(static_cast<size_t>(len));
                    if (len > 0) env->GetShortArrayRegion(static_cast<jshortArray>(array), 0, len, shorts[k].data());
                    d.data = shorts[k].data();
                    d.size = shorts[k].size() * sizeof(int16_t);
                    break;
                default: // images, encoded audio, unknown kinds (rejected by the C ABI with the item's index)
                    if (env->IsInstanceOf(element.get(), static_cast<jclass>(byte_class.get())) != JNI_TRUE) {
                        return wrong_array_type();
                    }
                    bytes[k].resize(static_cast<size_t>(len));
                    if (len > 0) {
                        env->GetByteArrayRegion(static_cast<jbyteArray>(array), 0, len,
                                                reinterpret_cast<jbyte *>(bytes[k].data()));
                    }
                    d.data = bytes[k].data();
                    d.size = bytes[k].size();
                    break;
            }
            if (d.size == 0) d.data = nullptr;
        }
        kggml_llama_mtmd_chunks * chunks = nullptr;
        const kggml_status s =
            kggml_llama_mtmd_tokenize_media(from_handle<kggml_llama_mtmd>(mtmd), prompt.c_str(), descs.data(),
                                            static_cast<int32_t>(n), add_special, parse_special, &chunks);
        set_long(env, out_handle, s == KGGML_STATUS_OK ? to_handle(chunks) : 0);
        return s;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeMtmdChunksFree)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_mtmd_chunks_free(from_handle<kggml_llama_mtmd_chunks>(handle));
}

/// `out`: n_tokens, n_pos, n_media.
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
// Speech synthesis (#414)
// ---------------------------------------------------------------------------------------------------------------

/// `ints`: backend, gpu_layers, n_threads, flash_attn, use_mmap.
JNIEXPORT jint JNICALL KGGML_JNI(nativeTtsLoad)(JNIEnv * env, jclass, jbyteArray model_utf8, jbyteArray mmproj_utf8,
                                                jintArray ints, jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (model_utf8 == nullptr || mmproj_utf8 == nullptr || !has_length(env, ints, kTtsParamCount) ||
            !has_length(env, out_handle, 1)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const Utf8Bytes model(env, model_utf8);
        const Utf8Bytes mmproj(env, mmproj_utf8);
        jint v[kTtsParamCount] = {};
        env->GetIntArrayRegion(ints, 0, kTtsParamCount, v);
        kggml_llama_mtmd_tts_params params{};
        if (const auto s = kggml_llama_mtmd_tts_default_params(&params); s != KGGML_STATUS_OK) return s;
        params.backend = v[0];
        params.gpu_layers = v[1];
        params.n_threads = v[2];
        params.flash_attn = v[3];
        params.use_mmap = v[4];
        kggml_llama_mtmd_tts * tts = nullptr;
        const kggml_status s = kggml_llama_mtmd_tts_load(model.c_str(), mmproj.c_str(), &params, &tts);
        set_long(env, out_handle, s == KGGML_STATUS_OK ? to_handle(tts) : 0);
        return s;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeTtsFree)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_mtmd_tts_free(from_handle<kggml_llama_mtmd_tts>(handle));
}

/// `out`: sample_rate, n_voices, speaker_reference.
JNIEXPORT jint JNICALL KGGML_JNI(nativeTtsInfo)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, kTtsInfoCount)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_llama_mtmd_tts_info info{};
        const kggml_status s = kggml_llama_mtmd_tts_get_info(from_handle<const kggml_llama_mtmd_tts>(handle), &info);
        if (s != KGGML_STATUS_OK) return s;
        const jint values[kTtsInfoCount] = {info.sample_rate, info.n_voices, info.speaker_reference};
        env->SetIntArrayRegion(out, 0, kTtsInfoCount, values);
        return KGGML_STATUS_OK;
    });
}

/// UTF-8 name of a predefined voice, or null when out of range.
JNIEXPORT jbyteArray JNICALL KGGML_JNI(nativeTtsVoiceName)(JNIEnv * env, jclass, jlong handle, jint index) {
    return static_cast<jbyteArray>(jni_guard_object([&]() -> jobject {
        const char * name = kggml_llama_mtmd_tts_voice_name(from_handle<const kggml_llama_mtmd_tts>(handle), index);
        if (name == nullptr) return nullptr;
        const auto n = static_cast<jsize>(std::char_traits<char>::length(name));
        jbyteArray out = env->NewByteArray(n);
        if (out != nullptr && n > 0) env->SetByteArrayRegion(out, 0, n, reinterpret_cast<const jbyte *>(name));
        return out;
    }));
}

/// `voice_utf8`, `speaker` (mono F32, copied: #218) and `language_utf8` may be null.
JNIEXPORT jint JNICALL KGGML_JNI(nativeTtsBegin)(JNIEnv * env, jclass, jlong handle, jbyteArray text_utf8,
                                                 jbyteArray voice_utf8, jfloatArray speaker, jint speaker_rate,
                                                 jbyteArray language_utf8, jint seed) {
    return jni_guard([&]() -> jint {
        const Utf8Bytes text(env, text_utf8);
        const Utf8Bytes voice(env, voice_utf8);
        const Utf8Bytes language(env, language_utf8);
        kggml_llama_mtmd_tts_options options{};
        options.voice = voice.c_str();
        options.language = language.c_str();
        options.seed = static_cast<uint32_t>(seed);
        std::vector<float> clip;
        kggml_llama_media media{};
        if (speaker != nullptr) {
            const jsize n = env->GetArrayLength(speaker);
            clip.resize(static_cast<size_t>(n));
            if (n > 0) env->GetFloatArrayRegion(speaker, 0, n, clip.data());
            media.kind = KGGML_LLAMA_MEDIA_AUDIO_PCM_F32;
            media.data = clip.data();
            media.size = clip.size() * sizeof(float);
            media.sample_rate = speaker_rate;
            media.channels = 1;
            options.speaker = &media;
        }
        return kggml_llama_mtmd_tts_begin(from_handle<kggml_llama_mtmd_tts>(handle), text.c_str(), text.value.size(),
                                          &options);
    });
}

/// The new samples, or null when there are none; `out`: status, done. A Java heap that cannot hold them is
/// OUT_OF_MEMORY (the pending OutOfMemoryError is cleared).
JNIEXPORT jfloatArray JNICALL KGGML_JNI(nativeTtsNext)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    jfloatArray result = nullptr;
    jint values[kTtsNextCount] = {KGGML_STATUS_INVALID_ARGUMENT, 1};
    if (!has_length(env, out, kTtsNextCount)) return nullptr;
    values[0] = jni_guard([&]() -> jint {
        const float * samples = nullptr;
        size_t n = 0;
        int32_t done = 1;
        const kggml_status s =
            kggml_llama_mtmd_tts_next(from_handle<kggml_llama_mtmd_tts>(handle), &samples, &n, &done);
        if (s != KGGML_STATUS_OK) return s;
        if (n > 0) {
            result = env->NewFloatArray(static_cast<jsize>(n));
            if (result == nullptr) {
                env->ExceptionClear();
                return KGGML_STATUS_OUT_OF_MEMORY;
            }
            env->SetFloatArrayRegion(result, 0, static_cast<jsize>(n), samples);
        }
        values[1] = done;
        return KGGML_STATUS_OK;
    });
    env->SetIntArrayRegion(out, 0, kTtsNextCount, values);
    return result;
}

JNIEXPORT void JNICALL KGGML_JNI(nativeTtsRequestAbort)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_mtmd_tts_request_abort(from_handle<kggml_llama_mtmd_tts>(handle));
}

JNIEXPORT void JNICALL KGGML_JNI(nativeTtsClearAbort)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_mtmd_tts_clear_abort(from_handle<kggml_llama_mtmd_tts>(handle));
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
