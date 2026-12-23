// kggml_transcribe_jni.cpp - JNI bridge between com.donfuldauer.kggml.transcribe.KggmlTranscribeJni (Android + JVM
// Desktop) and the kggml_transcribe C ABI, plus the runtime's PCM converter (kggml_pcm.h) the engine resamples with
// (#402).
//
// Rules (AGENTS.md §2.4):
//  * Every JNI entry point is extern "C" and runs its body behind jni_guard(), so no C++ exception ever crosses
//    into the JVM. Failures are reported as kggml_status codes, which Kotlin maps onto the typed
//    InferenceException hierarchy of :kggml-core-api.
//  * Paths and language codes cross as raw UTF-8 byte[] rather than jstring, so supplementary characters are never
//    mangled by JNI's modified UTF-8; transcripts and model strings come back as byte[] for the same reason.
//  * Audio for inference (kggml_transcribe_run / _stream_feed) is copied into a native buffer with
//    GetFloatArrayRegion first: a critical region (kggml::jni::PinnedArray) must never be held across inference (#218,
//    scripts/ci/check-jni-critical.sh). PCM to resample is copied slice by slice (kggml/jni_pcm_slices.hpp):
//    a recording can take seconds to convert. PinnedArray is used only for the resampler's bounded tail.
//  * Contexts and resamplers cross as opaque jlong handles; Kotlin serializes every call on one context except
//    nativeRequestAbort / nativeAbortRequested, which are lock-free.
//  * This library links kggml_transcribe (and through it the runtime's shared ggml and PCM converter) dynamically.

#include <jni.h>

#include "kggml/jni_pcm_slices.hpp"
#include "kggml/jni_pinned_array.hpp"
#include "kggml_pcm.h"
#include "kggml_transcribe.h"

#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
#    include "kggml_transcribe_testing.h"
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

using kggml::jni::PinnedArray; // RAII GetPrimitiveArrayCritical pin (kggml/jni_pinned_array.hpp)

// Version selectors for nativeVersionString(); mirrored by KggmlTranscribeJni.VERSION_* in Kotlin.
constexpr jint kVersionModule = 0;
constexpr jint kVersionUpstream = 1;
constexpr jint kVersionUpstreamCommit = 2;
constexpr jint kVersionFamilies = 3;

// Array layouts; mirrored by KggmlTranscribeJni.*_COUNT in Kotlin.
constexpr jsize kParamCount = 3;      // backend, n_threads, use_mmap
constexpr jsize kModelIntCount = 3;   // language_count, detects_language, supports_streaming
constexpr jsize kModelTextCount = 3;  // family, variant, backend_name
constexpr jsize kResultIntCount = 2;  // truncated, segment_count
constexpr jsize kResultTextCount = 2; // text, detected_language
constexpr jsize kStreamTextCount = 2; // committed, tentative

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

kggml_transcribe_context * from_handle(jlong handle) {
    return reinterpret_cast<kggml_transcribe_context *>(static_cast<intptr_t>(handle));
}

kggml_pcm_resampler * resampler_from_handle(jlong handle) {
    return reinterpret_cast<kggml_pcm_resampler *>(static_cast<intptr_t>(handle));
}

jlong to_handle(const void * p) {
    return static_cast<jlong>(reinterpret_cast<intptr_t>(p));
}

/// Feeds `frames` interleaved frames of `in` to `resampler`, slice by slice (kggml/jni_pcm_slices.hpp).
kggml_status resample(JNIEnv * env, kggml_pcm_resampler * resampler, jfloatArray in, jint frames, jint channels,
                      jfloatArray out, size_t & produced) {
    return kggml::jni::resample_in_slices<jfloat>(
        env, in, frames, channels, out,
        [&](size_t n, size_t * bound) { return kggml_pcm_resampler_max_output(resampler, n, bound); },
        [&](const void * src, size_t n, float * dst, size_t capacity, size_t * written) {
            return kggml_pcm_resampler_process(resampler, src, n, dst, capacity, written);
        },
        produced);
}

bool has_length(JNIEnv * env, jarray array, jsize n) {
    return array != nullptr && env->GetArrayLength(array) >= n;
}

/// Copies a Java byte[] holding UTF-8 into a std::string.
std::string utf8_bytes(JNIEnv * env, jbyteArray bytes) {
    std::string value;
    const jsize n = env->GetArrayLength(bytes);
    value.resize(static_cast<size_t>(n));
    if (n > 0) env->GetByteArrayRegion(bytes, 0, n, reinterpret_cast<jbyte *>(value.data()));
    return value;
}

/// An optional UTF-8 argument (a language code): `present` is false for a null array. An embedded NUL would cut the C
/// string short, so it makes the argument invalid.
struct OptionalUtf8 {
    std::string value;
    bool present = false;
    bool valid = true;

    OptionalUtf8(JNIEnv * env, jbyteArray bytes) {
        if (bytes == nullptr) return;
        value = utf8_bytes(env, bytes);
        present = true;
        valid = value.find('\0') == std::string::npos;
    }

    [[nodiscard]] const char * c_str() const { return present ? value.c_str() : nullptr; }
};

/// Stores `size` bytes of `text` (UTF-8, not necessarily NUL-terminated) as a new byte[] in `out[index]`.
jint store_bytes(JNIEnv * env, jobjectArray out, jsize index, const char * text, size_t size) {
    if (size > static_cast<size_t>(INT32_MAX)) return KGGML_STATUS_OUT_OF_MEMORY;
    jbyteArray array = env->NewByteArray(static_cast<jsize>(size));
    if (array == nullptr) {
        env->ExceptionClear(); // OutOfMemoryError
        return KGGML_STATUS_OUT_OF_MEMORY;
    }
    if (size > 0) env->SetByteArrayRegion(array, 0, static_cast<jsize>(size), reinterpret_cast<const jbyte *>(text));
    env->SetObjectArrayElement(out, index, array);
    env->DeleteLocalRef(array);
    return KGGML_STATUS_OK;
}

/// store_bytes() for a NUL-terminated string (NULL stores an empty array).
jint store_string(JNIEnv * env, jobjectArray out, jsize index, const char * text) {
    return store_bytes(env, out, index, text != nullptr ? text : "", text != nullptr ? std::strlen(text) : 0);
}

/// A native copy of `samples[offset, offset + count)`, taken with GetFloatArrayRegion so nothing is pinned while
/// transcribe.cpp runs. False when the range is outside the array.
bool copy_samples(JNIEnv * env, jfloatArray samples, jint offset, jint count, std::vector<float> & out) {
    if (samples == nullptr || offset < 0 || count < 0) return false;
    if (static_cast<int64_t>(offset) + count > static_cast<int64_t>(env->GetArrayLength(samples))) return false;
    out.resize(static_cast<size_t>(count));
    if (count > 0) env->GetFloatArrayRegion(samples, offset, count, out.data());
    return true;
}

/// Writes `produced` (clamped to INT32_MAX) into `out_frames[0]`.
void store_frames(JNIEnv * env, jintArray out_frames, size_t produced) {
    const jint value = produced > static_cast<size_t>(INT32_MAX) ? INT32_MAX : static_cast<jint>(produced);
    env->SetIntArrayRegion(out_frames, 0, 1, &value);
}

} // namespace

#define KGGML_JNI(name) Java_com_donfuldauer_kggml_transcribe_KggmlTranscribeJni_##name

extern "C" {

// ---------------------------------------------------------------------------------------------------------------
// Versions & errors
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT jstring JNICALL KGGML_JNI(nativeVersionString)(JNIEnv * env, jclass, jint which) {
    return static_cast<jstring>(jni_guard_object([&]() -> jobject {
        switch (which) {
            case kVersionModule: return to_ascii_jstring(env, kggml_transcribe_version());
            case kVersionUpstream: return to_ascii_jstring(env, kggml_transcribe_upstream_version());
            case kVersionUpstreamCommit: return to_ascii_jstring(env, kggml_transcribe_upstream_commit());
            case kVersionFamilies: return to_ascii_jstring(env, kggml_transcribe_families());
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
        jni_guard_object([&]() -> jobject { return to_ascii_jstring(env, kggml_transcribe_last_error()); }));
}

/// The calling thread's runtime last error (the PCM converter reports through it).
JNIEXPORT jstring JNICALL KGGML_JNI(nativeRuntimeLastError)(JNIEnv * env, jclass) {
    return static_cast<jstring>(
        jni_guard_object([&]() -> jobject { return to_ascii_jstring(env, kggml_runtime_last_error()); }));
}

// ---------------------------------------------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------------------------------------------

/// `path_utf8`: the model path (INVALID_ARGUMENT when it holds a NUL). `ints`: backend, n_threads, use_mmap.
JNIEXPORT jint JNICALL KGGML_JNI(nativeInit)(JNIEnv * env, jclass, jbyteArray path_utf8, jintArray ints,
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

        kggml_transcribe_context_params p{};
        const kggml_status defaults = kggml_transcribe_context_default_params(&p);
        if (defaults != KGGML_STATUS_OK) return static_cast<jint>(defaults);
        p.backend = v[0];
        p.n_threads = v[1];
        p.use_mmap = v[2];

        kggml_transcribe_context * context = nullptr;
        const kggml_status status = kggml_transcribe_init_from_file(path.c_str(), &p, &context);
        const jlong handle = status == KGGML_STATUS_OK ? to_handle(context) : 0;
        env->SetLongArrayRegion(out_handle, 0, 1, &handle);
        return static_cast<jint>(status);
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeFree)(JNIEnv *, jclass, jlong handle) {
    kggml_transcribe_free(from_handle(handle));
}

/// `out_ints`: language_count, detects_language, supports_streaming. `out_text`: family, variant, backend_name (UTF-8).
JNIEXPORT jint JNICALL KGGML_JNI(nativeModelInfo)(JNIEnv * env, jclass, jlong handle, jintArray out_ints,
                                                  jobjectArray out_text) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_ints, kModelIntCount) || !has_length(env, out_text, kModelTextCount)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const kggml_transcribe_context * context = from_handle(handle);
        std::array<int32_t, kModelIntCount> ints{};
        std::array<const char *, kModelTextCount> text{};
        kggml_status status = kggml_transcribe_language_count(context, &ints[0]);
        if (status == KGGML_STATUS_OK) status = kggml_transcribe_detects_language(context, &ints[1]);
        if (status == KGGML_STATUS_OK) status = kggml_transcribe_supports_streaming(context, &ints[2]);
        if (status == KGGML_STATUS_OK) status = kggml_transcribe_model_family(context, &text[0]);
        if (status == KGGML_STATUS_OK) status = kggml_transcribe_model_variant(context, &text[1]);
        if (status == KGGML_STATUS_OK) status = kggml_transcribe_backend_name(context, &text[2]);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        const std::array<jint, kModelIntCount> values = {ints[0], ints[1], ints[2]};
        env->SetIntArrayRegion(out_ints, 0, kModelIntCount, values.data());
        for (jsize i = 0; i < kModelTextCount; ++i) {
            const jint stored = store_string(env, out_text, i, text[static_cast<size_t>(i)]);
            if (stored != KGGML_STATUS_OK) return stored;
        }
        return KGGML_STATUS_OK;
    });
}

/// Language `index` of the model as UTF-8 in `out_text[0]`.
JNIEXPORT jint JNICALL KGGML_JNI(nativeLanguage)(JNIEnv * env, jclass, jlong handle, jint index,
                                                 jobjectArray out_text) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_text, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const char * language = nullptr;
        const kggml_status status = kggml_transcribe_language(from_handle(handle), index, &language);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        return store_string(env, out_text, 0, language);
    });
}

// ---------------------------------------------------------------------------------------------------------------
// One-shot transcription
// ---------------------------------------------------------------------------------------------------------------

/// Transcribes `samples[0, count)` (16 kHz mono, copied before the call). `language_utf8` may be null.
JNIEXPORT jint JNICALL KGGML_JNI(nativeRun)(JNIEnv * env, jclass, jlong handle, jfloatArray samples, jint count,
                                            jbyteArray language_utf8) {
    return jni_guard([&]() -> jint {
        std::vector<float> pcm;
        if (!copy_samples(env, samples, 0, count, pcm)) return KGGML_STATUS_INVALID_ARGUMENT;
        const OptionalUtf8 language(env, language_utf8);
        if (!language.valid) return KGGML_STATUS_INVALID_ARGUMENT;
        return static_cast<jint>(kggml_transcribe_run(from_handle(handle), pcm.data(), pcm.size(), language.c_str()));
    });
}

/// The last run's result: `out_ints` = truncated, segment_count; `out_text` = text, detected_language (UTF-8).
JNIEXPORT jint JNICALL KGGML_JNI(nativeResult)(JNIEnv * env, jclass, jlong handle, jintArray out_ints,
                                               jobjectArray out_text) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_ints, kResultIntCount) || !has_length(env, out_text, kResultTextCount)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const kggml_transcribe_context * context = from_handle(handle);
        int32_t truncated = 0;
        int32_t segments = 0;
        const char * text = nullptr;
        const char * language = nullptr;
        kggml_status status = kggml_transcribe_truncated(context, &truncated);
        if (status == KGGML_STATUS_OK) status = kggml_transcribe_segment_count(context, &segments);
        if (status == KGGML_STATUS_OK) status = kggml_transcribe_text(context, &text);
        if (status == KGGML_STATUS_OK) status = kggml_transcribe_detected_language(context, &language);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        const std::array<jint, kResultIntCount> values = {truncated, segments};
        env->SetIntArrayRegion(out_ints, 0, kResultIntCount, values.data());
        jint stored = store_string(env, out_text, 0, text);
        if (stored == KGGML_STATUS_OK) stored = store_string(env, out_text, 1, language);
        return stored;
    });
}

/// Segment `index` of the last run: `out_span` = start_ms, end_ms; `out_text[0]` = its text (UTF-8).
JNIEXPORT jint JNICALL KGGML_JNI(nativeSegment)(JNIEnv * env, jclass, jlong handle, jint index, jlongArray out_span,
                                                jobjectArray out_text) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_span, 2) || !has_length(env, out_text, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const char * text = nullptr;
        int64_t start = 0;
        int64_t end = 0;
        const kggml_status status = kggml_transcribe_segment(from_handle(handle), index, &text, &start, &end);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        const std::array<jlong, 2> span = {start, end};
        env->SetLongArrayRegion(out_span, 0, 2, span.data());
        return store_string(env, out_text, 0, text);
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------------------------------------------

/// `chunk_ms`: one of the model's stream chunk sizes, or -1 for its default.
JNIEXPORT jint JNICALL KGGML_JNI(nativeStreamBegin)(JNIEnv * env, jclass, jlong handle, jbyteArray language_utf8,
                                                    jint min_decode_interval_ms, jint chunk_ms) {
    return jni_guard([&]() -> jint {
        const OptionalUtf8 language(env, language_utf8);
        if (!language.valid) return KGGML_STATUS_INVALID_ARGUMENT;
        return static_cast<jint>(
            kggml_transcribe_stream_begin(from_handle(handle), language.c_str(), min_decode_interval_ms, chunk_ms));
    });
}

/// `out_count[0]` = the number of stream chunk sizes the model offers.
JNIEXPORT jint JNICALL KGGML_JNI(nativeStreamChunkCount)(JNIEnv * env, jclass, jlong handle, jintArray out_count) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_count, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t count = 0;
        const kggml_status status = kggml_transcribe_stream_chunk_count(from_handle(handle), &count);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        const jint value = count;
        env->SetIntArrayRegion(out_count, 0, 1, &value);
        return KGGML_STATUS_OK;
    });
}

/// `out_ms[0]` = stream chunk size `index` in milliseconds (index 0: the model's default).
JNIEXPORT jint JNICALL KGGML_JNI(nativeStreamChunkMs)(JNIEnv * env, jclass, jlong handle, jint index,
                                                      jintArray out_ms) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_ms, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t chunk_ms = 0;
        const kggml_status status = kggml_transcribe_stream_chunk_ms(from_handle(handle), index, &chunk_ms);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        const jint value = chunk_ms;
        env->SetIntArrayRegion(out_ms, 0, 1, &value);
        return KGGML_STATUS_OK;
    });
}

/// Feeds `samples[offset, offset + count)` (copied before the call). `out_changed[0]` = 1 when the text changed.
JNIEXPORT jint JNICALL KGGML_JNI(nativeStreamFeed)(JNIEnv * env, jclass, jlong handle, jfloatArray samples, jint offset,
                                                   jint count, jintArray out_changed) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_changed, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        std::vector<float> pcm;
        if (!copy_samples(env, samples, offset, count, pcm)) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t changed = 0;
        const kggml_status status = kggml_transcribe_stream_feed(from_handle(handle), pcm.data(), pcm.size(), &changed);
        const jint value = changed;
        env->SetIntArrayRegion(out_changed, 0, 1, &value);
        return static_cast<jint>(status);
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeStreamFinalize)(JNIEnv *, jclass, jlong handle) {
    return jni_guard(
        [&]() -> jint { return static_cast<jint>(kggml_transcribe_stream_finalize(from_handle(handle))); });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeStreamReset)(JNIEnv *, jclass, jlong handle) {
    return jni_guard([&]() -> jint { return static_cast<jint>(kggml_transcribe_stream_reset(from_handle(handle))); });
}

/// `out_active[0]` = 1 while a stream is active.
JNIEXPORT jint JNICALL KGGML_JNI(nativeStreamActive)(JNIEnv * env, jclass, jlong handle, jintArray out_active) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_active, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t active = 0;
        const kggml_status status = kggml_transcribe_stream_active(from_handle(handle), &active);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        const jint value = active;
        env->SetIntArrayRegion(out_active, 0, 1, &value);
        return KGGML_STATUS_OK;
    });
}

/// `out_text` = committed, tentative (UTF-8 bytes).
JNIEXPORT jint JNICALL KGGML_JNI(nativeStreamText)(JNIEnv * env, jclass, jlong handle, jobjectArray out_text) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_text, kStreamTextCount)) return KGGML_STATUS_INVALID_ARGUMENT;
        const char * committed = nullptr;
        const char * tentative = nullptr;
        size_t committed_bytes = 0;
        size_t tentative_bytes = 0;
        const kggml_status status = kggml_transcribe_stream_text(from_handle(handle), &committed, &committed_bytes,
                                                                 &tentative, &tentative_bytes);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        jint stored = store_bytes(env, out_text, 0, committed, committed_bytes);
        if (stored == KGGML_STATUS_OK) stored = store_bytes(env, out_text, 1, tentative, tentative_bytes);
        return stored;
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Abort (lock-free, any thread)
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT void JNICALL KGGML_JNI(nativeRequestAbort)(JNIEnv *, jclass, jlong handle) {
    kggml_transcribe_request_abort(from_handle(handle));
}

JNIEXPORT void JNICALL KGGML_JNI(nativeClearAbort)(JNIEnv *, jclass, jlong handle) {
    kggml_transcribe_clear_abort(from_handle(handle));
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeAbortRequested)(JNIEnv *, jclass, jlong handle) {
    return kggml_transcribe_abort_requested(from_handle(handle));
}

// ---------------------------------------------------------------------------------------------------------------
// PCM conversion to 16 kHz mono (the runtime's kggml_pcm.h; F32 input, sinc quality)
// ---------------------------------------------------------------------------------------------------------------

/// Exact 16 kHz output length of `frames` input frames at `sample_rate`, or -1 on invalid input.
JNIEXPORT jlong JNICALL KGGML_JNI(nativePcmResampledLength)(JNIEnv *, jclass, jlong frames, jint sample_rate) {
    try {
        if (frames < 0) return -1;
        size_t out = 0;
        if (kggml_pcm_resampled_length(static_cast<size_t>(frames), sample_rate, KGGML_TRANSCRIBE_SAMPLE_RATE, &out) !=
            KGGML_STATUS_OK) {
            return -1;
        }
        return out > static_cast<size_t>(INT64_MAX) ? -1 : static_cast<jlong>(out);
    } catch (...) {
        return -1;
    }
}

/// One-shot conversion of `frames` interleaved F32 frames (`channels`, `sample_rate`) of `in` into `out` (16 kHz mono).
/// `out_frames[0]` = frames written (or the required size on BUFFER_TOO_SMALL). The arrays are copied in slices.
JNIEXPORT jint JNICALL KGGML_JNI(nativePcmConvert)(JNIEnv * env, jclass, jfloatArray in, jint frames, jint channels,
                                                   jint sample_rate, jfloatArray out, jintArray out_frames) {
    return jni_guard([&]() -> jint {
        if (in == nullptr || out == nullptr || !has_length(env, out_frames, 1) || frames < 0 || channels <= 0) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        if (static_cast<int64_t>(env->GetArrayLength(in)) < static_cast<int64_t>(frames) * channels) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        size_t produced = 0;
        kggml_pcm_resampler * created = nullptr;
        kggml_status status = kggml_pcm_resampler_create(sample_rate, KGGML_TRANSCRIBE_SAMPLE_RATE, channels,
                                                         KGGML_PCM_F32, KGGML_RESAMPLE_SINC, &created);
        const std::unique_ptr<kggml_pcm_resampler, decltype(&kggml_pcm_resampler_free)> resampler(
            created, &kggml_pcm_resampler_free);
        if (status == KGGML_STATUS_OK) {
            // Rejects an `out` smaller than the whole output, tail included (for a new resampler that is the bound).
            status = resample(env, resampler.get(), in, frames, channels, out, produced);
        }
        if (status == KGGML_STATUS_OK) {
            size_t tail = 0;
            status = kggml::jni::flush_resampler(
                env, out, produced,
                [&](size_t n, size_t * bound) { return kggml_pcm_resampler_max_output(resampler.get(), n, bound); },
                [&](float * dst, size_t capacity, size_t * written) {
                    return kggml_pcm_resampler_flush(resampler.get(), dst, capacity, written);
                },
                tail);
            produced += tail;
        }
        store_frames(env, out_frames, produced);
        return static_cast<jint>(status);
    });
}

/// A streaming converter from interleaved F32 (`channels`, `sample_rate`) to 16 kHz mono into `out_handle[0]`.
JNIEXPORT jint JNICALL KGGML_JNI(nativeResamplerCreate)(JNIEnv * env, jclass, jint sample_rate, jint channels,
                                                        jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_handle, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_pcm_resampler * resampler = nullptr;
        const kggml_status status = kggml_pcm_resampler_create(sample_rate, KGGML_TRANSCRIBE_SAMPLE_RATE, channels,
                                                               KGGML_PCM_F32, KGGML_RESAMPLE_SINC, &resampler);
        const jlong handle = status == KGGML_STATUS_OK ? to_handle(resampler) : 0;
        env->SetLongArrayRegion(out_handle, 0, 1, &handle);
        return static_cast<jint>(status);
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeResamplerFree)(JNIEnv *, jclass, jlong handle) {
    kggml_pcm_resampler_free(resampler_from_handle(handle));
}

/// Upper bound of the frames the next process() of `frames` input frames (or flush(), with 0) emits; -1 on error.
JNIEXPORT jlong JNICALL KGGML_JNI(nativeResamplerMaxOutput)(JNIEnv *, jclass, jlong handle, jlong frames) {
    try {
        if (frames < 0) return -1;
        size_t out = 0;
        if (kggml_pcm_resampler_max_output(resampler_from_handle(handle), static_cast<size_t>(frames), &out) !=
            KGGML_STATUS_OK) {
            return -1;
        }
        return out > static_cast<size_t>(INT64_MAX) ? -1 : static_cast<jlong>(out);
    } catch (...) {
        return -1;
    }
}

/// Feeds `frames` interleaved frames of `in` and writes the determined output into `out`; `out_frames[0]` = written.
JNIEXPORT jint JNICALL KGGML_JNI(nativeResamplerProcess)(JNIEnv * env, jclass, jlong handle, jfloatArray in,
                                                         jint frames, jint channels, jfloatArray out,
                                                         jintArray out_frames) {
    return jni_guard([&]() -> jint {
        if (in == nullptr || out == nullptr || !has_length(env, out_frames, 1) || frames < 0 || channels <= 0) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        if (static_cast<int64_t>(env->GetArrayLength(in)) < static_cast<int64_t>(frames) * channels) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        size_t produced = 0;
        const kggml_status status = resample(env, resampler_from_handle(handle), in, frames, channels, out, produced);
        store_frames(env, out_frames, produced);
        return static_cast<jint>(status);
    });
}

/// Emits the resampler's tail into `out`; `out_frames[0]` = frames written.
JNIEXPORT jint JNICALL KGGML_JNI(nativeResamplerFlush)(JNIEnv * env, jclass, jlong handle, jfloatArray out,
                                                       jintArray out_frames) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || !has_length(env, out_frames, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const jsize capacity = env->GetArrayLength(out);
        size_t produced = 0;
        kggml_status status = KGGML_STATUS_NATIVE_FAILURE;
        {
            PinnedArray dst(env, out, 0);
            if (dst.get() == nullptr && capacity > 0) return KGGML_STATUS_OUT_OF_MEMORY;
            status = kggml_pcm_resampler_flush(resampler_from_handle(handle), static_cast<float *>(dst.get()),
                                               static_cast<size_t>(capacity), &produced);
        }
        store_frames(env, out_frames, produced);
        return static_cast<jint>(status);
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Test hooks (KGGML_TRANSCRIBE_TEST_HOOKS builds only; release libraries report "unavailable")
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT jboolean JNICALL KGGML_JNI(nativeTestHooksAvailable)(JNIEnv *, jclass) {
#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

/// Live kggml_transcribe_context objects in this process, or -1 when unavailable.
JNIEXPORT jlong JNICALL KGGML_JNI(nativeTestLiveContexts)(JNIEnv *, jclass) {
#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
    return static_cast<jlong>(kggml_transcribe_test_live_contexts());
#else
    return -1;
#endif
}

/// kggml_transcribe_test_abort_after_polls(): the context requests its own abort at its `polls`-th next abort poll.
JNIEXPORT void JNICALL KGGML_JNI(nativeTestAbortAfterPolls)(JNIEnv *, jclass, jlong handle, jlong polls) {
#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
    kggml_transcribe_test_abort_after_polls(from_handle(handle), polls);
#else
    (void) handle;
    (void) polls;
#endif
}

} // extern "C"
