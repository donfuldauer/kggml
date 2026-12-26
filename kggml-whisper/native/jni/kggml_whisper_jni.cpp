// kggml_whisper_jni.cpp - JNI bridge between com.donfuldauer.kggml.whisper.KggmlWhisperJni (Android + JVM
// Desktop) and the kggml_whisper C ABI.
//
// Rules (AGENTS.md §2.4):
//  * Every JNI entry point is extern "C" and runs its body behind jni_guard(), so no C++ exception ever
//    crosses into the JVM. Failures are reported as kggml_status codes, which Kotlin maps onto the typed
//    InferenceException hierarchy of :kggml-core-api.
//  * PCM to transcribe is copied once into native memory (GetFloatArrayRegion) before whisper.cpp runs, never
//    pinned: a JNI critical region blocks the GC of the whole process on ART, so it is never held across an
//    inference (#218). PCM to resample / downmix is copied slice by slice (kggml/jni_pcm_slices.hpp), since a recording
//    can take seconds to convert. PinnedArray (GetPrimitiveArrayCritical, released on every path by RAII) is used
//    only for short, bounded work: the resampler's tail. No other JNI function is called on the same thread while an
//    array is pinned (a review rule). scripts/ci/check-jni-critical.sh rejects a PinnedArray in scope at a direct
//    inference or one-shot conversion call.
//  * Streaming transcriptions and transcribeEvents call back into Kotlin (WhisperSegmentListener.onNewSegments,
//    WhisperTranscriptionListener.onNewSegments / onProgress, #409) on the calling
//    thread; pending Java exceptions raised by the listener are cleared and turned into an error status that
//    stops decoding.
//  * Contexts, streaming states and resamplers cross as opaque jlong handles; Kotlin serializes every call on one context except
//    nativeRequestAbort / nativeAbortRequested, which are lock-free.
//  * This library links kggml_whisper (and through it the runtime's shared ggml) dynamically.

#include <jni.h>

#include <kggml/jni_pcm_slices.hpp>
#include <kggml/jni_pinned_array.hpp>

#include "kggml_whisper.h"

#if defined(KGGML_WHISPER_TEST_HOOKS)
#    include "kggml_whisper_testing.h"
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <algorithm>
#include <array>
#include <utility>
#include <vector>

namespace {

// Version selectors for nativeVersionString(); mirrored by KggmlWhisperJni.VERSION_* in Kotlin.
constexpr jint kVersionModule = 0;
constexpr jint kVersionUpstream = 1;
constexpr jint kVersionUpstreamCommit = 2;
constexpr jint kVersionSystemInfo = 3;

// Layout of the `ints` argument of nativeTranscribe(); mirrored by KggmlWhisperJni.TRANSCRIBE_* in Kotlin.
// n_threads, translate, no_context, single_segment, no_timestamps, max_tokens, decoding, best_of, beam_size,
// suppress_blank, suppress_nst, token_timestamps, max_len, split_on_word, audio_ctx, then the VAD's (#302)
// min_speech_ms, min_silence_ms, max_speech_s, speech_pad_ms, overlap_ms
constexpr jsize kTranscribeIntCount = 20;
// Layout of the `floats` argument: temperature, temperature_inc, no_speech_thold, entropy_thold, logprob_thold,
// thold_pt, thold_ptsum, vad threshold.
constexpr jsize kTranscribeFloatCount = 8;
// Slots of the `out` argument of nativeGetSegmentTokenData(): ids (int[]), flags (int[]), times (long[], t0, t1,
// dtw_t0, dtw_t1 per token), probs (float[], p, plog per token), texts (byte[][]).
constexpr jsize kTokenDataSlots = 5;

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

/// NewStringUTF expects *modified* UTF-8; diagnostics may carry arbitrary bytes, so anything outside
/// printable 7-bit ASCII (plus tab/newline) is replaced with '?'.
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

template <typename Fn>
jobject jni_guard_object(Fn && body) noexcept {
    try {
        return std::forward<Fn>(body)();
    } catch (...) {
        return nullptr;
    }
}

kggml_whisper_context * from_handle(jlong handle) {
    return reinterpret_cast<kggml_whisper_context *>(static_cast<intptr_t>(handle));
}

using kggml::jni::PinnedArray; // RAII GetPrimitiveArrayCritical pin (kggml/jni_pinned_array.hpp)

/// Copies a Java byte[] of UTF-8 (Kotlin `String.encodeToByteArray()`) into a NUL-terminated std::string; `present`
/// is false for null. Not GetStringUTFChars: its modified UTF-8 turns supplementary characters (emoji) into surrogate
/// pairs, which no file system or tokenizer reads as the text (#387).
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

kggml_whisper_state * state_from_handle(jlong handle) {
    return reinterpret_cast<kggml_whisper_state *>(static_cast<intptr_t>(handle));
}

kggml_whisper_vad * vad_from_handle(jlong handle) {
    return reinterpret_cast<kggml_whisper_vad *>(static_cast<intptr_t>(handle));
}

kggml_whisper_resampler * resampler_from_handle(jlong handle) {
    return reinterpret_cast<kggml_whisper_resampler *>(static_cast<intptr_t>(handle));
}

jlong to_handle(const void * p) {
    return static_cast<jlong>(reinterpret_cast<intptr_t>(p));
}

/// Reads the transcribe flags + strings shared by nativeTranscribe and nativeTranscribeWithState.
struct TranscribeArgs {
    Utf8Bytes language;
    Utf8Bytes prompt;
    kggml_whisper_transcribe_params params{};
    jint status = KGGML_STATUS_OK;

    TranscribeArgs(JNIEnv * env, jbyteArray lang, jbyteArray initial_prompt, jintArray ints, jfloatArray floats,
                   jlong vad)
        : language(env, lang), prompt(env, initial_prompt) {
        if (language.has_nul() || prompt.has_nul()) {
            status = KGGML_STATUS_INVALID_ARGUMENT;
            return;
        }
        std::array<jint, kTranscribeIntCount> flags{};
        env->GetIntArrayRegion(ints, 0, kTranscribeIntCount, flags.data());
        std::array<jfloat, kTranscribeFloatCount> values{};
        env->GetFloatArrayRegion(floats, 0, kTranscribeFloatCount, values.data());
        if (const auto s = kggml_whisper_transcribe_default_params(&params); s != KGGML_STATUS_OK) {
            status = static_cast<jint>(s);
            return;
        }
        params.language = language.c_str();
        params.initial_prompt = prompt.c_str();
        params.n_threads = flags[0];
        params.translate = flags[1];
        params.no_context = flags[2];
        params.single_segment = flags[3];
        params.no_timestamps = flags[4];
        params.max_tokens = flags[5];
        params.decoding = flags[6];
        params.best_of = flags[7];
        params.beam_size = flags[8];
        params.suppress_blank = flags[9];
        params.suppress_nst = flags[10];
        params.token_timestamps = flags[11];
        params.max_len = flags[12];
        params.split_on_word = flags[13];
        params.audio_ctx = flags[14];
        params.vad = vad_from_handle(vad);
        params.vad_params.min_speech_ms = flags[15];
        params.vad_params.min_silence_ms = flags[16];
        params.vad_params.max_speech_s = flags[17];
        params.vad_params.speech_pad_ms = flags[18];
        params.vad_params.overlap_ms = flags[19];
        params.vad_params.threshold = values[7];
        params.thold_pt = values[5];
        params.thold_ptsum = values[6];
        params.temperature = values[0];
        params.temperature_inc = values[1];
        params.no_speech_thold = values[2];
        params.entropy_thold = values[3];
        params.logprob_thold = values[4];
    }
    ~TranscribeArgs() = default;
    TranscribeArgs(const TranscribeArgs &) = delete; // params points into language / prompt
    TranscribeArgs & operator=(const TranscribeArgs &) = delete;
    TranscribeArgs(TranscribeArgs &&) = delete;
    TranscribeArgs & operator=(TranscribeArgs &&) = delete;
};

/// user_data of the kggml_whisper_new_segment_callback that forwards to a Kotlin WhisperSegmentListener.
struct JavaSegmentListener {
    JNIEnv * env;
    jobject listener;
    jmethodID method; // int onNewSegments(int firstIndex, int count)
};

int32_t forward_new_segments(kggml_whisper_state *, int32_t first_index, int32_t n_new, void * user_data) {
    auto * l = static_cast<JavaSegmentListener *>(user_data);
    const jint status = l->env->CallIntMethod(l->listener, l->method, first_index, n_new);
    if (l->env->ExceptionCheck() != JNI_FALSE) {
        // Never leave a Java exception pending inside native code: clear it and stop the decode instead.
        l->env->ExceptionClear();
        return KGGML_STATUS_NATIVE_FAILURE;
    }
    return status;
}

/// user_data of the kggml_whisper_transcribe_with_callbacks() callbacks that forward to a Kotlin
/// WhisperTranscriptionListener (#409).
struct JavaTranscriptionListener {
    JNIEnv * env;
    jobject listener;
    jmethodID on_segments; // int onNewSegments(int firstIndex, int count)
    jmethodID on_progress; // int onProgress(int percent)
};

/// The listener's status, or NATIVE_FAILURE (exception cleared) when it threw: never a pending exception in native code.
int32_t listener_status(JNIEnv * env, jint status) {
    if (env->ExceptionCheck() != JNI_FALSE) {
        env->ExceptionClear();
        return KGGML_STATUS_NATIVE_FAILURE;
    }
    return status;
}

int32_t forward_context_segments(kggml_whisper_context *, int32_t first_index, int32_t n_new, void * user_data) {
    auto * l = static_cast<JavaTranscriptionListener *>(user_data);
    return listener_status(l->env, l->env->CallIntMethod(l->listener, l->on_segments, first_index, n_new));
}

int32_t forward_progress(int32_t progress, void * user_data) {
    auto * l = static_cast<JavaTranscriptionListener *>(user_data);
    return listener_status(l->env, l->env->CallIntMethod(l->listener, l->on_progress, progress));
}

/// Writes a native int vector into `out[0]` as a new int[]. Returns a kggml_status.
jint set_int_array_element(JNIEnv * env, jobjectArray out, const std::vector<int32_t> & values) {
    if (values.size() > static_cast<size_t>(INT32_MAX)) return KGGML_STATUS_NATIVE_FAILURE;
    jintArray array = env->NewIntArray(static_cast<jsize>(values.size()));
    if (array == nullptr) return KGGML_STATUS_OUT_OF_MEMORY;
    if (!values.empty()) {
        env->SetIntArrayRegion(array, 0, static_cast<jsize>(values.size()),
                               reinterpret_cast<const jint *>(values.data()));
    }
    env->SetObjectArrayElement(out, 0, array);
    env->DeleteLocalRef(array);
    return KGGML_STATUS_OK;
}

/// Writes one kggml_whisper_segment into the Kotlin out-arrays (see nativeGetSegment).
jint write_segment(JNIEnv * env, const kggml_whisper_segment & segment, jlongArray times, jfloatArray probs,
                   jobjectArray text) {
    const std::array<jlong, 2> t = {static_cast<jlong>(segment.t0_ms), static_cast<jlong>(segment.t1_ms)};
    env->SetLongArrayRegion(times, 0, 2, t.data());
    const jfloat p = segment.no_speech_prob;
    env->SetFloatArrayRegion(probs, 0, 1, &p);

    const size_t len = segment.text != nullptr ? std::strlen(segment.text) : 0;
    if (len > static_cast<size_t>(INT32_MAX)) return KGGML_STATUS_NATIVE_FAILURE;
    jbyteArray bytes = env->NewByteArray(static_cast<jsize>(len));
    if (bytes == nullptr) return KGGML_STATUS_OUT_OF_MEMORY;
    if (len > 0)
        env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(len), reinterpret_cast<const jbyte *>(segment.text));
    env->SetObjectArrayElement(text, 0, bytes);
    env->DeleteLocalRef(bytes);
    return KGGML_STATUS_OK;
}

/// Creates a Java int[] holding `values` (nullptr after a failed allocation, with an OutOfMemoryError pending).
jintArray new_int_array(JNIEnv * env, const std::vector<jint> & values) {
    const auto n = static_cast<jsize>(values.size());
    jintArray a = env->NewIntArray(n);
    if (a != nullptr && n > 0) env->SetIntArrayRegion(a, 0, n, values.data());
    return a;
}

jlongArray new_long_array(JNIEnv * env, const std::vector<jlong> & values) {
    const auto n = static_cast<jsize>(values.size());
    jlongArray a = env->NewLongArray(n);
    if (a != nullptr && n > 0) env->SetLongArrayRegion(a, 0, n, values.data());
    return a;
}

jfloatArray new_float_array(JNIEnv * env, const std::vector<jfloat> & values) {
    const auto n = static_cast<jsize>(values.size());
    jfloatArray a = env->NewFloatArray(n);
    if (a != nullptr && n > 0) env->SetFloatArrayRegion(a, 0, n, values.data());
    return a;
}

/// Stores `value` in `out[slot]` and drops the local reference. False (OutOfMemoryError pending) if it is null.
bool put_slot(JNIEnv * env, jobjectArray out, jsize slot, jobject value) {
    if (value == nullptr) return false;
    env->SetObjectArrayElement(out, slot, value);
    env->DeleteLocalRef(value);
    return true;
}

/// Writes the tokens into the out-slots of nativeGetSegmentTokenData() (#303): one JNI call per array, never per
/// token field. Returns a kggml_status.
jint write_token_data(JNIEnv * env, const std::vector<kggml_whisper_token> & tokens, jobjectArray out) {
    if (tokens.size() > static_cast<size_t>(INT32_MAX / 4)) return KGGML_STATUS_NATIVE_FAILURE;
    const auto n = static_cast<jsize>(tokens.size());
    std::vector<jint> ids;
    std::vector<jint> flags;
    std::vector<jlong> times;
    std::vector<jfloat> probs;
    ids.reserve(tokens.size());
    flags.reserve(tokens.size());
    times.reserve(tokens.size() * 4);
    probs.reserve(tokens.size() * 2);
    for (const auto & t : tokens) {
        ids.push_back(t.id);
        flags.push_back(t.flags);
        times.insert(times.end(), {static_cast<jlong>(t.t0_ms), static_cast<jlong>(t.t1_ms),
                                   static_cast<jlong>(t.dtw_t0_ms), static_cast<jlong>(t.dtw_t1_ms)});
        probs.insert(probs.end(), {t.p, t.plog});
    }
    jclass byte_array_class = env->FindClass("[B");
    if (byte_array_class == nullptr) return KGGML_STATUS_OUT_OF_MEMORY;
    jobjectArray texts = env->NewObjectArray(n, byte_array_class, nullptr);
    env->DeleteLocalRef(byte_array_class);
    if (texts == nullptr) return KGGML_STATUS_OUT_OF_MEMORY;
    for (jsize i = 0; i < n; ++i) {
        const char * text = tokens[static_cast<size_t>(i)].text;
        const size_t len = text != nullptr ? std::strlen(text) : 0;
        if (len > static_cast<size_t>(INT32_MAX)) {
            env->DeleteLocalRef(texts);
            return KGGML_STATUS_NATIVE_FAILURE;
        }
        jbyteArray bytes = env->NewByteArray(static_cast<jsize>(len));
        if (bytes == nullptr) {
            env->DeleteLocalRef(texts);
            return KGGML_STATUS_OUT_OF_MEMORY;
        }
        if (len > 0) env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(len), reinterpret_cast<const jbyte *>(text));
        env->SetObjectArrayElement(texts, i, bytes);
        env->DeleteLocalRef(bytes);
    }
    // texts first: put_slot() releases each local reference it stores, so nothing is left to clean up on failure.
    const bool ok = put_slot(env, out, 4, texts) && put_slot(env, out, 0, new_int_array(env, ids)) &&
                    put_slot(env, out, 1, new_int_array(env, flags)) &&
                    put_slot(env, out, 2, new_long_array(env, times)) &&
                    put_slot(env, out, 3, new_float_array(env, probs));
    return ok ? KGGML_STATUS_OK : KGGML_STATUS_OUT_OF_MEMORY;
}

/// Size query, then fill, of a token-data accessor (`read(out, capacity, out_count)`). Returns a kggml_status.
template <typename Read>
jint read_token_data(JNIEnv * env, jobjectArray out, const Read & read) {
    if (out == nullptr || env->GetArrayLength(out) < kTokenDataSlots) return KGGML_STATUS_INVALID_ARGUMENT;
    int32_t needed = 0;
    kggml_status status = read(nullptr, 0, &needed);
    if (status != KGGML_STATUS_OK && status != KGGML_STATUS_BUFFER_TOO_SMALL) return static_cast<jint>(status);
    std::vector<kggml_whisper_token> tokens(static_cast<size_t>(needed));
    int32_t got = 0;
    status = read(tokens.data(), needed, &got);
    if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
    tokens.resize(static_cast<size_t>(got));
    return write_token_data(env, tokens, out);
}

/// Writes `regions` as start, end pairs into a new long[] in `out[0]`.
jint put_regions(JNIEnv * env, const std::vector<kggml_whisper_speech_region> & regions, jobjectArray out) {
    std::vector<jlong> flat;
    flat.reserve(regions.size() * 2);
    for (const auto & r : regions) {
        flat.push_back(r.start_ms);
        flat.push_back(r.end_ms);
    }
    jlongArray array = new_long_array(env, flat);
    if (array == nullptr) return KGGML_STATUS_OUT_OF_MEMORY;
    return put_slot(env, out, 0, array) ? KGGML_STATUS_OK : KGGML_STATUS_NATIVE_FAILURE;
}

bool segment_out_arrays_valid(JNIEnv * env, jlongArray times, jfloatArray probs, jobjectArray text) {
    return times != nullptr && probs != nullptr && text != nullptr && env->GetArrayLength(times) >= 2 &&
           env->GetArrayLength(probs) >= 1 && env->GetArrayLength(text) >= 1;
}

/// Copies samples[0, count) into native memory (GetFloatArrayRegion) so inference never runs inside a JNI critical
/// region (#218); the copy costs ~1 ms per 10 s of 16 kHz audio. The caller has checked 0 <= count <= length.
std::vector<float> copy_samples(JNIEnv * env, jfloatArray samples, jint count) {
    std::vector<float> pcm(static_cast<size_t>(count));
    if (count > 0) env->GetFloatArrayRegion(samples, 0, count, pcm.data());
    return pcm;
}

/// Feeds `frames` interleaved frames of `in` (jfloatArray / jshortArray of `Sample`) to `resampler`, slice by slice
/// (kggml/jni_pcm_slices.hpp).
template <typename Sample, typename Array>
kggml_status resample(JNIEnv * env, kggml_whisper_resampler * resampler, Array in, jint frames, jint channels,
                      jfloatArray out, size_t & produced) {
    return kggml::jni::resample_in_slices<Sample>(
        env, in, frames, channels, out,
        [&](size_t n, size_t * bound) { return kggml_whisper_resampler_max_output(resampler, n, bound); },
        [&](const void * src, size_t n, float * dst, size_t capacity, size_t * written) {
            return kggml_whisper_resampler_process(resampler, src, n, dst, capacity, written);
        },
        produced);
}

template <typename Sample, typename Array>
jint resampler_process(JNIEnv * env, jlong handle, Array in, jint frames, jint samples_per_frame, jfloatArray out,
                       jintArray out_frames) {
    if (in == nullptr || out == nullptr || out_frames == nullptr || env->GetArrayLength(out_frames) < 1 || frames < 0 ||
        samples_per_frame <= 0) {
        return KGGML_STATUS_INVALID_ARGUMENT;
    }
    if (static_cast<int64_t>(env->GetArrayLength(in)) < static_cast<int64_t>(frames) * samples_per_frame) {
        return KGGML_STATUS_INVALID_ARGUMENT;
    }
    size_t produced = 0;
    const kggml_status status =
        resample<Sample>(env, resampler_from_handle(handle), in, frames, samples_per_frame, out, produced);
    const jint jproduced = produced > static_cast<size_t>(INT32_MAX) ? INT32_MAX : static_cast<jint>(produced);
    env->SetIntArrayRegion(out_frames, 0, 1, &jproduced);
    return static_cast<jint>(status);
}

/// kggml_whisper_pcm_to_whisper() of a Java array of any length: the same resampler, fed slice by slice.
template <typename Sample, typename Array>
jint pcm_to_whisper(JNIEnv * env, Array in, jint format, jint frames, jint channels, jint sample_rate, jint quality,
                    jfloatArray out, jintArray out_frames) {
    if (in == nullptr || out == nullptr || out_frames == nullptr || env->GetArrayLength(out_frames) < 1 || frames < 0 ||
        channels <= 0) {
        return KGGML_STATUS_INVALID_ARGUMENT;
    }
    if (static_cast<int64_t>(env->GetArrayLength(in)) < static_cast<int64_t>(frames) * channels) {
        return KGGML_STATUS_INVALID_ARGUMENT;
    }
    size_t produced = 0;
    kggml_whisper_resampler * created = nullptr;
    kggml_status status =
        kggml_whisper_resampler_create(sample_rate, KGGML_WHISPER_SAMPLE_RATE, channels, format, quality, &created);
    const std::unique_ptr<kggml_whisper_resampler, decltype(&kggml_whisper_resampler_free)> resampler(
        created, &kggml_whisper_resampler_free);
    if (status == KGGML_STATUS_OK) {
        // Rejects an `out` smaller than the whole output, tail included (for a new resampler that is the bound).
        status = resample<Sample>(env, resampler.get(), in, frames, channels, out, produced);
    }
    if (status == KGGML_STATUS_OK) {
        size_t tail = 0;
        status = kggml::jni::flush_resampler(
            env, out, produced,
            [&](size_t n, size_t * bound) { return kggml_whisper_resampler_max_output(resampler.get(), n, bound); },
            [&](float * dst, size_t capacity, size_t * written) {
                return kggml_whisper_resampler_flush(resampler.get(), dst, capacity, written);
            },
            tail);
        produced += tail;
    }
    const jint jproduced = produced > static_cast<size_t>(INT32_MAX) ? INT32_MAX : static_cast<jint>(produced);
    env->SetIntArrayRegion(out_frames, 0, 1, &jproduced);
    return static_cast<jint>(status);
}

/// The shared part of the nativeInitFrom*() entry points: builds the parameters, runs `load(params, &context)` and
/// stores the context's handle into `outHandle[0]`.
template <typename Load>
jint init_context(JNIEnv * env, jint backend, jint gpuDevice, jint flashAttn, jint alignmentHeads, jlongArray outHandle,
                  const Load & load) {
    if (outHandle == nullptr || env->GetArrayLength(outHandle) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
    kggml_whisper_context_params params;
    if (const auto s = kggml_whisper_context_default_params(&params); s != KGGML_STATUS_OK) {
        return static_cast<jint>(s);
    }
    params.backend = backend;
    params.gpu_device = gpuDevice;
    params.flash_attn = flashAttn;
    params.alignment_heads = alignmentHeads;

    kggml_whisper_context * context = nullptr;
    const kggml_status status = load(&params, &context);
    if (status == KGGML_STATUS_OK) {
        const auto handle = static_cast<jlong>(reinterpret_cast<intptr_t>(context));
        env->SetLongArrayRegion(outHandle, 0, 1, &handle);
    }
    return static_cast<jint>(status);
}

} // namespace

#define KGGML_JNI(name) Java_com_donfuldauer_kggml_whisper_KggmlWhisperJni_##name

extern "C" {

JNIEXPORT jstring JNICALL KGGML_JNI(nativeVersionString)(JNIEnv * env, jclass, jint which) {
    return static_cast<jstring>(jni_guard_object([&]() -> jobject {
        switch (which) {
            case kVersionModule: return to_ascii_jstring(env, kggml_whisper_version());
            case kVersionUpstream: return to_ascii_jstring(env, kggml_whisper_upstream_version());
            case kVersionUpstreamCommit: return to_ascii_jstring(env, kggml_whisper_upstream_commit());
            case kVersionSystemInfo: return to_ascii_jstring(env, kggml_whisper_system_info());
            default: return nullptr;
        }
    }));
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeHasCoreml)(JNIEnv *, jclass) {
    return jni_guard([] { return static_cast<jint>(kggml_whisper_has_coreml()); });
}

JNIEXPORT jstring JNICALL KGGML_JNI(nativeStatusName)(JNIEnv * env, jclass, jint status) {
    return static_cast<jstring>(jni_guard_object(
        [&]() -> jobject { return to_ascii_jstring(env, kggml_status_name(static_cast<kggml_status>(status))); }));
}

JNIEXPORT jstring JNICALL KGGML_JNI(nativeLastError)(JNIEnv * env, jclass) {
    return static_cast<jstring>(
        jni_guard_object([&]() -> jobject { return to_ascii_jstring(env, kggml_whisper_last_error()); }));
}

/**
 * Loads a model (`alignmentHeads`: a kggml_whisper_alignment_heads, #303). `outHandle[0]` receives the context handle
 * on success. Returns a kggml_status.
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeInitFromFile)(JNIEnv * env, jclass, jbyteArray modelPath, jint backend,
                                                     jint gpuDevice, jint flashAttn, jint alignmentHeads,
                                                     jlongArray outHandle) {
    return jni_guard([&]() -> jint {
        if (modelPath == nullptr) return KGGML_STATUS_INVALID_ARGUMENT;
        const Utf8Bytes path(env, modelPath);
        if (path.has_nul()) return KGGML_STATUS_INVALID_ARGUMENT;
        return init_context(env, backend, gpuDevice, flashAttn, alignmentHeads, outHandle,
                            [&](const kggml_whisper_context_params * params, kggml_whisper_context ** context) {
                                return kggml_whisper_init_from_file(path.c_str(), params, context);
                            });
    });
}

/** nativeInitFromFile for `length` bytes (-1 = to the end) at `offset` of the open descriptor `fd` (#418). */
JNIEXPORT jint JNICALL KGGML_JNI(nativeInitFromFd)(JNIEnv * env, jclass, jint fd, jlong offset, jlong length,
                                                   jint backend, jint gpuDevice, jint flashAttn, jint alignmentHeads,
                                                   jlongArray outHandle) {
    return jni_guard([&]() -> jint {
        return init_context(env, backend, gpuDevice, flashAttn, alignmentHeads, outHandle,
                            [&](const kggml_whisper_context_params * params, kggml_whisper_context ** context) {
                                return kggml_whisper_init_from_fd(fd, offset, length, params, context);
                            });
    });
}

/**
 * nativeInitFromFile for a model in memory (#418). Loads a native copy of `model`: a load is far too long for a JNI
 * critical region.
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeInitFromBytes)(JNIEnv * env, jclass, jbyteArray model, jint backend,
                                                      jint gpuDevice, jint flashAttn, jint alignmentHeads,
                                                      jlongArray outHandle) {
    return jni_guard([&]() -> jint {
        if (model == nullptr) return KGGML_STATUS_INVALID_ARGUMENT;
        const jsize size = env->GetArrayLength(model);
        std::vector<jbyte> copy(static_cast<size_t>(size));
        env->GetByteArrayRegion(model, 0, size, copy.data());
        return init_context(env, backend, gpuDevice, flashAttn, alignmentHeads, outHandle,
                            [&](const kggml_whisper_context_params * params, kggml_whisper_context ** context) {
                                return kggml_whisper_init_from_buffer(copy.data(), copy.size(), params, context);
                            });
    });
}

/** Duplicates `fd` into `outFd[0]` (#418). Returns a kggml_status. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeDupFd)(JNIEnv * env, jclass, jint fd, jintArray outFd) {
    return jni_guard([&]() -> jint {
        if (outFd == nullptr || env->GetArrayLength(outFd) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t copy = -1;
        const kggml_status status = kggml_whisper_dup_fd(fd, &copy);
        const jint out = copy;
        env->SetIntArrayRegion(outFd, 0, 1, &out);
        return static_cast<jint>(status);
    });
}

/** Closes a descriptor nativeDupFd returned. */
JNIEXPORT void JNICALL KGGML_JNI(nativeCloseFd)(JNIEnv *, jclass, jint fd) {
    kggml_whisper_close_fd(fd);
}

JNIEXPORT void JNICALL KGGML_JNI(nativeFree)(JNIEnv *, jclass, jlong handle) {
    jni_guard([&] {
        kggml_whisper_free(from_handle(handle));
        return 0;
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeGetBackend)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || env->GetArrayLength(out) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t value = 0;
        const kggml_status status = kggml_whisper_get_backend(from_handle(handle), &value);
        const jint out_value = value;
        env->SetIntArrayRegion(out, 0, 1, &out_value);
        return static_cast<jint>(status);
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeUsesGpu)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || env->GetArrayLength(out) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t value = 0;
        const kggml_status status = kggml_whisper_uses_gpu(from_handle(handle), &value);
        const jint out_value = value;
        env->SetIntArrayRegion(out, 0, 1, &out_value);
        return static_cast<jint>(status);
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeRequestAbort)(JNIEnv *, jclass, jlong handle) {
    jni_guard([&] {
        kggml_whisper_request_abort(from_handle(handle));
        return 0;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeClearAbort)(JNIEnv *, jclass, jlong handle) {
    jni_guard([&] {
        kggml_whisper_clear_abort(from_handle(handle));
        return 0;
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeAbortRequested)(JNIEnv *, jclass, jlong handle) {
    return jni_guard([&] { return static_cast<jint>(kggml_whisper_abort_requested(from_handle(handle))); });
}

/**
 * Transcribes `count` 16 kHz mono samples of `samples`, copied into native memory first so no JNI critical region
 * is held during inference (#218). `ints` holds n_threads, translate, no_context, single_segment, no_timestamps,
 * max_tokens, decoding, best_of, beam_size, suppress_blank, suppress_nst, token_timestamps, max_len, split_on_word,
 * audio_ctx, vad min_speech_ms, min_silence_ms, max_speech_s, speech_pad_ms, overlap_ms;
 * `floats` temperature, temperature_inc, no_speech_thold, entropy_thold, logprob_thold, thold_pt, thold_ptsum, vad
 * threshold; `vad` a kggml_whisper_vad handle or 0 (#302).
 * Returns a kggml_status.
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeTranscribe)(JNIEnv * env, jclass, jlong handle, jfloatArray samples, jint count,
                                                   jbyteArray language, jbyteArray initialPrompt, jintArray ints,
                                                   jfloatArray floats, jlong vad) {
    return jni_guard([&]() -> jint {
        if (samples == nullptr || ints == nullptr || floats == nullptr || count < 0 ||
            env->GetArrayLength(samples) < count || env->GetArrayLength(ints) < kTranscribeIntCount ||
            env->GetArrayLength(floats) < kTranscribeFloatCount) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        // Every JNI call that is not allowed inside a critical region happens first.
        const TranscribeArgs args(env, language, initialPrompt, ints, floats, vad);
        if (args.status != KGGML_STATUS_OK) return args.status;

        const std::vector<float> pcm = copy_samples(env, samples, count);
        return static_cast<jint>(kggml_whisper_transcribe(from_handle(handle), pcm.data(), pcm.size(), &args.params));
    });
}

/**
 * nativeTranscribe through kggml_whisper_transcribe_with_callbacks() (#409): `listener` (a WhisperTranscriptionListener)
 * is called back on this thread through onNewSegments(II)I and onProgress(I)I. Returns a kggml_status.
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeTranscribeWithCallbacks)(JNIEnv * env, jclass, jlong handle, jfloatArray samples,
                                                                jint count, jbyteArray language,
                                                                jbyteArray initialPrompt, jintArray ints,
                                                                jfloatArray floats, jlong vad, jobject listener) {
    return jni_guard([&]() -> jint {
        if (samples == nullptr || ints == nullptr || floats == nullptr || listener == nullptr || count < 0 ||
            env->GetArrayLength(samples) < count || env->GetArrayLength(ints) < kTranscribeIntCount ||
            env->GetArrayLength(floats) < kTranscribeFloatCount) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const TranscribeArgs args(env, language, initialPrompt, ints, floats, vad);
        if (args.status != KGGML_STATUS_OK) return args.status;

        jclass cls = env->GetObjectClass(listener);
        if (cls == nullptr) return KGGML_STATUS_NATIVE_FAILURE;
        const jmethodID on_segments = env->GetMethodID(cls, "onNewSegments", "(II)I");
        const jmethodID on_progress = on_segments != nullptr ? env->GetMethodID(cls, "onProgress", "(I)I") : nullptr;
        env->DeleteLocalRef(cls);
        if (on_segments == nullptr || on_progress == nullptr) {
            env->ExceptionClear(); // NoSuchMethodError
            return KGGML_STATUS_NATIVE_FAILURE;
        }
        JavaTranscriptionListener forward{env, listener, on_segments, on_progress};
        const std::vector<float> pcm = copy_samples(env, samples, count);
        return static_cast<jint>(kggml_whisper_transcribe_with_callbacks(from_handle(handle), pcm.data(), pcm.size(),
                                                                         &args.params, forward_context_segments,
                                                                         forward_progress, &forward));
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeSegmentCount)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || env->GetArrayLength(out) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t value = 0;
        const kggml_status status = kggml_whisper_segment_count(from_handle(handle), &value);
        const jint out_value = value;
        env->SetIntArrayRegion(out, 0, 1, &out_value);
        return static_cast<jint>(status);
    });
}

/**
 * Reads segment `index`: `times` receives t0_ms, t1_ms; `probs[0]` the no-speech probability; `text[0]` the raw
 * UTF-8 bytes (decoded leniently in Kotlin, since whisper.cpp may split multi-byte characters across tokens).
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeGetSegment)(JNIEnv * env, jclass, jlong handle, jint index, jlongArray times,
                                                   jfloatArray probs, jobjectArray text) {
    return jni_guard([&]() -> jint {
        if (!segment_out_arrays_valid(env, times, probs, text)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_whisper_segment segment{};
        const kggml_status status = kggml_whisper_get_segment(from_handle(handle), index, &segment);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        return write_segment(env, segment, times, probs, text);
    });
}

/**
 * Token data of segment `index` of the last transcription (#303): `out` (5 slots) receives ids (int[]), flags
 * (int[]), times (long[]: t0_ms, t1_ms, dtw_t0_ms, dtw_t1_ms per token), probs (float[]: p, plog per token) and the
 * raw token bytes (byte[][]). Returns a kggml_status.
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeGetSegmentTokenData)(JNIEnv * env, jclass, jlong handle, jint index,
                                                            jobjectArray out) {
    return jni_guard([&]() -> jint {
        return read_token_data(env, out, [&](kggml_whisper_token * tokens, int32_t capacity, int32_t * count) {
            return kggml_whisper_get_segment_token_data(from_handle(handle), index, tokens, capacity, count);
        });
    });
}

/* ---------------------------------------------------------------------------------------------------- */
/* Languages (#301)                                                                                      */
/* ---------------------------------------------------------------------------------------------------- */

JNIEXPORT jint JNICALL KGGML_JNI(nativeIsMultilingual)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || env->GetArrayLength(out) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t value = 0;
        const kggml_status status = kggml_whisper_is_multilingual(from_handle(handle), &value);
        const jint out_value = value;
        env->SetIntArrayRegion(out, 0, 1, &out_value);
        return static_cast<jint>(status);
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeLangTableSize)(JNIEnv *, jclass) {
    return jni_guard([] { return static_cast<jint>(kggml_whisper_lang_table_size()); });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeLangCount)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || env->GetArrayLength(out) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t value = 0;
        const kggml_status status = kggml_whisper_lang_count(from_handle(handle), &value);
        const jint out_value = value;
        env->SetIntArrayRegion(out, 0, 1, &out_value);
        return static_cast<jint>(status);
    });
}

/** whisper's code (`name` = 0) or English name (`name` = 1) of language `id`, or null for an invalid id. */
JNIEXPORT jstring JNICALL KGGML_JNI(nativeLangString)(JNIEnv * env, jclass, jint id, jint name) {
    return static_cast<jstring>(jni_guard_object([&]() -> jobject {
        const char * text = nullptr;
        const kggml_status status = name != 0 ? kggml_whisper_lang_name(id, &text) : kggml_whisper_lang_code(id, &text);
        return status == KGGML_STATUS_OK ? to_ascii_jstring(env, text) : nullptr;
    }));
}

/**
 * Detects the language of `count` 16 kHz mono samples, copied into native memory first like nativeTranscribe (#218).
 * `probs` receives one probability per supported language; `out` = count (also on BUFFER_TOO_SMALL), top id.
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeDetectLanguage)(JNIEnv * env, jclass, jlong handle, jfloatArray samples,
                                                       jint count, jint threads, jfloatArray probs, jintArray out) {
    return jni_guard([&]() -> jint {
        if (samples == nullptr || probs == nullptr || out == nullptr || count < 0 ||
            env->GetArrayLength(samples) < count || env->GetArrayLength(out) < 2) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const jsize capacity = env->GetArrayLength(probs);
        const std::vector<float> pcm = copy_samples(env, samples, count);
        std::vector<float> result(static_cast<size_t>(capacity));
        int32_t n = 0;
        int32_t top = -1;
        const kggml_status status =
            kggml_whisper_detect_language(from_handle(handle), pcm.data(), pcm.size(), threads,
                                          result.empty() ? nullptr : result.data(), capacity, &n, &top);
        if (status == KGGML_STATUS_OK && n > 0) env->SetFloatArrayRegion(probs, 0, n, result.data());
        const std::array<jint, 2> values = {n, top};
        env->SetIntArrayRegion(out, 0, 2, values.data());
        return static_cast<jint>(status);
    });
}

/** `outId[0]` / `outProb[0]` = kggml_whisper_result_language (`state` = 0) or kggml_whisper_state_result_language. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeResultLanguage)(JNIEnv * env, jclass, jlong handle, jlong state, jintArray outId,
                                                       jfloatArray outProb) {
    return jni_guard([&]() -> jint {
        if (outId == nullptr || outProb == nullptr || env->GetArrayLength(outId) < 1 ||
            env->GetArrayLength(outProb) < 1) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        int32_t id = -1;
        float probability = -1.0f;
        const kggml_status status =
            state != 0 ? kggml_whisper_state_result_language(state_from_handle(state), &id, &probability)
                       : kggml_whisper_result_language(from_handle(handle), &id, &probability);
        const jint jid = id;
        const jfloat jprob = probability;
        env->SetIntArrayRegion(outId, 0, 1, &jid);
        env->SetFloatArrayRegion(outProb, 0, 1, &jprob);
        return static_cast<jint>(status);
    });
}

/**
 * kggml_whisper_state_get_timings() (state != 0) or kggml_whisper_get_timings() (#413): `outMs` receives mel, encode,
 * decode and sample milliseconds, `outCounts` the encoder passes and the sampled tokens.
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeTimings)(JNIEnv * env, jclass, jlong handle, jlong state, jdoubleArray outMs,
                                                jintArray outCounts) {
    return jni_guard([&]() -> jint {
        if (outMs == nullptr || outCounts == nullptr || env->GetArrayLength(outMs) < 4 ||
            env->GetArrayLength(outCounts) < 2) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        kggml_whisper_timings timings{};
        const kggml_status status = state != 0 ? kggml_whisper_state_get_timings(state_from_handle(state), &timings)
                                               : kggml_whisper_get_timings(from_handle(handle), &timings);
        const std::array<jdouble, 4> ms{timings.mel_ms, timings.encode_ms, timings.decode_ms, timings.sample_ms};
        const std::array<jint, 2> counts{timings.n_encode, timings.n_decode};
        env->SetDoubleArrayRegion(outMs, 0, 4, ms.data());
        env->SetIntArrayRegion(outCounts, 0, 2, counts.data());
        return static_cast<jint>(status);
    });
}

/* ---------------------------------------------------------------------------------------------------- */
/* Silero VAD (#302)                                                                                     */
/* ---------------------------------------------------------------------------------------------------- */

/** kggml_whisper_vad_init_from_file(); `outHandle[0]` receives the handle. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeVadInit)(JNIEnv * env, jclass, jbyteArray modelPath, jint threads,
                                                jlongArray outHandle) {
    return jni_guard([&]() -> jint {
        if (modelPath == nullptr || outHandle == nullptr || env->GetArrayLength(outHandle) < 1) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const Utf8Bytes path(env, modelPath);
        if (path.has_nul()) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_whisper_vad * vad = nullptr;
        const kggml_status status = kggml_whisper_vad_init_from_file(path.c_str(), threads, &vad);
        const jlong out = to_handle(vad);
        env->SetLongArrayRegion(outHandle, 0, 1, &out);
        return static_cast<jint>(status);
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeVadFree)(JNIEnv *, jclass, jlong vad) {
    kggml_whisper_vad_free(vad_from_handle(vad));
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeVadWindowSamples)(JNIEnv * env, jclass, jlong vad, jintArray out) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || env->GetArrayLength(out) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t value = 0;
        const kggml_status status = kggml_whisper_vad_window_samples(vad_from_handle(vad), &value);
        const jint out_value = value;
        env->SetIntArrayRegion(out, 0, 1, &out_value);
        return static_cast<jint>(status);
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeVadReset)(JNIEnv *, jclass, jlong vad) {
    return jni_guard([&]() -> jint { return static_cast<jint>(kggml_whisper_vad_reset(vad_from_handle(vad))); });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeVadRequestAbort)(JNIEnv *, jclass, jlong vad) {
    kggml_whisper_vad_request_abort(vad_from_handle(vad));
}

JNIEXPORT void JNICALL KGGML_JNI(nativeVadClearAbort)(JNIEnv *, jclass, jlong vad) {
    kggml_whisper_vad_clear_abort(vad_from_handle(vad));
}

/**
 * kggml_whisper_vad_probabilities() on samples[offset, offset + count), copied into native memory first (#218): `probs`
 * receives the probabilities, `outCount[0]` their number (also on BUFFER_TOO_SMALL).
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeVadProbabilities)(JNIEnv * env, jclass, jlong vad, jfloatArray samples,
                                                         jint offset, jint count, jfloatArray probs,
                                                         jintArray outCount) {
    return jni_guard([&]() -> jint {
        if (samples == nullptr || probs == nullptr || outCount == nullptr || env->GetArrayLength(outCount) < 1 ||
            offset < 0 || count < 0 || env->GetArrayLength(samples) - offset < count) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        std::vector<float> pcm(static_cast<size_t>(count));
        if (count > 0) env->GetFloatArrayRegion(samples, offset, count, pcm.data());
        const jsize capacity = env->GetArrayLength(probs);
        std::vector<float> result(static_cast<size_t>(capacity));
        int32_t n = 0;
        const kggml_status status = kggml_whisper_vad_probabilities(
            vad_from_handle(vad), pcm.data(), count, result.empty() ? nullptr : result.data(), capacity, &n);
        if (status == KGGML_STATUS_OK && n > 0) env->SetFloatArrayRegion(probs, 0, n, result.data());
        const jint out_n = n;
        env->SetIntArrayRegion(outCount, 0, 1, &out_n);
        return static_cast<jint>(status);
    });
}

/**
 * kggml_whisper_vad_detect_speech() on samples[0, count) (copied first, #218). `ints` = min_speech_ms, min_silence_ms,
 * max_speech_s, speech_pad_ms, overlap_ms; `threshold`. `out[0]` receives the regions as start, end pairs (long[]).
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeVadDetectSpeech)(JNIEnv * env, jclass, jlong vad, jfloatArray samples,
                                                        jint count, jintArray ints, jfloat threshold,
                                                        jobjectArray out) {
    return jni_guard([&]() -> jint {
        if (samples == nullptr || ints == nullptr || out == nullptr || count < 0 ||
            env->GetArrayLength(samples) < count || env->GetArrayLength(ints) < 5 || env->GetArrayLength(out) < 1) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        std::array<jint, 5> values{};
        env->GetIntArrayRegion(ints, 0, 5, values.data());
        kggml_whisper_vad_params params{};
        params.threshold = threshold;
        params.min_speech_ms = values[0];
        params.min_silence_ms = values[1];
        params.max_speech_s = values[2];
        params.speech_pad_ms = values[3];
        params.overlap_ms = values[4];
        const std::vector<float> pcm = copy_samples(env, samples, count);
        kggml_whisper_vad * handle = vad_from_handle(vad);
        int32_t n = 0;
        kggml_status status = kggml_whisper_vad_detect_speech(handle, pcm.data(), count, &params, nullptr, 0, &n);
        std::vector<kggml_whisper_speech_region> regions;
        if (status == KGGML_STATUS_BUFFER_TOO_SMALL) {
            // The detection result is kept for exactly this retry with the same samples, count and params.
            regions.resize(static_cast<size_t>(n));
            status = kggml_whisper_vad_detect_speech(handle, pcm.data(), count, &params, regions.data(), n, &n);
            regions.resize(static_cast<size_t>(std::max(n, 0)));
        }
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        return put_regions(env, regions, out);
    });
}

/**
 * The speech regions of the last transcription with a VAD on context `handle` (`state` = 0) or on `state`: `out[0]`
 * receives start, end pairs (long[]).
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeSpeechRegions)(JNIEnv * env, jclass, jlong handle, jlong state,
                                                      jobjectArray out) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || env->GetArrayLength(out) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t n = 0;
        kggml_status status = state != 0 ? kggml_whisper_state_speech_region_count(state_from_handle(state), &n)
                                         : kggml_whisper_speech_region_count(from_handle(handle), &n);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        std::vector<kggml_whisper_speech_region> regions(static_cast<size_t>(std::max(n, 0)));
        for (int32_t i = 0; i < n; ++i) {
            auto * r = &regions[static_cast<size_t>(i)];
            status = state != 0 ? kggml_whisper_state_get_speech_region(state_from_handle(state), i, r)
                                : kggml_whisper_get_speech_region(from_handle(handle), i, r);
            if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        }
        return put_regions(env, regions, out);
    });
}

/* ---------------------------------------------------------------------------------------------------- */
/* Streaming states                                                                                      */
/* ---------------------------------------------------------------------------------------------------- */

/** whisper_init_state() on context `handle`; `outHandle[0]` receives the state handle. Returns a kggml_status. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeStateCreate)(JNIEnv * env, jclass, jlong handle, jlongArray outHandle) {
    return jni_guard([&]() -> jint {
        if (outHandle == nullptr || env->GetArrayLength(outHandle) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_whisper_state * state = nullptr;
        const kggml_status status = kggml_whisper_state_create(from_handle(handle), &state);
        if (status == KGGML_STATUS_OK) {
            const jlong h = to_handle(state);
            env->SetLongArrayRegion(outHandle, 0, 1, &h);
        }
        return static_cast<jint>(status);
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeStateFree)(JNIEnv *, jclass, jlong state) {
    jni_guard([&] {
        kggml_whisper_state_free(state_from_handle(state));
        return 0;
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeMaxPromptTokens)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || env->GetArrayLength(out) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t value = 0;
        const kggml_status status = kggml_whisper_max_prompt_tokens(from_handle(handle), &value);
        const jint out_value = value;
        env->SetIntArrayRegion(out, 0, 1, &out_value);
        return static_cast<jint>(status);
    });
}

/** kggml_whisper_n_audio_ctx(): the model's encoder window in frames of 20 ms (#399), written to out[0]. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeAudioContextSize)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || env->GetArrayLength(out) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t value = 0;
        const kggml_status status = kggml_whisper_n_audio_ctx(from_handle(handle), &value);
        const jint out_value = value;
        env->SetIntArrayRegion(out, 0, 1, &out_value);
        return static_cast<jint>(status);
    });
}

/**
 * kggml_whisper_transcribe_with_state() on `count` samples with the first `promptCount` ids of `promptTokens`.
 * With a `listener` (WhisperSegmentListener), its onNewSegments(firstIndex, count) is called on this thread for
 * every finalized segment. The samples are copied into native memory first (never pinned: see nativeTranscribe).
 * Returns a kggml_status.
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeTranscribeWithState)(JNIEnv * env, jclass, jlong handle, jlong state,
                                                            jfloatArray samples, jint count, jbyteArray language,
                                                            jbyteArray initialPrompt, jintArray ints,
                                                            jfloatArray floats, jlong vad, jintArray promptTokens,
                                                            jint promptCount, jobject listener) {
    return jni_guard([&]() -> jint {
        if (samples == nullptr || ints == nullptr || floats == nullptr || count < 0 ||
            env->GetArrayLength(samples) < count || env->GetArrayLength(ints) < kTranscribeIntCount ||
            env->GetArrayLength(floats) < kTranscribeFloatCount || promptCount < 0 ||
            (promptCount > 0 && (promptTokens == nullptr || env->GetArrayLength(promptTokens) < promptCount))) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const TranscribeArgs args(env, language, initialPrompt, ints, floats, vad);
        if (args.status != KGGML_STATUS_OK) return args.status;

        std::vector<int32_t> prompt(static_cast<size_t>(promptCount));
        if (promptCount > 0) {
            env->GetIntArrayRegion(promptTokens, 0, promptCount, reinterpret_cast<jint *>(prompt.data()));
        }

        const std::vector<float> pcm = copy_samples(env, samples, count);
        if (listener == nullptr) {
            return static_cast<jint>(kggml_whisper_transcribe_with_state(from_handle(handle), state_from_handle(state),
                                                                         pcm.data(), pcm.size(), &args.params,
                                                                         prompt.data(), promptCount, nullptr, nullptr));
        }

        jclass cls = env->GetObjectClass(listener);
        if (cls == nullptr) return KGGML_STATUS_NATIVE_FAILURE;
        const jmethodID method = env->GetMethodID(cls, "onNewSegments", "(II)I");
        env->DeleteLocalRef(cls);
        if (method == nullptr) {
            env->ExceptionClear(); // NoSuchMethodError
            return KGGML_STATUS_NATIVE_FAILURE;
        }
        JavaSegmentListener forward{env, listener, method};
        return static_cast<jint>(kggml_whisper_transcribe_with_state(
            from_handle(handle), state_from_handle(state), pcm.data(), pcm.size(), &args.params, prompt.data(),
            promptCount, forward_new_segments, &forward));
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeStateSegmentCount)(JNIEnv * env, jclass, jlong state, jintArray out) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || env->GetArrayLength(out) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t value = 0;
        const kggml_status status = kggml_whisper_state_segment_count(state_from_handle(state), &value);
        const jint out_value = value;
        env->SetIntArrayRegion(out, 0, 1, &out_value);
        return static_cast<jint>(status);
    });
}

/** Like nativeGetSegment, for segment `index` of streaming state `state`. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeStateGetSegment)(JNIEnv * env, jclass, jlong state, jint index, jlongArray times,
                                                        jfloatArray probs, jobjectArray text) {
    return jni_guard([&]() -> jint {
        if (!segment_out_arrays_valid(env, times, probs, text)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_whisper_segment segment{};
        const kggml_status status = kggml_whisper_state_get_segment(state_from_handle(state), index, &segment);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        return write_segment(env, segment, times, probs, text);
    });
}

/** Text token ids of segment `index` of `state` into `out[0]` (a new int[]). Returns a kggml_status. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeStateSegmentTokens)(JNIEnv * env, jclass, jlong state, jint index,
                                                           jobjectArray out) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || env->GetArrayLength(out) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_whisper_state * st = state_from_handle(state);
        int32_t needed = 0;
        kggml_status status = kggml_whisper_state_get_segment_tokens(st, index, nullptr, 0, &needed);
        if (status != KGGML_STATUS_OK && status != KGGML_STATUS_BUFFER_TOO_SMALL) return static_cast<jint>(status);
        std::vector<int32_t> tokens(static_cast<size_t>(needed));
        int32_t got = 0;
        status = kggml_whisper_state_get_segment_tokens(st, index, tokens.data(), needed, &got);
        if (status != KGGML_STATUS_OK) return static_cast<jint>(status);
        tokens.resize(static_cast<size_t>(got));
        return set_int_array_element(env, out, tokens);
    });
}

/** Like nativeGetSegmentTokenData, for segment `index` of streaming state `state`. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeStateGetSegmentTokenData)(JNIEnv * env, jclass, jlong state, jint index,
                                                                 jobjectArray out) {
    return jni_guard([&]() -> jint {
        return read_token_data(env, out, [&](kggml_whisper_token * tokens, int32_t capacity, int32_t * count) {
            return kggml_whisper_state_get_segment_token_data(state_from_handle(state), index, tokens, capacity, count);
        });
    });
}

/* ---------------------------------------------------------------------------------------------------- */
/* Streaming resampler                                                                                   */
/* ---------------------------------------------------------------------------------------------------- */

/** Streaming converter `inRate`/`channels`/`format` -> 16 kHz mono float (sinc). `outHandle[0]` gets the handle. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeResamplerCreate)(JNIEnv * env, jclass, jint inRate, jint channels, jint format,
                                                        jint quality, jlongArray outHandle) {
    return jni_guard([&]() -> jint {
        if (outHandle == nullptr || env->GetArrayLength(outHandle) < 1) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_whisper_resampler * r = nullptr;
        const kggml_status status =
            kggml_whisper_resampler_create(inRate, KGGML_WHISPER_SAMPLE_RATE, channels, format, quality, &r);
        if (status == KGGML_STATUS_OK) {
            const jlong h = to_handle(r);
            env->SetLongArrayRegion(outHandle, 0, 1, &h);
        }
        return static_cast<jint>(status);
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeResamplerFree)(JNIEnv *, jclass, jlong handle) {
    jni_guard([&] {
        kggml_whisper_resampler_free(resampler_from_handle(handle));
        return 0;
    });
}

/** Upper bound of output frames for `frames` input frames (0 = flush), or -1 on invalid input. */
JNIEXPORT jlong JNICALL KGGML_JNI(nativeResamplerMaxOutput)(JNIEnv *, jclass, jlong handle, jlong frames) {
    try {
        if (frames < 0) return -1;
        size_t out = 0;
        if (kggml_whisper_resampler_max_output(resampler_from_handle(handle), static_cast<size_t>(frames), &out) !=
            KGGML_STATUS_OK) {
            return -1;
        }
        return out > static_cast<size_t>(INT64_MAX) ? -1 : static_cast<jlong>(out);
    } catch (...) {
        return -1;
    }
}

/** Feeds `frames` interleaved float frames (copied in slices). `outFrames[0]` = frames written. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeResamplerProcessF32)(JNIEnv * env, jclass, jlong handle, jfloatArray in,
                                                            jint frames, jint channels, jfloatArray out,
                                                            jintArray outFrames) {
    return jni_guard([&] { return resampler_process<jfloat>(env, handle, in, frames, channels, out, outFrames); });
}

/** Feeds `frames` interleaved int16 frames (copied in slices). `outFrames[0]` = frames written. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeResamplerProcessS16)(JNIEnv * env, jclass, jlong handle, jshortArray in,
                                                            jint frames, jint channels, jfloatArray out,
                                                            jintArray outFrames) {
    return jni_guard([&] { return resampler_process<jshort>(env, handle, in, frames, channels, out, outFrames); });
}

/** Emits the resampler's tail. `outFrames[0]` = frames written. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeResamplerFlush)(JNIEnv * env, jclass, jlong handle, jfloatArray out,
                                                       jintArray outFrames) {
    return jni_guard([&]() -> jint {
        if (out == nullptr || outFrames == nullptr || env->GetArrayLength(outFrames) < 1) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const jsize capacity = env->GetArrayLength(out);
        size_t produced = 0;
        kggml_status status = KGGML_STATUS_NATIVE_FAILURE;
        {
            PinnedArray dst(env, out, 0);
            if (dst.get() == nullptr && capacity > 0) return KGGML_STATUS_OUT_OF_MEMORY;
            status = kggml_whisper_resampler_flush(resampler_from_handle(handle), static_cast<float *>(dst.get()),
                                                   static_cast<size_t>(capacity), &produced);
        }
        const jint jproduced = produced > static_cast<size_t>(INT32_MAX) ? INT32_MAX : static_cast<jint>(produced);
        env->SetIntArrayRegion(outFrames, 0, 1, &jproduced);
        return static_cast<jint>(status);
    });
}

/** Exact 16 kHz output length for `frames` input frames at `sampleRate`, or -1 on invalid input. */
JNIEXPORT jlong JNICALL KGGML_JNI(nativeResampledLength)(JNIEnv *, jclass, jlong frames, jint sampleRate) {
    try {
        if (frames < 0) return -1;
        size_t out = 0;
        if (kggml_whisper_resampled_length(static_cast<size_t>(frames), sampleRate, KGGML_WHISPER_SAMPLE_RATE, &out) !=
            KGGML_STATUS_OK) {
            return -1;
        }
        return out > static_cast<size_t>(INT64_MAX) ? -1 : static_cast<jlong>(out);
    } catch (...) {
        return -1;
    }
}

/** Converts interleaved float PCM to 16 kHz mono (both arrays copied in slices, never pinned). Returns a kggml_status. */
JNIEXPORT jint JNICALL KGGML_JNI(nativePcmF32ToWhisper)(JNIEnv * env, jclass, jfloatArray in, jint frames,
                                                        jint channels, jint sampleRate, jint quality, jfloatArray out,
                                                        jintArray outFrames) {
    return jni_guard([&] {
        return pcm_to_whisper<jfloat>(env, in, KGGML_PCM_F32, frames, channels, sampleRate, quality, out, outFrames);
    });
}

/** Converts interleaved int16 PCM to 16 kHz mono float (both arrays copied in slices, never pinned). Returns a kggml_status. */
JNIEXPORT jint JNICALL KGGML_JNI(nativePcmS16ToWhisper)(JNIEnv * env, jclass, jshortArray in, jint frames,
                                                        jint channels, jint sampleRate, jint quality, jfloatArray out,
                                                        jintArray outFrames) {
    return jni_guard([&] {
        return pcm_to_whisper<jshort>(env, in, KGGML_PCM_S16, frames, channels, sampleRate, quality, out, outFrames);
    });
}

/* ---------------------------------------------------------------------------------------------------- */
/* Test hooks (KGGML_WHISPER_TEST_HOOKS builds only; otherwise they report "unsupported")                */
/* ---------------------------------------------------------------------------------------------------- */

JNIEXPORT jboolean JNICALL KGGML_JNI(nativeTestHooksAvailable)(JNIEnv *, jclass) {
#if defined(KGGML_WHISPER_TEST_HOOKS)
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

/** use_gpu (out[0]) and coreml_allowed (out[1]) that init would pass for `backend`. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestResolveUseGpu)(JNIEnv * env, jclass, jint backend, jintArray out) {
    return jni_guard([&]() -> jint {
#if defined(KGGML_WHISPER_TEST_HOOKS)
        if (out == nullptr || env->GetArrayLength(out) < 2) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_whisper_context_params params;
        kggml_whisper_context_default_params(&params);
        params.backend = backend;
        int32_t use_gpu = 0;
        int32_t coreml = 0;
        const kggml_status status = kggml_whisper_test_resolve_use_gpu(&params, &use_gpu, &coreml);
        const jint values[2] = {use_gpu, coreml};
        env->SetIntArrayRegion(out, 0, 2, values);
        return static_cast<jint>(status);
#else
        (void) env;
        (void) backend;
        (void) out;
        return KGGML_STATUS_NATIVE_FAILURE;
#endif
    });
}

/** Number of abort-callback polls whisper.cpp made during the last transcription. */
JNIEXPORT jlong JNICALL KGGML_JNI(nativeTestAbortPollCount)(JNIEnv *, jclass, jlong handle) {
    try {
#if defined(KGGML_WHISPER_TEST_HOOKS)
        int64_t polls = 0;
        if (kggml_whisper_test_abort_poll_count(from_handle(handle), &polls) != KGGML_STATUS_OK) return -1;
        return static_cast<jlong>(polls);
#else
        (void) handle;
        return -1;
#endif
    } catch (...) {
        return -1;
    }
}

/**
 * The next transcription on `handle` skips whisper.cpp and treats `rc` as whisper_full_with_state()'s return code
 * (#300); false when test hooks are unavailable.
 */
JNIEXPORT jboolean JNICALL KGGML_JNI(nativeTestForceFullRc)(JNIEnv *, jclass, jlong handle, jint rc) {
    try {
#if defined(KGGML_WHISPER_TEST_HOOKS)
        return kggml_whisper_test_force_full_rc(from_handle(handle), static_cast<int32_t>(rc)) == KGGML_STATUS_OK
                   ? JNI_TRUE
                   : JNI_FALSE;
#else
        (void) handle;
        (void) rc;
        return JNI_FALSE;
#endif
    } catch (...) {
        return JNI_FALSE;
    }
}

/** Makes the next `count` weight-buffer allocations fail (#274); false when test hooks are unavailable. */
JNIEXPORT jboolean JNICALL KGGML_JNI(nativeTestFailWeightAllocs)(JNIEnv *, jclass, jint count) {
#if defined(KGGML_WHISPER_TEST_HOOKS)
    kggml_whisper_test_fail_weight_allocs(static_cast<int32_t>(count));
    return JNI_TRUE;
#else
    (void) count;
    return JNI_FALSE;
#endif
}

/** whisper_context_params.flash_attn of context `handle` (0/1, #303), or -1 when test hooks are unavailable. */
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestFlashAttn)(JNIEnv *, jclass, jlong handle) {
    return jni_guard([&]() -> jint {
#if defined(KGGML_WHISPER_TEST_HOOKS)
        int32_t flash = -1;
        if (kggml_whisper_test_flash_attn(from_handle(handle), &flash) != KGGML_STATUS_OK) return -1;
        return flash;
#else
        (void) handle;
        return -1;
#endif
    });
}

/**
 * Encoder window (exp_n_audio_ctx, 0 = full) the last decode on `state` (0: the context's own state) of context
 * `handle` ran with (#399), or -1 when test hooks are unavailable.
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestAudioCtx)(JNIEnv *, jclass, jlong handle, jlong state) {
    return jni_guard([&]() -> jint {
#if defined(KGGML_WHISPER_TEST_HOOKS)
        int32_t window = -1;
        if (kggml_whisper_test_audio_ctx(from_handle(handle), state_from_handle(state), &window) != KGGML_STATUS_OK) {
            return -1;
        }
        return window;
#else
        (void) handle;
        (void) state;
        return -1;
#endif
    });
}

/** Live kggml_whisper_state objects in this process, or -1 when test hooks are unavailable. */
JNIEXPORT jlong JNICALL KGGML_JNI(nativeTestLiveStateCount)(JNIEnv *, jclass) {
#if defined(KGGML_WHISPER_TEST_HOOKS)
    return static_cast<jlong>(kggml_whisper_test_live_state_count());
#else
    return -1;
#endif
}

/** Live kggml_whisper_vad handles in this process (#302), or -1 when test hooks are unavailable. */
JNIEXPORT jlong JNICALL KGGML_JNI(nativeTestLiveVadCount)(JNIEnv *, jclass) {
#if defined(KGGML_WHISPER_TEST_HOOKS)
    return static_cast<jlong>(kggml_whisper_test_live_vad_count());
#else
    return -1;
#endif
}

/** whisper_full_with_state() calls in this process (#302), or -1 when test hooks are unavailable. */
JNIEXPORT jlong JNICALL KGGML_JNI(nativeTestFullCallCount)(JNIEnv *, jclass) {
#if defined(KGGML_WHISPER_TEST_HOOKS)
    return static_cast<jlong>(kggml_whisper_test_full_call_count());
#else
    return -1;
#endif
}

/** prompt_tokens the last transcription on `state` passed to whisper.cpp, or null when unavailable. */
JNIEXPORT jintArray JNICALL KGGML_JNI(nativeTestStateLastPrompt)(JNIEnv * env, jclass, jlong state) {
    return static_cast<jintArray>(jni_guard_object([&]() -> jobject {
#if defined(KGGML_WHISPER_TEST_HOOKS)
        kggml_whisper_state * st = state_from_handle(state);
        int32_t needed = 0;
        kggml_status status = kggml_whisper_test_state_last_prompt(st, nullptr, 0, &needed);
        if (status != KGGML_STATUS_OK && status != KGGML_STATUS_BUFFER_TOO_SMALL) return nullptr;
        std::vector<int32_t> tokens(static_cast<size_t>(needed));
        int32_t got = 0;
        if (kggml_whisper_test_state_last_prompt(st, tokens.data(), needed, &got) != KGGML_STATUS_OK) return nullptr;
        jintArray array = env->NewIntArray(got);
        if (array != nullptr && got > 0)
            env->SetIntArrayRegion(array, 0, got, reinterpret_cast<const jint *>(tokens.data()));
        return array;
#else
        (void) env;
        (void) state;
        return nullptr;
#endif
    }));
}

} // extern "C"
