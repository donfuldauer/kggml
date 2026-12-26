// kggml_llama_jni.cpp - JNI bridge between com.donfuldauer.kggml.llama.KggmlLlamaJni (Android + JVM Desktop) and
// the kggml_llama C ABI.
//
// Rules (AGENTS.md §2.4):
//  * Every JNI entry point is extern "C" and runs its body behind jni_guard(), so no C++ exception ever crosses
//    into the JVM. Failures are reported as kggml_status codes, which Kotlin maps onto the typed
//    InferenceException hierarchy of :kggml-core-api.
//  * Token ids are copied into native memory (Get<Type>ArrayRegion) before llama.cpp runs, never pinned: a JNI
//    critical region blocks the GC of the whole process on ART, so it is never held across a decode (#218). scripts/ci/check-jni-critical.sh enforces it.
//  * Text (prompts, grammars, model paths) crosses as raw UTF-8 byte[] rather than jstring, so supplementary
//    characters and embedded bytes are never mangled by JNI's modified UTF-8.
//  * Models, contexts and samplers cross as opaque jlong handles; Kotlin serializes every call on one engine
//    except nativeRequestAbort / nativeAbortRequested, which are lock-free.
//  * This library links kggml_llama (and through it the runtime's shared ggml) dynamically.

#include <jni.h>

#include "kggml_llama.h"

#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_testing.h"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <array>
#include <cstring>
#include <exception>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

// Version selectors for nativeVersionString(); mirrored by KggmlLlamaJni.VERSION_* in Kotlin.
constexpr jint kVersionModule = 0;
constexpr jint kVersionUpstream = 1;
constexpr jint kVersionUpstreamCommit = 2;
constexpr jint kVersionSystemInfo = 3;

// Array layouts; mirrored by KggmlLlamaJni.*_COUNT in Kotlin.
constexpr jsize kModelParamCount = 5;    // backend, gpu_layers, gpu_device, use_mmap, use_mlock
constexpr jsize kModelInfoInts = 11;     // n_vocab, n_ctx_train, n_embd, n_layer, has_encoder, has_decoder, backend,
                                         // uses_gpu, bos, eos, n_pos_max
constexpr jsize kModelInfoLongs = 2;     // size_bytes, n_params
constexpr jsize kContextParamCount = 12; // n_ctx, n_batch, n_ubatch, n_seq_max, n_threads, n_threads_batch,
                                         // flash_attn, embeddings, pooling, type_k, type_v, n_outputs_max
constexpr jsize kSamplerIntCount = 8;    // top_k, repeat_last_n, seed (uint32 bits), dry_allowed_length,
                                         // dry_penalty_last_n, mirostat, n_top_logprobs, grammar_lazy
constexpr jsize kSamplerFloatCount = 16; // temperature, top_p, min_p, repeat_penalty, frequency_penalty,
                                         // presence_penalty, dry_multiplier, dry_base, xtc_probability,
                                         // xtc_threshold, typical_p, top_n_sigma, dynatemp_range,
                                         // dynatemp_exponent, mirostat_tau, mirostat_eta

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

/// Stores a new byte[] with `n` bytes of `data` into `out[0]`.
jint set_byte_array_element(JNIEnv * env, jobjectArray out, const void * data, size_t n) {
    if (n > static_cast<size_t>(INT32_MAX)) return KGGML_STATUS_OUT_OF_MEMORY;
    jbyteArray array = env->NewByteArray(static_cast<jsize>(n));
    if (array == nullptr) return KGGML_STATUS_OUT_OF_MEMORY;
    if (n > 0) env->SetByteArrayRegion(array, 0, static_cast<jsize>(n), static_cast<const jbyte *>(data));
    env->SetObjectArrayElement(out, 0, array);
    env->DeleteLocalRef(array);
    return KGGML_STATUS_OK;
}

/// The shared part of the nativeModelLoad*() entry points: decodes `ints`, runs `load(params, &model)` and stores the
/// model's handle (0 on failure) into `out_handle[0]`.
template <typename Load>
jint load_model(JNIEnv * env, jintArray ints, jlongArray out_handle, const Load & load) {
    if (!has_length(env, ints, kModelParamCount) || !has_length(env, out_handle, 1)) {
        return KGGML_STATUS_INVALID_ARGUMENT;
    }
    std::array<jint, kModelParamCount> v{};
    env->GetIntArrayRegion(ints, 0, kModelParamCount, v.data());
    kggml_llama_model_params params{};
    if (const auto s = kggml_llama_model_default_params(&params); s != KGGML_STATUS_OK) return s;
    params.backend = v[0];
    params.gpu_layers = v[1];
    params.gpu_device = v[2];
    params.use_mmap = v[3];
    params.use_mlock = v[4];
    kggml_llama_model * model = nullptr;
    const kggml_status s = load(&params, &model);
    set_long(env, out_handle, s == KGGML_STATUS_OK ? to_handle(model) : 0);
    return s;
}

} // namespace

#define KGGML_JNI(name) Java_com_donfuldauer_kggml_llama_KggmlLlamaJni_##name

extern "C" {

// ---------------------------------------------------------------------------------------------------------------
// Versions & errors
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT jstring JNICALL KGGML_JNI(nativeVersionString)(JNIEnv * env, jclass, jint which) {
    return static_cast<jstring>(jni_guard_object([&]() -> jobject {
        switch (which) {
            case kVersionModule: return to_ascii_jstring(env, kggml_llama_version());
            case kVersionUpstream: return to_ascii_jstring(env, kggml_llama_upstream_version());
            case kVersionUpstreamCommit: return to_ascii_jstring(env, kggml_llama_upstream_commit());
            case kVersionSystemInfo: return to_ascii_jstring(env, kggml_llama_system_info());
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
        jni_guard_object([&]() -> jobject { return to_ascii_jstring(env, kggml_llama_last_error()); }));
}

// ---------------------------------------------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------------------------------------------

/// `ints`: backend, gpu_layers, gpu_device, use_mmap, use_mlock.
JNIEXPORT jint JNICALL KGGML_JNI(nativeModelLoad)(JNIEnv * env, jclass, jbyteArray path_utf8, jintArray ints,
                                                  jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (path_utf8 == nullptr) return KGGML_STATUS_INVALID_ARGUMENT;
        const Utf8Bytes path(env, path_utf8);
        return load_model(env, ints, out_handle,
                          [&](const kggml_llama_model_params * params, kggml_llama_model ** model) {
                              return kggml_llama_model_load(path.c_str(), params, model);
                          });
    });
}

/// nativeModelLoad for `length` bytes (-1 = to the end) at `offset` of the open descriptor `fd` (#418).
JNIEXPORT jint JNICALL KGGML_JNI(nativeModelLoadFromFd)(JNIEnv * env, jclass, jint fd, jlong offset, jlong length,
                                                        jintArray ints, jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        return load_model(env, ints, out_handle,
                          [&](const kggml_llama_model_params * params, kggml_llama_model ** model) {
                              return kggml_llama_model_load_from_fd(fd, offset, length, params, model);
                          });
    });
}

/// nativeModelLoad for a model in memory (#418). Loads a native copy of `bytes`: a load is far too long for a JNI
/// critical region.
JNIEXPORT jint JNICALL KGGML_JNI(nativeModelLoadFromBytes)(JNIEnv * env, jclass, jbyteArray bytes, jintArray ints,
                                                           jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (bytes == nullptr) return KGGML_STATUS_INVALID_ARGUMENT;
        const jsize size = env->GetArrayLength(bytes);
        std::vector<jbyte> copy(static_cast<size_t>(size));
        env->GetByteArrayRegion(bytes, 0, size, copy.data());
        return load_model(env, ints, out_handle,
                          [&](const kggml_llama_model_params * params, kggml_llama_model ** model) {
                              return kggml_llama_model_load_from_buffer(copy.data(), copy.size(), params, model);
                          });
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeModelFree)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_model_free(from_handle<kggml_llama_model>(handle));
}

// ---------------------------------------------------------------------------------------------------------------
// LoRA adapters (#296)
// ---------------------------------------------------------------------------------------------------------------

/// Loads the adapter at `path_utf8` for `model`; `out_handle[0]` receives the adapter (0 on failure). Reads the whole
/// file: no critical region is held (the path is a copy).
JNIEXPORT jint JNICALL KGGML_JNI(nativeLoraLoad)(JNIEnv * env, jclass, jlong model, jbyteArray path_utf8,
                                                 jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (path_utf8 == nullptr || !has_length(env, out_handle, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const Utf8Bytes path(env, path_utf8);
        kggml_llama_lora * lora = nullptr;
        const kggml_status s = kggml_llama_lora_load(from_handle<kggml_llama_model>(model), path.c_str(), &lora);
        set_long(env, out_handle, s == KGGML_STATUS_OK ? to_handle(lora) : 0);
        return s;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeLoraFree)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_lora_free(from_handle<kggml_llama_lora>(handle));
}

/// `out_longs` = {identity, size_bytes}, `out_floats` = {alpha}.
JNIEXPORT jint JNICALL KGGML_JNI(nativeLoraInfo)(JNIEnv * env, jclass, jlong handle, jlongArray out_longs,
                                                 jfloatArray out_floats) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_longs, 2) || !has_length(env, out_floats, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_llama_lora_info info{};
        const kggml_status s = kggml_llama_lora_get_info(from_handle<const kggml_llama_lora>(handle), &info);
        if (s != KGGML_STATUS_OK) return s;
        const jlong longs[2] = {static_cast<jlong>(info.identity), static_cast<jlong>(info.size_bytes)};
        env->SetLongArrayRegion(out_longs, 0, 2, longs);
        const jfloat floats[1] = {info.alpha};
        env->SetFloatArrayRegion(out_floats, 0, 1, floats);
        return KGGML_STATUS_OK;
    });
}

/// Sets `loras` (adapter handles) with `scales` (same length) on the context; empty arrays clear the set. Both arrays
/// are copied first.
JNIEXPORT jint JNICALL KGGML_JNI(nativeContextSetLoras)(JNIEnv * env, jclass, jlong context, jlongArray loras,
                                                        jfloatArray scales) {
    return jni_guard([&]() -> jint {
        if (loras == nullptr || scales == nullptr) return KGGML_STATUS_INVALID_ARGUMENT;
        const jsize n = env->GetArrayLength(loras);
        if (env->GetArrayLength(scales) != n) return KGGML_STATUS_INVALID_ARGUMENT;
        std::vector<jlong> handles(static_cast<size_t>(n));
        std::vector<float> values(static_cast<size_t>(n));
        if (n > 0) {
            env->GetLongArrayRegion(loras, 0, n, handles.data());
            env->GetFloatArrayRegion(scales, 0, n, values.data());
        }
        std::vector<kggml_llama_lora *> adapters(static_cast<size_t>(n));
        for (size_t i = 0; i < adapters.size(); ++i) adapters[i] = from_handle<kggml_llama_lora>(handles[i]);
        return kggml_llama_context_set_loras(from_handle<kggml_llama_context>(context),
                                             n > 0 ? adapters.data() : nullptr, n > 0 ? values.data() : nullptr, n);
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Speculative decoding (#299)
// ---------------------------------------------------------------------------------------------------------------

/// Links `draft` to `target`; `out_handle[0]` receives the speculative object (0 on failure).
JNIEXPORT jint JNICALL KGGML_JNI(nativeSpeculativeCreate)(JNIEnv * env, jclass, jlong target, jlong draft,
                                                          jint n_draft_max, jfloat p_min, jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_handle, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const kggml_llama_speculative_params params{n_draft_max, p_min};
        kggml_llama_speculative * spec = nullptr;
        const kggml_status s = kggml_llama_speculative_create(from_handle<kggml_llama_context>(target),
                                                              from_handle<kggml_llama_context>(draft), &params, &spec);
        set_long(env, out_handle, s == KGGML_STATUS_OK ? to_handle(spec) : 0);
        return s;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeSpeculativeFree)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_speculative_free(from_handle<kggml_llama_speculative>(handle));
}

/// Hands `tokens[0, count)` (copied out of the Java array first: the draft decodes them) to the speculative object.
JNIEXPORT jint JNICALL KGGML_JNI(nativeSpeculativeSync)(JNIEnv * env, jclass, jlong spec, jintArray tokens,
                                                        jint count) {
    return jni_guard([&]() -> jint {
        if (tokens == nullptr || count < 0 || count > env->GetArrayLength(tokens)) return KGGML_STATUS_INVALID_ARGUMENT;
        static_assert(sizeof(jint) == sizeof(kggml_llama_token), "token ids are int32");
        std::vector<kggml_llama_token> ids(static_cast<size_t>(count));
        if (count > 0) env->GetIntArrayRegion(tokens, 0, count, reinterpret_cast<jint *>(ids.data()));
        return kggml_llama_speculative_sync(from_handle<kggml_llama_speculative>(spec), ids.data(), count);
    });
}

/// One step; the sampled tokens are written back into `out_tokens` (its length is the capacity) and
/// `out_counts` = {count, drafted}. No critical region: the outputs are a native buffer copied out afterwards.
JNIEXPORT jint JNICALL KGGML_JNI(nativeSpeculativeStep)(JNIEnv * env, jclass, jlong spec, jlong sampler, jint pending,
                                                        jint n_past, jint n_max_out, jintArray out_tokens,
                                                        jintArray out_counts) {
    return jni_guard([&]() -> jint {
        if (out_tokens == nullptr || !has_length(env, out_counts, 2)) return KGGML_STATUS_INVALID_ARGUMENT;
        const jsize capacity = env->GetArrayLength(out_tokens);
        std::vector<kggml_llama_token> out(static_cast<size_t>(std::max<jsize>(capacity, 1)));
        int32_t count = 0;
        int32_t drafted = 0;
        const kggml_status s = kggml_llama_speculative_step(from_handle<kggml_llama_speculative>(spec),
                                                            from_handle<kggml_llama_sampler>(sampler), pending, n_past,
                                                            n_max_out, out.data(), capacity, &count, &drafted);
        if (s == KGGML_STATUS_OK && count > 0) {
            env->SetIntArrayRegion(out_tokens, 0, count, reinterpret_cast<const jint *>(out.data()));
        }
        const jint counts[2] = {count, drafted};
        env->SetIntArrayRegion(out_counts, 0, 2, counts);
        return s;
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeModelInfo)(JNIEnv * env, jclass, jlong handle, jintArray out_ints,
                                                  jlongArray out_longs) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_ints, kModelInfoInts) || !has_length(env, out_longs, kModelInfoLongs)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        kggml_llama_model_info info{};
        const kggml_status s = kggml_llama_model_get_info(from_handle<const kggml_llama_model>(handle), &info);
        if (s != KGGML_STATUS_OK) return s;
        const jint ints[kModelInfoInts] = {info.n_vocab,     info.n_ctx_train, info.n_embd,   info.n_layer,
                                           info.has_encoder, info.has_decoder, info.backend,  info.uses_gpu,
                                           info.bos,         info.eos,         info.n_pos_max};
        env->SetIntArrayRegion(out_ints, 0, kModelInfoInts, ints);
        const jlong longs[kModelInfoLongs] = {static_cast<jlong>(info.size_bytes), static_cast<jlong>(info.n_params)};
        env->SetLongArrayRegion(out_longs, 0, kModelInfoLongs, longs);
        return KGGML_STATUS_OK;
    });
}

/// `out[0]` receives llama_model_desc() as UTF-8 bytes.
JNIEXPORT jint JNICALL KGGML_JNI(nativeModelDesc)(JNIEnv * env, jclass, jlong handle, jobjectArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const auto * model = from_handle<const kggml_llama_model>(handle);
        size_t length = 0;
        kggml_status s = kggml_llama_model_desc(model, nullptr, 0, &length);
        if (s != KGGML_STATUS_OK && s != KGGML_STATUS_BUFFER_TOO_SMALL) return s;
        std::vector<char> buffer(length + 1, '\0');
        s = kggml_llama_model_desc(model, buffer.data(), buffer.size(), &length);
        if (s != KGGML_STATUS_OK) return s;
        return set_byte_array_element(env, out, buffer.data(), std::strlen(buffer.data()));
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeTokenIsEog)(JNIEnv *, jclass, jlong model, jint token) {
    return kggml_llama_token_is_eog(from_handle<const kggml_llama_model>(model), token);
}

/// Tokenizes UTF-8 `text`; `out[0]` receives the token ids.
JNIEXPORT jint JNICALL KGGML_JNI(nativeTokenize)(JNIEnv * env, jclass, jlong model, jbyteArray text, jint add_special,
                                                 jint parse_special, jobjectArray out) {
    return jni_guard([&]() -> jint {
        if (text == nullptr || !has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const Utf8Bytes utf8(env, text);
        const auto * m = from_handle<const kggml_llama_model>(model);
        // A token covers at least one byte, plus BOS/EOS: a generous first guess that usually fits.
        std::vector<kggml_llama_token> tokens(utf8.value.size() + 8);
        int32_t count = 0;
        kggml_status s = kggml_llama_tokenize(m, utf8.value.data(), utf8.value.size(), add_special, parse_special,
                                              tokens.data(), static_cast<int32_t>(tokens.size()), &count);
        if (s == KGGML_STATUS_BUFFER_TOO_SMALL && count > 0) {
            tokens.resize(static_cast<size_t>(count));
            s = kggml_llama_tokenize(m, utf8.value.data(), utf8.value.size(), add_special, parse_special, tokens.data(),
                                     static_cast<int32_t>(tokens.size()), &count);
        }
        if (s != KGGML_STATUS_OK) return s;
        jintArray array = env->NewIntArray(count);
        if (array == nullptr) return KGGML_STATUS_OUT_OF_MEMORY;
        if (count > 0) env->SetIntArrayRegion(array, 0, count, reinterpret_cast<const jint *>(tokens.data()));
        env->SetObjectArrayElement(out, 0, array);
        env->DeleteLocalRef(array);
        return KGGML_STATUS_OK;
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeModelIsReranker)(JNIEnv *, jclass, jlong model) {
    return kggml_llama_model_is_reranker(from_handle<const kggml_llama_model>(model));
}

/// The classifier labels as UTF-8 byte arrays (a label is the model author's text, not NewStringUTF()'s encoding).
JNIEXPORT jobjectArray JNICALL KGGML_JNI(nativeClassifierLabels)(JNIEnv * env, jclass, jlong model) {
    return static_cast<jobjectArray>(jni_guard_object([&]() -> jobject {
        const auto * m = from_handle<const kggml_llama_model>(model);
        const int32_t count = kggml_llama_model_n_classifier_labels(m);
        jclass bytes_class = env->FindClass("[B");
        if (bytes_class == nullptr) return nullptr;
        jobjectArray array = env->NewObjectArray(count, bytes_class, nullptr);
        env->DeleteLocalRef(bytes_class);
        if (array == nullptr) return nullptr;
        for (int32_t k = 0; k < count; ++k) {
            const char * label = kggml_llama_model_classifier_label(m, k);
            const auto length = static_cast<jsize>(label != nullptr ? std::strlen(label) : 0);
            jbyteArray bytes = env->NewByteArray(length);
            if (bytes == nullptr) return nullptr;
            if (length > 0) env->SetByteArrayRegion(bytes, 0, length, reinterpret_cast<const jbyte *>(label));
            env->SetObjectArrayElement(array, k, bytes);
            env->DeleteLocalRef(bytes);
        }
        return array;
    }));
}

/// Tokenizes a UTF-8 (query, document) pair in the model's rerank format; `out[0]` receives the token ids.
JNIEXPORT jint JNICALL KGGML_JNI(nativeRerankTokenize)(JNIEnv * env, jclass, jlong model, jbyteArray query,
                                                       jbyteArray document, jobjectArray out) {
    return jni_guard([&]() -> jint {
        if (query == nullptr || document == nullptr || !has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const Utf8Bytes q(env, query);
        const Utf8Bytes d(env, document);
        const auto * m = from_handle<const kggml_llama_model>(model);
        std::vector<kggml_llama_token> tokens(q.value.size() + d.value.size() + 64);
        int32_t count = 0;
        const auto call = [&]() {
            return kggml_llama_rerank_tokenize(m, q.value.data(), q.value.size(), d.value.data(), d.value.size(),
                                               tokens.data(), static_cast<int32_t>(tokens.size()), &count);
        };
        kggml_status s = call();
        if (s == KGGML_STATUS_BUFFER_TOO_SMALL && count > 0) {
            tokens.resize(static_cast<size_t>(count));
            s = call();
        }
        if (s != KGGML_STATUS_OK) return s;
        jintArray array = env->NewIntArray(count);
        if (array == nullptr) return KGGML_STATUS_OUT_OF_MEMORY;
        if (count > 0) env->SetIntArrayRegion(array, 0, count, reinterpret_cast<const jint *>(tokens.data()));
        env->SetObjectArrayElement(out, 0, array);
        env->DeleteLocalRef(array);
        return KGGML_STATUS_OK;
    });
}

/// `out[0]` receives the raw UTF-8 bytes of `token` (possibly an incomplete multi-byte sequence).
JNIEXPORT jint JNICALL KGGML_JNI(nativeTokenToPiece)(JNIEnv * env, jclass, jlong model, jint token, jint special,
                                                     jobjectArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const auto * m = from_handle<const kggml_llama_model>(model);
        char small[64];
        int32_t length = 0;
        kggml_status s = kggml_llama_token_to_piece(m, token, special, small, sizeof(small), &length);
        if (s == KGGML_STATUS_OK) return set_byte_array_element(env, out, small, static_cast<size_t>(length));
        if (s != KGGML_STATUS_BUFFER_TOO_SMALL || length <= 0) return s;
        std::vector<char> big(static_cast<size_t>(length));
        s = kggml_llama_token_to_piece(m, token, special, big.data(), length, &length);
        if (s != KGGML_STATUS_OK) return s;
        return set_byte_array_element(env, out, big.data(), static_cast<size_t>(length));
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------------------------------------------

/// `ints`: n_ctx, n_batch, n_ubatch, n_seq_max, n_threads, n_threads_batch, flash_attn, embeddings, pooling, type_k,
/// type_v, n_outputs_max.
JNIEXPORT jint JNICALL KGGML_JNI(nativeContextCreate)(JNIEnv * env, jclass, jlong model, jintArray ints,
                                                      jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, ints, kContextParamCount) || !has_length(env, out_handle, 1)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        jint v[kContextParamCount] = {};
        env->GetIntArrayRegion(ints, 0, kContextParamCount, v);
        for (int i = 0; i < 4; ++i) {
            if (v[i] < 0) return KGGML_STATUS_INVALID_ARGUMENT;
        }
        if (v[11] < 0) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_llama_context_params params{};
        if (const auto s = kggml_llama_context_default_params(&params); s != KGGML_STATUS_OK) return s;
        params.n_ctx = static_cast<uint32_t>(v[0]);
        params.n_batch = static_cast<uint32_t>(v[1]);
        params.n_ubatch = static_cast<uint32_t>(v[2]);
        params.n_seq_max = static_cast<uint32_t>(v[3]);
        params.n_threads = v[4];
        params.n_threads_batch = v[5];
        params.flash_attn = v[6];
        params.embeddings = v[7];
        params.pooling = v[8];
        params.type_k = v[9];
        params.type_v = v[10];
        params.n_outputs_max = static_cast<uint32_t>(v[11]);
        kggml_llama_context * context = nullptr;
        const kggml_status s = kggml_llama_context_create(from_handle<kggml_llama_model>(model), &params, &context);
        set_long(env, out_handle, s == KGGML_STATUS_OK ? to_handle(context) : 0);
        return s;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeContextFree)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_context_free(from_handle<kggml_llama_context>(handle));
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeContextNCtx)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        uint32_t n_ctx = 0;
        const kggml_status s = kggml_llama_context_n_ctx(from_handle<const kggml_llama_context>(handle), &n_ctx);
        set_int(env, out, n_ctx > static_cast<uint32_t>(INT32_MAX) ? INT32_MAX : static_cast<jint>(n_ctx));
        return s;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeRequestAbort)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_request_abort(from_handle<kggml_llama_context>(handle));
}

JNIEXPORT void JNICALL KGGML_JNI(nativeClearAbort)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_clear_abort(from_handle<kggml_llama_context>(handle));
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeAbortRequested)(JNIEnv *, jclass, jlong handle) {
    return kggml_llama_abort_requested(from_handle<const kggml_llama_context>(handle));
}

/// Decodes tokens[offset, offset + count), copied into native memory first so no JNI critical region is held during
/// the (possibly seconds-long) decode (#218).
JNIEXPORT jint JNICALL KGGML_JNI(nativeDecode)(JNIEnv * env, jclass, jlong handle, jintArray tokens, jint offset,
                                               jint count, jint pos0, jint seq_id, jint logits_last) {
    return jni_guard([&]() -> jint {
        if (tokens == nullptr || offset < 0 || count <= 0) return KGGML_STATUS_INVALID_ARGUMENT;
        if (static_cast<int64_t>(offset) + count > env->GetArrayLength(tokens)) return KGGML_STATUS_INVALID_ARGUMENT;
        static_assert(sizeof(jint) == sizeof(kggml_llama_token), "token ids are int32");
        std::vector<kggml_llama_token> ids(static_cast<size_t>(count));
        env->GetIntArrayRegion(tokens, offset, count, reinterpret_cast<jint *>(ids.data()));
        return kggml_llama_decode(from_handle<kggml_llama_context>(handle), ids.data(), count, pos0, seq_id,
                                  logits_last);
    });
}

/// kggml_llama_decode_batch() on three arrays of the same length (copied into native memory: #218).
JNIEXPORT jint JNICALL KGGML_JNI(nativeDecodeBatch)(JNIEnv * env, jclass, jlong handle, jintArray tokens,
                                                    jintArray seq_ids, jintArray outputs) {
    return jni_guard([&]() -> jint {
        if (tokens == nullptr || seq_ids == nullptr || outputs == nullptr) return KGGML_STATUS_INVALID_ARGUMENT;
        static_assert(sizeof(jint) == sizeof(kggml_llama_token), "token ids are int32");
        const jsize count = env->GetArrayLength(tokens);
        if (count <= 0 || env->GetArrayLength(seq_ids) != count || env->GetArrayLength(outputs) != count) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const auto copy = [&](jintArray from) {
            std::vector<int32_t> values(static_cast<size_t>(count));
            env->GetIntArrayRegion(from, 0, count, reinterpret_cast<jint *>(values.data()));
            return values;
        };
        const std::vector<int32_t> ids = copy(tokens);
        const std::vector<int32_t> seqs = copy(seq_ids);
        const std::vector<int32_t> flags = copy(outputs);
        return kggml_llama_decode_batch(from_handle<kggml_llama_context>(handle), ids.data(), seqs.data(), flags.data(),
                                        count);
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeMemorySeqCp)(JNIEnv *, jclass, jlong handle, jint seq_src, jint seq_dst) {
    return jni_guard([&]() -> jint {
        return kggml_llama_memory_seq_cp(from_handle<kggml_llama_context>(handle), seq_src, seq_dst);
    });
}

/// kggml_llama_score() on `tokens` (copied into native memory, no critical region during the decode: #218). The
/// rows are computed into native buffers and copied into the caller-sized output arrays afterwards (n_rows =
/// tokens.length - first_scored + 1 entries in out_token_logprobs, n_rows * top_k in out_top_*, n_rows * n_queries in
/// out_query_logprobs; `queries` holds n_rows * n_queries ids).
JNIEXPORT jint JNICALL KGGML_JNI(nativeScore)(JNIEnv * env, jclass, jlong handle, jintArray tokens, jint seq_id,
                                              jint first_scored, jint top_k, jintArray queries, jint n_queries,
                                              jfloatArray out_token_logprobs, jintArray out_top_tokens,
                                              jfloatArray out_top_logprobs, jfloatArray out_query_logprobs) {
    return jni_guard([&]() -> jint {
        if (tokens == nullptr || queries == nullptr || out_token_logprobs == nullptr || out_top_tokens == nullptr ||
            out_top_logprobs == nullptr || out_query_logprobs == nullptr) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const jsize count = env->GetArrayLength(tokens);
        if (count <= 0 || first_scored < 1 || first_scored > count || top_k < 0 || n_queries < 0) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const int64_t rows = static_cast<int64_t>(count) - first_scored + 1;
        const int64_t top = rows * top_k;
        const int64_t asked = rows * n_queries;
        if (top > INT32_MAX || asked > INT32_MAX || env->GetArrayLength(out_token_logprobs) != rows ||
            env->GetArrayLength(out_top_tokens) != top || env->GetArrayLength(out_top_logprobs) != top ||
            env->GetArrayLength(queries) != asked || env->GetArrayLength(out_query_logprobs) != asked) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        static_assert(sizeof(jint) == sizeof(kggml_llama_token), "token ids are int32");
        std::vector<kggml_llama_token> ids(static_cast<size_t>(count));
        env->GetIntArrayRegion(tokens, 0, count, reinterpret_cast<jint *>(ids.data()));
        std::vector<kggml_llama_token> asked_ids(static_cast<size_t>(asked));
        if (asked > 0) {
            env->GetIntArrayRegion(queries, 0, static_cast<jsize>(asked), reinterpret_cast<jint *>(asked_ids.data()));
        }
        std::vector<float> token_logprobs(static_cast<size_t>(rows));
        std::vector<kggml_llama_token> top_tokens(static_cast<size_t>(top));
        std::vector<float> top_logprobs(static_cast<size_t>(top));
        std::vector<float> query_logprobs(static_cast<size_t>(asked));
        const kggml_status s = kggml_llama_score(
            from_handle<kggml_llama_context>(handle), ids.data(), count, seq_id, first_scored, top_k, asked_ids.data(),
            n_queries, token_logprobs.data(), top_tokens.data(), top_logprobs.data(), query_logprobs.data());
        if (s != KGGML_STATUS_OK) return s;
        env->SetFloatArrayRegion(out_token_logprobs, 0, static_cast<jsize>(rows), token_logprobs.data());
        if (top > 0) {
            env->SetIntArrayRegion(out_top_tokens, 0, static_cast<jsize>(top),
                                   reinterpret_cast<const jint *>(top_tokens.data()));
            env->SetFloatArrayRegion(out_top_logprobs, 0, static_cast<jsize>(top), top_logprobs.data());
        }
        if (asked > 0) {
            env->SetFloatArrayRegion(out_query_logprobs, 0, static_cast<jsize>(asked), query_logprobs.data());
        }
        return KGGML_STATUS_OK;
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeMemorySeqRm)(JNIEnv *, jclass, jlong handle, jint seq_id, jint p0, jint p1) {
    return jni_guard(
        [&]() -> jint { return kggml_llama_memory_seq_rm(from_handle<kggml_llama_context>(handle), seq_id, p0, p1); });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeMemoryClear)(JNIEnv *, jclass, jlong handle) {
    return jni_guard([&]() -> jint { return kggml_llama_memory_clear(from_handle<kggml_llama_context>(handle)); });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeMemorySeqPosMax)(JNIEnv * env, jclass, jlong handle, jint seq_id,
                                                        jintArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t pos = -1;
        const kggml_status s = kggml_llama_memory_seq_pos_max(from_handle<kggml_llama_context>(handle), seq_id, &pos);
        set_int(env, out, pos);
        return s;
    });
}

/// `out[0]` = 1 if kggml_llama_memory_seq_shift() is supported on the context (#290).
JNIEXPORT jint JNICALL KGGML_JNI(nativeContextCanShift)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t can_shift = 0;
        const kggml_status s =
            kggml_llama_context_can_shift(from_handle<const kggml_llama_context>(handle), &can_shift);
        set_int(env, out, can_shift);
        return s;
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeMemorySeqShift)(JNIEnv *, jclass, jlong handle, jint seq_id, jint n_keep,
                                                       jint n_discard) {
    return jni_guard([&]() -> jint {
        return kggml_llama_memory_seq_shift(from_handle<kggml_llama_context>(handle), seq_id, n_keep, n_discard);
    });
}

/// kggml_llama_embed_batch() on `tokens` and `seq_lengths`, copied into native memory first (no critical region during
/// the decode: #218).
JNIEXPORT jint JNICALL KGGML_JNI(nativeEmbedBatch)(JNIEnv * env, jclass, jlong handle, jintArray tokens,
                                                   jintArray seq_lengths) {
    return jni_guard([&]() -> jint {
        if (tokens == nullptr || seq_lengths == nullptr) return KGGML_STATUS_INVALID_ARGUMENT;
        static_assert(sizeof(jint) == sizeof(kggml_llama_token), "token ids are int32");
        const jsize n_tokens = env->GetArrayLength(tokens);
        const jsize n_seqs = env->GetArrayLength(seq_lengths);
        std::vector<kggml_llama_token> ids(static_cast<size_t>(n_tokens));
        std::vector<int32_t> lengths(static_cast<size_t>(n_seqs));
        if (n_tokens > 0) env->GetIntArrayRegion(tokens, 0, n_tokens, reinterpret_cast<jint *>(ids.data()));
        if (n_seqs > 0) env->GetIntArrayRegion(seq_lengths, 0, n_seqs, reinterpret_cast<jint *>(lengths.data()));
        return kggml_llama_embed_batch(from_handle<kggml_llama_context>(handle), ids.data(), n_tokens, lengths.data(),
                                       n_seqs);
    });
}

/// `out[0]` receives the (optionally L2-normalized) embedding of `seq_id` as a float[].
JNIEXPORT jint JNICALL KGGML_JNI(nativeGetEmbeddings)(JNIEnv * env, jclass, jlong handle, jint seq_id, jint normalize,
                                                      jobjectArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        auto * context = from_handle<kggml_llama_context>(handle);
        int32_t count = 0;
        kggml_status s = kggml_llama_get_embeddings(context, seq_id, normalize, nullptr, 0, &count);
        if (s != KGGML_STATUS_BUFFER_TOO_SMALL && s != KGGML_STATUS_OK) return s;
        std::vector<float> values(static_cast<size_t>(count > 0 ? count : 0));
        s = kggml_llama_get_embeddings(context, seq_id, normalize, values.data(), count, &count);
        if (s != KGGML_STATUS_OK) return s;
        jfloatArray array = env->NewFloatArray(count);
        if (array == nullptr) return KGGML_STATUS_OUT_OF_MEMORY;
        if (count > 0) env->SetFloatArrayRegion(array, 0, count, values.data());
        env->SetObjectArrayElement(out, 0, array);
        env->DeleteLocalRef(array);
        return KGGML_STATUS_OK;
    });
}

/// Serializes the state of `seq_id` (< 0 = whole context) into a new byte[] stored in `out[0]`.
JNIEXPORT jint JNICALL KGGML_JNI(nativeStateSave)(JNIEnv * env, jclass, jlong handle, jint seq_id, jobjectArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        auto * context = from_handle<kggml_llama_context>(handle);
        size_t size = 0;
        kggml_status s = kggml_llama_state_size(context, seq_id, &size);
        if (s != KGGML_STATUS_OK) return s;
        if (size > static_cast<size_t>(INT32_MAX)) return KGGML_STATUS_OUT_OF_MEMORY; // Java arrays are int-indexed
        std::vector<uint8_t> buffer(size);
        size_t written = 0;
        s = kggml_llama_state_save(context, seq_id, buffer.data(), buffer.size(), &written);
        if (s != KGGML_STATUS_OK) return s;
        return set_byte_array_element(env, out, buffer.data(), written);
    });
}

/// Restores a state from `data` (copied out of the Java heap first: llama.cpp may allocate while reading it).
JNIEXPORT jint JNICALL KGGML_JNI(nativeStateLoad)(JNIEnv * env, jclass, jlong handle, jint seq_id, jbyteArray data) {
    return jni_guard([&]() -> jint {
        if (data == nullptr) return KGGML_STATUS_INVALID_ARGUMENT;
        const jsize n = env->GetArrayLength(data);
        std::vector<uint8_t> bytes(static_cast<size_t>(n));
        if (n > 0) env->GetByteArrayRegion(data, 0, n, reinterpret_cast<jbyte *>(bytes.data()));
        return kggml_llama_state_load(from_handle<kggml_llama_context>(handle), seq_id, bytes.data(), bytes.size());
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Sampler
// ---------------------------------------------------------------------------------------------------------------

/// `ints` / `floats`: see kSamplerIntCount / kSamplerFloatCount. Grammar strings are UTF-8. `bias_tokens` /
/// `bias_values`: the logit biases (same length). `breakers_utf8`: the DRY sequence breakers as UTF-8, null = llama.cpp's
/// defaults. `trigger_patterns_utf8` / `trigger_tokens` / `grammar_prefill`: the lazy-grammar triggers and the grammar
/// prefill (#408). Everything is copied before kggml_llama_sampler_create() runs (no critical regions).
JNIEXPORT jint JNICALL KGGML_JNI(nativeSamplerCreate)(JNIEnv * env, jclass, jlong model, jintArray ints,
                                                      jfloatArray floats, jbyteArray grammar_utf8, jbyteArray root_utf8,
                                                      jintArray bias_tokens, jfloatArray bias_values,
                                                      jobjectArray breakers_utf8, jobjectArray trigger_patterns_utf8,
                                                      jintArray trigger_tokens, jintArray grammar_prefill,
                                                      jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, ints, kSamplerIntCount) || !has_length(env, floats, kSamplerFloatCount) ||
            !has_length(env, out_handle, 1) || bias_tokens == nullptr || bias_values == nullptr ||
            trigger_patterns_utf8 == nullptr || trigger_tokens == nullptr || grammar_prefill == nullptr) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const jsize n_bias = env->GetArrayLength(bias_tokens);
        if (env->GetArrayLength(bias_values) != n_bias) return KGGML_STATUS_INVALID_ARGUMENT;
        jint iv[kSamplerIntCount] = {};
        jfloat fv[kSamplerFloatCount] = {};
        env->GetIntArrayRegion(ints, 0, kSamplerIntCount, iv);
        env->GetFloatArrayRegion(floats, 0, kSamplerFloatCount, fv);
        const Utf8Bytes grammar(env, grammar_utf8);
        const Utf8Bytes root(env, root_utf8);

        std::vector<jint> bias_ids(static_cast<size_t>(n_bias));
        std::vector<jfloat> bias_amounts(static_cast<size_t>(n_bias));
        if (n_bias > 0) {
            env->GetIntArrayRegion(bias_tokens, 0, n_bias, bias_ids.data());
            env->GetFloatArrayRegion(bias_values, 0, n_bias, bias_amounts.data());
        }
        std::vector<kggml_llama_logit_bias> biases(static_cast<size_t>(n_bias));
        for (size_t i = 0; i < biases.size(); ++i)
            biases[i] = kggml_llama_logit_bias{static_cast<kggml_llama_token>(bias_ids[i]), bias_amounts[i]};

        std::vector<std::string> breakers;
        if (breakers_utf8 != nullptr) {
            const jsize n = env->GetArrayLength(breakers_utf8);
            breakers.reserve(static_cast<size_t>(n));
            for (jsize i = 0; i < n; ++i) {
                auto * element = static_cast<jbyteArray>(env->GetObjectArrayElement(breakers_utf8, i));
                if (element == nullptr) return KGGML_STATUS_INVALID_ARGUMENT;
                const Utf8Bytes breaker(env, element);
                env->DeleteLocalRef(element);
                breakers.push_back(breaker.value);
            }
        }
        std::vector<const char *> breaker_ptrs;
        breaker_ptrs.reserve(breakers.size());
        for (const auto & b : breakers) breaker_ptrs.push_back(b.c_str());

        const jsize n_patterns = env->GetArrayLength(trigger_patterns_utf8);
        std::vector<std::string> patterns;
        patterns.reserve(static_cast<size_t>(n_patterns));
        for (jsize i = 0; i < n_patterns; ++i) {
            auto * element = static_cast<jbyteArray>(env->GetObjectArrayElement(trigger_patterns_utf8, i));
            if (element == nullptr) return KGGML_STATUS_INVALID_ARGUMENT;
            const Utf8Bytes pattern(env, element);
            env->DeleteLocalRef(element);
            if (pattern.value.find('\0') != std::string::npos) return KGGML_STATUS_INVALID_ARGUMENT;
            patterns.push_back(pattern.value);
        }
        std::vector<const char *> pattern_ptrs;
        pattern_ptrs.reserve(patterns.size());
        for (const auto & p : patterns) pattern_ptrs.push_back(p.c_str());
        const auto read_tokens = [env](jintArray array) {
            std::vector<jint> ids(static_cast<size_t>(env->GetArrayLength(array)));
            if (!ids.empty()) env->GetIntArrayRegion(array, 0, static_cast<jsize>(ids.size()), ids.data());
            return std::vector<kggml_llama_token>(ids.begin(), ids.end());
        };
        const std::vector<kggml_llama_token> trigger_ids = read_tokens(trigger_tokens);
        const std::vector<kggml_llama_token> prefill_ids = read_tokens(grammar_prefill);

        kggml_llama_sampler_params params{};
        if (const auto s = kggml_llama_sampler_default_params(&params); s != KGGML_STATUS_OK) return s;
        params.top_k = iv[0];
        params.repeat_last_n = iv[1];
        params.seed = static_cast<uint32_t>(iv[2]);
        params.dry_allowed_length = iv[3];
        params.dry_penalty_last_n = iv[4];
        params.mirostat = iv[5];
        params.n_top_logprobs = iv[6];
        params.grammar_lazy = iv[7];
        params.grammar_trigger_patterns = pattern_ptrs.empty() ? nullptr : pattern_ptrs.data();
        params.n_grammar_trigger_patterns = static_cast<int32_t>(pattern_ptrs.size());
        params.grammar_trigger_tokens = trigger_ids.empty() ? nullptr : trigger_ids.data();
        params.n_grammar_trigger_tokens = static_cast<int32_t>(trigger_ids.size());
        params.grammar_prefill = prefill_ids.empty() ? nullptr : prefill_ids.data();
        params.n_grammar_prefill = static_cast<int32_t>(prefill_ids.size());
        params.temperature = fv[0];
        params.top_p = fv[1];
        params.min_p = fv[2];
        params.repeat_penalty = fv[3];
        params.frequency_penalty = fv[4];
        params.presence_penalty = fv[5];
        params.dry_multiplier = fv[6];
        params.dry_base = fv[7];
        params.xtc_probability = fv[8];
        params.xtc_threshold = fv[9];
        params.typical_p = fv[10];
        params.top_n_sigma = fv[11];
        params.dynatemp_range = fv[12];
        params.dynatemp_exponent = fv[13];
        params.mirostat_tau = fv[14];
        params.mirostat_eta = fv[15];
        params.grammar = grammar.c_str();
        params.grammar_root = root.c_str();
        params.logit_bias = biases.empty() ? nullptr : biases.data();
        params.n_logit_bias = n_bias;
        const char * no_breaker = nullptr; // an explicit empty list: non-NULL with count 0 (NULL = the defaults)
        if (breakers_utf8 != nullptr) {
            params.dry_sequence_breakers = breaker_ptrs.empty() ? &no_breaker : breaker_ptrs.data();
            params.n_dry_sequence_breakers = static_cast<int32_t>(breaker_ptrs.size());
        }
        kggml_llama_sampler * sampler = nullptr;
        const kggml_status s =
            kggml_llama_sampler_create(from_handle<const kggml_llama_model>(model), &params, &sampler);
        set_long(env, out_handle, s == KGGML_STATUS_OK ? to_handle(sampler) : 0);
        return s;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeSamplerFree)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_sampler_free(from_handle<kggml_llama_sampler>(handle));
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeSamplerSample)(JNIEnv * env, jclass, jlong sampler, jlong context, jint idx,
                                                      jintArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        kggml_llama_token token = -1;
        const kggml_status s = kggml_llama_sampler_sample(from_handle<kggml_llama_sampler>(sampler),
                                                          from_handle<kggml_llama_context>(context), idx, &token);
        set_int(env, out, token);
        return s;
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeSamplerAccept)(JNIEnv *, jclass, jlong sampler, jint token, jint apply_grammar) {
    return jni_guard([&]() -> jint {
        return kggml_llama_sampler_accept(from_handle<kggml_llama_sampler>(sampler), token, apply_grammar);
    });
}

/// Accepts `tokens[offset, offset + count)` (copied out of the Java array first).
JNIEXPORT jint JNICALL KGGML_JNI(nativeSamplerAcceptTokens)(JNIEnv * env, jclass, jlong sampler, jintArray tokens,
                                                            jint offset, jint count, jint apply_grammar) {
    return jni_guard([&]() -> jint {
        if (tokens == nullptr || offset < 0 || count < 0 ||
            static_cast<int64_t>(offset) + count > env->GetArrayLength(tokens)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        static_assert(sizeof(jint) == sizeof(kggml_llama_token), "token ids are int32");
        std::vector<kggml_llama_token> ids(static_cast<size_t>(count));
        if (count > 0) env->GetIntArrayRegion(tokens, offset, count, reinterpret_cast<jint *>(ids.data()));
        return kggml_llama_sampler_accept_tokens(from_handle<kggml_llama_sampler>(sampler), ids.data(), count,
                                                 apply_grammar);
    });
}

/// Log-probabilities of sample `record`: `out_logprob[0]`, the alternatives in `out_tokens` / `out_logprobs` (equal
/// lengths, the capacity), their number in `out_count[0]` (also on BUFFER_TOO_SMALL).
JNIEXPORT jint JNICALL KGGML_JNI(nativeSamplerLogprobs)(JNIEnv * env, jclass, jlong sampler, jint record,
                                                        jfloatArray out_logprob, jintArray out_tokens,
                                                        jfloatArray out_logprobs, jintArray out_count) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_logprob, 1) || !has_length(env, out_count, 1) || out_tokens == nullptr ||
            out_logprobs == nullptr) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const jsize capacity = env->GetArrayLength(out_tokens);
        if (env->GetArrayLength(out_logprobs) != capacity) return KGGML_STATUS_INVALID_ARGUMENT;
        std::vector<kggml_llama_token> tokens(static_cast<size_t>(capacity));
        std::vector<float> logprobs(static_cast<size_t>(capacity));
        float logprob = 0.0f;
        int32_t count = 0;
        const kggml_status s = kggml_llama_sampler_get_logprobs(
            from_handle<const kggml_llama_sampler>(sampler), record, &logprob, capacity > 0 ? tokens.data() : nullptr,
            capacity > 0 ? logprobs.data() : nullptr, capacity, &count);
        set_int(env, out_count, count);
        if (s != KGGML_STATUS_OK) return s;
        env->SetFloatArrayRegion(out_logprob, 0, 1, &logprob);
        if (count > 0) {
            env->SetIntArrayRegion(out_tokens, 0, count, reinterpret_cast<const jint *>(tokens.data()));
            env->SetFloatArrayRegion(out_logprobs, 0, count, logprobs.data());
        }
        return KGGML_STATUS_OK;
    });
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeSamplerReset)(JNIEnv *, jclass, jlong sampler) {
    return jni_guard([&]() -> jint { return kggml_llama_sampler_reset(from_handle<kggml_llama_sampler>(sampler)); });
}

// ---------------------------------------------------------------------------------------------------------------
// Chat templates
// ---------------------------------------------------------------------------------------------------------------

/// `out[0]` receives the model's tokenizer.chat_template as UTF-8 bytes, `out_present[0]` 1 if the GGUF has one.
JNIEXPORT jint JNICALL KGGML_JNI(nativeModelChatTemplate)(JNIEnv * env, jclass, jlong model, jobjectArray out,
                                                          jintArray out_present) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, 1) || !has_length(env, out_present, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const auto * m = from_handle<const kggml_llama_model>(model);
        size_t length = 0;
        int32_t present = 0;
        kggml_status s = kggml_llama_model_chat_template(m, nullptr, 0, &length, &present);
        if (s != KGGML_STATUS_OK && s != KGGML_STATUS_BUFFER_TOO_SMALL) return s;
        set_int(env, out_present, present != 0 ? 1 : 0);
        if (present == 0) return KGGML_STATUS_OK;
        std::vector<char> buffer(length + 1, '\0'); // room for a NUL, should the C ABI write one
        s = kggml_llama_model_chat_template(m, buffer.data(), buffer.size(), &length, &present);
        if (s != KGGML_STATUS_OK) return s;
        return set_byte_array_element(env, out, buffer.data(), length < buffer.size() ? length : buffer.size());
    });
}

/// Parses a chat template; `source_utf8` (null = the model's own template) is copied and passed with its length.
JNIEXPORT jint JNICALL KGGML_JNI(nativeChatTemplateInit)(JNIEnv * env, jclass, jlong model, jbyteArray source_utf8,
                                                         jint kind, jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_handle, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const Utf8Bytes source(env, source_utf8);
        kggml_llama_chat_template * tmpl = nullptr;
        const kggml_status s =
            kggml_llama_chat_template_init(from_handle<const kggml_llama_model>(model), source.c_str(),
                                           source.present ? source.value.size() : 0, kind, &tmpl);
        set_long(env, out_handle, s == KGGML_STATUS_OK ? to_handle(tmpl) : 0);
        return s;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeChatTemplateFree)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_chat_template_free(from_handle<kggml_llama_chat_template>(handle));
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeChatTemplateIsJinja)(JNIEnv * env, jclass, jlong handle, jintArray out) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t is_jinja = 0;
        const kggml_status s =
            kggml_llama_chat_template_is_jinja(from_handle<const kggml_llama_chat_template>(handle), &is_jinja);
        set_int(env, out, is_jinja);
        return s;
    });
}

/**
 * Renders a conversation: `roles[i]` is a KGGML_LLAMA_CHAT_ROLE_* value and `contents[i]` the UTF-8 content of
 * message i. Contents are copied into native memory (GetByteArrayRegion, never pinned: no JNI critical region) and
 * passed with their exact length. `out[0]` receives the rendered prompt as UTF-8 bytes (apply, then result: the
 * template renders once).
 */
JNIEXPORT jint JNICALL KGGML_JNI(nativeChatTemplateApply)(JNIEnv * env, jclass, jlong handle, jintArray roles,
                                                          jobjectArray contents, jobjectArray reasonings,
                                                          jint add_generation_prompt, jint enable_thinking,
                                                          jbyteArray variables_utf8, jobjectArray out) {
    return jni_guard([&]() -> jint {
        if (roles == nullptr || contents == nullptr || !has_length(env, out, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const jsize n = env->GetArrayLength(contents);
        if (env->GetArrayLength(roles) != n) return KGGML_STATUS_INVALID_ARGUMENT;
        if (reasonings == nullptr || env->GetArrayLength(reasonings) != n) return KGGML_STATUS_INVALID_ARGUMENT;
        std::vector<jint> role_values(static_cast<size_t>(n));
        if (n > 0) env->GetIntArrayRegion(roles, 0, n, role_values.data());
        std::vector<std::string> texts;
        texts.reserve(static_cast<size_t>(n));
        for (jsize i = 0; i < n; ++i) {
            auto * element = static_cast<jbyteArray>(env->GetObjectArrayElement(contents, i));
            if (element == nullptr) return KGGML_STATUS_INVALID_ARGUMENT;
            texts.push_back(Utf8Bytes(env, element).value);
            env->DeleteLocalRef(element);
        }
        // A null element is a message without reasoning (#407).
        std::vector<Utf8Bytes> reasoning_texts;
        reasoning_texts.reserve(static_cast<size_t>(n));
        for (jsize i = 0; i < n; ++i) {
            auto * element = static_cast<jbyteArray>(env->GetObjectArrayElement(reasonings, i));
            reasoning_texts.emplace_back(env, element);
            if (element != nullptr) env->DeleteLocalRef(element);
        }
        std::vector<kggml_llama_chat_message> messages(static_cast<size_t>(n));
        for (size_t k = 0; k < messages.size(); ++k) {
            messages[k].role = role_values[k];
            messages[k].content = texts[k].data();
            messages[k].content_len = texts[k].size();
            messages[k].reasoning = reasoning_texts[k].present ? reasoning_texts[k].value.data() : nullptr;
            messages[k].reasoning_len = reasoning_texts[k].present ? reasoning_texts[k].value.size() : 0;
        }
        const Utf8Bytes variables(env, variables_utf8);
        auto * tmpl = from_handle<kggml_llama_chat_template>(handle);
        size_t length = 0;
        kggml_status s = kggml_llama_chat_template_apply(
            tmpl, messages.empty() ? nullptr : messages.data(), static_cast<int32_t>(n), add_generation_prompt,
            enable_thinking, variables.c_str(), variables.present ? variables.value.size() : 0, &length);
        if (s != KGGML_STATUS_OK) return s;
        std::vector<char> buffer(length + 1, '\0'); // room for a NUL, should the C ABI write one
        s = kggml_llama_chat_template_result(tmpl, buffer.data(), buffer.size(), &length);
        if (s != KGGML_STATUS_OK) return s;
        return set_byte_array_element(env, out, buffer.data(), length < buffer.size() ? length : buffer.size());
    });
}

/// Names of llama.cpp's builtin chat templates (ASCII), or null on failure.
JNIEXPORT jobjectArray JNICALL KGGML_JNI(nativeChatBuiltinTemplates)(JNIEnv * env, jclass) {
    return static_cast<jobjectArray>(jni_guard_object([&]() -> jobject {
        int32_t count = 0;
        kggml_status s = kggml_llama_chat_builtin_templates(nullptr, 0, &count);
        if ((s != KGGML_STATUS_OK && s != KGGML_STATUS_BUFFER_TOO_SMALL) || count < 0) return nullptr;
        std::vector<const char *> names(static_cast<size_t>(count), nullptr);
        if (count > 0) {
            s = kggml_llama_chat_builtin_templates(names.data(), count, &count);
            if (s != KGGML_STATUS_OK) return nullptr;
            names.resize(static_cast<size_t>(count));
        }
        jclass string_class = env->FindClass("java/lang/String");
        if (string_class == nullptr) return nullptr;
        jobjectArray array = env->NewObjectArray(static_cast<jsize>(names.size()), string_class, nullptr);
        env->DeleteLocalRef(string_class);
        if (array == nullptr) return nullptr;
        for (size_t k = 0; k < names.size(); ++k) {
            jstring name = to_ascii_jstring(env, names[k]);
            if (name == nullptr) return nullptr;
            env->SetObjectArrayElement(array, static_cast<jsize>(k), name);
            env->DeleteLocalRef(name);
        }
        return array;
    }));
}

// ---------------------------------------------------------------------------------------------------------------
// Test hooks (KGGML_LLAMA_TEST_HOOKS builds only; release libraries report "unavailable")
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT jboolean JNICALL KGGML_JNI(nativeTestHooksAvailable)(JNIEnv *, jclass) {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

/// Live kggml_llama models / contexts / samplers / chat templates in this process, or -1 when unavailable.
JNIEXPORT jlong JNICALL KGGML_JNI(nativeTestLiveObjects)(JNIEnv *, jclass) {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    return kggml_llama_test_live_objects();
#else
    return -1;
#endif
}

/// Abort-callback polls llama.cpp made on the context since it was created, or -1 when unavailable.
JNIEXPORT jlong JNICALL KGGML_JNI(nativeTestAbortPollCount)(JNIEnv *, jclass, jlong handle) {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    int64_t polls = -1;
    if (kggml_llama_test_abort_poll_count(from_handle<const kggml_llama_context>(handle), &polls) != KGGML_STATUS_OK) {
        return -1;
    }
    return polls;
#else
    (void) handle;
    return -1;
#endif
}

/// Makes the context request abort on itself after `n` further abort polls (-1 disarms). Returns a status.
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestAbortAfterPolls)(JNIEnv *, jclass, jlong handle, jint n) {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    return kggml_llama_test_abort_after_polls(from_handle<kggml_llama_context>(handle), n);
#else
    (void) handle;
    (void) n;
    return KGGML_STATUS_BACKEND_UNAVAILABLE;
#endif
}

/// Marks the context as unable to shift (#290). Returns a status (BACKEND_UNAVAILABLE without test hooks).
JNIEXPORT jint JNICALL KGGML_JNI(nativeTestForceNoShift)(JNIEnv *, jclass, jlong handle) {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    return kggml_llama_test_force_no_shift(from_handle<kggml_llama_context>(handle));
#else
    (void) handle;
    return KGGML_STATUS_BACKEND_UNAVAILABLE;
#endif
}

} // extern "C"
