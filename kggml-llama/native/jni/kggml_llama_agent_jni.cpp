// kggml_llama_agent_jni.cpp - JNI bridge between com.donfuldauer.kggml.llama.agent.KggmlLlamaAgentJni (Android + JVM
// Desktop) and the kggml_llama_agent C ABI of the agent add-on (#407): chat templates rendered and replies parsed by
// llama.cpp's chat layer.
//
// Rules (AGENTS.md §2.4), as in kggml_llama_jni.cpp:
//  * Every JNI entry point is extern "C" and runs its body behind jni_guard(), so no C++ exception ever crosses
//    into the JVM. Failures are reported as kggml_status codes (details: nativeLastError, the add-on's own last error).
//  * Text crosses as raw UTF-8 byte[] rather than jstring, copied (Get/SetByteArrayRegion), never pinned.
//  * Models are the engine's (kggml_llama_jni) jlong handles; templates and sessions are this library's. Kotlin
//    serializes every call on one engine.
//  * This library links kggml_llama_agent, and through it kggml_llama and the runtime's shared ggml, dynamically.

#include <jni.h>

#include "kggml_llama_agent.h"

#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "agent/kggml_llama_agent_testing.h"
#endif

#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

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

/// Copies a Java byte[] holding UTF-8 into a std::string; `present` is false for null.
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

bool has_length(JNIEnv * env, jarray array, jsize n) {
    return array != nullptr && env->GetArrayLength(array) >= n;
}

void set_long(JNIEnv * env, jlongArray out, jlong value) {
    env->SetLongArrayRegion(out, 0, 1, &value);
}

/// `text` as a new byte[], or null when the JVM is out of memory (an OutOfMemoryError is pending).
jbyteArray to_bytes(JNIEnv * env, const std::string & text) {
    const auto n = static_cast<jsize>(text.size());
    jbyteArray bytes = env->NewByteArray(n);
    if (bytes != nullptr && n > 0) env->SetByteArrayRegion(bytes, 0, n, reinterpret_cast<const jbyte *>(text.data()));
    return bytes;
}

using PartGetter = kggml_status (*)(const kggml_llama_agent_session *, int32_t, char *, size_t, size_t *);

/// One part of a session as a new byte[] (empty for an empty part), or null with the status in `*status`.
jbyteArray read_part(JNIEnv * env, PartGetter get, const kggml_llama_agent_session * session, int32_t part,
                     kggml_status * status) {
    size_t n = 0;
    kggml_status s = get(session, part, nullptr, 0, &n);
    std::string text(n, '\0');
    if (s == KGGML_STATUS_BUFFER_TOO_SMALL) s = get(session, part, text.data(), text.size(), &n);
    *status = s;
    if (s != KGGML_STATUS_OK) return nullptr;
    return to_bytes(env, text);
}

} // namespace

#define KGGML_JNI(name) Java_com_donfuldauer_kggml_llama_agent_KggmlLlamaAgentJni_##name

extern "C" {

// ---------------------------------------------------------------------------------------------------------------
// Versions & errors
// ---------------------------------------------------------------------------------------------------------------

JNIEXPORT jstring JNICALL KGGML_JNI(nativeVersion)(JNIEnv * env, jclass) {
    return static_cast<jstring>(
        jni_guard_object([&]() -> jobject { return to_ascii_jstring(env, kggml_llama_agent_version()); }));
}

JNIEXPORT jint JNICALL KGGML_JNI(nativeCheckEngine)(JNIEnv *, jclass) {
    return jni_guard([&]() -> jint { return kggml_llama_agent_check_engine(); });
}

JNIEXPORT jstring JNICALL KGGML_JNI(nativeLastError)(JNIEnv * env, jclass) {
    return static_cast<jstring>(
        jni_guard_object([&]() -> jobject { return to_ascii_jstring(env, kggml_llama_agent_last_error()); }));
}

// ---------------------------------------------------------------------------------------------------------------
// Templates & sessions
// ---------------------------------------------------------------------------------------------------------------

/// `source_utf8`: the Jinja source, or null for the model's own template.
JNIEXPORT jint JNICALL KGGML_JNI(nativeTemplatesInit)(JNIEnv * env, jclass, jlong model, jbyteArray source_utf8,
                                                      jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_handle, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        const Utf8Bytes source(env, source_utf8);
        kggml_llama_agent_templates * templates = nullptr;
        const kggml_status s = kggml_llama_agent_templates_init(from_handle<kggml_llama_model>(model),
                                                                source.present ? source.value.data() : nullptr,
                                                                source.value.size(), &templates);
        set_long(env, out_handle, s == KGGML_STATUS_OK ? to_handle(templates) : 0);
        return s;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeTemplatesFree)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_agent_templates_free(from_handle<kggml_llama_agent_templates>(handle));
}

/// `roles[i]` (KGGML_LLAMA_CHAT_ROLE_*, KGGML_LLAMA_AGENT_ROLE_TOOL), `contents[i]` and `reasonings[i]` (null: none)
/// are message i; `variables_json`: null or a JSON object; `tools_json`: null or the tools object (#408).
/// `out_handle`: the session.
JNIEXPORT jint JNICALL KGGML_JNI(nativeSessionInit)(JNIEnv * env, jclass, jlong templates, jintArray roles,
                                                    jobjectArray contents, jobjectArray reasonings, jint generation,
                                                    jint enable_thinking, jbyteArray variables_json,
                                                    jbyteArray tools_json, jlongArray out_handle) {
    return jni_guard([&]() -> jint {
        if (roles == nullptr || contents == nullptr || reasonings == nullptr || !has_length(env, out_handle, 1)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        const jsize n = env->GetArrayLength(roles);
        if (env->GetArrayLength(contents) != n || env->GetArrayLength(reasonings) != n) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        std::vector<jint> role_values(static_cast<size_t>(n));
        if (n > 0) env->GetIntArrayRegion(roles, 0, n, role_values.data());
        std::vector<Utf8Bytes> texts;
        texts.reserve(static_cast<size_t>(n) * 2);
        std::vector<kggml_llama_chat_message> messages(static_cast<size_t>(n));
        for (jsize i = 0; i < n; ++i) {
            const LocalRef content(env, env->GetObjectArrayElement(contents, i));
            if (content.get() == nullptr) return KGGML_STATUS_INVALID_ARGUMENT;
            const Utf8Bytes & c = texts.emplace_back(env, static_cast<jbyteArray>(content.get()));
            const LocalRef reasoning(env, env->GetObjectArrayElement(reasonings, i));
            const Utf8Bytes & r = texts.emplace_back(env, static_cast<jbyteArray>(reasoning.get()));
            auto & m = messages[static_cast<size_t>(i)];
            m.role = role_values[static_cast<size_t>(i)];
            m.content = c.value.data();
            m.content_len = c.value.size();
            m.reasoning = r.present ? r.value.data() : nullptr;
            m.reasoning_len = r.value.size();
        }
        const Utf8Bytes variables(env, variables_json);
        const Utf8Bytes tools(env, tools_json);
        kggml_llama_agent_session * session = nullptr;
        size_t prompt_length = 0;
        const kggml_status s = kggml_llama_agent_session_init(
            from_handle<kggml_llama_agent_templates>(templates), messages.data(), static_cast<int32_t>(n), generation,
            enable_thinking, variables.present ? variables.value.data() : nullptr, variables.value.size(),
            tools.present ? tools.value.data() : nullptr, tools.value.size(), &session, &prompt_length);
        set_long(env, out_handle, s == KGGML_STATUS_OK ? to_handle(session) : 0);
        return s;
    });
}

JNIEXPORT void JNICALL KGGML_JNI(nativeSessionFree)(JNIEnv *, jclass, jlong handle) {
    kggml_llama_agent_session_free(from_handle<kggml_llama_agent_session>(handle));
}

/// The rendered prompt (UTF-8), or null on failure (details: nativeLastError).
JNIEXPORT jbyteArray JNICALL KGGML_JNI(nativeSessionPrompt)(JNIEnv * env, jclass, jlong handle) {
    return static_cast<jbyteArray>(jni_guard_object([&]() -> jobject {
        const auto * session = from_handle<kggml_llama_agent_session>(handle);
        size_t n = 0;
        kggml_status s = kggml_llama_agent_session_prompt(session, nullptr, 0, &n);
        std::string text(n, '\0');
        if (s == KGGML_STATUS_BUFFER_TOO_SMALL) s = kggml_llama_agent_session_prompt(session, text.data(), n, &n);
        return s == KGGML_STATUS_OK ? to_bytes(env, text) : nullptr;
    }));
}

/// Feeds `n_tokens` tokens of `tokens` (the last feed with `is_final` != 0) and stores the new reasoning / content
/// bytes in `out_deltas[0]` / `[1]` (null when there are none).
JNIEXPORT jint JNICALL KGGML_JNI(nativeSessionFeed)(JNIEnv * env, jclass, jlong handle, jintArray tokens, jint n_tokens,
                                                    jint is_final, jobjectArray out_deltas) {
    return jni_guard([&]() -> jint {
        if (tokens == nullptr || n_tokens < 0 || env->GetArrayLength(tokens) < n_tokens ||
            !has_length(env, out_deltas, 2)) {
            return KGGML_STATUS_INVALID_ARGUMENT;
        }
        std::vector<int32_t> ids(static_cast<size_t>(n_tokens));
        if (n_tokens > 0) env->GetIntArrayRegion(tokens, 0, n_tokens, reinterpret_cast<jint *>(ids.data()));
        auto * session = from_handle<kggml_llama_agent_session>(handle);
        size_t reasoning = 0;
        size_t content = 0;
        kggml_status s = kggml_llama_agent_session_feed(session, ids.data(), n_tokens, is_final, &reasoning, &content);
        if (s != KGGML_STATUS_OK) return s;
        const size_t lengths[2] = {reasoning, content};
        for (int32_t part = 0; part < 2; ++part) {
            jbyteArray bytes = nullptr;
            if (lengths[part] > 0) {
                bytes = read_part(env, kggml_llama_agent_session_delta, session, part, &s);
                if (s != KGGML_STATUS_OK) return s;
                if (bytes == nullptr) return KGGML_STATUS_OUT_OF_MEMORY;
            }
            env->SetObjectArrayElement(out_deltas, part, bytes);
            if (bytes != nullptr) env->DeleteLocalRef(bytes);
        }
        return KGGML_STATUS_OK;
    });
}

/// One part (KGGML_LLAMA_AGENT_REASONING / _CONTENT) of the parsed message, or null on failure.
JNIEXPORT jbyteArray JNICALL KGGML_JNI(nativeSessionMessage)(JNIEnv * env, jclass, jlong handle, jint part) {
    return static_cast<jbyteArray>(jni_guard_object([&]() -> jobject {
        kggml_status s = KGGML_STATUS_OK;
        return read_part(env, kggml_llama_agent_session_message, from_handle<kggml_llama_agent_session>(handle), part,
                         &s);
    }));
}

/// The number of complete tool calls (#408) into `out_count[0]`.
JNIEXPORT jint JNICALL KGGML_JNI(nativeSessionToolCallCount)(JNIEnv * env, jclass, jlong handle, jintArray out_count) {
    return jni_guard([&]() -> jint {
        if (!has_length(env, out_count, 1)) return KGGML_STATUS_INVALID_ARGUMENT;
        int32_t count = 0;
        const kggml_status s =
            kggml_llama_agent_session_tool_call_count(from_handle<kggml_llama_agent_session>(handle), &count);
        const jint value = s == KGGML_STATUS_OK ? count : 0;
        env->SetIntArrayRegion(out_count, 0, 1, &value);
        return s;
    });
}

/// A JSON document (KGGML_LLAMA_AGENT_JSON_*, #408) of the session (UTF-8), or null on failure.
JNIEXPORT jbyteArray JNICALL KGGML_JNI(nativeSessionJson)(JNIEnv * env, jclass, jlong handle, jint what) {
    return static_cast<jbyteArray>(jni_guard_object([&]() -> jobject {
        kggml_status s = KGGML_STATUS_OK;
        return read_part(env, kggml_llama_agent_session_json, from_handle<kggml_llama_agent_session>(handle), what, &s);
    }));
}

// ---------------------------------------------------------------------------------------------------------------
// Test hooks (test builds only; absent hooks report "unavailable")
// ---------------------------------------------------------------------------------------------------------------

/// Live templates / sessions of the add-on in this process, or -1 when the library was built without test hooks.
JNIEXPORT jlong JNICALL KGGML_JNI(nativeTestLiveObjects)(JNIEnv *, jclass) {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    return static_cast<jlong>(kggml_llama_agent_test_live_objects());
#else
    return -1;
#endif
}

} // extern "C"
