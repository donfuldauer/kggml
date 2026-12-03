// kggml/ffi_guard.hpp: the shared FFI exception firewall and per-library last-error storage (issue #146).
#include <kggml/ffi_guard.hpp>

#include "kggml_runtime.h"

#include <gtest/gtest.h>

#include <new>
#include <stdexcept>
#include <string>
#include <thread>

#if defined(_WIN32)
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

namespace {

// ----- the template itself, instantiated in this test binary ---------------------------------------------

struct TagA {
    static constexpr bool kTestHooks = false;
};
// Only used with LastError<>, which (unlike guarded<> / fail<>) never reads kTestHooks.
struct TagB {};

int g_cleared = 0;
struct TagWithHooks {
    static constexpr bool kTestHooks = true;
    static int armed;
    static void maybe_throw_injected_fault() {
        const int fault = armed;
        armed = 0;
        if (fault == 1) throw std::bad_alloc();
    }
    static void on_clear() noexcept { ++g_cleared; }
};
int TagWithHooks::armed = 0;

TEST(FfiGuardTest, MapsExceptionsToStatusesAndMessages) {
    using E = kggml::ffi::LastError<TagA>;
    EXPECT_EQ(kggml::ffi::guarded<TagA>("f", []() -> kggml_status { throw std::bad_alloc(); }),
              KGGML_STATUS_OUT_OF_MEMORY);
    EXPECT_EQ(std::string(E::get()).rfind("f: out of memory: ", 0), 0u) << E::get();
    EXPECT_EQ(kggml::ffi::guarded<TagA>("g", []() -> kggml_status { throw std::out_of_range("oops"); }),
              KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_STREQ(E::get(), "g: oops");
    EXPECT_EQ(kggml::ffi::guarded<TagA>("h", []() -> kggml_status { throw 42; }), KGGML_STATUS_UNKNOWN);
    EXPECT_STREQ(E::get(), "h: unknown non-standard C++ exception");
    EXPECT_EQ(kggml::ffi::guarded<TagA>("i", []() { return KGGML_STATUS_INVALID_ARGUMENT; }),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_STREQ(E::get(), "") << "guarded() clears the previous error";
}

TEST(FfiGuardTest, SetHandlesNullArgumentsAndFailReturnsTheStatus) {
    using E = kggml::ffi::LastError<TagA>;
    E::set(nullptr, nullptr, nullptr);
    EXPECT_STREQ(E::get(), "");
    E::set("w", nullptr, "d");
    EXPECT_STREQ(E::get(), "w: d");
    E::set(nullptr);
    EXPECT_STREQ(E::get(), "");
    EXPECT_EQ(kggml::ffi::fail<TagA>(KGGML_STATUS_BUFFER_TOO_SMALL, "small"), KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_STREQ(E::get(), "small");
    E::clear();
    EXPECT_STREQ(E::get(), "");
}

TEST(FfiGuardTest, TagsHaveSeparateStorage) {
    kggml::ffi::LastError<TagA>::set("a");
    kggml::ffi::LastError<TagB>::set("b");
    EXPECT_STREQ(kggml::ffi::LastError<TagA>::get(), "a");
    EXPECT_STREQ(kggml::ffi::LastError<TagB>::get(), "b");
    kggml::ffi::LastError<TagB>::clear();
    EXPECT_STREQ(kggml::ffi::LastError<TagA>::get(), "a");
    kggml::ffi::LastError<TagA>::clear();
}

TEST(FfiGuardTest, StorageIsPerThread) {
    kggml::ffi::LastError<TagA>::set("main");
    std::string seen = "unset";
    std::thread([&] {
        seen = kggml::ffi::LastError<TagA>::get();
        kggml::ffi::LastError<TagA>::set("worker");
    }).join();
    EXPECT_EQ(seen, "");
    EXPECT_STREQ(kggml::ffi::LastError<TagA>::get(), "main");
    kggml::ffi::LastError<TagA>::clear();
}

TEST(FfiGuardTest, RunsTheFaultHookAndTheClearHook) {
    g_cleared = 0;
    TagWithHooks::armed = 1;
    bool ran = false;
    EXPECT_EQ(kggml::ffi::guarded<TagWithHooks>("f",
                                                [&] {
                                                    ran = true;
                                                    return KGGML_STATUS_OK;
                                                }),
              KGGML_STATUS_OUT_OF_MEMORY);
    EXPECT_FALSE(ran) << "the injected fault fires before the body";
    EXPECT_EQ(g_cleared, 1);
    EXPECT_EQ(kggml::ffi::guarded<TagWithHooks>("f",
                                                [&] {
                                                    ran = true;
                                                    return KGGML_STATUS_OK;
                                                }),
              KGGML_STATUS_OK);
    EXPECT_TRUE(ran) << "one-shot fault";
    EXPECT_EQ(g_cleared, 2);
}

// ----- two shared libraries instantiating the same tag ---------------------------------------------------

#if defined(KGGML_TEST_FFI_PROBE_A) && defined(KGGML_TEST_FFI_PROBE_B)

struct Probe {
    kggml_status (*throw_)(const char *) = nullptr;
    kggml_status (*ok)() = nullptr;
    const char * (*last_error)() = nullptr;
};

void * open_library(const char * path) {
#    if defined(_WIN32)
    return reinterpret_cast<void *>(LoadLibraryA(path));
#    else
    // RTLD_GLOBAL: were the storage symbols exported, the second copy would bind to the first copy's storage.
    return dlopen(path, RTLD_NOW | RTLD_GLOBAL);
#    endif
}

template <typename T>
void bind(void * lib, const char * name, T & out) {
#    if defined(_WIN32)
    out = reinterpret_cast<T>(reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(lib), name)));
#    else
    out = reinterpret_cast<T>(dlsym(lib, name));
#    endif
}

Probe load_probe(const char * path) {
    void * lib = open_library(path);
    EXPECT_NE(lib, nullptr) << path;
    Probe p;
    if (lib != nullptr) {
        bind(lib, "kggml_probe_throw", p.throw_);
        bind(lib, "kggml_probe_ok", p.ok);
        bind(lib, "kggml_probe_last_error", p.last_error);
    }
    return p;
}

TEST(FfiGuardTest, TwoLibrariesWithTheSameTagKeepSeparateLastErrors) {
    const Probe a = load_probe(KGGML_TEST_FFI_PROBE_A);
    const Probe b = load_probe(KGGML_TEST_FFI_PROBE_B);
    ASSERT_TRUE(a.throw_ && a.ok && a.last_error && b.throw_ && b.ok && b.last_error);

    EXPECT_EQ(a.throw_("from a"), KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_STREQ(a.last_error(), "kggml_probe_throw: from a");
    EXPECT_STREQ(b.last_error(), "") << "an error in library a must not show in library b";

    EXPECT_EQ(b.throw_("from b"), KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_STREQ(b.last_error(), "kggml_probe_throw: from b");
    EXPECT_STREQ(a.last_error(), "kggml_probe_throw: from a");

    EXPECT_EQ(a.ok(), KGGML_STATUS_OK);
    EXPECT_STREQ(a.last_error(), "");
    EXPECT_STREQ(b.last_error(), "kggml_probe_throw: from b") << "clearing a must not clear b";
    EXPECT_EQ(b.ok(), KGGML_STATUS_OK);

    // Nor do they share storage with the runtime (a third library on the same template).
    EXPECT_EQ(a.throw_("again"), KGGML_STATUS_NATIVE_FAILURE);
    kggml_runtime_clear_last_error();
    EXPECT_STREQ(a.last_error(), "kggml_probe_throw: again");
    EXPECT_EQ(kggml_runtime_performance_thread_count(nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_STRNE(kggml_runtime_last_error(), "");
    EXPECT_STREQ(a.last_error(), "kggml_probe_throw: again");
    EXPECT_EQ(a.ok(), KGGML_STATUS_OK);
}

#endif

} // namespace
