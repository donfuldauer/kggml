// Serialized backend tensor transfers and the "throw instead of abort" mode of kggml/backend_transfer.hpp (#317).
//
// The fake backend buffer below does what ggml-opencl's patched set_tensor does: it opens a throwing transfer_scope,
// stages every upload through one function-level `static` scratch buffer (like transpose_2d()'s `static ggml_cl_buffer
// buf`) and, when told to fail, reports the failure like the patched CL_CHECK. Weights are uploaded from several
// threads through ggml_backend_tensor_set() (libggml-base), as stable-diffusion.cpp's model loader does.
#include "kggml/backend_transfer.hpp"

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace bt = kggml::backend_transfer;

namespace {

struct FakeBuffer {
    std::vector<uint8_t> storage;
    std::atomic<int> inside{0};
    std::atomic<int> max_inside{0};
    std::atomic<bool> fail{false};
};

void fake_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset,
                     size_t size) {
    const bt::transfer_scope scope(true);
    auto * fake = static_cast<FakeBuffer *>(buffer->context);
    const int now = fake->inside.fetch_add(1) + 1;
    int seen = fake->max_inside.load();
    while (now > seen && !fake->max_inside.compare_exchange_weak(seen, now)) {
    }
    static std::vector<uint8_t> scratch; // shared by every caller, like ggml-opencl's repack buffers
    const auto * bytes = static_cast<const uint8_t *>(data);
    scratch.assign(bytes, bytes + size);
    std::this_thread::yield(); // widen the window a concurrent caller would race in
    std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, scratch.data(), size);
    fake->inside.fetch_sub(1);
    if (fake->fail.load()) {
        // The patched CL_CHECK: log (omitted), throw inside a throwing scope, abort otherwise.
        if (bt::errors_throw()) bt::throw_error("fake_backend", "fakeCreateSubBuffer(buf)", -61, __FILE__, __LINE__);
        std::abort();
    }
}

class BackendTransferTest : public ::testing::Test {
protected:
    static constexpr int kTensors = 64;
    static constexpr int64_t kElements = 512;

    void SetUp() override {
        fake_.storage.resize(static_cast<size_t>(kTensors * kElements) * sizeof(float));
        ggml_backend_buffer_i iface{};
        iface.set_tensor = fake_set_tensor;
        buffer_ = ggml_backend_buffer_init(nullptr, iface, &fake_, fake_.storage.size());
        ggml_init_params params{ggml_tensor_overhead() * kTensors, nullptr, true};
        ctx_ = ggml_init(params);
        ASSERT_NE(ctx_, nullptr);
        for (int i = 0; i < kTensors; ++i) {
            ggml_tensor * t = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, kElements);
            t->buffer = buffer_;
            t->data = fake_.storage.data() + static_cast<size_t>(i) * ggml_nbytes(t);
            tensors_.push_back(t);
        }
    }

    void TearDown() override {
        ggml_free(ctx_);
        ggml_backend_buffer_free(buffer_);
    }

    FakeBuffer fake_;
    ggml_backend_buffer_t buffer_ = nullptr;
    ggml_context * ctx_ = nullptr;
    std::vector<ggml_tensor *> tensors_;
};

TEST_F(BackendTransferTest, ConcurrentUploadsAreSerializedAndIntact) {
    std::vector<std::vector<float>> sources(kTensors, std::vector<float>(kElements));
    for (int i = 0; i < kTensors; ++i) {
        std::fill(sources[static_cast<size_t>(i)].begin(), sources[static_cast<size_t>(i)].end(),
                  static_cast<float>(i + 1));
    }
    std::atomic<int> next{0};
    std::vector<std::thread> workers;
    for (int w = 0; w < 8; ++w) {
        workers.emplace_back([&] {
            for (int i = next.fetch_add(1); i < kTensors; i = next.fetch_add(1)) {
                ggml_tensor * t = tensors_[static_cast<size_t>(i)];
                ggml_backend_tensor_set(t, sources[static_cast<size_t>(i)].data(), 0, ggml_nbytes(t));
            }
        });
    }
    for (auto & w : workers) w.join();

    EXPECT_EQ(fake_.max_inside.load(), 1) << "two uploads ran at once";
    for (int i = 0; i < kTensors; ++i) {
        const auto * data = static_cast<const float *>(tensors_[static_cast<size_t>(i)]->data);
        for (int64_t e = 0; e < kElements; ++e) {
            ASSERT_EQ(data[e], static_cast<float>(i + 1)) << "tensor " << i << " element " << e;
        }
    }
}

TEST_F(BackendTransferTest, FailureThrowsThroughTensorSet) {
#if defined(_MSC_VER)
    // MSVC's /EHsc assumes extern "C" functions (ggml_backend_tensor_set) never throw and drops the handler; the
    // throwing transfers only exist in Android's ggml-opencl (Clang, shared libc++), where they unwind through it.
    GTEST_SKIP() << "an exception through ggml's extern \"C\" API needs Clang / GCC unwinding";
#endif
    fake_.fail = true;
    std::vector<float> source(kElements, 1.0F);
    ggml_tensor * t = tensors_.front();
    try {
        ggml_backend_tensor_set(t, source.data(), 0, ggml_nbytes(t));
        FAIL() << "the failed upload did not throw";
    } catch (const std::runtime_error & e) { // what a caller in another library sees (std:: typeinfo is shared)
        const std::string what = e.what();
        EXPECT_NE(what.find("fake_backend: fakeCreateSubBuffer(buf) error -61 at "), std::string::npos) << what;
        EXPECT_NE(dynamic_cast<const bt::backend_error *>(&e), nullptr);
        EXPECT_EQ(dynamic_cast<const bt::backend_error &>(e).code(), -61);
    }
    EXPECT_FALSE(bt::errors_throw()) << "the scope must close when the error leaves it";
    EXPECT_EQ(bt::throw_depth(), 0);
}

TEST_F(BackendTransferTest, ConcurrentFailuresEachReachTheirCaller) {
#if defined(_MSC_VER)
    // MSVC's /EHsc assumes extern "C" functions (ggml_backend_tensor_set) never throw and drops the handler; the
    // throwing transfers only exist in Android's ggml-opencl (Clang, shared libc++), where they unwind through it.
    GTEST_SKIP() << "an exception through ggml's extern \"C\" API needs Clang / GCC unwinding";
#endif
    fake_.fail = true;
    std::atomic<int> caught{0};
    std::vector<std::thread> workers;
    for (int w = 0; w < 4; ++w) {
        workers.emplace_back([&, w] {
            std::vector<float> source(kElements, 2.0F);
            ggml_tensor * t = tensors_[static_cast<size_t>(w)];
            try {
                ggml_backend_tensor_set(t, source.data(), 0, ggml_nbytes(t));
            } catch (const std::exception &) {
                caught.fetch_add(1);
            }
        });
    }
    for (auto & w : workers) w.join();
    EXPECT_EQ(caught.load(), 4);
}

} // namespace

TEST(BackendTransferScopeTest, OnlyThrowingScopesThrow) {
    EXPECT_FALSE(bt::errors_throw());
    {
        const bt::transfer_scope compute(false); // graph_compute: serialized, errors still abort
        EXPECT_FALSE(bt::errors_throw());
        {
            const bt::transfer_scope upload(true); // recursive: a transfer reached from inside another
            EXPECT_TRUE(bt::errors_throw());
            {
                const bt::transfer_scope nested(true);
                EXPECT_EQ(bt::throw_depth(), 2);
            }
            EXPECT_TRUE(bt::errors_throw());
        }
        EXPECT_FALSE(bt::errors_throw());
    }
    EXPECT_FALSE(bt::errors_throw());
}

TEST(BackendTransferScopeTest, ThrowingModeIsPerThread) {
    const bt::transfer_scope upload(true);
    bool other_thread_throws = true;
    // The mutex is recursive and held here; the other thread only reads its own thread-local depth.
    std::thread([&] { other_thread_throws = bt::errors_throw(); }).join();
    EXPECT_FALSE(other_thread_throws);
    EXPECT_TRUE(bt::errors_throw());
}

TEST(BackendTransferScopeTest, ScopesExcludeEachOtherAcrossThreads) {
    std::atomic<bool> entered{false};
    std::thread other;
    {
        const bt::transfer_scope held(false);
        other = std::thread([&] {
            const bt::transfer_scope waiting(true);
            entered = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        EXPECT_FALSE(entered.load()) << "a second thread entered a transfer while one was open";
    }
    other.join();
    EXPECT_TRUE(entered.load());
}

TEST(BackendTransferScopeTest, FormatsTheFailedCall) {
    EXPECT_EQ(bt::format_error("ggml_opencl", "clCreateSubBuffer(...)", -13, "ggml-opencl.cpp", 10048),
              "ggml_opencl: clCreateSubBuffer(...) error -13 at ggml-opencl.cpp:10048");
    EXPECT_EQ(bt::format_error(nullptr, nullptr, 0, nullptr, 0), ":  error 0 at :0");
    const std::string long_call(4096, 'x');
    EXPECT_LT(bt::format_error("b", long_call.c_str(), 1, "f", 1).size(), 1024U);
}
