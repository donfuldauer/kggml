// UploadFailures (#317): stable-diffusion.cpp's model loader uploads GPU weights from several worker threads through
// it (patched src/model.cpp). A failing upload must not escape its std::thread (std::terminate); the first failure is
// kept and rethrown as UploadError on the loading thread, and every other upload behaves like ggml_backend_tensor_set.
#include "tensor_alloc.hpp"

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ta = kggml::diffusion::tensor_alloc;

namespace {

/// A non-host (GPU-like) backend buffer whose uploads copy into host memory, or throw for the tensors marked failing.
struct FakeGpuBuffer {
    std::vector<uint8_t> storage;
    std::vector<ggml_tensor *> failing;
    std::atomic<int> uploads{0};
};

void fake_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset,
                     size_t size) {
    auto * fake = static_cast<FakeGpuBuffer *>(buffer->context);
    fake->uploads.fetch_add(1);
    for (const ggml_tensor * f : fake->failing) {
        if (f == tensor)
            throw std::runtime_error(std::string("ggml_opencl: clCreateSubBuffer error -13 for ") + tensor->name);
    }
    std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
}

class UploadFailuresTest : public ::testing::Test {
protected:
    static constexpr int kTensors = 32;
    static constexpr int64_t kElements = 64;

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
            ggml_format_name(t, "weight.%d", i);
            t->buffer = buffer_;
            t->data = fake_.storage.data() + static_cast<size_t>(i) * ggml_nbytes(t);
            tensors_.push_back(t);
        }
    }

    void TearDown() override {
        ta::fail_next_uploads(0);
        ggml_free(ctx_);
        ggml_backend_buffer_free(buffer_);
    }

    /// Uploads every tensor from `threads` workers like ModelLoader::load_tensors(): a worker stops at its first
    /// failure, and every worker stops once any failed.
    void upload_all(ta::UploadFailures & failures, int threads) {
        std::atomic<int> next{0};
        std::atomic<bool> failed{false};
        std::vector<std::thread> workers;
        const std::vector<float> source(kElements, 3.0F);
        for (int w = 0; w < threads; ++w) {
            workers.emplace_back([&] {
                while (true) {
                    const int i = next.fetch_add(1);
                    if (i >= kTensors || failed) break;
                    ggml_tensor * t = tensors_[static_cast<size_t>(i)];
                    if (!failures.set_tensor(t, source.data(), 0, ggml_nbytes(t))) {
                        failed = true;
                        break;
                    }
                }
            });
        }
        for (auto & w : workers) w.join();
    }

    FakeGpuBuffer fake_;
    ggml_backend_buffer_t buffer_ = nullptr;
    ggml_context * ctx_ = nullptr;
    std::vector<ggml_tensor *> tensors_;
};

TEST_F(UploadFailuresTest, SuccessfulUploadsBehaveLikeTensorSet) {
    ta::UploadFailures failures;
    upload_all(failures, 4);
    EXPECT_NO_THROW(failures.rethrow_first());
    EXPECT_EQ(fake_.uploads.load(), kTensors);
    for (ggml_tensor * t : tensors_) {
        EXPECT_EQ(static_cast<const float *>(t->data)[kElements - 1], 3.0F) << t->name;
    }
}

TEST_F(UploadFailuresTest, AWorkerFailureIsRethrownOnTheLoadingThread) {
#if defined(_MSC_VER)
    // MSVC's /EHsc assumes extern "C" functions (ggml_backend_tensor_set) never throw and drops the handler; the
    // throwing transfers only exist in Android's ggml-opencl (Clang, shared libc++), where they unwind through it.
    GTEST_SKIP() << "an exception through ggml's extern \"C\" API needs Clang / GCC unwinding";
#endif
    fake_.failing = {tensors_[5], tensors_[6], tensors_[7]};
    ta::UploadFailures failures;
    upload_all(failures, 4); // no std::terminate: nothing escaped a worker
    EXPECT_LT(fake_.uploads.load(), kTensors + 1);
    try {
        failures.rethrow_first();
        FAIL() << "the failed upload was not rethrown";
    } catch (const ta::UploadError & e) {
        const std::string what = e.what();
        EXPECT_NE(what.find("kggml: failed to upload the model weights to the GPU: ggml_opencl: clCreateSubBuffer "
                            "error -13 for weight."),
                  std::string::npos)
            << what;
    }
    // Rethrowing again reports the same (first) failure.
    EXPECT_THROW(failures.rethrow_first(), ta::UploadError);
}

TEST_F(UploadFailuresTest, NonStandardExceptionsAreKeptToo) {
#if defined(_MSC_VER)
    // MSVC's /EHsc assumes extern "C" functions (ggml_backend_tensor_set) never throw and drops the handler; the
    // throwing transfers only exist in Android's ggml-opencl (Clang, shared libc++), where they unwind through it.
    GTEST_SKIP() << "an exception through ggml's extern \"C\" API needs Clang / GCC unwinding";
#endif
    ggml_backend_buffer_i iface{};
    iface.set_tensor = [](ggml_backend_buffer_t, ggml_tensor *, const void *, size_t, size_t) { throw 42; };
    ggml_backend_buffer_t odd = ggml_backend_buffer_init(nullptr, iface, nullptr, 0);
    ggml_tensor * t = tensors_.front();
    t->buffer = odd;
    const std::vector<float> source(kElements, 1.0F);
    ta::UploadFailures failures;
    EXPECT_FALSE(failures.set_tensor(t, source.data(), 0, ggml_nbytes(t)));
    try {
        failures.rethrow_first();
        FAIL() << "not rethrown";
    } catch (const ta::UploadError & e) {
        EXPECT_NE(std::string(e.what()).find("unknown exception"), std::string::npos) << e.what();
    }
    t->buffer = buffer_;
    ggml_backend_buffer_free(odd);
}

TEST_F(UploadFailuresTest, ArmedHookFailsTheNextUploads) {
    ta::fail_next_uploads(1);
    ta::UploadFailures failures;
    const std::vector<float> source(kElements, 1.0F);
    EXPECT_FALSE(failures.set_tensor(tensors_[0], source.data(), 0, ggml_nbytes(tensors_[0])));
    EXPECT_TRUE(failures.set_tensor(tensors_[1], source.data(), 0, ggml_nbytes(tensors_[1])));
    EXPECT_EQ(fake_.uploads.load(), 1); // the forced failure never reached the backend
    EXPECT_THROW(failures.rethrow_first(), ta::UploadError);
}

} // namespace
