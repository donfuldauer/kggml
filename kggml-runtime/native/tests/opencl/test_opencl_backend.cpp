// The patched ggml OpenCL backend (kggml-ggml-opencl-patch.cmake) used by several engines at once (#564), on a stub
// OpenCL library: no device, no results, but the backend's own code runs, and ThreadSanitizer (native-sanitizers.sh
// tsan) sees every access to the state the engines share. Without it the counters below still catch mixed kernel
// arguments and a second backend context.
#include "stub_opencl.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-opencl.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

namespace {

constexpr int kEngines = 4;
constexpr int64_t kColumns = 64;
constexpr int64_t kRows = 8;

struct Free {
    void operator()(ggml_context * ctx) const { ggml_free(ctx); }
    void operator()(ggml_backend * backend) const { ggml_backend_free(backend); }
    void operator()(ggml_backend_buffer * buffer) const { ggml_backend_buffer_free(buffer); }
};

/// One engine's life, as whisper.cpp, llama.cpp and stable-diffusion.cpp drive the backend: buffer type first, weights,
/// then a backend, graphs and teardown. Returns false when a step fails.
bool run_engine(ggml_backend_dev_t device, int graphs) {
    const std::unique_ptr<ggml_context, Free> ctx(
        ggml_init({ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, /*no_alloc=*/true}));
    ggml_tensor * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, kColumns, kRows);
    ggml_tensor * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, kColumns, kRows);
    ggml_tensor * quantized = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, kColumns, kRows);
    ggml_tensor * sum = ggml_add(ctx.get(), a, b);
    ggml_tensor * order = ggml_argsort(ctx.get(), ggml_mul(ctx.get(), sum, b), GGML_SORT_ORDER_ASC);
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, order);

    ggml_backend_buffer_type_t type = ggml_backend_dev_buffer_type(device);
    if (!ggml_backend_dev_supports_buft(device, type)) return false;
    // supports_op compiles the argsort kernel on first use.
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (!ggml_backend_dev_supports_op(device, ggml_graph_node(graph, i))) return false;
    }
    const std::unique_ptr<ggml_backend_buffer, Free> buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), type));
    if (!buffer) return false;
    const std::vector<float> values(static_cast<size_t>(kColumns * kRows), 1.5F);
    const std::vector<unsigned char> blocks(ggml_nbytes(quantized), 0x11);
    std::vector<float> read(values.size());

    const std::unique_ptr<ggml_backend, Free> backend(ggml_backend_dev_init(device, nullptr));
    if (!backend) return false;
    for (int i = 0; i < graphs; ++i) {
        ggml_backend_tensor_set(a, values.data(), 0, ggml_nbytes(a));
        ggml_backend_tensor_set(b, values.data(), 0, ggml_nbytes(b));
        ggml_backend_tensor_set(quantized, blocks.data(), 0, ggml_nbytes(quantized)); // repacked by kernels
        if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) return false;
        ggml_backend_synchronize(backend.get());
        ggml_backend_tensor_get(a, read.data(), 0, ggml_nbytes(a));
        if (read != values) return false;
    }
    return true;
}

/// Runs `body` on kEngines threads that start together.
template <typename Body>
void on_engine_threads(Body body) {
    std::atomic<int> ready{0};
    std::vector<std::thread> threads;
    threads.reserve(kEngines);
    for (int i = 0; i < kEngines; ++i) {
        threads.emplace_back([&ready, &body] {
            ready.fetch_add(1);
            while (ready.load() < kEngines) std::this_thread::yield();
            body();
        });
    }
    for (std::thread & thread : threads) thread.join();
}

class OpenClBackendTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ASSERT_EQ(setenv("GGML_OPENCL_KERNEL_CACHE_DIR", "off", 1), 0); // no kernel cache in the home directory
        ASSERT_EQ(ggml_backend_reg_dev_count(ggml_backend_opencl_reg()), 1U);
    }

    ggml_backend_dev_t device_ = ggml_backend_reg_dev_get(ggml_backend_opencl_reg(), 0);
};

// CTest runs each test in a process of its own, so here the threads race for the backend's very first use.
TEST_F(OpenClBackendTest, EnginesThatStartTogetherShareOneContext) {
    std::atomic<int> succeeded{0};
    on_engine_threads([&] { succeeded.fetch_add(run_engine(device_, 2) ? 1 : 0); });

    EXPECT_EQ(succeeded.load(), kEngines);
    const stub_opencl::Counters seen = stub_opencl::counters();
    EXPECT_EQ(seen.queues, 1) << "the device's backend context was created more than once";
    EXPECT_EQ(seen.argsort_kernels, 1) << "the argsort kernel was compiled more than once";
    EXPECT_GT(seen.dispatches, 0);
    EXPECT_EQ(seen.mixed_arguments, 0) << "two engines set the arguments of one kernel at the same time";
}

TEST_F(OpenClBackendTest, EnginesComputeWhileOthersLoadAndClose) {
    std::atomic<int> succeeded{0};
    on_engine_threads([&] {
        bool ok = true;
        for (int life = 0; life < 5; ++life) ok = run_engine(device_, 4) && ok;
        succeeded.fetch_add(ok ? 1 : 0);
    });

    EXPECT_EQ(succeeded.load(), kEngines);
    EXPECT_EQ(stub_opencl::counters().mixed_arguments, 0) << "two engines set the arguments of one kernel at once";
}

TEST_F(OpenClBackendTest, UpstreamInitCountsItsReferenceToo) {
    on_engine_threads([] {
        for (int i = 0; i < 20; ++i) {
            const std::unique_ptr<ggml_backend, Free> backend(ggml_backend_opencl_init());
            EXPECT_TRUE(ggml_backend_is_opencl(backend.get()));
        }
    });
    EXPECT_EQ(stub_opencl::counters().queues, 1);
}

} // namespace
