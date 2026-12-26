// Several contexts of one loaded model on different threads (#415): each generates what it generates alone, contexts come
// and go while others decode, LoRA scales stay per context, and the compute lock of OpenCL models serializes and aborts.
#include "fixtures.hpp"
#include "kggml_llama_addon.h"
#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_testing.h"
#endif
#include "turn_lock.hpp"

#include <algorithm>
#include <atomic>
#include <functional>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

using namespace kggml::test;

namespace {

constexpr int32_t kThreads = 4;
constexpr int32_t kSteps = 24;

struct LoraDeleter {
    void operator()(kggml_llama_lora * l) const noexcept { kggml_llama_lora_free(l); }
};
using LoraPtr = std::unique_ptr<kggml_llama_lora, LoraDeleter>;

/// The logits after each of kSteps greedy steps from a prompt of `length` letters, on a cleared `ctx`.
std::vector<std::vector<float>> generate(kggml_llama_context * ctx, int32_t length) {
    std::vector<std::vector<float>> steps;
    EXPECT_EQ(kggml_llama_memory_clear(ctx), KGGML_STATUS_OK);
    std::vector<kggml_llama_token> next = letter_prompt(length);
    int32_t pos = 0;
    for (int32_t i = 0; i < kSteps; ++i) {
        const auto n = static_cast<int32_t>(next.size());
        EXPECT_EQ(kggml_llama_decode(ctx, next.data(), n, pos, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
        pos += n;
        steps.push_back(last_logits(ctx));
        const auto & logits = steps.back();
        next = {static_cast<kggml_llama_token>(std::max_element(logits.begin(), logits.end()) - logits.begin())};
    }
    return steps;
}

/// Runs `body(thread index)` on kThreads threads at once.
template <typename Body>
void on_threads(const Body & body) {
    std::atomic<int32_t> ready{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int32_t t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            ++ready;
            while (ready.load() < kThreads) std::this_thread::yield();
            body(t);
        });
    }
    for (auto & thread : threads) thread.join();
}

/// Every thread's own context generates what one context generates alone.
void expect_concurrent_equals_alone(kggml_llama_model * model) {
    std::vector<std::vector<std::vector<float>>> alone;
    {
        const auto ctx = make_context(model, small_context_params());
        for (int32_t t = 0; t < kThreads; ++t) alone.push_back(generate(ctx.get(), 5 + 9 * t));
    }
    on_threads([&](int32_t t) {
        const auto ctx = make_context(model, small_context_params());
        for (int32_t round = 0; round < 2; ++round) {
            EXPECT_EQ(generate(ctx.get(), 5 + 9 * t), alone[static_cast<size_t>(t)]) << "thread " << t;
        }
    });
}

} // namespace

TEST(LlamaSharedModel, ConcurrentContextsGenerateWhatEachGeneratesAlone) {
    const auto model = load_tiny_model();
    ASSERT_TRUE(model);
    expect_concurrent_equals_alone(model.get());
}

TEST(LlamaSharedModel, ContextsComeAndGoWhileAnotherDecodes) {
    const auto model = load_tiny_model();
    ASSERT_TRUE(model);
    const auto ctx = make_context(model.get(), small_context_params());
    const auto alone = generate(ctx.get(), 9);
    on_threads([&](int32_t t) {
        for (int32_t round = 0; round < 4; ++round) {
            if (t == 0) {
                EXPECT_EQ(generate(ctx.get(), 9), alone);
            } else {
                EXPECT_EQ(generate(make_context(model.get(), small_context_params()).get(), 9), alone);
            }
        }
    });
}

TEST(LlamaSharedModel, OneAdapterHasItsOwnScaleInEveryContext) {
    const auto model = load_tiny_model();
    ASSERT_TRUE(model);
    kggml_llama_lora * raw = nullptr;
    ASSERT_EQ(kggml_llama_lora_load(model.get(), tiny_lora_path(TinyLora::VALID).c_str(), &raw), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    const LoraPtr lora(raw);
    const auto scaled = [&](int32_t t) {
        auto ctx = make_context(model.get(), small_context_params());
        const float scale = 0.5f * static_cast<float>(t);
        kggml_llama_lora * adapter = lora.get();
        EXPECT_EQ(kggml_llama_context_set_loras(ctx.get(), &adapter, &scale, 1), KGGML_STATUS_OK);
        return generate(ctx.get(), 9);
    };
    std::vector<std::vector<std::vector<float>>> alone;
    for (int32_t t = 0; t < kThreads; ++t) alone.push_back(scaled(t));
    EXPECT_NE(alone[0], alone[1]) << "the scale changes the output";
    on_threads([&](int32_t t) { EXPECT_EQ(scaled(t), alone[static_cast<size_t>(t)]) << "scale of thread " << t; });
}

TEST(LlamaTurnLock, WaitersGetTheLockInTheOrderTheyCame) {
    kggml::llama::TurnLock lock;
    const auto never = [] { return false; };
    ASSERT_TRUE(lock.lock(never));
    std::vector<int32_t> order; // guarded by the lock
    std::atomic<bool> give_up{false};
    std::vector<std::thread> threads;
    for (int32_t t = 0; t < kThreads; ++t) {
        std::atomic<bool> waiting{false};
        threads.emplace_back([&, t] {
            const bool locked = lock.lock([&waiting, &give_up, t, first = true]() mutable {
                if (first) waiting = true; // looked at once queued; `waiting` is gone later
                first = false;
                return t == 1 && give_up.load();
            });
            EXPECT_EQ(locked, t != 1);
            if (!locked) return;
            order.push_back(t);
            lock.unlock();
        });
        while (!waiting.load()) std::this_thread::yield();
    }
    give_up = true;
    threads[1].join(); // while the lock is held
    lock.unlock();
    for (auto & thread : threads) {
        if (thread.joinable()) thread.join();
    }
    EXPECT_EQ(order, (std::vector<int32_t>{0, 2, 3}));
    EXPECT_TRUE(lock.lock(never));
    lock.unlock();
}

TEST(LlamaTurnLock, AnAbortedCallNeverGetsTheLock) {
    kggml::llama::TurnLock lock;
    EXPECT_FALSE(lock.lock([] { return true; })) << "a free lock";
    ASSERT_TRUE(lock.lock([] { return false; }));
    std::atomic<bool> aborted{false};
    std::thread waiter(
        [&] { EXPECT_FALSE(lock.lock([&] { return aborted.load(); })) << "a lock freed after the abort"; });
    while (lock.waiters() != 1) std::this_thread::yield();
    aborted = true;
    lock.unlock();
    waiter.join();
    EXPECT_EQ(lock.waiters(), -1);
}

TEST(LlamaSharedModel, ACpuModelNeedsNoComputeLock) {
    const auto model = load_tiny_model();
    ASSERT_TRUE(model);
    kggml_llama_addon_compute_lock * lock = nullptr;
    EXPECT_EQ(kggml_llama_addon_compute_lock_acquire(model.get(), nullptr, 0, &lock), KGGML_STATUS_OK);
    EXPECT_EQ(lock, nullptr);
    kggml_llama_addon_compute_lock_release(lock);

    // Unless its projector may run on OpenCL: a second turn then waits, until an abort.
    const auto ctx = make_context(model.get(), small_context_params());
    ASSERT_EQ(kggml_llama_addon_compute_lock_acquire(model.get(), nullptr, 1, &lock), KGGML_STATUS_OK);
    ASSERT_NE(lock, nullptr);
    std::thread abort([&] { kggml_llama_request_abort(ctx.get()); });
    kggml_llama_addon_compute_lock * second = nullptr;
    EXPECT_EQ(kggml_llama_addon_compute_lock_acquire(nullptr, ctx.get(), 1, &second), KGGML_STATUS_CANCELLED);
    EXPECT_EQ(second, nullptr);
    abort.join();
    kggml_llama_addon_compute_lock_release(lock);
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
class LlamaComputeLock : public ::testing::Test {
protected:
    void SetUp() override {
        kggml_llama_test_force_compute_lock(1);
        model_ = load_tiny_model();
        ASSERT_TRUE(model_);
    }
    void TearDown() override {
        model_.reset();
        kggml_llama_test_force_compute_lock(0);
    }
    ModelPtr model_;
};

TEST_F(LlamaComputeLock, SerializedContextsGenerateWhatEachGeneratesAlone) {
    expect_concurrent_equals_alone(model_.get());
}

TEST_F(LlamaComputeLock, EditsThatUseTheBackendWaitForTheirTurnEvenWhenAborted) {
    const auto ctx = make_context(model_.get(), small_context_params());
    const auto prompt = letter_prompt(4);
    using Edit = std::function<kggml_status()>;
    const Edit edits[] = {
        [&] { return kggml_llama_memory_seq_rm(ctx.get(), 0, 0, -1); },
        [&] { return kggml_llama_memory_clear(ctx.get()); },
    };
    kggml_llama_test_force_compute_lock(2); // as for DeepSeek-V4
    for (const Edit & edit : edits) {
        kggml_llama_clear_abort(ctx.get());
        ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_OK)
            << kggml_llama_last_error();
        kggml_llama_addon_compute_lock * lock = nullptr;
        ASSERT_EQ(kggml_llama_addon_compute_lock_acquire(model_.get(), nullptr, 0, &lock), KGGML_STATUS_OK);
        kggml_llama_request_abort(ctx.get());
        std::atomic<bool> done{false};
        std::thread cleanup([&] {
            EXPECT_EQ(edit(), KGGML_STATUS_OK);
            done = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        EXPECT_FALSE(done.load()) << "the edit ran without the lock";
        kggml_llama_addon_compute_lock_release(lock);
        cleanup.join();
        int32_t last = 0;
        EXPECT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 0, &last), KGGML_STATUS_OK);
        EXPECT_EQ(last, -1);
    }
}

TEST_F(LlamaComputeLock, AnAbortEndsTheWaitForTheLock) {
    const auto ctx = make_context(model_.get(), small_context_params());
    const auto prompt = letter_prompt(4);
    kggml_llama_addon_compute_lock * lock = nullptr;
    ASSERT_EQ(kggml_llama_addon_compute_lock_acquire(model_.get(), nullptr, 0, &lock), KGGML_STATUS_OK);
    ASSERT_NE(lock, nullptr);
    std::atomic<bool> done{false};
    std::thread decode([&] {
        EXPECT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_CANCELLED);
        done = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_FALSE(done.load()) << "the decode ran without the lock";
    kggml_llama_request_abort(ctx.get());
    decode.join(); // while the lock is still held
    EXPECT_EQ(kggml_llama_memory_clear(ctx.get()), KGGML_STATUS_OK) << "the clean-up needs no turn";
    kggml_llama_addon_compute_lock_release(lock);

    kggml_llama_clear_abort(ctx.get());
    EXPECT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
}
#endif
