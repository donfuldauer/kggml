// One projector used by several contexts of its model on different threads (#415): each prompt gets the embeddings of its
// own images, and an abort ends the wait for another context's image.
#include "fixtures.hpp"
#include "kggml_llama_mtmd.h"
#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_addon.h"
#    include "kggml_llama_testing.h"
#endif

#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace kggml::test;

namespace {

constexpr int32_t kThreads = 4;
constexpr int32_t kRounds = 6;

struct MtmdDeleter {
    void operator()(kggml_llama_mtmd * m) const noexcept { kggml_llama_mtmd_free(m); }
};
using MtmdPtr = std::unique_ptr<kggml_llama_mtmd, MtmdDeleter>;

MtmdPtr load_projector(kggml_llama_model * model) {
    kggml_llama_mtmd_params p{};
    kggml_llama_mtmd_default_params(&p);
    p.n_threads = 1;
    kggml_llama_mtmd * mt = nullptr;
    EXPECT_EQ(kggml_llama_mtmd_init(model, tiny_mmproj_path().c_str(), &p, &mt), KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    return MtmdPtr(mt);
}

/// A packed RGB888 image that differs per `seed`.
std::vector<uint8_t> pixels(int32_t seed) {
    std::vector<uint8_t> px(static_cast<size_t>(kTinyMmprojImageSize) * kTinyMmprojImageSize * 3);
    const auto salt = static_cast<size_t>(seed) * 101;
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>((i * 37 + salt + (i / 3) * 7) & 0xFF);
    return px;
}

kggml_status eval(kggml_llama_mtmd * mt, kggml_llama_context * ctx, const std::vector<uint8_t> & px) {
    const std::string prompt = std::string("ab ") + kggml_llama_mtmd_default_marker() + " z";
    const kggml_llama_image image{px.data(), px.size(), KGGML_LLAMA_IMAGE_RGB, kTinyMmprojImageSize,
                                  kTinyMmprojImageSize};
    int32_t n_past = 0;
    return kggml_llama_mtmd_eval(mt, ctx, prompt.c_str(), &image, 1, 0, 0, 1, 1, &n_past);
}

std::vector<float> image_logits(kggml_llama_mtmd * mt, kggml_llama_context * ctx, int32_t seed) {
    EXPECT_EQ(kggml_llama_memory_clear(ctx), KGGML_STATUS_OK);
    EXPECT_EQ(eval(mt, ctx, pixels(seed)), KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
    return last_logits(ctx);
}

} // namespace

TEST(LlamaMtmdShared, EveryContextGetsTheEmbeddingsOfItsOwnImage) {
    const auto model = load_tiny_model();
    ASSERT_TRUE(model);
    const auto mt = load_projector(model.get());
    ASSERT_TRUE(mt);
    std::vector<std::vector<float>> alone;
    {
        const auto ctx = make_context(model.get(), small_context_params());
        for (int32_t t = 0; t < kThreads; ++t) alone.push_back(image_logits(mt.get(), ctx.get(), t));
    }
    ASSERT_NE(alone[0], alone[1]) << "the image changes the output";

    std::atomic<int32_t> ready{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int32_t t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            const auto ctx = make_context(model.get(), small_context_params());
            ++ready;
            while (ready.load() < kThreads) std::this_thread::yield();
            for (int32_t round = 0; round < kRounds; ++round) {
                EXPECT_EQ(image_logits(mt.get(), ctx.get(), t), alone[static_cast<size_t>(t)]) << "thread " << t;
            }
        });
    }
    for (auto & thread : threads) thread.join();
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST(LlamaMtmdShared, AnAbortEndsTheWaitsForAnotherContextsImage) {
    kggml_llama_test_force_compute_lock(1);
    {
        const auto model = load_tiny_model();
        ASSERT_TRUE(model);
        const auto mt = load_projector(model.get());
        ASSERT_TRUE(mt);
        const auto first = make_context(model.get(), small_context_params());
        const auto second = make_context(model.get(), small_context_params());
        const auto px = pixels(1);

        // Whichever context takes the projector's lock waits for the compute lock held here, the other for the
        // projector's: both waits must end.
        kggml_llama_addon_compute_lock * lock = nullptr;
        ASSERT_EQ(kggml_llama_addon_compute_lock_acquire(model.get(), nullptr, &lock), KGGML_STATUS_OK);
        ASSERT_NE(lock, nullptr);
        std::atomic<int32_t> done{0};
        std::vector<std::thread> threads;
        for (kggml_llama_context * ctx : {first.get(), second.get()}) {
            threads.emplace_back([&, ctx] {
                EXPECT_EQ(eval(mt.get(), ctx, px), KGGML_STATUS_CANCELLED);
                ++done;
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        EXPECT_EQ(done.load(), 0) << "an image was encoded without the lock";
        kggml_llama_request_abort(first.get());
        kggml_llama_request_abort(second.get());
        for (auto & thread : threads) thread.join(); // while the lock is still held
        kggml_llama_addon_compute_lock_release(lock);

        kggml_llama_clear_abort(second.get());
        EXPECT_FALSE(image_logits(mt.get(), second.get(), 1).empty());
    }
    kggml_llama_test_force_compute_lock(0);
}
#endif
