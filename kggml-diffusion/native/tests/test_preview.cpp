// Live previews (#410). kggml_diffusion_test_simulate_generate_params() runs the real generation machinery with the
// sampler replaced by a loop that asks the per-thread preview hooks of src/sd_preview.hpp exactly as the patched
// stable-diffusion.cpp sampler does, so every preview below travels: kggml_sd_preview_due() -> upstream's preview path
// (kggml_sd_preview_callback() inside a kggml_sd_preview_scope) -> the wrapper's per-thread dispatcher -> the caller's
// preview_cb, scaled from latent resolution to the request size.
#include "fixtures.hpp"

#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace kggml::test;

namespace {

struct Preview {
    int32_t step = 0;
    int32_t total = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    int32_t noisy = 0;
    std::vector<uint8_t> pixels;
};

struct Recorder {
    std::vector<Preview> previews;
    std::vector<int32_t> progress;
    std::thread::id thread;
    bool wrong_thread = false;
    int32_t throw_at = -1; // preview_cb throws at this step
};

void record_progress(int32_t step, int32_t /*total*/, float /*seconds*/, void * user_data) {
    static_cast<Recorder *>(user_data)->progress.push_back(step);
}

void record_preview(int32_t step, int32_t total, const kggml_diffusion_image_view * frame, int32_t noisy,
                    void * user_data) {
    auto * r = static_cast<Recorder *>(user_data);
    if (std::this_thread::get_id() != r->thread) r->wrong_thread = true;
    if (step == r->throw_at) throw std::runtime_error("preview callback bug");
    Preview p;
    p.step = step;
    p.total = total;
    p.width = frame->width;
    p.height = frame->height;
    p.channels = frame->channels;
    p.noisy = noisy;
    const size_t n = static_cast<size_t>(frame->width) * frame->height * frame->channels;
    p.pixels.assign(frame->data, frame->data + n);
    r->previews.push_back(std::move(p));
}

kggml_diffusion_generate_params preview_params(int32_t steps, int32_t width, int32_t height, int32_t mode,
                                               int32_t interval, int32_t noisy = 0) {
    kggml_diffusion_generate_params p{};
    EXPECT_EQ(kggml_diffusion_generate_default_params(&p), KGGML_STATUS_OK);
    p.sample_steps = steps;
    p.width = width;
    p.height = height;
    p.preview_mode = mode;
    p.preview_interval = interval;
    p.preview_noisy = noisy;
    p.preview_cb = record_preview;
    return p;
}

kggml_status simulate(kggml_diffusion_context * c, const kggml_diffusion_generate_params & p, Recorder & r,
                      Image & img) {
    r.thread = std::this_thread::get_id();
    return kggml_diffusion_test_simulate_generate_params(c, &p, 0, 0, record_progress, nullptr, &r, img.out());
}

/// The simulated projection preview of `step`, scaled up to width x height: pixel (x, y) = {step, x / 8, y / 8}.
std::vector<uint8_t> expected_pixels(int32_t step, uint32_t width, uint32_t height) {
    std::vector<uint8_t> px(static_cast<size_t>(width) * height * 3u);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t * p = px.data() + (static_cast<size_t>(y) * width + x) * 3u;
            p[0] = static_cast<uint8_t>(step & 255);
            p[1] = static_cast<uint8_t>(x / 8u);
            p[2] = static_cast<uint8_t>(y / 8u);
        }
    }
    return px;
}

std::vector<int32_t> steps_of(const Recorder & r) {
    std::vector<int32_t> v;
    for (const auto & p : r.previews) v.push_back(p.step);
    return v;
}

} // namespace

TEST(DiffusionPreview, DefaultParamsHaveNoPreviews) {
    kggml_diffusion_generate_params p{};
    ASSERT_EQ(kggml_diffusion_generate_default_params(&p), KGGML_STATUS_OK);
    EXPECT_EQ(p.preview_mode, KGGML_DIFFUSION_PREVIEW_NONE);
    EXPECT_EQ(p.preview_interval, 1);
    EXPECT_EQ(p.preview_noisy, 0);
    EXPECT_EQ(p.preview_cb, nullptr);
    kggml_diffusion_context_params c{};
    ASSERT_EQ(kggml_diffusion_context_default_params(&c), KGGML_STATUS_OK);
    EXPECT_EQ(c.tae_preview_only, 0);
}

TEST(DiffusionPreview, ArriveAtTheIntervalWithTheRequestSizeBeforeTheirProgressPoint) {
    ContextPtr stub = make_stub();
    Recorder r;
    Image img;
    const auto p = preview_params(7, 40, 24, KGGML_DIFFUSION_PREVIEW_PROJ, 3);
    ASSERT_EQ(simulate(stub.get(), p, r, img), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    EXPECT_EQ(steps_of(r), (std::vector<int32_t>{3, 6}));
    for (const auto & preview : r.previews) {
        EXPECT_EQ(preview.total, 7);
        EXPECT_EQ(preview.width, 40u);
        EXPECT_EQ(preview.height, 24u);
        EXPECT_EQ(preview.channels, 3u);
        EXPECT_EQ(preview.noisy, 0);
        EXPECT_EQ(preview.pixels, expected_pixels(preview.step, 40, 24)) << "scaled from the 5x3 latent frame";
    }
    EXPECT_EQ(r.progress, (std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7}));
    EXPECT_FALSE(r.wrong_thread);
    EXPECT_EQ(img.img.width, 40u);
}

TEST(DiffusionPreview, NoisyPreviewsAreTheirOwnChoice) {
    ContextPtr stub = make_stub();
    Recorder r;
    Image img;
    const auto p = preview_params(4, 16, 16, KGGML_DIFFUSION_PREVIEW_PROJ, 1, 1);
    ASSERT_EQ(simulate(stub.get(), p, r, img), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    EXPECT_EQ(steps_of(r), (std::vector<int32_t>{1, 2, 3, 4})) << "one preview per step, the noisy one";
    for (const auto & preview : r.previews) EXPECT_EQ(preview.noisy, 1);
}

TEST(DiffusionPreview, NoneWithoutACallbackOrAMode) {
    ContextPtr stub = make_stub();
    Recorder r;
    Image img;
    auto p = preview_params(3, 16, 16, KGGML_DIFFUSION_PREVIEW_NONE, 1);
    ASSERT_EQ(simulate(stub.get(), p, r, img), KGGML_STATUS_OK);
    p = preview_params(3, 16, 16, KGGML_DIFFUSION_PREVIEW_PROJ, 1);
    p.preview_cb = nullptr;
    Image img2;
    ASSERT_EQ(simulate(stub.get(), p, r, img2), KGGML_STATUS_OK);
    EXPECT_TRUE(r.previews.empty());
    EXPECT_EQ(r.progress.size(), 8u);
}

TEST(DiffusionPreview, BadSettingsAreInvalidArguments) {
    ContextPtr stub = make_stub();
    Recorder r;
    struct Case {
        int32_t mode;
        int32_t interval;
        const char * needle;
    };
    const Case cases[] = {
        {-1, 1, "preview_mode"},
        {4, 1, "preview_mode"},
        {KGGML_DIFFUSION_PREVIEW_PROJ, 0, "preview_interval"},
        {KGGML_DIFFUSION_PREVIEW_VAE, 10001, "preview_interval"},
        {KGGML_DIFFUSION_PREVIEW_TAE, 1, "taesd_path"},
    };
    for (const auto & c : cases) {
        SCOPED_TRACE(std::string(c.needle) + " mode " + std::to_string(c.mode));
        Image img;
        EXPECT_EQ(simulate(stub.get(), preview_params(3, 16, 16, c.mode, c.interval), r, img),
                  KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_NE(std::strstr(kggml_diffusion_last_error(), c.needle), nullptr) << kggml_diffusion_last_error();
        // The real entry point validates previews too, before it notices the stub has no model.
        auto p = preview_params(3, 16, 16, c.mode, c.interval);
        Image real;
        EXPECT_EQ(kggml_diffusion_generate(stub.get(), &p, nullptr, nullptr, &r, real.out()),
                  KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_NE(std::strstr(kggml_diffusion_last_error(), c.needle), nullptr) << kggml_diffusion_last_error();
    }
    EXPECT_TRUE(r.previews.empty());
    // An interval is irrelevant without previews.
    Image img;
    EXPECT_EQ(simulate(stub.get(), preview_params(3, 16, 16, KGGML_DIFFUSION_PREVIEW_NONE, 0), r, img),
              KGGML_STATUS_OK);
}

TEST(DiffusionPreview, AThrowingCallbackAbortsAtTheNextProgressPoint) {
    ContextPtr stub = make_stub();
    Recorder r;
    r.throw_at = 2;
    Image img;
    EXPECT_EQ(simulate(stub.get(), preview_params(6, 16, 16, KGGML_DIFFUSION_PREVIEW_PROJ, 1), r, img),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(steps_of(r), (std::vector<int32_t>{1}));
    EXPECT_EQ(r.progress, (std::vector<int32_t>{0, 1, 2})) << "the step's own progress point is where it stops";
    EXPECT_EQ(img.img.data, nullptr);
    // The next generation on the context is unaffected.
    Recorder again;
    Image ok;
    EXPECT_EQ(simulate(stub.get(), preview_params(2, 16, 16, KGGML_DIFFUSION_PREVIEW_PROJ, 1), again, ok),
              KGGML_STATUS_OK);
    EXPECT_EQ(steps_of(again), (std::vector<int32_t>{1, 2}));
}

TEST(DiffusionPreview, ConcurrentContextsEachReceiveOnlyTheirOwnPreviews) {
    // Two contexts generate at the same time on two threads with different sizes, step counts and intervals. The
    // preview path is process-wide upstream; every preview must reach only the generation of the calling thread.
    constexpr int kThreads = 2;
    std::vector<ContextPtr> contexts;
    for (int i = 0; i < kThreads; ++i) contexts.push_back(make_stub());
    struct PerThread {
        Recorder rec;
        kggml_status status = KGGML_STATUS_UNKNOWN;
        int32_t steps = 0;
        int32_t interval = 0;
        int32_t width = 0;
    };
    std::vector<PerThread> results(kThreads);
    std::mutex m;
    std::condition_variable cv;
    int ready = 0;
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i) {
        threads.emplace_back([&, i] {
            PerThread & pt = results[i];
            pt.steps = 200 + 37 * i;
            pt.interval = 1 + i;
            pt.width = 16 * (i + 1);
            {
                std::unique_lock<std::mutex> lock(m);
                ++ready;
                cv.notify_all();
                cv.wait(lock, [&] { return ready == kThreads; });
            }
            Image img;
            pt.status = simulate(contexts[i].get(),
                                 preview_params(pt.steps, pt.width, 8, KGGML_DIFFUSION_PREVIEW_PROJ, pt.interval),
                                 pt.rec, img);
        });
    }
    for (auto & t : threads) t.join();
    for (int i = 0; i < kThreads; ++i) {
        const PerThread & pt = results[i];
        SCOPED_TRACE("thread " + std::to_string(i));
        EXPECT_EQ(pt.status, KGGML_STATUS_OK);
        EXPECT_FALSE(pt.rec.wrong_thread);
        std::vector<int32_t> expected;
        for (int32_t s = pt.interval; s <= pt.steps; s += pt.interval) expected.push_back(s);
        EXPECT_EQ(steps_of(pt.rec), expected);
        for (const auto & preview : pt.rec.previews) {
            ASSERT_EQ(preview.total, pt.steps) << "saw another context's total";
            ASSERT_EQ(preview.width, static_cast<uint32_t>(pt.width)) << "saw another context's frame";
            ASSERT_EQ(preview.pixels, expected_pixels(preview.step, preview.width, 8));
        }
    }
}
