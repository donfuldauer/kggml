// Step caches (#423): stable-diffusion.cpp's real sampler and caches around the fake model of the test hooks, which counts
// how often it ran.
#include "fixtures.hpp"

#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

constexpr int32_t kSteps = 20;

ContextPtr image_model(bool dit) {
    kggml_diffusion_context * c = nullptr;
    EXPECT_EQ(kggml_diffusion_test_context_create_image_model(&c), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    if (dit) {
        EXPECT_EQ(kggml_diffusion_test_make_dit_model(c), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    }
    return ContextPtr(c);
}

/// 20 Euler steps without CFG: one model evaluation per step.
kggml_diffusion_generate_params request(int32_t mode) {
    kggml_diffusion_generate_params p{};
    EXPECT_EQ(kggml_diffusion_generate_default_params(&p), KGGML_STATUS_OK);
    p.prompt = "a cached image";
    p.sample_steps = kSteps;
    p.sample_method = 0; // euler
    p.cfg_scale = 1.0f;
    p.width = 64;
    p.height = 64;
    p.seed = 7;
    p.cache.mode = mode;
    return p;
}

struct Generated {
    std::vector<uint8_t> pixels;
    int32_t computes = 0;
    int32_t cached = 0;
    int32_t progress_steps = 0;
};

void count_steps(int32_t step, int32_t /*total*/, float /*seconds*/, void * user_data) {
    if (step > 0) ++*static_cast<int32_t *>(user_data);
}

Generated generate(kggml_diffusion_context * c, const kggml_diffusion_generate_params & p) {
    Generated run;
    Image img;
    const int32_t before = kggml_diffusion_test_model_computes(c);
    EXPECT_EQ(kggml_diffusion_generate(c, &p, count_steps, nullptr, &run.progress_steps, img.out()), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
    run.computes = kggml_diffusion_test_model_computes(c) - before;
    run.cached = kggml_diffusion_cached_steps(c);
    if (img.img.data != nullptr) {
        run.pixels.assign(img.img.data, img.img.data + size_t{img.img.width} * img.img.height * 3);
    }
    return run;
}

void record_preview(int32_t step, int32_t /*total*/, const kggml_diffusion_image_view * /*frame*/, int32_t /*noisy*/,
                    void * user_data) {
    static_cast<std::vector<int32_t> *>(user_data)->push_back(step);
}

kggml_status status_of(kggml_diffusion_context * c, const kggml_diffusion_generate_params & p) {
    Image img;
    return kggml_diffusion_generate(c, &p, nullptr, nullptr, nullptr, img.out());
}

bool last_error_has(const char * needle) {
    return std::strstr(kggml_diffusion_last_error(), needle) != nullptr;
}

struct ModeCase {
    int32_t mode;
    bool dit;
};
const ModeCase kSupported[] = {
    {KGGML_DIFFUSION_CACHE_UCACHE, false},   {KGGML_DIFFUSION_CACHE_SPECTRUM, false},
    {KGGML_DIFFUSION_CACHE_EASYCACHE, true}, {KGGML_DIFFUSION_CACHE_DBCACHE, true},
    {KGGML_DIFFUSION_CACHE_SPECTRUM, true},
};

} // namespace

// #567: the discrete scheduler's last timestep rounds to just below 0 with these step counts (22 everywhere, 20 where the
// compiler fuses the multiply and the subtraction), which read before the sigma table; the sanitizer builds report it.
TEST(DiffusionSchedule, StepCountsWhoseLastTimestepRoundsBelowZeroStayInTheTable) {
    const ContextPtr c = image_model(false);
    for (const int32_t steps : {20, 22}) {
        kggml_diffusion_generate_params p = request(KGGML_DIFFUSION_CACHE_NONE);
        p.sample_steps = steps;
        EXPECT_EQ(generate(c.get(), p).progress_steps, steps);
    }
}

TEST(DiffusionCache, ContextInfoNamesTheModesOfTheModel) {
    kggml_diffusion_context_info info{};
    ASSERT_EQ(kggml_diffusion_context_get_info(image_model(false).get(), &info), KGGML_STATUS_OK);
    EXPECT_EQ(info.cache_modes, (1 << KGGML_DIFFUSION_CACHE_UCACHE) | (1 << KGGML_DIFFUSION_CACHE_SPECTRUM));
    ASSERT_EQ(kggml_diffusion_context_get_info(image_model(true).get(), &info), KGGML_STATUS_OK);
    EXPECT_EQ(info.cache_modes, (1 << KGGML_DIFFUSION_CACHE_EASYCACHE) | (1 << KGGML_DIFFUSION_CACHE_DBCACHE) |
                                    (1 << KGGML_DIFFUSION_CACHE_SPECTRUM));
    ASSERT_EQ(kggml_diffusion_context_get_info(make_stub().get(), &info), KGGML_STATUS_OK);
    EXPECT_EQ(info.cache_modes, 0);
}

TEST(DiffusionCache, EveryModeReplacesModelEvaluationsAndReportsThem) {
    for (const auto & k : kSupported) {
        SCOPED_TRACE("mode " + std::to_string(k.mode) + (k.dit ? " DiT" : " UNet"));
        const ContextPtr c = image_model(k.dit);
        const Generated full = generate(c.get(), request(KGGML_DIFFUSION_CACHE_NONE));
        EXPECT_EQ(full.computes, kSteps);
        EXPECT_EQ(full.cached, 0);

        const Generated cached = generate(c.get(), request(k.mode));
        EXPECT_GT(cached.cached, 0);
        EXPECT_EQ(cached.computes, kSteps - cached.cached);
        EXPECT_EQ(cached.progress_steps, full.progress_steps) << "a reused step is still reported";
        EXPECT_EQ(cached.pixels.size(), full.pixels.size());
        EXPECT_EQ(generate(c.get(), request(k.mode)).pixels, cached.pixels) << "deterministic";

        const Generated again = generate(c.get(), request(KGGML_DIFFUSION_CACHE_NONE));
        EXPECT_EQ(again.pixels, full.pixels) << "a cache leaves nothing behind";
        EXPECT_EQ(again.cached, 0);
    }
}

TEST(DiffusionCache, ThresholdZeroNeverReuses) {
    for (const auto & k : kSupported) {
        if (k.mode == KGGML_DIFFUSION_CACHE_SPECTRUM) continue;
        SCOPED_TRACE("mode " + std::to_string(k.mode));
        const ContextPtr c = image_model(k.dit);
        auto p = request(k.mode);
        p.cache.threshold = 0.0f;
        const Generated run = generate(c.get(), p);
        EXPECT_EQ(run.cached, 0);
        EXPECT_EQ(run.computes, kSteps);
        EXPECT_EQ(run.pixels, generate(c.get(), request(KGGML_DIFFUSION_CACHE_NONE)).pixels);
    }
}

TEST(DiffusionCache, TheRangeAndTheWarmupLimitTheReuse) {
    const ContextPtr unet = image_model(false);
    auto p = request(KGGML_DIFFUSION_CACHE_UCACHE);
    const int32_t all = generate(unet.get(), p).cached;
    p.cache.start_fraction = 0.6f;
    const int32_t late = generate(unet.get(), p).cached;
    EXPECT_LT(late, all);

    p = request(KGGML_DIFFUSION_CACHE_SPECTRUM);
    const int32_t spectrum = generate(unet.get(), p).cached;
    p.cache.end_fraction = 0.5f;
    EXPECT_LT(generate(unet.get(), p).cached, spectrum);
    p.cache.end_fraction = 0.01f; // less than one step: upstream would read it as "no end"
    EXPECT_EQ(generate(unet.get(), p).cached, 0);
    p.cache.end_fraction = -1.0f;
    p.cache.spectrum_warmup_steps = kSteps;
    EXPECT_EQ(generate(unet.get(), p).cached, 0);
}

TEST(DiffusionCache, WithGuidanceBothConditionsAreReused) {
    const ContextPtr c = image_model(false);
    auto p = request(KGGML_DIFFUSION_CACHE_UCACHE);
    p.cfg_scale = 7.0f;
    const Generated run = generate(c.get(), p);
    EXPECT_GT(run.cached, 0);
    EXPECT_EQ(run.computes, 2 * (kSteps - run.cached));
}

TEST(DiffusionCache, EachImageOfABatchHasItsOwnCache) {
    const ContextPtr c = image_model(false);
    for (const int32_t mode : {KGGML_DIFFUSION_CACHE_UCACHE, KGGML_DIFFUSION_CACHE_SPECTRUM}) {
        SCOPED_TRACE("mode " + std::to_string(mode));
        std::vector<std::vector<uint8_t>> single;
        int32_t cached = 0;
        auto p = request(mode);
        for (int32_t i = 0; i < 2; ++i) {
            p.seed = 7 + i;
            const Generated run = generate(c.get(), p);
            single.push_back(run.pixels);
            cached += run.cached;
        }
        p.seed = 7;
        p.batch_count = 2;
        p.image_cb = [](int32_t, int64_t, const kggml_diffusion_image_view * image, void * user_data) {
            static_cast<std::vector<std::vector<uint8_t>> *>(user_data)->emplace_back(
                image->data, image->data + size_t{image->width} * image->height * image->channels);
        };
        std::vector<std::vector<uint8_t>> batch;
        Image img;
        ASSERT_EQ(kggml_diffusion_generate(c.get(), &p, nullptr, nullptr, &batch, img.out()), KGGML_STATUS_OK)
            << kggml_diffusion_last_error();
        EXPECT_EQ(batch, single);
        EXPECT_EQ(kggml_diffusion_cached_steps(c.get()), cached);
    }
}

TEST(DiffusionCache, AnAbortedGenerationReportsNoCachedSteps) {
    const ContextPtr c = image_model(false);
    const auto p = request(KGGML_DIFFUSION_CACHE_SPECTRUM);
    ASSERT_GT(generate(c.get(), p).cached, 0);
    Image img;
    int32_t polls = 0;
    const kggml_diffusion_abort_callback stop = [](void * user_data) -> int32_t {
        return ++*static_cast<int32_t *>(user_data) > 12 ? 1 : 0;
    };
    EXPECT_EQ(kggml_diffusion_generate(c.get(), &p, nullptr, stop, &polls, img.out()), KGGML_STATUS_CANCELLED);
    EXPECT_EQ(kggml_diffusion_cached_steps(c.get()), 0);
    EXPECT_EQ(kggml_diffusion_cached_steps(nullptr), 0);
}

TEST(DiffusionCache, ARejectedRequestClearsTheCachedSteps) {
    const ContextPtr c = image_model(false);
    const auto cached = request(KGGML_DIFFUSION_CACHE_SPECTRUM);
    ASSERT_GT(generate(c.get(), cached).cached, 0);
    EXPECT_EQ(status_of(c.get(), request(KGGML_DIFFUSION_CACHE_EASYCACHE)), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_diffusion_cached_steps(c.get()), 0);

    ASSERT_GT(generate(c.get(), cached).cached, 0);
    kggml_diffusion_request_abort(c.get());
    EXPECT_EQ(status_of(c.get(), cached), KGGML_STATUS_CANCELLED);
    EXPECT_EQ(kggml_diffusion_cached_steps(c.get()), 0);
}

TEST(DiffusionCache, EveryStepStillSendsItsPreview) {
    for (const auto & k : kSupported) {
        for (const int32_t noisy : {0, 1}) {
            SCOPED_TRACE("mode " + std::to_string(k.mode) + (k.dit ? " DiT" : " UNet") + (noisy != 0 ? " noisy" : ""));
            const ContextPtr c = image_model(k.dit);
            auto p = request(k.mode);
            p.preview_mode = KGGML_DIFFUSION_PREVIEW_PROJ;
            p.preview_interval = 1;
            p.preview_noisy = noisy;
            p.preview_cb = record_preview;
            std::vector<int32_t> steps;
            Image img;
            ASSERT_EQ(kggml_diffusion_generate(c.get(), &p, nullptr, nullptr, &steps, img.out()), KGGML_STATUS_OK)
                << kggml_diffusion_last_error();
            EXPECT_GT(kggml_diffusion_cached_steps(c.get()), 0);
            std::vector<int32_t> every;
            for (int32_t step = 1; step <= kSteps; ++step) every.push_back(step);
            EXPECT_EQ(steps, every);
        }
    }
}

TEST(DiffusionCache, ModesUpstreamWouldIgnoreAreInvalidArguments) {
    const ContextPtr unet = image_model(false);
    const ContextPtr dit = image_model(true);
    for (const int32_t mode : {KGGML_DIFFUSION_CACHE_EASYCACHE, KGGML_DIFFUSION_CACHE_DBCACHE}) {
        EXPECT_EQ(status_of(unet.get(), request(mode)), KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_TRUE(last_error_has("does not support this model")) << kggml_diffusion_last_error();
    }
    EXPECT_EQ(status_of(dit.get(), request(KGGML_DIFFUSION_CACHE_UCACHE)), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(last_error_has("does not support this model")) << kggml_diffusion_last_error();
    for (const int32_t mode : {-1, 4, 5, 7}) { // 4 and 5: TaylorSeer and Cache-DiT
        EXPECT_EQ(status_of(dit.get(), request(mode)), KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_TRUE(last_error_has("is not supported")) << kggml_diffusion_last_error();
    }
    auto p = request(KGGML_DIFFUSION_CACHE_SPECTRUM);
    for (const int32_t sampler : {15, 16}) { // euler_cfg_pp, euler_a_cfg_pp
        p.sample_method = sampler;
        EXPECT_EQ(status_of(unet.get(), p), KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_TRUE(last_error_has("CFG++")) << kggml_diffusion_last_error();
    }
}

TEST(DiffusionCache, OutOfRangeParametersOfTheModeAreInvalidArguments) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    struct Case {
        int32_t mode;
        const char * needle;
        void (*set)(kggml_diffusion_cache_params &, float);
        std::vector<float> values;
    };
    using P = kggml_diffusion_cache_params;
    const Case cases[] = {
        {KGGML_DIFFUSION_CACHE_UCACHE, "threshold", [](P & c, float v) { c.threshold = v; }, {nan, inf, -inf}},
        {KGGML_DIFFUSION_CACHE_UCACHE,
         "start_fraction",
         [](P & c, float v) { c.start_fraction = v; },
         {nan, -0.1f, 0.95f, 1.0f}},
        {KGGML_DIFFUSION_CACHE_UCACHE, "end_fraction", [](P & c, float v) { c.end_fraction = v; }, {nan, 0.0f, 1.1f}},
        {KGGML_DIFFUSION_CACHE_UCACHE, "start_fraction", [](P & c, float v) { c.end_fraction = v; }, {0.1f}},
        {KGGML_DIFFUSION_CACHE_UCACHE, "error_decay", [](P & c, float v) { c.error_decay = v; }, {nan, -0.1f, 1.1f}},
        {KGGML_DIFFUSION_CACHE_SPECTRUM, "end_fraction", [](P & c, float v) { c.end_fraction = v; }, {nan, 0.0f, 1.1f}},
        {KGGML_DIFFUSION_CACHE_SPECTRUM,
         "spectrum_blend",
         [](P & c, float v) { c.spectrum_blend = v; },
         {nan, -1.0f, 2.0f}},
        {KGGML_DIFFUSION_CACHE_SPECTRUM,
         "spectrum_degree",
         [](P & c, float v) { c.spectrum_degree = static_cast<int32_t>(v); },
         {0.0f, 9.0f}},
        {KGGML_DIFFUSION_CACHE_SPECTRUM,
         "spectrum_regularization",
         [](P & c, float v) { c.spectrum_regularization = v; },
         {nan, inf, 0.0f}},
        {KGGML_DIFFUSION_CACHE_SPECTRUM,
         "spectrum_window must",
         [](P & c, float v) { c.spectrum_window = static_cast<int32_t>(v); },
         {0.0f, 10001.0f}},
        {KGGML_DIFFUSION_CACHE_SPECTRUM,
         "spectrum_window_growth",
         [](P & c, float v) { c.spectrum_window_growth = v; },
         {nan, -1.0f, inf}},
        {KGGML_DIFFUSION_CACHE_SPECTRUM,
         "spectrum_warmup_steps",
         [](P & c, float v) { c.spectrum_warmup_steps = static_cast<int32_t>(v); },
         {-1.0f, 10001.0f}},
    };
    const ContextPtr c = image_model(false);
    for (const auto & k : cases) {
        for (const float value : k.values) {
            SCOPED_TRACE(std::string(k.needle) + " = " + std::to_string(value));
            auto p = request(k.mode);
            k.set(p.cache, value);
            EXPECT_EQ(status_of(c.get(), p), KGGML_STATUS_INVALID_ARGUMENT);
            EXPECT_TRUE(last_error_has(k.needle)) << kggml_diffusion_last_error();
        }
    }
}
