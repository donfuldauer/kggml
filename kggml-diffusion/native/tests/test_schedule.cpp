// Noise schedules (#567, #569): every scheduler stays inside its tables and finite for every step count.
#include "fixtures.hpp"

#include <cmath>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

constexpr float kLastTimestep = 999.0f;
constexpr int32_t kSchedulers = 11; // stable-diffusion.cpp's scheduler_t, discrete .. bong_tangent

ContextPtr image_model() {
    kggml_diffusion_context * c = nullptr;
    EXPECT_EQ(kggml_diffusion_test_context_create_image_model(&c), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    return ContextPtr(c);
}

float sigma(const ContextPtr & c, float t) {
    float value = -1.0f;
    EXPECT_EQ(kggml_diffusion_test_t_to_sigma(c.get(), t, &value), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    return value;
}

/// The discrete scheduler's last timestep for `steps`, with the multiply and the subtraction rounded separately. The
/// volatile product keeps the compiler from fusing them.
float last_timestep_plain(int32_t steps) {
    const float step = kLastTimestep / static_cast<float>(steps - 1);
    const volatile float product = step * static_cast<float>(steps - 1);
    return kLastTimestep - product;
}

/// The same with one rounding, as compilers fuse it by default on ARM64.
float last_timestep_fused(int32_t steps) {
    const float step = kLastTimestep / static_cast<float>(steps - 1);
    return std::fma(-step, static_cast<float>(steps - 1), kLastTimestep);
}

} // namespace

TEST(DiffusionSchedule, TimestepsOutsideTheTableUseItsEnds) {
    const ContextPtr c = image_model();
    const float first = sigma(c, 0.0f);
    const float last = sigma(c, kLastTimestep);
    ASSERT_GT(first, 0.0f);
    ASSERT_GT(last, first);
    // -0.5 gives whatever lies before the table half the weight, so an unclamped read shows without a sanitizer too.
    for (const float t : {-1e-5f, -0.5f}) EXPECT_EQ(sigma(c, t), first) << t;
    for (const float t : {999.0001f, 999.5f}) EXPECT_EQ(sigma(c, t), last) << t;
    EXPECT_GT(sigma(c, 0.5f), first);
    EXPECT_LT(sigma(c, 998.5f), last);
}

TEST(DiffusionSchedule, TheLastDiscreteTimestepStaysInTheTableForEveryStepCount) {
    // 20 steps underflow only fused, 22 either way.
    ASSERT_GE(last_timestep_plain(20), 0.0f);
    ASSERT_LT(last_timestep_fused(20), 0.0f);
    ASSERT_LT(last_timestep_plain(22), 0.0f);
    ASSERT_LT(last_timestep_fused(22), 0.0f);

    const ContextPtr c = image_model();
    const float first = sigma(c, 0.0f);
    for (int32_t steps = 2; steps <= 1000; ++steps) {
        for (const float t : {last_timestep_plain(steps), last_timestep_fused(steps)}) {
            if (t < 0.0f) {
                EXPECT_EQ(sigma(c, t), first) << steps << " steps, t = " << t;
            }
        }
    }
}

// The scheduler itself, however this build rounds: under ASan + UBSan an out-of-bounds read fails the test.
TEST(DiffusionSchedule, AffectedStepCountsGenerate) {
    const ContextPtr c = image_model();
    for (const int32_t steps : {20, 22, 43, 46}) {
        SCOPED_TRACE(std::to_string(steps) + " steps");
        kggml_diffusion_generate_params p{};
        ASSERT_EQ(kggml_diffusion_generate_default_params(&p), KGGML_STATUS_OK);
        p.prompt = "a schedule";
        p.sample_steps = steps;
        p.sample_method = 0; // euler
        p.scheduler = 0;     // discrete
        p.cfg_scale = 1.0f;
        p.width = 64;
        p.height = 64;
        p.seed = 7;
        Image img;
        const int32_t before = kggml_diffusion_test_model_computes(c.get());
        EXPECT_EQ(kggml_diffusion_generate(c.get(), &p, nullptr, nullptr, nullptr, img.out()), KGGML_STATUS_OK)
            << kggml_diffusion_last_error();
        EXPECT_EQ(kggml_diffusion_test_model_computes(c.get()) - before, steps);
    }
}

// #569: the fake model is an SD 1.x one, so every scheduler applies. 1 step and 8283 steps (AYS, GITS) read outside a table,
// which ASan reports; Karras and exponential returned NaN for 1 step.
TEST(DiffusionSchedule, EverySchedulerIsFiniteForEveryStepCount) {
    const ContextPtr c = image_model();
    std::vector<int32_t> counts;
    for (int32_t steps = 1; steps <= 64; ++steps) counts.push_back(steps);
    for (const int32_t steps : {1000, 8283, 10000}) counts.push_back(steps);
    for (int32_t scheduler = 0; scheduler < kSchedulers; ++scheduler) {
        for (const int32_t steps : counts) {
            SCOPED_TRACE("scheduler " + std::to_string(scheduler) + ", " + std::to_string(steps) + " steps");
            std::vector<float> sigmas(static_cast<size_t>(steps) + 1);
            ASSERT_EQ(kggml_diffusion_test_schedule(c.get(), scheduler, steps, sigmas.data(), sigmas.size()),
                      KGGML_STATUS_OK)
                << kggml_diffusion_last_error();
            EXPECT_GT(sigmas.front(), 0.0f);
            EXPECT_EQ(sigmas.back(), 0.0f);
            for (const float value : sigmas) ASSERT_TRUE(std::isfinite(value) && value >= 0.0f) << value;
        }
    }
    float sigma = 0.0f;
    EXPECT_EQ(kggml_diffusion_test_schedule(c.get(), kSchedulers, 1, &sigma, 1), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(DiffusionSchedule, EverySchedulerGeneratesWithOneStep) {
    const ContextPtr c = image_model();
    for (int32_t scheduler = 0; scheduler < kSchedulers; ++scheduler) {
        SCOPED_TRACE("scheduler " + std::to_string(scheduler));
        kggml_diffusion_generate_params p{};
        ASSERT_EQ(kggml_diffusion_generate_default_params(&p), KGGML_STATUS_OK);
        p.prompt = "one step";
        p.sample_steps = 1;
        p.sample_method = 0; // euler
        p.scheduler = scheduler;
        p.cfg_scale = 1.0f;
        p.width = 64;
        p.height = 64;
        p.seed = 7;
        Image img;
        const int32_t before = kggml_diffusion_test_model_computes(c.get());
        EXPECT_EQ(kggml_diffusion_generate(c.get(), &p, nullptr, nullptr, nullptr, img.out()), KGGML_STATUS_OK)
            << kggml_diffusion_last_error();
        EXPECT_EQ(kggml_diffusion_test_model_computes(c.get()) - before, 1);
    }
}
