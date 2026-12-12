// Image-to-image / inpainting (#291): the native validation of kggml_diffusion_generate() (on stub contexts, which reach
// every check before "context has no model"), the defaults, the vae_encoder info, and the progress phases reported by
// kggml_diffusion_progress_phase() through the real dispatch (kggml_diffusion_test_simulate_generate_phases()).
#include "fixtures.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace kggml::test;

namespace {

constexpr int32_t kWidth = 16;
constexpr int32_t kHeight = 8;

struct Pixels {
    std::vector<uint8_t> rgb = std::vector<uint8_t>(static_cast<size_t>(kWidth * kHeight * 3), 0x80);
    std::vector<uint8_t> mask = std::vector<uint8_t>(static_cast<size_t>(kWidth * kHeight), 0xFF);
};

kggml_diffusion_generate_params img2img_params(const Pixels & px) {
    kggml_diffusion_generate_params p{};
    EXPECT_EQ(kggml_diffusion_generate_default_params(&p), KGGML_STATUS_OK);
    p.prompt = "a lighthouse";
    p.width = kWidth;
    p.height = kHeight;
    p.sample_steps = 2;
    p.init_image = kggml_diffusion_image_view{px.rgb.data(), kWidth, kHeight, 3};
    p.strength = 0.5f;
    return p;
}

/// Status and last error of kggml_diffusion_generate() with `p` on `c`.
std::pair<kggml_status, std::string> generate(kggml_diffusion_context * c, const kggml_diffusion_generate_params & p) {
    Image img;
    const kggml_status s = kggml_diffusion_generate(c, &p, nullptr, nullptr, nullptr, img.out());
    return {s, kggml_diffusion_last_error()};
}

ContextPtr make_encoder_stub() {
    ContextPtr c = make_stub();
    EXPECT_EQ(kggml_diffusion_test_set_vae_encoder(c.get(), 1), KGGML_STATUS_OK);
    return c;
}

void expect_invalid(kggml_diffusion_context * c, const kggml_diffusion_generate_params & p, const char * needle) {
    const auto [status, message] = generate(c, p);
    EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT) << message;
    EXPECT_NE(message.find(needle), std::string::npos) << message;
}

struct PhaseRecorder {
    std::vector<std::pair<int32_t, int32_t>> points; // (phase, step)
    int32_t abort_at_encode_tile = -1;
};

void record_phase(int32_t step, int32_t /*total*/, float /*seconds*/, void * user_data) {
    auto * r = static_cast<PhaseRecorder *>(user_data);
    r->points.emplace_back(kggml_diffusion_progress_phase(), step);
}

int32_t abort_in_encode(void * user_data) {
    const auto * r = static_cast<const PhaseRecorder *>(user_data);
    if (r->abort_at_encode_tile < 0 || r->points.empty()) return 0;
    const auto & last = r->points.back();
    return last.first == KGGML_DIFFUSION_PHASE_VAE_ENCODE && last.second >= r->abort_at_encode_tile ? 1 : 0;
}

} // namespace

TEST(DiffusionImg2Img, DefaultsAreTxt2ImgWithUpstreamStrength) {
    kggml_diffusion_generate_params p{};
    std::memset(&p, 0xAB, sizeof(p));
    ASSERT_EQ(kggml_diffusion_generate_default_params(&p), KGGML_STATUS_OK);
    EXPECT_EQ(p.init_image.data, nullptr);
    EXPECT_EQ(p.init_image.width, 0u);
    EXPECT_EQ(p.init_image.height, 0u);
    EXPECT_EQ(p.init_image.channels, 0u);
    EXPECT_EQ(p.mask_image.data, nullptr);
    EXPECT_EQ(p.mask_image.channels, 0u);
    EXPECT_EQ(p.strength, 0.75f);

    kggml_diffusion_context_params cp{};
    ASSERT_EQ(kggml_diffusion_context_default_params(&cp), KGGML_STATUS_OK);
    EXPECT_EQ(cp.vae_decode_only, 1);
}

TEST(DiffusionImg2Img, InfoReportsTheVaeEncoder) {
    ContextPtr c = make_stub();
    kggml_diffusion_context_info info{};
    ASSERT_EQ(kggml_diffusion_context_get_info(c.get(), &info), KGGML_STATUS_OK);
    EXPECT_EQ(info.vae_encoder, 0);
    ASSERT_EQ(kggml_diffusion_test_set_vae_encoder(c.get(), 1), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_diffusion_context_get_info(c.get(), &info), KGGML_STATUS_OK);
    EXPECT_EQ(info.vae_encoder, 1);
    ASSERT_EQ(kggml_diffusion_test_set_vae_encoder(c.get(), 0), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_diffusion_context_get_info(c.get(), &info), KGGML_STATUS_OK);
    EXPECT_EQ(info.vae_encoder, 0);
    EXPECT_EQ(kggml_diffusion_test_set_vae_encoder(nullptr, 1), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(DiffusionImg2Img, AnInitImageOnADecodeOnlyContextIsRejectedInsteadOfAborting) {
    // Upstream would GGML_ASSERT(!decode_only) inside the VAE encode and kill the process.
    const Pixels px;
    ContextPtr c = make_stub();
    expect_invalid(c.get(), img2img_params(px), "vae_decode_only = 0");
}

TEST(DiffusionImg2Img, AWellFormedRequestPassesValidation) {
    const Pixels px;
    ContextPtr c = make_encoder_stub();
    auto p = img2img_params(px);
    expect_invalid(c.get(), p, "context has no model"); // the first check after the image-to-image ones
    p.mask_image = kggml_diffusion_image_view{px.mask.data(), kWidth, kHeight, 1};
    expect_invalid(c.get(), p, "context has no model");
    for (const float strength : {1.0f, 0.0001f, std::nextafter(0.0f, 1.0f)}) {
        p.strength = strength;
        expect_invalid(c.get(), p, "context has no model");
    }
    // Txt2img ignores strength entirely.
    kggml_diffusion_generate_params txt = img2img_params(px);
    txt.init_image = kggml_diffusion_image_view{nullptr, 0, 0, 0};
    txt.strength = std::numeric_limits<float>::quiet_NaN();
    expect_invalid(c.get(), txt, "context has no model");
}

TEST(DiffusionImg2Img, TheInitImageMustBeRgbOfTheRequestSize) {
    const Pixels px;
    ContextPtr c = make_encoder_stub();
    for (const uint32_t channels : {1u, 2u, 4u}) {
        auto p = img2img_params(px);
        p.init_image.channels = channels;
        expect_invalid(c.get(), p, "init_image must have 3 channels");
    }
    auto wide = img2img_params(px);
    wide.init_image.width = kWidth * 2;
    expect_invalid(c.get(), wide, "init_image must be exactly 16x8");
    auto tall = img2img_params(px);
    tall.init_image.height = kHeight / 2;
    expect_invalid(c.get(), tall, "init_image must be exactly 16x8");
}

TEST(DiffusionImg2Img, TheMaskNeedsAnInitImageOneChannelAndItsSize) {
    const Pixels px;
    ContextPtr c = make_encoder_stub();
    auto no_init = img2img_params(px);
    no_init.init_image = kggml_diffusion_image_view{nullptr, 0, 0, 0};
    no_init.mask_image = kggml_diffusion_image_view{px.mask.data(), kWidth, kHeight, 1};
    expect_invalid(c.get(), no_init, "mask_image needs an init_image");

    auto rgb_mask = img2img_params(px);
    rgb_mask.mask_image = kggml_diffusion_image_view{px.rgb.data(), kWidth, kHeight, 3};
    expect_invalid(c.get(), rgb_mask, "mask_image must have 1 channel");

    auto small_mask = img2img_params(px);
    small_mask.mask_image = kggml_diffusion_image_view{px.mask.data(), kWidth / 2, kHeight, 1};
    expect_invalid(c.get(), small_mask, "mask_image must be the init_image's size");
}

TEST(DiffusionImg2Img, StrengthIsInTheHalfOpenUnitInterval) {
    const Pixels px;
    ContextPtr c = make_encoder_stub();
    for (const float strength : {0.0f, -0.1f, 1.0001f, 2.0f, std::numeric_limits<float>::quiet_NaN(),
                                 std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
        auto p = img2img_params(px);
        p.strength = strength;
        expect_invalid(c.get(), p, "strength must be in (0, 1]");
    }
}

TEST(DiffusionImg2Img, ThePhaseIsNoneOutsideAProgressCallback) {
    EXPECT_EQ(kggml_diffusion_progress_phase(), KGGML_DIFFUSION_PHASE_NONE);
    ContextPtr c = make_stub();
    Image img;
    ASSERT_EQ(kggml_diffusion_test_simulate_generate_phases(c.get(), 1, 1, 1, 8, 8, nullptr, nullptr, nullptr, -1, 0,
                                                            img.out()),
              KGGML_STATUS_OK);
    EXPECT_EQ(kggml_diffusion_progress_phase(), KGGML_DIFFUSION_PHASE_NONE);
}

TEST(DiffusionImg2Img, PhasesFollowEncodeThenDenoiseThenDecode) {
    ContextPtr c = make_stub();
    PhaseRecorder r;
    Image img;
    ASSERT_EQ(kggml_diffusion_test_simulate_generate_phases(c.get(), 3, 4, 2, 8, 8, record_phase, nullptr, &r, -1, 0,
                                                            img.out()),
              KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
    std::vector<std::pair<int32_t, int32_t>> expected;
    for (int32_t i = 0; i <= 3; ++i) expected.emplace_back(KGGML_DIFFUSION_PHASE_VAE_ENCODE, i);
    for (int32_t i = 0; i <= 4; ++i) expected.emplace_back(KGGML_DIFFUSION_PHASE_DENOISING, i);
    for (int32_t i = 0; i <= 2; ++i) expected.emplace_back(KGGML_DIFFUSION_PHASE_VAE_DECODE, i);
    EXPECT_EQ(r.points, expected);
    EXPECT_EQ(img.img.width, 8u);
}

TEST(DiffusionImg2Img, Txt2ImgPhasesAreUnchanged) {
    ContextPtr c = make_stub();
    PhaseRecorder r;
    Image img;
    ASSERT_EQ(kggml_diffusion_test_simulate_generate(c.get(), 2, 8, 8, record_phase, nullptr, &r, -1, 0, img.out()),
              KGGML_STATUS_OK);
    const std::vector<std::pair<int32_t, int32_t>> expected = {{KGGML_DIFFUSION_PHASE_DENOISING, 0},
                                                               {KGGML_DIFFUSION_PHASE_DENOISING, 1},
                                                               {KGGML_DIFFUSION_PHASE_DENOISING, 2}};
    EXPECT_EQ(r.points, expected);
}

TEST(DiffusionImg2Img, AnAbortDuringTheEncodeStopsAtTheNextEncodeTile) {
    ContextPtr c = make_stub();
    PhaseRecorder r;
    r.abort_at_encode_tile = 1;
    Image img;
    const kggml_status s = kggml_diffusion_test_simulate_generate_phases(c.get(), 3, 4, 2, 8, 8, record_phase,
                                                                         abort_in_encode, &r, -1, 0, img.out());
    EXPECT_EQ(s, KGGML_STATUS_CANCELLED) << kggml_diffusion_last_error();
    const std::vector<std::pair<int32_t, int32_t>> expected = {{KGGML_DIFFUSION_PHASE_VAE_ENCODE, 0},
                                                               {KGGML_DIFFUSION_PHASE_VAE_ENCODE, 1}};
    EXPECT_EQ(r.points, expected);
    EXPECT_EQ(img.img.data, nullptr);
    // The scope was unwound: the next generation starts denoising, outside any phase scope.
    EXPECT_EQ(kggml_diffusion_progress_phase(), KGGML_DIFFUSION_PHASE_NONE);
    PhaseRecorder next;
    Image again;
    ASSERT_EQ(kggml_diffusion_test_simulate_generate(c.get(), 1, 8, 8, record_phase, nullptr, &next, -1, 0, again.out()),
              KGGML_STATUS_OK);
    ASSERT_FALSE(next.points.empty());
    EXPECT_EQ(next.points.front().first, KGGML_DIFFUSION_PHASE_DENOISING);
}

TEST(DiffusionImg2Img, ALatchedAbortDuringTheEncodeIsCancelled) {
    ContextPtr c = make_stub();
    struct State {
        kggml_diffusion_context * context;
        int32_t calls = 0;
    } st{c.get()};
    auto latch = [](int32_t step, int32_t, float, void * user_data) {
        auto * s = static_cast<State *>(user_data);
        ++s->calls;
        if (kggml_diffusion_progress_phase() == KGGML_DIFFUSION_PHASE_VAE_ENCODE && step == 2) {
            kggml_diffusion_request_abort(s->context);
        }
    };
    Image img;
    EXPECT_EQ(kggml_diffusion_test_simulate_generate_phases(c.get(), 4, 4, 0, 8, 8, latch, nullptr, &st, -1, 0,
                                                            img.out()),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(st.calls, 3);
    kggml_diffusion_clear_abort(c.get());
}

TEST(DiffusionImg2Img, NegativeTileCountsAreInvalid) {
    ContextPtr c = make_stub();
    Image img;
    EXPECT_EQ(kggml_diffusion_test_simulate_generate_phases(c.get(), -1, 1, 0, 8, 8, nullptr, nullptr, nullptr, -1, 0,
                                                            img.out()),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_diffusion_test_simulate_generate_phases(c.get(), 0, 1, -1, 8, 8, nullptr, nullptr, nullptr, -1, 0,
                                                            img.out()),
              KGGML_STATUS_INVALID_ARGUMENT);
}
