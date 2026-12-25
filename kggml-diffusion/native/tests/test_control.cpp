// ControlNet (#419). A generated ControlNet with stable-diffusion.cpp's real network (a tenth of the real width) runs in
// its real sampler next to the fake model of the test hooks; the Canny preprocessing is compared with golden images.
#include "fixtures.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

using namespace kggml::test;

namespace {

/// A generated ControlNet file, deleted with the object.
struct ControlNetFile {
    std::string path = temp_path("kggml-diffusion-control-", ".gguf");
    explicit ControlNetFile(int32_t variant) {
        EXPECT_EQ(kggml_diffusion_test_write_control_net(path.c_str(), variant), KGGML_STATUS_OK)
            << kggml_diffusion_last_error();
    }
    ~ControlNetFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    ControlNetFile(const ControlNetFile &) = delete;
    ControlNetFile & operator=(const ControlNetFile &) = delete;
};

ContextPtr image_model() {
    kggml_diffusion_context * c = nullptr;
    EXPECT_EQ(kggml_diffusion_test_context_create_image_model(&c), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    return ContextPtr(c);
}

ContextPtr controlled_model() {
    ContextPtr c = image_model();
    const ControlNetFile file(KGGML_DIFFUSION_TEST_CONTROL_NET_SD1);
    EXPECT_EQ(kggml_diffusion_test_load_control_net(c.get(), file.path.c_str(), KGGML_DIFFUSION_TEST_MODEL_SD1),
              KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
    return c;
}

struct Rgb {
    uint32_t width;
    uint32_t height;
    std::vector<uint8_t> pixels;
    Rgb(uint32_t w, uint32_t h, uint8_t value) : width(w), height(h), pixels(size_t{w} * h * 3, value) {}
    [[nodiscard]] kggml_diffusion_image_view view() const { return {pixels.data(), width, height, 3}; }
    void set(uint32_t x, uint32_t y, uint8_t value) {
        std::fill_n(pixels.begin() + static_cast<std::ptrdiff_t>((size_t{y} * width + x) * 3), 3, value);
    }
    [[nodiscard]] uint8_t at(uint32_t x, uint32_t y) const { return pixels[(size_t{y} * width + x) * 3]; }
};

/// Black with a white square in the middle half.
Rgb square(uint32_t size) {
    Rgb image(size, size, 0);
    for (uint32_t y = size / 4; y < size - size / 4; ++y) {
        for (uint32_t x = size / 4; x < size - size / 4; ++x) image.set(x, y, 255);
    }
    return image;
}

kggml_diffusion_generate_params request() {
    kggml_diffusion_generate_params p{};
    EXPECT_EQ(kggml_diffusion_generate_default_params(&p), KGGML_STATUS_OK);
    p.prompt = "a controlled image";
    p.sample_steps = 3;
    p.width = 64;
    p.height = 64;
    p.seed = 7;
    return p;
}

std::vector<uint8_t> generate(kggml_diffusion_context * c, const kggml_diffusion_generate_params & p) {
    Image img;
    EXPECT_EQ(kggml_diffusion_generate(c, &p, nullptr, nullptr, nullptr, img.out()), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
    if (img.img.data == nullptr) return {};
    return {img.img.data, img.img.data + size_t{img.img.width} * img.img.height * 3};
}

bool last_error_has(const char * needle) {
    return std::strstr(kggml_diffusion_last_error(), needle) != nullptr;
}

kggml_status canny(const Rgb & in, Rgb & out, bool inverse = false) {
    const auto view = in.view();
    return kggml_diffusion_canny_edges(&view, 0.08f, 0.08f, 0.8f, 1.0f, inverse ? 1 : 0, out.pixels.data(),
                                       out.pixels.size());
}

/// One row per line, '#' for a white and '.' for a black pixel, '?' for any other value.
std::string picture(const Rgb & image) {
    std::string s;
    for (uint32_t y = 0; y < image.height; ++y) {
        for (uint32_t x = 0; x < image.width; ++x) {
            const uint8_t v = image.at(x, y);
            s += v == 255 ? '#' : v == 0 ? '.' : '?';
        }
        s += '\n';
    }
    return s;
}

} // namespace

TEST(DiffusionControl, DefaultsToNoControl) {
    kggml_diffusion_context_params c{};
    ASSERT_EQ(kggml_diffusion_context_default_params(&c), KGGML_STATUS_OK);
    EXPECT_EQ(c.control_net_path, nullptr);
    EXPECT_EQ(c.keep_control_net_on_cpu, 0);
    const auto p = request();
    EXPECT_EQ(p.control_image.data, nullptr);
    EXPECT_FLOAT_EQ(p.control_strength, 0.9f);
}

TEST(DiffusionControl, StrengthZeroEqualsNoControlAndMoreStrengthChangesTheImage) {
    const ContextPtr c = controlled_model();
    const Rgb edges = square(64);
    auto p = request();
    const auto uncontrolled = generate(c.get(), p);
    p.control_image = edges.view();
    p.control_strength = 0.0f;
    EXPECT_EQ(generate(c.get(), p), uncontrolled);
    p.control_strength = 0.5f;
    const auto half = generate(c.get(), p);
    EXPECT_NE(half, uncontrolled);
    EXPECT_EQ(generate(c.get(), p), half) << "deterministic";
    p.control_strength = 1.0f;
    EXPECT_NE(generate(c.get(), p), half);
    // Without a ControlNet the same request gives the same uncontrolled image.
    EXPECT_EQ(generate(image_model().get(), request()), uncontrolled);
}

TEST(DiffusionControl, TheControlImageIsReadAfreshAndResized) {
    const ContextPtr c = controlled_model();
    const Rgb a = square(64);
    const Rgb blank(64, 64, 0);
    const Rgb twice = square(128);
    auto p = request();
    p.control_image = a.view();
    const auto from_a = generate(c.get(), p);
    p.control_image = blank.view();
    EXPECT_NE(generate(c.get(), p), from_a) << "the hint of the previous generation was reused";
    p.control_image = twice.view(); // nearest neighbour gives the 64 x 64 square back
    EXPECT_EQ(generate(c.get(), p), from_a);
}

TEST(DiffusionControl, ABatchIsControlledLikeSingleImages) {
    const ContextPtr c = controlled_model();
    const Rgb edges = square(64);
    auto p = request();
    p.control_image = edges.view();
    std::vector<std::vector<uint8_t>> images;
    auto batch = p;
    batch.batch_count = 2;
    batch.image_cb = [](int32_t, int64_t, const kggml_diffusion_image_view * image, void * user_data) {
        static_cast<std::vector<std::vector<uint8_t>> *>(user_data)->emplace_back(
            image->data, image->data + size_t{image->width} * image->height * 3);
    };
    Image none;
    ASSERT_EQ(kggml_diffusion_generate(c.get(), &batch, nullptr, nullptr, &images, none.out()), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
    ASSERT_EQ(images.size(), 2u);
    EXPECT_EQ(generate(c.get(), p), images[0]);
    p.seed += 1;
    EXPECT_EQ(generate(c.get(), p), images[1]);
}

TEST(DiffusionControl, AnAbortedGenerationLeavesNoHintBehind) {
    const ContextPtr c = controlled_model();
    const Rgb a = square(64);
    const Rgb blank(64, 64, 0);
    auto p = request();
    p.control_image = blank.view();
    const auto expected = generate(c.get(), p);
    p.control_image = a.view();
    int polls = 0;
    const auto abort_at_step_one = [](void * user_data) -> int32_t { return ++*static_cast<int *>(user_data) > 3; };
    Image img;
    EXPECT_EQ(kggml_diffusion_generate(c.get(), &p, nullptr, abort_at_step_one, &polls, img.out()),
              KGGML_STATUS_CANCELLED);
    p.control_image = blank.view();
    EXPECT_EQ(generate(c.get(), p), expected);
}

TEST(DiffusionControl, AFailedControlNetComputeFailsTheGeneration) {
    const ContextPtr c = controlled_model();
    const Rgb edges = square(64);
    auto p = request();
    const auto uncontrolled = generate(c.get(), p);
    ASSERT_EQ(kggml_diffusion_test_fail_computes(c.get(), 1), KGGML_STATUS_OK);
    EXPECT_EQ(generate(c.get(), p), uncontrolled) << "the fake model computes no graph";
    p.control_image = edges.view();
    Image img;
    EXPECT_EQ(kggml_diffusion_generate(c.get(), &p, nullptr, nullptr, nullptr, img.out()), KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_TRUE(last_error_has("ControlNet failed")) << kggml_diffusion_last_error();
    EXPECT_EQ(img.img.data, nullptr);
    ASSERT_EQ(kggml_diffusion_test_fail_computes(c.get(), 0), KGGML_STATUS_OK);
    EXPECT_NE(generate(c.get(), p), uncontrolled) << "the context still works";
}

TEST(DiffusionControl, BadControlRequestsAreInvalidArguments) {
    const Rgb edges = square(64);
    auto p = request();
    p.control_image = edges.view();
    Image img;
    const ContextPtr without = image_model();
    EXPECT_EQ(kggml_diffusion_generate(without.get(), &p, nullptr, nullptr, nullptr, img.out()),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(last_error_has("control_net_path")) << kggml_diffusion_last_error();
    p.control_strength = 0.0f;
    EXPECT_EQ(kggml_diffusion_generate(without.get(), &p, nullptr, nullptr, nullptr, img.out()),
              KGGML_STATUS_INVALID_ARGUMENT)
        << "also at strength 0";

    const ContextPtr c = controlled_model();
    for (const float strength :
         {-0.1f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        p.control_strength = strength;
        EXPECT_EQ(kggml_diffusion_generate(c.get(), &p, nullptr, nullptr, nullptr, img.out()),
                  KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_TRUE(last_error_has("control_strength")) << kggml_diffusion_last_error();
    }
    p.control_strength = 0.9f;
    for (const auto & view : {kggml_diffusion_image_view{edges.pixels.data(), 64, 64, 1},
                              kggml_diffusion_image_view{edges.pixels.data(), 0, 64, 3},
                              kggml_diffusion_image_view{edges.pixels.data(), 64, 20000, 3}}) {
        p.control_image = view;
        EXPECT_EQ(kggml_diffusion_generate(c.get(), &p, nullptr, nullptr, nullptr, img.out()),
                  KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_TRUE(last_error_has("control_image")) << kggml_diffusion_last_error();
    }
}

TEST(DiffusionControl, OnlyAControlNetForTheModelLoads) {
    struct Case {
        int32_t file;
        int32_t model;
        const char * needle; // nullptr: loads
    };
    const Case cases[] = {
        {KGGML_DIFFUSION_TEST_CONTROL_NET_SD2, KGGML_DIFFUSION_TEST_MODEL_SD2, nullptr},
        {KGGML_DIFFUSION_TEST_CONTROL_NET_SD2, KGGML_DIFFUSION_TEST_MODEL_SD1, "does not fit this model"},
        {KGGML_DIFFUSION_TEST_CONTROL_NET_SD1, KGGML_DIFFUSION_TEST_MODEL_SD2, "does not fit this model"},
        {KGGML_DIFFUSION_TEST_CONTROL_NET_SD1, KGGML_DIFFUSION_TEST_MODEL_SD1_TINY, "full UNet"},
        {KGGML_DIFFUSION_TEST_CONTROL_NET_SD1, KGGML_DIFFUSION_TEST_MODEL_FLUX, "full UNet"},
        {KGGML_DIFFUSION_TEST_CONTROL_NET_MISSING_TENSOR, KGGML_DIFFUSION_TEST_MODEL_SD1, "middle_block_out"},
        {KGGML_DIFFUSION_TEST_CONTROL_NET_DIFFUSERS, KGGML_DIFFUSION_TEST_MODEL_SD1, "diffusers layout"},
    };
    const ContextPtr c = image_model();
    for (const auto & k : cases) {
        SCOPED_TRACE("file " + std::to_string(k.file) + ", model " + std::to_string(k.model));
        const ControlNetFile file(k.file);
        const kggml_status status = kggml_diffusion_test_load_control_net(c.get(), file.path.c_str(), k.model);
        if (k.needle == nullptr) {
            EXPECT_EQ(status, KGGML_STATUS_OK) << kggml_diffusion_last_error();
        } else {
            EXPECT_EQ(status, KGGML_STATUS_MODEL_LOAD_FAILED);
            EXPECT_TRUE(last_error_has(k.needle)) << kggml_diffusion_last_error();
            EXPECT_TRUE(last_error_has(file.path.c_str())) << kggml_diffusion_last_error();
        }
    }
    const std::string garbage = write_file("kggml-diffusion-control-garbage-", ".safetensors", "not a ControlNet");
    EXPECT_EQ(kggml_diffusion_test_load_control_net(c.get(), garbage.c_str(), KGGML_DIFFUSION_TEST_MODEL_SD1),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_TRUE(last_error_has(garbage.c_str())) << kggml_diffusion_last_error();
}

TEST(DiffusionControl, AMissingControlNetFileFailsTheLoadNamingIt) {
    const std::string model = write_gguf("kggml-diffusion-any-", "some.weight", 64);
    auto params = cpu_params(model);
    params.control_net_path = "/nonexistent/control.safetensors";
    kggml_diffusion_context * c = nullptr;
    EXPECT_EQ(kggml_diffusion_context_create(&params, &c), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(c, nullptr);
    EXPECT_TRUE(last_error_has("ControlNet file '/nonexistent/control.safetensors'")) << kggml_diffusion_last_error();
}

TEST(DiffusionControl, KeepingTheControlNetOnTheCpuOnlyChangesGpuBackends) {
    for (const int32_t backend : {KGGML_BACKEND_CPU, KGGML_BACKEND_METAL, KGGML_BACKEND_VULKAN, KGGML_BACKEND_OPENCL}) {
        SCOPED_TRACE(backend);
        const std::string model = "unused"; // outlives params, which keep its pointer
        auto params = cpu_params(model);
        params.backend = backend;
        char plain[128] = {};
        char kept[128] = {};
        if (kggml_diffusion_test_resolve_backend(&params, plain, sizeof(plain), nullptr) != KGGML_STATUS_OK) continue;
        params.keep_control_net_on_cpu = 1;
        ASSERT_EQ(kggml_diffusion_test_resolve_backend(&params, kept, sizeof(kept), nullptr), KGGML_STATUS_OK);
        EXPECT_STREQ(kept, plain) << "no ControlNet";
        params.control_net_path = "control.safetensors";
        ASSERT_EQ(kggml_diffusion_test_resolve_backend(&params, kept, sizeof(kept), nullptr), KGGML_STATUS_OK);
        EXPECT_EQ(std::string(kept), std::string(plain) + (backend == KGGML_BACKEND_CPU ? "" : ",controlnet=cpu"));
    }
}

TEST(DiffusionCanny, GoldenSquare) {
    const Rgb in = square(24);
    Rgb out(24, 24, 77);
    ASSERT_EQ(canny(in, out), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    // Every side of the square, whichever way its brightness changes.
    EXPECT_EQ(picture(out), "........................\n"
                            "........................\n"
                            "........................\n"
                            "........................\n"
                            "........................\n"
                            "........................\n"
                            "......############......\n"
                            "......#..........#......\n"
                            "......#..........#......\n"
                            "......#...........#.....\n"
                            "......#...........#.....\n"
                            "......#...........#.....\n"
                            "......#...........#.....\n"
                            "......#...........#.....\n"
                            "......#...........#.....\n"
                            "......#..........#......\n"
                            "......#..........#......\n"
                            "......###......###......\n"
                            ".........######.........\n"
                            "........................\n"
                            "........................\n"
                            "........................\n"
                            "........................\n"
                            "........................\n");
    Rgb again(24, 24, 0);
    ASSERT_EQ(canny(in, again), KGGML_STATUS_OK);
    EXPECT_EQ(again.pixels, out.pixels);

    Rgb inverse(24, 24, 77);
    ASSERT_EQ(canny(in, inverse, true), KGGML_STATUS_OK);
    for (size_t i = 0; i < out.pixels.size(); ++i) {
        ASSERT_EQ(inverse.pixels[i], 255 - out.pixels[i]) << i;
    }

    Rgb in_place = in;
    const auto view = in_place.view();
    ASSERT_EQ(
        kggml_diffusion_canny_edges(&view, 0.08f, 0.08f, 0.8f, 1.0f, 0, in_place.pixels.data(), in_place.pixels.size()),
        KGGML_STATUS_OK);
    EXPECT_EQ(in_place.pixels, out.pixels);
}

TEST(DiffusionCanny, WeakEdgesStayOnlyWhenLinkedToAStrongOne) {
    // Two vertical bars: one brightens from a weak edge at the top to a strong one, the other is weak all the way.
    Rgb in(48, 48, 0);
    for (uint32_t y = 0; y < 48; ++y) {
        for (uint32_t i = 0; i < 8 * 3; ++i) {
            in.pixels[(y * 48 + 8) * 3 + i] = static_cast<uint8_t>(90 + y * 3);
            in.pixels[(y * 48 + 32) * 3 + i] = 90;
        }
    }
    std::vector<uint8_t> out(in.pixels.size(), 77);
    const auto view = in.view();
    ASSERT_EQ(kggml_diffusion_canny_edges(&view, 0.5f, 0.5f, 0.8f, 1.0f, 0, out.data(), out.size()), KGGML_STATUS_OK);
    for (uint32_t y = 3; y < 45; ++y) {
        SCOPED_TRACE(y);
        const auto row = out.begin() + static_cast<std::ptrdiff_t>(y) * 48 * 3;
        EXPECT_NE(std::count(row, row + 12 * 3, uint8_t{255}), 0) << "the linked weak edge";
        EXPECT_EQ(std::count(row + 24 * 3, row + 48 * 3, uint8_t{0}), 24 * 3) << "the weak bar on its own";
    }
}

TEST(DiffusionCanny, UniformAndTinyImagesHaveNoEdges) {
    for (const uint8_t value : {uint8_t{0}, uint8_t{128}, uint8_t{255}}) {
        for (const auto & [w, h] : {std::pair<uint32_t, uint32_t>{32, 16}, {7, 9}, {1, 1}, {2, 40}}) {
            SCOPED_TRACE(std::to_string(value) + " " + std::to_string(w) + "x" + std::to_string(h));
            const Rgb in(w, h, value);
            Rgb out(w, h, 77);
            ASSERT_EQ(canny(in, out), KGGML_STATUS_OK) << kggml_diffusion_last_error();
            EXPECT_EQ(out.pixels, Rgb(w, h, 0).pixels);
        }
    }
}

TEST(DiffusionCanny, BadArgumentsAreRejected) {
    const Rgb in = square(16);
    std::vector<uint8_t> out(in.pixels.size(), 9);
    const auto call = [&](const kggml_diffusion_image_view & view, float high, float low, float weak, float strong,
                          size_t size) {
        return kggml_diffusion_canny_edges(&view, high, low, weak, strong, 0, out.data(), size);
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto view = in.view();
    EXPECT_EQ(call(view, 0.08f, 0.08f, 0.8f, 1.0f, out.size() - 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(view, nan, 0.08f, 0.8f, 1.0f, out.size()), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(view, 0.08f, 1.5f, 0.8f, 1.0f, out.size()), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(view, 0.08f, 0.08f, 0.0f, 1.0f, out.size()), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call(view, 0.08f, 0.08f, 1.0f, 1.0f, out.size()), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call({in.pixels.data(), 16, 16, 1}, 0.08f, 0.08f, 0.8f, 1.0f, 256), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(call({nullptr, 16, 16, 3}, 0.08f, 0.08f, 0.8f, 1.0f, out.size()), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_diffusion_canny_edges(nullptr, 0.08f, 0.08f, 0.8f, 1.0f, 0, out.data(), out.size()),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(out, std::vector<uint8_t>(out.size(), 9)) << "a rejected call writes nothing";
}
