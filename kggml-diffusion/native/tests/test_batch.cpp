// Batches (#422). The simulated sampler checks what the wrapper does around stable-diffusion.cpp (validation, per-image
// delivery, indices, seeds, aborts); the image model runs stable-diffusion.cpp's real, patched generate_image() on a fake
// model whose pixels depend on the seed, so image i of a batch can be compared with a single generation of seed + i.
#include "fixtures.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace kggml::test;

namespace {

struct Delivered {
    int32_t index = -1;
    int64_t seed = -1;
    int32_t progress_index = -2; // kggml_diffusion_progress_image_index() inside the callback
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> pixels;
};

struct Recorder {
    std::vector<Delivered> images;
    std::vector<std::pair<int32_t, int32_t>> progress; // (image index, step) of every point
    std::vector<size_t> images_at_progress;            // images already delivered at each point
    std::vector<std::pair<int32_t, int32_t>> previews; // (image index, step)
    int32_t throw_at = -1;                             // image_cb throws for this index
    kggml_diffusion_context * abort_after_first = nullptr;
};

void record_progress(int32_t step, int32_t /*total*/, float /*seconds*/, void * user_data) {
    auto * r = static_cast<Recorder *>(user_data);
    r->progress.emplace_back(kggml_diffusion_progress_image_index(), step);
    r->images_at_progress.push_back(r->images.size());
}

void record_preview(int32_t step, int32_t /*total*/, const kggml_diffusion_image_view * /*frame*/, int32_t /*noisy*/,
                    void * user_data) {
    static_cast<Recorder *>(user_data)->previews.emplace_back(kggml_diffusion_progress_image_index(), step);
}

void record_image(int32_t index, int64_t seed, const kggml_diffusion_image_view * image, void * user_data) {
    auto * r = static_cast<Recorder *>(user_data);
    if (index == r->throw_at) throw std::runtime_error("image callback bug");
    Delivered d;
    d.index = index;
    d.seed = seed;
    d.progress_index = kggml_diffusion_progress_image_index();
    d.width = image->width;
    d.height = image->height;
    d.pixels.assign(image->data, image->data + static_cast<size_t>(image->width) * image->height * image->channels);
    r->images.push_back(std::move(d));
    if (r->abort_after_first != nullptr) kggml_diffusion_request_abort(r->abort_after_first);
}

kggml_diffusion_generate_params batch_params(int32_t count, int32_t steps, int32_t size, int64_t seed) {
    kggml_diffusion_generate_params p{};
    EXPECT_EQ(kggml_diffusion_generate_default_params(&p), KGGML_STATUS_OK);
    p.prompt = "a batch";
    p.sample_steps = steps;
    p.width = size;
    p.height = size;
    p.seed = seed;
    p.batch_count = count;
    p.image_cb = record_image;
    return p;
}

kggml_status simulate(kggml_diffusion_context * c, const kggml_diffusion_generate_params & p, Recorder & r, Image & img,
                      int32_t decode_tiles = 0) {
    return kggml_diffusion_test_simulate_generate_params(c, &p, 0, decode_tiles, record_progress, nullptr, &r,
                                                         img.out());
}

kggml_status generate(kggml_diffusion_context * c, const kggml_diffusion_generate_params & p, Recorder & r,
                      Image & img) {
    return kggml_diffusion_generate(c, &p, record_progress, nullptr, &r, img.out());
}

ContextPtr image_model() {
    kggml_diffusion_context * c = nullptr;
    EXPECT_EQ(kggml_diffusion_test_context_create_image_model(&c), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    return ContextPtr(c);
}

} // namespace

TEST(DiffusionBatch, DefaultsToOneImageWithoutACallback) {
    kggml_diffusion_generate_params p{};
    ASSERT_EQ(kggml_diffusion_generate_default_params(&p), KGGML_STATUS_OK);
    EXPECT_EQ(p.batch_count, 1);
    EXPECT_EQ(p.image_cb, nullptr);
    EXPECT_EQ(kggml_diffusion_progress_image_index(), -1) << "no generation runs on this thread";
}

TEST(DiffusionBatch, BadBatchesAreInvalidArguments) {
    const ContextPtr stub = make_stub();
    struct Case {
        int32_t count;
        int64_t seed;
        kggml_diffusion_image_callback callback;
        const char * needle;
    };
    const int64_t max_seed = std::numeric_limits<int64_t>::max();
    const Case cases[] = {
        {0, 1, record_image, "batch_count"},
        {-3, 1, record_image, "batch_count"},
        {KGGML_DIFFUSION_MAX_BATCH + 1, 1, record_image, "batch_count"},
        {2, 1, nullptr, "image_cb"},
        {2, max_seed, record_image, "too large"},
    };
    for (const auto & c : cases) {
        SCOPED_TRACE(std::string(c.needle) + " count " + std::to_string(c.count));
        auto p = batch_params(c.count, 2, 16, c.seed);
        p.image_cb = c.callback;
        Recorder r;
        Image img;
        // The real entry point rejects the batch before it notices the stub has no model.
        EXPECT_EQ(generate(stub.get(), p, r, img), KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_NE(std::strstr(kggml_diffusion_last_error(), c.needle), nullptr) << kggml_diffusion_last_error();
        EXPECT_EQ(simulate(stub.get(), p, r, img), KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_TRUE(r.images.empty());
        EXPECT_TRUE(r.progress.empty());
    }
    // The largest seed still fits one image, and the last image of a batch may use it.
    Recorder r;
    Image img;
    EXPECT_EQ(simulate(stub.get(), batch_params(1, 1, 16, max_seed), r, img), KGGML_STATUS_OK);
    EXPECT_EQ(simulate(stub.get(), batch_params(2, 1, 16, max_seed - 1), r, img), KGGML_STATUS_OK);
    EXPECT_EQ(r.images.back().seed, max_seed);
}

TEST(DiffusionBatch, EveryImageIsDeliveredRightAfterItsDecode) {
    const ContextPtr stub = make_stub();
    Recorder r;
    Image img;
    ASSERT_EQ(simulate(stub.get(), batch_params(3, 2, 16, 40), r, img, 1), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
    // Sampling 0..2 of each image, then the decode tiles 0..1 of each.
    const std::vector<std::pair<int32_t, int32_t>> expected = {{0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1},
                                                               {1, 2}, {2, 0}, {2, 1}, {2, 2}, {0, 0},
                                                               {0, 1}, {1, 0}, {1, 1}, {2, 0}, {2, 1}};
    EXPECT_EQ(r.progress, expected);
    EXPECT_EQ(r.images_at_progress, (std::vector<size_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2}));
    ASSERT_EQ(r.images.size(), 3u);
    for (int32_t i = 0; i < 3; ++i) {
        const Delivered & d = r.images[static_cast<size_t>(i)];
        EXPECT_EQ(d.index, i);
        EXPECT_EQ(d.seed, 40 + i);
        EXPECT_EQ(d.progress_index, i);
        EXPECT_EQ(d.width, 16u);
        EXPECT_EQ(d.height, 16u);
        EXPECT_EQ(d.pixels[2], i) << "the simulated image i";
    }
    EXPECT_EQ(img.img.data, nullptr) << "the callback received the images";
}

TEST(DiffusionBatch, PreviewsRestartWithEachImage) {
    const ContextPtr stub = make_stub();
    auto p = batch_params(2, 1, 16, 1);
    p.preview_mode = KGGML_DIFFUSION_PREVIEW_PROJ;
    p.preview_cb = record_preview;
    Recorder r;
    Image img;
    ASSERT_EQ(simulate(stub.get(), p, r, img), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    EXPECT_EQ(r.previews, (std::vector<std::pair<int32_t, int32_t>>{{0, 1}, {1, 1}}));
}

TEST(DiffusionBatch, ARandomSeedIsResolvedOnceForTheBatch) {
    const ContextPtr stub = make_stub();
    Recorder r;
    Image img;
    ASSERT_EQ(simulate(stub.get(), batch_params(3, 1, 16, -1), r, img), KGGML_STATUS_OK);
    ASSERT_EQ(r.images.size(), 3u);
    EXPECT_GE(r.images[0].seed, 0);
    EXPECT_EQ(r.images[1].seed, r.images[0].seed + 1);
    EXPECT_EQ(r.images[2].seed, r.images[0].seed + 2);
}

TEST(DiffusionBatch, AnAbortOrAThrowingCallbackStopsBetweenImages) {
    const ContextPtr stub = make_stub();
    Recorder aborted;
    aborted.abort_after_first = stub.get();
    Image img;
    EXPECT_EQ(simulate(stub.get(), batch_params(3, 1, 16, 1), aborted, img), KGGML_STATUS_CANCELLED);
    EXPECT_EQ(aborted.images.size(), 1u) << "the delivered image stays, no other follows";
    EXPECT_NE(std::strstr(kggml_diffusion_last_error(), "of image 2/3"), nullptr) << kggml_diffusion_last_error();
    kggml_diffusion_clear_abort(stub.get());

    Recorder throwing;
    throwing.throw_at = 1;
    EXPECT_EQ(simulate(stub.get(), batch_params(3, 1, 16, 1), throwing, img), KGGML_STATUS_CANCELLED);
    EXPECT_EQ(throwing.images.size(), 1u);
    EXPECT_EQ(kggml_diffusion_progress_image_index(), -1);

    Recorder again;
    EXPECT_EQ(simulate(stub.get(), batch_params(2, 1, 16, 1), again, img), KGGML_STATUS_OK);
    EXPECT_EQ(again.images.size(), 2u);
}

TEST(DiffusionBatch, ImageIEqualsASingleGenerationWithSeedPlusI) {
    const ContextPtr c = image_model();
    ASSERT_NE(c, nullptr);
    // Euler a draws from the sampler's own RNG on every step, which each image must start afresh.
    for (const int32_t method : {static_cast<int32_t>(KGGML_DIFFUSION_DEFAULT), 0, 1}) {
        for (const int32_t tiling : {0, 1}) {
            SCOPED_TRACE("sample_method " + std::to_string(method) + ", vae_tiling " + std::to_string(tiling));
            auto p = batch_params(3, 4, 64, 1234);
            p.sample_method = method;
            p.vae_tiling = tiling;
            Recorder batch;
            Image none;
            ASSERT_EQ(generate(c.get(), p, batch, none), KGGML_STATUS_OK) << kggml_diffusion_last_error();
            EXPECT_EQ(none.img.data, nullptr);
            ASSERT_EQ(batch.images.size(), 3u);
            for (int32_t i = 0; i < 3; ++i) {
                auto single = p;
                single.batch_count = 1;
                single.image_cb = nullptr;
                single.seed = p.seed + i;
                Recorder r;
                Image img;
                ASSERT_EQ(generate(c.get(), single, r, img), KGGML_STATUS_OK) << kggml_diffusion_last_error();
                ASSERT_NE(img.img.data, nullptr);
                const std::vector<uint8_t> pixels(img.img.data, img.img.data + size_t{64} * 64 * 3);
                const Delivered & d = batch.images[static_cast<size_t>(i)];
                EXPECT_EQ(d.seed, single.seed);
                EXPECT_EQ(d.pixels, pixels) << "image " << i;
                EXPECT_NE(std::count(pixels.begin(), pixels.end(), pixels[0]), 64 * 64 * 3) << "a constant image";
            }
            EXPECT_NE(batch.images[0].pixels, batch.images[1].pixels);
            EXPECT_NE(batch.images[1].pixels, batch.images[2].pixels);
        }
    }
}

TEST(DiffusionBatch, TheRealGenerationReportsImageIndicesAndStopsBetweenDecodes) {
    const ContextPtr c = image_model();
    ASSERT_NE(c, nullptr);
    Recorder r;
    Image img;
    ASSERT_EQ(generate(c.get(), batch_params(2, 2, 64, 5), r, img), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    EXPECT_EQ(r.progress,
              (std::vector<std::pair<int32_t, int32_t>>{{0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}, {1, 2}}));

    Recorder aborted;
    aborted.abort_after_first = c.get();
    EXPECT_EQ(generate(c.get(), batch_params(3, 2, 64, 5), aborted, img), KGGML_STATUS_CANCELLED);
    EXPECT_EQ(aborted.images.size(), 1u);
}
