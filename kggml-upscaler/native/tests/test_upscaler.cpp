// Real stable-diffusion.cpp ESRGAN loads and upscales on the CPU with the tiny generated model (fixtures.cpp), load
// failures (missing / empty / garbage / non-ESRGAN files, unavailable backends, refused weight buffers), the ggml logger
// around a load, tiled progress and abort, determinism and concurrency (#292).
#include "fixtures.hpp"

#include "ggml.h"

#include <kggml/non_ascii_copy.hpp>

#if defined(__linux__)
#    include "ggml-alloc.h"

#    include <dlfcn.h>
#endif

#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using namespace kggml::test;

#if defined(__linux__)
// Live ggml compute allocators (ggml_gallocr, which owns a graph's compute buffer). On ELF the test executable's
// definitions interpose the ones libkggml_upscaler calls through its PLT; both forward to ggml through dlsym.
namespace {
std::atomic<int> g_live_gallocrs{0};
std::atomic<int> g_created_gallocrs{0};
} // namespace

extern "C" ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft) {
    using Fn = ggml_gallocr_t (*)(ggml_backend_buffer_type_t);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): dlsym returns the function as void *
    static const Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "ggml_gallocr_new"));
    ggml_gallocr_t galloc = real(buft);
    if (galloc != nullptr) {
        g_live_gallocrs.fetch_add(1);
        g_created_gallocrs.fetch_add(1);
    }
    return galloc;
}

extern "C" void ggml_gallocr_free(ggml_gallocr_t galloc) {
    using Fn = void (*)(ggml_gallocr_t);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): dlsym returns the function as void *
    static const Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "ggml_gallocr_free"));
    if (galloc != nullptr) g_live_gallocrs.fetch_sub(1);
    real(galloc);
}
#endif

namespace {

bool contains(const char * haystack, const char * needle) {
    return haystack != nullptr && std::string(haystack).find(needle) != std::string::npos;
}

/// The tiny model of each scale, written once per test binary run.
const std::string & tiny_model(int32_t scale) {
    static const std::string x1 = write_tiny_esrgan(1);
    static const std::string x2 = write_tiny_esrgan(2);
    static const std::string x4 = write_tiny_esrgan(4);
    return scale == 1 ? x1 : scale == 2 ? x2 : x4;
}

UpscalerPtr load(int32_t scale, int32_t tile_size = KGGML_UPSCALER_DEFAULT_TILE_SIZE) {
    kggml_upscaler_params p = cpu_params(tiny_model(scale));
    p.tile_size = tile_size;
    kggml_upscaler * u = nullptr;
    EXPECT_EQ(kggml_upscaler_create(&p, &u), KGGML_STATUS_OK) << kggml_upscaler_last_error();
    return UpscalerPtr(u);
}

struct Progress {
    std::vector<int32_t> tiles;
    std::vector<int32_t> totals;
    int32_t abort_at = -1;
    kggml_upscaler * upscaler = nullptr;
};

void record_progress(int32_t tile, int32_t total, float /*seconds*/, void * user_data) {
    auto * p = static_cast<Progress *>(user_data);
    p->tiles.push_back(tile);
    p->totals.push_back(total);
    if (tile == p->abort_at) kggml_upscaler_request_abort(p->upscaler);
}

void counting_logger(enum ggml_log_level /*level*/, const char * /*text*/, void * user_data) {
    static_cast<std::atomic<int> *>(user_data)->fetch_add(1);
}

/// Installs a recognisable ggml logger for the test and puts the previous one back afterwards.
struct LoggerFixture {
    ggml_log_callback saved = nullptr;
    void * saved_user_data = nullptr;
    std::atomic<int> lines{0};
    LoggerFixture() {
        ggml_log_get(&saved, &saved_user_data);
        ggml_log_set(counting_logger, &lines);
    }
    ~LoggerFixture() { ggml_log_set(saved, saved_user_data); }
    LoggerFixture(const LoggerFixture &) = delete;
    LoggerFixture & operator=(const LoggerFixture &) = delete;
    LoggerFixture(LoggerFixture &&) = delete;
    LoggerFixture & operator=(LoggerFixture &&) = delete;
};

bool logger_is(const LoggerFixture & f) {
    ggml_log_callback cb = nullptr;
    void * ud = nullptr;
    ggml_log_get(&cb, &ud);
    return cb == &counting_logger && ud == &f.lines;
}

kggml_status create_from(const std::string & path, kggml_upscaler ** out) {
    kggml_upscaler_params p = cpu_params(path);
    return kggml_upscaler_create(&p, out);
}

} // namespace

TEST(UpscalerLoad, LoadsFromAPathWithNonAsciiCharacters) {
    const NonAsciiCopy copy(tiny_model(2));
    kggml_upscaler * u = nullptr;
    EXPECT_EQ(create_from(copy.path(), &u), KGGML_STATUS_OK) << kggml_upscaler_last_error();
    kggml_upscaler_free(u);
}

TEST(UpscalerLoad, MissingEmptyGarbageAndNonEsrganFilesFailWithModelLoadFailed) {
    const LoggerFixture logger;
    kggml_upscaler * u = reinterpret_cast<kggml_upscaler *>(0x1);
    EXPECT_EQ(create_from(temp_path("kggml-upscaler-missing-", ".pth"), &u), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(u, nullptr);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "cannot open")) << kggml_upscaler_last_error();

    EXPECT_EQ(create_from(write_file("kggml-upscaler-empty-", ".pth", ""), &u), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "is empty")) << kggml_upscaler_last_error();

    EXPECT_EQ(create_from(::testing::TempDir(), &u), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "directory")) << kggml_upscaler_last_error();

    EXPECT_EQ(create_from(write_file("kggml-upscaler-garbage-", ".pth", std::string(4096, 'k')), &u),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(create_from(write_file("kggml-upscaler-garbage-", ".safetensors", std::string(4096, '\x7f')), &u),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(create_from(write_file("kggml-upscaler-garbage-", ".gguf", "GGUF" + std::string(64, '\0')), &u),
              KGGML_STATUS_MODEL_LOAD_FAILED);

    // A well-formed GGUF that is not an ESRGAN model (no conv_first / model.0 tensors).
    EXPECT_EQ(create_from(write_gguf("kggml-upscaler-not-esrgan-", "model.diffusion_model.out.weight", 64), &u),
              KGGML_STATUS_MODEL_LOAD_FAILED)
        << kggml_upscaler_last_error();
    EXPECT_EQ(u, nullptr);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "could not load an ESRGAN model")) << kggml_upscaler_last_error();

    // Every failed create restored the ggml logger the process had and left nothing alive.
    EXPECT_TRUE(logger_is(logger));
    EXPECT_EQ(kggml_upscaler_test_live_objects(), 0);
}

TEST(UpscalerLoad, CoreMlIsUnavailableAndAnUnknownGpuDeviceToo) {
    kggml_upscaler * u = nullptr;
    kggml_upscaler_params p = cpu_params(tiny_model(4));
    p.backend = KGGML_BACKEND_COREML;
    EXPECT_EQ(kggml_upscaler_create(&p, &u), KGGML_STATUS_BACKEND_UNAVAILABLE);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "CoreML")) << kggml_upscaler_last_error();
    p.backend = KGGML_BACKEND_VULKAN;
    p.gpu_device = 99;
    EXPECT_EQ(kggml_upscaler_create(&p, &u), KGGML_STATUS_BACKEND_UNAVAILABLE);
    EXPECT_EQ(u, nullptr);
    EXPECT_EQ(kggml_upscaler_test_live_objects(), 0);
}

TEST(UpscalerLoad, ARefusedWeightBufferIsOutOfMemoryAndFreesEverything) {
    const LoggerFixture logger;
    kggml_upscaler_test_fail_tensor_allocs(1);
    kggml_upscaler * u = nullptr;
    EXPECT_EQ(create_from(tiny_model(4), &u), KGGML_STATUS_OUT_OF_MEMORY);
    kggml_upscaler_test_fail_tensor_allocs(0);
    EXPECT_EQ(u, nullptr);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "could not allocate the ESRGAN weights"))
        << kggml_upscaler_last_error();
    EXPECT_TRUE(logger_is(logger));
    EXPECT_EQ(kggml_upscaler_test_live_objects(), 0);
    // The next create works.
    UpscalerPtr ok = load(4);
    EXPECT_NE(ok, nullptr);
}

TEST(UpscalerLoad, ALoadKeepsTheProcessLogger) {
    const LoggerFixture logger;
    UpscalerPtr u = load(2);
    ASSERT_NE(u, nullptr);
    EXPECT_TRUE(logger_is(logger));
}

TEST(UpscalerUpscale, EachScaleMultipliesTheSizeOnTheCpu) {
    for (const int32_t scale : {1, 2, 4}) {
        UpscalerPtr u = load(scale);
        ASSERT_NE(u, nullptr);
        kggml_upscaler_info info{};
        ASSERT_EQ(kggml_upscaler_get_info(u.get(), &info), KGGML_STATUS_OK);
        EXPECT_EQ(info.scale, scale);
        EXPECT_EQ(info.backend, KGGML_BACKEND_CPU);
        EXPECT_EQ(info.uses_gpu, 0);
        EXPECT_EQ(info.n_threads, 2);
        EXPECT_EQ(info.tile_size, KGGML_UPSCALER_DEFAULT_TILE_SIZE);

        Rgb rgb(16, 12);
        Image img;
        ASSERT_EQ(kggml_upscaler_upscale(u.get(), &rgb.view, nullptr, nullptr, nullptr, img.out()), KGGML_STATUS_OK)
            << kggml_upscaler_last_error();
        EXPECT_EQ(img.img.width, static_cast<uint32_t>(16 * scale));
        EXPECT_EQ(img.img.height, static_cast<uint32_t>(12 * scale));
        EXPECT_EQ(img.img.channels, 3u);
        ASSERT_NE(img.img.data, nullptr);
    }
}

TEST(UpscalerUpscale, IsDeterministicAndRejectsAlpha) {
    UpscalerPtr u = load(4);
    ASSERT_NE(u, nullptr);
    Rgb rgb(16, 12);
    Image a;
    Image b;
    ASSERT_EQ(kggml_upscaler_upscale(u.get(), &rgb.view, nullptr, nullptr, nullptr, a.out()), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_upscaler_upscale(u.get(), &rgb.view, nullptr, nullptr, nullptr, b.out()), KGGML_STATUS_OK);
    const size_t n = static_cast<size_t>(a.img.width) * a.img.height * 3;
    ASSERT_EQ(b.img.width, a.img.width);
    EXPECT_EQ(0, std::memcmp(a.img.data, b.img.data, n));
    // The input was only read.
    EXPECT_EQ(rgb.pixels, Rgb(16, 12).pixels);

    Rgb rgba(16, 12, 4);
    Image c;
    EXPECT_EQ(kggml_upscaler_upscale(u.get(), &rgba.view, nullptr, nullptr, nullptr, c.out()),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "3 channels"));
}

TEST(UpscalerUpscale, TilesReportProgressAndNoTilingReportsNone) {
    UpscalerPtr tiled = load(2, KGGML_UPSCALER_MIN_TILE_SIZE);
    ASSERT_NE(tiled, nullptr);
    Rgb rgb(40, 24); // larger than one 16-pixel tile
    Progress progress;
    Image img;
    ASSERT_EQ(kggml_upscaler_upscale(tiled.get(), &rgb.view, record_progress, nullptr, &progress, img.out()),
              KGGML_STATUS_OK)
        << kggml_upscaler_last_error();
    EXPECT_EQ(img.img.width, 80u);
    EXPECT_EQ(img.img.height, 48u);
    ASSERT_GE(progress.tiles.size(), 3u);
    EXPECT_EQ(progress.tiles.front(), 0);
    const int32_t total = progress.totals.front();
    EXPECT_GT(total, 1);
    EXPECT_EQ(progress.tiles.back(), total);

    // Tiled and untiled results have the same size (tiles blend at their overlaps, so pixels may differ).
    UpscalerPtr whole = load(2, KGGML_UPSCALER_NO_TILING);
    ASSERT_NE(whole, nullptr);
    Progress none;
    Image one;
    ASSERT_EQ(kggml_upscaler_upscale(whole.get(), &rgb.view, record_progress, nullptr, &none, one.out()),
              KGGML_STATUS_OK);
    EXPECT_TRUE(none.tiles.empty());
    EXPECT_EQ(one.img.width, 80u);
}

TEST(UpscalerUpscale, AbortAtATileCancelsAndTheUpscalerStaysUsable) {
    UpscalerPtr u = load(2, KGGML_UPSCALER_MIN_TILE_SIZE);
    ASSERT_NE(u, nullptr);
    Rgb rgb(48, 48);
    Progress progress;
    progress.upscaler = u.get();
    progress.abort_at = 1;
    Image img;
    EXPECT_EQ(kggml_upscaler_upscale(u.get(), &rgb.view, record_progress, nullptr, &progress, img.out()),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(img.img.data, nullptr);
    EXPECT_EQ(progress.tiles.back(), 1) << "stopped at the tile boundary after the abort";
    kggml_upscaler_clear_abort(u.get());
    Image again;
    ASSERT_EQ(kggml_upscaler_upscale(u.get(), &rgb.view, nullptr, nullptr, nullptr, again.out()), KGGML_STATUS_OK)
        << kggml_upscaler_last_error();
    EXPECT_EQ(again.img.width, 96u);
}

TEST(UpscalerUpscale, AnAbortedUpscaleFreesItsComputeBuffer) {
#if defined(__linux__)
    UpscalerPtr u = load(2, KGGML_UPSCALER_MIN_TILE_SIZE);
    ASSERT_NE(u, nullptr);
    Rgb rgb(48, 48);
    const int before = g_live_gallocrs.load();
    {
        Image ok;
        ASSERT_EQ(kggml_upscaler_upscale(u.get(), &rgb.view, nullptr, nullptr, nullptr, ok.out()), KGGML_STATUS_OK)
            << kggml_upscaler_last_error();
    }
    ASSERT_GT(g_created_gallocrs.load(), 0) << "the interposed ggml_gallocr_new was not called";
    EXPECT_EQ(g_live_gallocrs.load(), before) << "a successful upscale frees its compute allocator";

    Progress progress;
    progress.upscaler = u.get();
    progress.abort_at = 1;
    Image img;
    ASSERT_EQ(kggml_upscaler_upscale(u.get(), &rgb.view, record_progress, nullptr, &progress, img.out()),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(g_live_gallocrs.load(), before)
        << "the aborted upscale left its compute allocator (and its compute buffer) allocated";
#else
    GTEST_SKIP() << "counts ggml compute allocators by symbol interposition, which needs ELF";
#endif
}

TEST(UpscalerUpscale, SeveralUpscalersRunConcurrently) {
    constexpr int kThreads = 3;
    std::vector<UpscalerPtr> upscalers;
    for (int i = 0; i < kThreads; ++i) upscalers.push_back(load(2, KGGML_UPSCALER_MIN_TILE_SIZE));
    std::vector<kggml_status> statuses(kThreads, KGGML_STATUS_UNKNOWN);
    std::vector<std::vector<uint8_t>> results(kThreads);
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i) {
        threads.emplace_back([&, i] {
            Rgb rgb(32, 20);
            Image img;
            statuses[static_cast<size_t>(i)] = kggml_upscaler_upscale(upscalers[static_cast<size_t>(i)].get(),
                                                                      &rgb.view, nullptr, nullptr, nullptr, img.out());
            if (img.img.data != nullptr) {
                results[static_cast<size_t>(i)].assign(img.img.data, img.img.data + static_cast<size_t>(img.img.width) *
                                                                                        img.img.height * 3);
            }
        });
    }
    for (auto & t : threads) t.join();
    for (int i = 0; i < kThreads; ++i) {
        EXPECT_EQ(statuses[static_cast<size_t>(i)], KGGML_STATUS_OK) << i;
        EXPECT_EQ(results[static_cast<size_t>(i)], results[0]) << "same model, same input, same output";
    }
    upscalers.clear();
    EXPECT_EQ(kggml_upscaler_test_live_objects(), 0);
}
