// extern "C" exception -> structured error code mapping (C++ exceptions never cross the FFI boundary), argument
// validation, the thread-local last-error contract, stable-diffusion.cpp log routing and the simulated upscale
// machinery (progress / abort dispatch, fault mapping, image ownership) of kggml_upscaler (#292).
#include "fixtures.hpp"

#include "ggml.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace kggml::test;

namespace {

bool contains(const char * haystack, const char * needle) {
    return haystack != nullptr && std::string(haystack).find(needle) != std::string::npos;
}

struct Progress {
    std::vector<int32_t> tiles;
    int32_t total = -1;
    int32_t abort_at = -1;
    kggml_upscaler * upscaler = nullptr;
};

void record_progress(int32_t tile, int32_t total, float /*seconds*/, void * user_data) {
    auto * p = static_cast<Progress *>(user_data);
    p->tiles.push_back(tile);
    p->total = total;
    if (tile == p->abort_at) kggml_upscaler_request_abort(p->upscaler);
}

} // namespace

TEST(UpscalerVersion, ReportsPinnedUpstream) {
    EXPECT_STREQ(kggml_upscaler_version(), KGGML_TEST_EXPECT_UPSCALER_VERSION);
    EXPECT_STREQ(kggml_upscaler_upstream_version(), KGGML_TEST_EXPECT_UPSTREAM_VERSION);
    EXPECT_STREQ(kggml_upscaler_upstream_commit(), KGGML_TEST_EXPECT_UPSTREAM_COMMIT);
    EXPECT_EQ(std::string(kggml_upscaler_upstream_commit()).size(), 40u);
}

TEST(UpscalerAbi, SharesTheRuntimeGgmlMaxName) {
    EXPECT_EQ(GGML_MAX_NAME, 128);
}

TEST(UpscalerErrors, NullArgumentsAreRejectedWithMessages) {
    EXPECT_EQ(kggml_upscaler_default_params(nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "params is NULL")) << kggml_upscaler_last_error();

    kggml_upscaler * u = reinterpret_cast<kggml_upscaler *>(0x1);
    EXPECT_EQ(kggml_upscaler_create(nullptr, &u), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(u, nullptr) << "out pointer must be cleared on failure";
    kggml_upscaler_params p{};
    ASSERT_EQ(kggml_upscaler_default_params(&p), KGGML_STATUS_OK);
    EXPECT_EQ(p.backend, KGGML_BACKEND_CPU);
    EXPECT_EQ(p.tile_size, KGGML_UPSCALER_DEFAULT_TILE_SIZE);
    EXPECT_EQ(kggml_upscaler_create(&p, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "out_upscaler is NULL"));
    EXPECT_EQ(kggml_upscaler_create(&p, &u), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "model_path is required"));

    kggml_upscaler_info info{};
    EXPECT_EQ(kggml_upscaler_get_info(nullptr, &info), KGGML_STATUS_INVALID_ARGUMENT);
    UpscalerPtr stub = make_stub(4);
    EXPECT_EQ(kggml_upscaler_get_info(stub.get(), nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(kggml_upscaler_get_info(stub.get(), &info), KGGML_STATUS_OK);
    EXPECT_EQ(info.scale, 4);

    Rgb rgb(4, 4);
    Image img;
    img.img.width = 7; // must be zeroed on failure
    EXPECT_EQ(kggml_upscaler_upscale(nullptr, &rgb.view, nullptr, nullptr, nullptr, img.out()),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "upscaler is NULL"));
    EXPECT_EQ(img.img.width, 0u);
    EXPECT_EQ(kggml_upscaler_upscale(stub.get(), &rgb.view, nullptr, nullptr, nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "out_image is NULL"));
    EXPECT_EQ(kggml_upscaler_upscale(stub.get(), nullptr, nullptr, nullptr, nullptr, img.out()),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "input image is NULL"));
    EXPECT_EQ(kggml_upscaler_upscale(stub.get(), &rgb.view, nullptr, nullptr, nullptr, img.out()),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "no model"));

    // Free / abort functions accept NULL; image_free accepts NULL and zeroed images (idempotent).
    kggml_upscaler_free(nullptr);
    kggml_upscaler_request_abort(nullptr);
    kggml_upscaler_clear_abort(nullptr);
    EXPECT_EQ(kggml_upscaler_abort_requested(nullptr), 0);
    kggml_upscaler_image_free(nullptr);
    kggml_upscaler_image_free(img.out());
    kggml_upscaler_image_free(img.out());
}

TEST(UpscalerErrors, InvalidParamsAreRejected) {
    kggml_upscaler * u = nullptr;
    kggml_upscaler_params p = cpu_params("unused.pth");
    p.backend = 99;
    EXPECT_EQ(kggml_upscaler_create(&p, &u), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "unknown backend kind 99"));
    p = cpu_params("unused.pth");
    p.gpu_device = -1;
    EXPECT_EQ(kggml_upscaler_create(&p, &u), KGGML_STATUS_INVALID_ARGUMENT);
    for (const int32_t tile : {-1, 1, KGGML_UPSCALER_MIN_TILE_SIZE - 1, KGGML_UPSCALER_MAX_TILE_SIZE + 1}) {
        p = cpu_params("unused.pth");
        p.tile_size = tile;
        EXPECT_EQ(kggml_upscaler_create(&p, &u), KGGML_STATUS_INVALID_ARGUMENT) << tile;
        EXPECT_TRUE(contains(kggml_upscaler_last_error(), "tile_size")) << kggml_upscaler_last_error();
    }
    p = cpu_params("");
    EXPECT_EQ(kggml_upscaler_create(&p, &u), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(u, nullptr);
}

TEST(UpscalerErrors, InvalidInputsAreRejectedBeforeAnyNativeWork) {
    UpscalerPtr stub = make_stub(4);
    Image img;
    Rgb rgba(4, 4, 4);
    EXPECT_EQ(kggml_upscaler_test_simulate_upscale(stub.get(), &rgba.view, 0, nullptr, nullptr, nullptr, -1, 0,
                                                   img.out()),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "3 channels")) << kggml_upscaler_last_error();
    Rgb gray(4, 4, 1);
    EXPECT_EQ(kggml_upscaler_test_simulate_upscale(stub.get(), &gray.view, 0, nullptr, nullptr, nullptr, -1, 0,
                                                   img.out()),
              KGGML_STATUS_INVALID_ARGUMENT);
    Rgb rgb(4, 4);
    kggml_upscaler_image_view empty = rgb.view;
    empty.width = 0;
    EXPECT_EQ(
        kggml_upscaler_test_simulate_upscale(stub.get(), &empty, 0, nullptr, nullptr, nullptr, -1, 0, img.out()),
        KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "empty"));
    // 4097 x 4 = 16388 > 16384 (the view's data is never read: the size is rejected first).
    kggml_upscaler_image_view wide = rgb.view;
    wide.width = KGGML_UPSCALER_MAX_DIMENSION / 4 + 1;
    EXPECT_EQ(kggml_upscaler_test_simulate_upscale(stub.get(), &wide, 0, nullptr, nullptr, nullptr, -1, 0, img.out()),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "exceeds 16384")) << kggml_upscaler_last_error();
    kggml_upscaler_image_view tall = rgb.view;
    tall.height = KGGML_UPSCALER_MAX_DIMENSION / 4 + 1;
    EXPECT_EQ(kggml_upscaler_test_simulate_upscale(stub.get(), &tall, 0, nullptr, nullptr, nullptr, -1, 0, img.out()),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(img.img.data, nullptr);
}

TEST(UpscalerSimulation, HandsOverANearestNeighbourImageAndReportsTiles) {
    UpscalerPtr stub = make_stub(2);
    Rgb rgb(5, 3);
    Progress progress;
    Image img;
    ASSERT_EQ(kggml_upscaler_test_simulate_upscale(stub.get(), &rgb.view, 4, record_progress, nullptr, &progress, -1,
                                                   0, img.out()),
              KGGML_STATUS_OK)
        << kggml_upscaler_last_error();
    EXPECT_EQ(img.img.width, 10u);
    EXPECT_EQ(img.img.height, 6u);
    EXPECT_EQ(img.img.channels, 3u);
    ASSERT_NE(img.img.data, nullptr);
    for (uint32_t y = 0; y < 6; ++y) {
        for (uint32_t x = 0; x < 10; ++x) {
            EXPECT_EQ(0, std::memcmp(img.img.data + (static_cast<size_t>(y) * 10 + x) * 3,
                                     rgb.pixels.data() + (static_cast<size_t>(y / 2) * 5 + x / 2) * 3, 3));
        }
    }
    EXPECT_EQ(progress.tiles, (std::vector<int32_t>{0, 1, 2, 3, 4}));
    EXPECT_EQ(progress.total, 4);

    // No tiles: no progress.
    Progress none;
    Image again;
    ASSERT_EQ(kggml_upscaler_test_simulate_upscale(stub.get(), &rgb.view, 0, record_progress, nullptr, &none, -1, 0,
                                                   again.out()),
              KGGML_STATUS_OK);
    EXPECT_TRUE(none.tiles.empty());
    EXPECT_EQ(kggml_upscaler_test_live_objects(), 1);
}

TEST(UpscalerSimulation, AbortStopsAtTheNextTileAndTheUpscalerStaysUsable) {
    UpscalerPtr stub = make_stub(4);
    Rgb rgb(4, 4);
    Progress progress;
    progress.upscaler = stub.get();
    progress.abort_at = 1;
    Image img;
    EXPECT_EQ(kggml_upscaler_test_simulate_upscale(stub.get(), &rgb.view, 6, record_progress, nullptr, &progress, -1,
                                                   0, img.out()),
              KGGML_STATUS_CANCELLED);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "aborted at tile 1/6")) << kggml_upscaler_last_error();
    EXPECT_EQ(progress.tiles, (std::vector<int32_t>{0, 1}));
    EXPECT_EQ(img.img.data, nullptr);

    // The abort is latched until cleared.
    EXPECT_EQ(kggml_upscaler_abort_requested(stub.get()), 1);
    EXPECT_EQ(kggml_upscaler_test_simulate_upscale(stub.get(), &rgb.view, 6, nullptr, nullptr, nullptr, -1, 0,
                                                   img.out()),
              KGGML_STATUS_CANCELLED);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "latched"));
    kggml_upscaler_clear_abort(stub.get());
    EXPECT_EQ(kggml_upscaler_test_simulate_upscale(stub.get(), &rgb.view, 6, nullptr, nullptr, nullptr, -1, 0,
                                                   img.out()),
              KGGML_STATUS_OK);
    EXPECT_EQ(img.img.width, 16u);

    // The abort callback stops it as well.
    Image cb;
    EXPECT_EQ(kggml_upscaler_test_simulate_upscale(
                  stub.get(), &rgb.view, 6, nullptr, [](void *) -> int32_t { return 1; }, nullptr, -1, 0, cb.out()),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(cb.img.data, nullptr);
}

TEST(UpscalerSimulation, AThrowingProgressCallbackAbortsWithoutCrossingTheBoundary) {
    UpscalerPtr stub = make_stub(2);
    Rgb rgb(4, 4);
    Image img;
    // A callback must not throw; one that does is treated as an abort request (never unwinds into the caller).
    EXPECT_EQ(kggml_upscaler_test_simulate_upscale(
                  stub.get(), &rgb.view, 3,
                  [](int32_t tile, int32_t, float, void *) {
                      if (tile == 2) throw std::runtime_error("listener failed");
                  },
                  nullptr, nullptr, -1, 0, img.out()),
              KGGML_STATUS_CANCELLED);
}

TEST(UpscalerSimulation, FaultsMapToStatusesAndAllocationFailuresRetireTheUpscaler) {
    Rgb rgb(4, 4);
    const struct {
        int32_t fault;
        kggml_status status;
        bool retires;
    } cases[] = {
        {KGGML_UPSCALER_TEST_FAULT_BAD_ALLOC, KGGML_STATUS_OUT_OF_MEMORY, false},
        {KGGML_UPSCALER_TEST_FAULT_RUNTIME_ERROR, KGGML_STATUS_NATIVE_FAILURE, false},
        {KGGML_UPSCALER_TEST_FAULT_LOGIC_ERROR, KGGML_STATUS_NATIVE_FAILURE, false},
        {KGGML_UPSCALER_TEST_FAULT_NON_STD, KGGML_STATUS_UNKNOWN, false},
        {KGGML_UPSCALER_TEST_FAULT_GPU_ALLOC_FAILURE, KGGML_STATUS_BACKEND_UNAVAILABLE, true},
        {KGGML_UPSCALER_TEST_FAULT_CPU_ALLOC_FAILURE, KGGML_STATUS_OUT_OF_MEMORY, true},
    };
    for (const auto & c : cases) {
        UpscalerPtr stub = make_stub(2);
        Image img;
        EXPECT_EQ(kggml_upscaler_test_simulate_upscale(stub.get(), &rgb.view, 3, nullptr, nullptr, nullptr, 1, c.fault,
                                                       img.out()),
                  c.status)
            << c.fault;
        EXPECT_EQ(img.img.data, nullptr);
        Image next;
        const kggml_status after = kggml_upscaler_test_simulate_upscale(stub.get(), &rgb.view, 3, nullptr, nullptr,
                                                                        nullptr, -1, 0, next.out());
        if (c.retires) {
            EXPECT_EQ(after, KGGML_STATUS_NATIVE_FAILURE) << c.fault;
            EXPECT_TRUE(contains(kggml_upscaler_last_error(), "can no longer upscale")) << kggml_upscaler_last_error();
        } else {
            EXPECT_EQ(after, KGGML_STATUS_OK) << c.fault << ": " << kggml_upscaler_last_error();
        }
    }
    EXPECT_EQ(kggml_upscaler_test_live_objects(), 0);
}

TEST(UpscalerErrors, InjectedFaultsNeverCrossTheBoundary) {
    kggml_upscaler_params p{};
    kggml_upscaler_test_inject_fault(KGGML_UPSCALER_TEST_FAULT_BAD_ALLOC);
    EXPECT_EQ(kggml_upscaler_default_params(&p), KGGML_STATUS_OUT_OF_MEMORY);
    kggml_upscaler_test_inject_fault(KGGML_UPSCALER_TEST_FAULT_RUNTIME_ERROR);
    EXPECT_EQ(kggml_upscaler_default_params(&p), KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "injected runtime_error")) << kggml_upscaler_last_error();
    kggml_upscaler_test_inject_fault(KGGML_UPSCALER_TEST_FAULT_NON_STD);
    EXPECT_EQ(kggml_upscaler_default_params(&p), KGGML_STATUS_UNKNOWN);
    EXPECT_EQ(kggml_upscaler_default_params(&p), KGGML_STATUS_OK) << "faults are one-shot";
    EXPECT_STREQ(kggml_upscaler_last_error(), "");
}

TEST(UpscalerErrors, LastErrorIsThreadLocalAndCarriesTheUpstreamErrorLine) {
    EXPECT_EQ(kggml_upscaler_default_params(nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    std::string other;
    std::thread([&] { other = kggml_upscaler_last_error(); }).join();
    EXPECT_EQ(other, "");
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "params is NULL"));
    kggml_upscaler_clear_last_error();
    EXPECT_STREQ(kggml_upscaler_last_error(), "");

    // A stable-diffusion.cpp ERROR line logged during a failing load is appended to the message.
    const std::string garbage = write_file("kggml-upscaler-garbage-", ".pth", std::string(64, 'x'));
    kggml_upscaler * u = nullptr;
    kggml_upscaler_params p = cpu_params(garbage);
    EXPECT_EQ(kggml_upscaler_create(&p, &u), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_TRUE(contains(kggml_upscaler_last_error(), "(stable-diffusion.cpp: ")) << kggml_upscaler_last_error();
}

TEST(UpscalerBudget, MetalShortfallNeedsTheComputeReserve) {
    char reason[512] = {};
    constexpr uint64_t kMiB = uint64_t{1} << 20;
    EXPECT_EQ(kggml_upscaler_test_gpu_budget_shortfall(64 * kMiB, 4096 * kMiB, 8192 * kMiB, reason, sizeof reason), 0);
    EXPECT_EQ(kggml_upscaler_test_gpu_budget_shortfall(64 * kMiB, 300 * kMiB, 8192 * kMiB, reason, sizeof reason), 1);
    EXPECT_TRUE(contains(reason, "320 MiB")) << reason;
    EXPECT_EQ(kggml_upscaler_test_gpu_budget_shortfall(64 * kMiB, 0, 0, reason, sizeof reason), 0) << "no figures";
    EXPECT_EQ(kggml_upscaler_test_gpu_budget_shortfall(UINT64_MAX, UINT64_MAX, 1, reason, sizeof reason), 1)
        << "overflow never fits";
}
