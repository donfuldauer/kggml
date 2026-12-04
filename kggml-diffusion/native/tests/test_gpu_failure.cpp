// GPU failure handling (#239): a generation during which ggml-metal reports a nil (unallocated) buffer fails with
// NATIVE_FAILURE instead of returning the garbage image, later generations on that context fail cleanly (never
// abort), ordinary failures leave the context usable, and the load-time Metal memory budget check refuses a model
// that cannot fit. KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER emits ggml-metal's exact log line through ggml's
// process-wide logger, so it travels the same path as on a device.
#include "fixtures.hpp"

#include "ggml.h"

#include <mutex>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

kggml_status simulate_with_fault(kggml_diffusion_context * c, int32_t fault, int32_t fault_at_step, Image & img) {
    return kggml_diffusion_test_simulate_generate(c, 4, 8, 8, nullptr, nullptr, nullptr, fault_at_step, fault,
                                                  img.out());
}

/// Records every line ggml logs while installed; puts the previous logger back when destroyed.
class RecordingGgmlLogger {
public:
    RecordingGgmlLogger() {
        ggml_log_get(&previous_, &previous_user_data_);
        ggml_log_set(&RecordingGgmlLogger::callback, this);
    }
    ~RecordingGgmlLogger() { ggml_log_set(previous_, previous_user_data_); }
    RecordingGgmlLogger(const RecordingGgmlLogger &) = delete;
    RecordingGgmlLogger & operator=(const RecordingGgmlLogger &) = delete;
    RecordingGgmlLogger(RecordingGgmlLogger &&) = delete;
    RecordingGgmlLogger & operator=(RecordingGgmlLogger &&) = delete;

    std::vector<std::string> lines() {
        std::lock_guard<std::mutex> lock(mutex_);
        return lines_;
    }

private:
    static void callback(enum ggml_log_level, const char * text, void * user_data) {
        auto * self = static_cast<RecordingGgmlLogger *>(user_data);
        std::lock_guard<std::mutex> lock(self->mutex_);
        self->lines_.emplace_back(text != nullptr ? text : "");
    }

    ggml_log_callback previous_ = nullptr;
    void * previous_user_data_ = nullptr;
    std::mutex mutex_;
    std::vector<std::string> lines_;
};

bool contains(const std::string & haystack, const char * needle) {
    return haystack.find(needle) != std::string::npos;
}

} // namespace

TEST(DiffusionGpuFailure, NilBufferDuringGenerationFailsInsteadOfReturningTheImage) {
    ContextPtr c = make_stub();
    Image img;
    ASSERT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER, 2, img),
              KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_EQ(img.img.data, nullptr) << "the image computed on nil buffers must be discarded";
    EXPECT_EQ(img.img.width, 0u);
    const std::string msg = kggml_diffusion_last_error();
    EXPECT_TRUE(contains(msg, "unallocated (nil) GPU buffer")) << msg;
    EXPECT_TRUE(contains(msg, "result was discarded")) << msg;
}

TEST(DiffusionGpuFailure, GenerationAfterANilBufferFailureFailsCleanly) {
    ContextPtr c = make_stub();
    Image img;
    ASSERT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER, 0, img),
              KGGML_STATUS_NATIVE_FAILURE);
    for (int i = 0; i < 2; ++i) {
        Image again;
        EXPECT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, again),
                  KGGML_STATUS_NATIVE_FAILURE);
        EXPECT_EQ(again.img.data, nullptr);
        const std::string msg = kggml_diffusion_last_error();
        EXPECT_TRUE(contains(msg, "can no longer generate")) << msg;
        EXPECT_TRUE(contains(msg, "load the model again")) << msg;
    }
    // Other contexts are unaffected.
    ContextPtr other = make_stub();
    Image fine;
    EXPECT_EQ(simulate_with_fault(other.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, fine), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
    EXPECT_NE(fine.img.data, nullptr);
}

TEST(DiffusionGpuFailure, NilBufferBeforeAThrownFailureStillRetiresTheContext) {
    ContextPtr c = make_stub();
    Image img;
    // A nil buffer, then (as #238's empty-conditioner throw would) a runtime_error from the same generation.
    ASSERT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER_THEN_THROW, 1, img),
              KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "injected runtime_error")) << kggml_diffusion_last_error();
    Image again;
    EXPECT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, again), KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "can no longer generate")) << kggml_diffusion_last_error();
}

TEST(DiffusionGpuFailure, OrdinaryFailuresLeaveTheContextUsable) {
    ContextPtr c = make_stub();
    const int32_t faults[] = {KGGML_DIFFUSION_TEST_FAULT_BAD_ALLOC, KGGML_DIFFUSION_TEST_FAULT_RUNTIME_ERROR,
                              KGGML_DIFFUSION_TEST_FAULT_LOGIC_ERROR, KGGML_DIFFUSION_TEST_FAULT_NON_STD};
    for (const int32_t fault : faults) {
        Image failed;
        EXPECT_NE(simulate_with_fault(c.get(), fault, 1, failed), KGGML_STATUS_OK) << "fault " << fault;
        EXPECT_EQ(failed.img.data, nullptr);
        Image next;
        EXPECT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, next), KGGML_STATUS_OK)
            << "fault " << fault << ": " << kggml_diffusion_last_error();
        EXPECT_NE(next.img.data, nullptr);
    }
}

TEST(DiffusionGpuFailure, LogTapForwardsEveryLineToTheLoggerItReplaced) {
    RecordingGgmlLogger recorder; // installed after any earlier tap, so the next generation re-installs the tap
    ContextPtr c = make_stub();
    Image img;
    ASSERT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER, 1, img),
              KGGML_STATUS_NATIVE_FAILURE);
    const auto lines = recorder.lines();
    ASSERT_EQ(lines.size(), 1u);
    EXPECT_TRUE(contains(lines[0], "buffer is nil")) << lines[0];

    // Lines that are not about nil buffers pass through without failing anything.
    ContextPtr fresh = make_stub();
    Image ok;
    EXPECT_EQ(simulate_with_fault(fresh.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, ok), KGGML_STATUS_OK);
    ggml_log_callback current = nullptr;
    void * user_data = nullptr;
    ggml_log_get(&current, &user_data);
    ASSERT_NE(current, nullptr);
    current(GGML_LOG_LEVEL_WARN, "unrelated warning\n", user_data);
    EXPECT_EQ(recorder.lines().size(), 2u);
    Image still_ok;
    EXPECT_EQ(simulate_with_fault(fresh.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, still_ok), KGGML_STATUS_OK);
}

TEST(DiffusionGpuBudget, FitsWhenWeightsPlusComputeReserveFit) {
    constexpr uint64_t kMiB = uint64_t{1} << 20;
    char reason[512] = "x";
    EXPECT_EQ(kggml_diffusion_test_gpu_budget_shortfall(1024 * kMiB, 4096 * kMiB, 4096 * kMiB, reason, sizeof reason),
              0);
    EXPECT_STREQ(reason, "");
    // Exactly at the limit still fits.
    EXPECT_EQ(kggml_diffusion_test_gpu_budget_shortfall(1024 * kMiB, 2048 * kMiB, 4096 * kMiB, reason, sizeof reason),
              0);
}

TEST(DiffusionGpuBudget, SdTurboOnAnIphone13DoesNotFit) {
    constexpr uint64_t kMiB = uint64_t{1} << 20;
    char reason[512] = "";
    // ~2 GB of weights against the 2863 MB recommendedMaxWorkingSetSize reported in #239.
    ASSERT_EQ(kggml_diffusion_test_gpu_budget_shortfall(2000 * kMiB, 2863 * kMiB, 2863 * kMiB, reason, sizeof reason),
              1);
    const std::string r = reason;
    EXPECT_TRUE(contains(r, "3024 MiB")) << r;
    EXPECT_TRUE(contains(r, "2000 MiB of weights")) << r;
    EXPECT_TRUE(contains(r, "2863 MiB available of 2863 MiB")) << r;
    EXPECT_TRUE(contains(r, "recommendedMaxWorkingSetSize")) << r;
}

TEST(DiffusionGpuBudget, UnknownDeviceMemoryNeverBlocksAndOverflowNeverFits) {
    char reason[16] = "";
    EXPECT_EQ(kggml_diffusion_test_gpu_budget_shortfall(UINT64_MAX, 0, 0, reason, sizeof reason), 0);
    EXPECT_EQ(kggml_diffusion_test_gpu_budget_shortfall(UINT64_MAX, UINT64_MAX, UINT64_MAX, reason, sizeof reason), 1);
    EXPECT_EQ(std::string(reason).size(), sizeof reason - 1) << "the reason is truncated to the buffer";
    EXPECT_EQ(kggml_diffusion_test_gpu_budget_shortfall(UINT64_MAX, 0, 1, nullptr, 0), 1);
}
