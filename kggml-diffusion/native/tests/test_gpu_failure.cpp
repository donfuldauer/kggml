// GPU failure handling (#239): a generation during which ggml-metal reports a nil (unallocated) buffer fails with
// NATIVE_FAILURE instead of returning the garbage image, later generations on that context fail cleanly (never
// abort), ordinary failures leave the context usable, and the load-time Metal memory budget check refuses a model
// that cannot fit. KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER emits ggml-metal's exact log line through ggml's
// process-wide logger, so it travels the same path as on a device.
#include "fixtures.hpp"

#include "ggml.h"

#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace kggml::test;

namespace {

kggml_status simulate_with_fault(kggml_diffusion_context * c, int32_t fault, int32_t fault_at_step, Image & img) {
    return kggml_diffusion_test_simulate_generate(c, 4, 8, 8, nullptr, nullptr, nullptr, fault_at_step, fault,
                                                  img.out());
}

/// Records every line ggml logs while installed. Destroying it puts back both ggml's logger and the tap's forwarding
/// target as they were when it was created, so nothing refers to the recorder afterwards.
class RecordingGgmlLogger {
public:
    RecordingGgmlLogger() {
        ggml_log_get(&previous_, &previous_user_data_);
        kggml_diffusion_test_get_ggml_log_tap_target(&previous_target_, &previous_target_user_data_);
        ggml_log_set(&RecordingGgmlLogger::callback, this);
    }
    ~RecordingGgmlLogger() {
        kggml_diffusion_test_set_ggml_log_tap_target(previous_target_, previous_target_user_data_);
        ggml_log_set(previous_, previous_user_data_);
    }
    RecordingGgmlLogger(const RecordingGgmlLogger &) = delete;
    RecordingGgmlLogger & operator=(const RecordingGgmlLogger &) = delete;
    RecordingGgmlLogger(RecordingGgmlLogger &&) = delete;
    RecordingGgmlLogger & operator=(RecordingGgmlLogger &&) = delete;

    std::vector<std::string> lines() {
        std::lock_guard<std::mutex> lock(mutex_);
        return lines_;
    }

private:
    static void callback(enum ggml_log_level, const char * text, void * opaque) {
        auto * self = static_cast<RecordingGgmlLogger *>(opaque);
        std::lock_guard<std::mutex> lock(self->mutex_);
        self->lines_.emplace_back(text != nullptr ? text : "");
    }

    ggml_log_callback previous_ = nullptr;
    void * previous_user_data_ = nullptr;
    ggml_log_callback previous_target_ = nullptr;
    void * previous_target_user_data_ = nullptr;
    std::mutex mutex_;
    std::vector<std::string> lines_;
};

bool contains(const std::string & haystack, const char * needle) {
    return haystack.find(needle) != std::string::npos;
}

/// Progress / abort callbacks: abort once `abort_from` has been reported; optionally create a context mid-run.
struct MidRun {
    int32_t abort_from = -1;
    int32_t last_step = -1;
    const kggml_diffusion_context_params * create_at_step_1 = nullptr;
    kggml_status create_status = KGGML_STATUS_OK;

    static void progress(int32_t step, int32_t, float, void * opaque) {
        auto * self = static_cast<MidRun *>(opaque);
        self->last_step = step;
        if (step == 1 && self->create_at_step_1 != nullptr) {
            kggml_diffusion_context * created = nullptr;
            self->create_status = kggml_diffusion_context_create(self->create_at_step_1, &created);
            kggml_diffusion_context_free(created);
        }
    }
    static int32_t abort(void * opaque) {
        const auto * self = static_cast<const MidRun *>(opaque);
        return self->abort_from >= 0 && self->last_step >= self->abort_from ? 1 : 0;
    }
};

kggml_status simulate_mid_run(kggml_diffusion_context * c, MidRun & run, int32_t fault, int32_t fault_at_step,
                              Image & img) {
    return kggml_diffusion_test_simulate_generate(c, 4, 8, 8, &MidRun::progress, &MidRun::abort, &run, fault_at_step,
                                                  fault, img.out());
}

} // namespace

TEST(DiffusionGpuFailure, NilBufferDuringGenerationFailsInsteadOfReturningTheImage) {
    ContextPtr c = make_stub();
    ASSERT_EQ(kggml_diffusion_test_set_watch_gpu_log(c.get(), 1), KGGML_STATUS_OK); // a Metal context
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
    ASSERT_EQ(kggml_diffusion_test_set_watch_gpu_log(c.get(), 1), KGGML_STATUS_OK); // a Metal context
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
    ASSERT_EQ(kggml_diffusion_test_set_watch_gpu_log(c.get(), 1), KGGML_STATUS_OK); // a Metal context
    Image img;
    // A nil buffer, then (as #238's empty-conditioner throw would) a runtime_error from the same generation.
    ASSERT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER_THEN_THROW, 1, img),
              KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "injected runtime_error")) << kggml_diffusion_last_error();
    Image again;
    EXPECT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, again), KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "can no longer generate")) << kggml_diffusion_last_error();
}

TEST(DiffusionGpuFailure, CancellationAfterANilBufferStillRetiresTheContext) {
    ContextPtr c = make_stub();
    ASSERT_EQ(kggml_diffusion_test_set_watch_gpu_log(c.get(), 1), KGGML_STATUS_OK); // a Metal context
    MidRun run;
    run.abort_from = 2;
    Image img;
    ASSERT_EQ(simulate_mid_run(c.get(), run, KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER, 1, img),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(img.img.data, nullptr);
    Image again;
    EXPECT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, again), KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "can no longer generate")) << kggml_diffusion_last_error();

    // A plain cancellation leaves the context usable.
    ContextPtr fine = make_stub();
    MidRun plain;
    plain.abort_from = 2;
    Image cancelled;
    ASSERT_EQ(simulate_mid_run(fine.get(), plain, KGGML_DIFFUSION_TEST_FAULT_NONE, -1, cancelled),
              KGGML_STATUS_CANCELLED);
    Image next;
    EXPECT_EQ(simulate_with_fault(fine.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, next), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
}

TEST(DiffusionGpuFailure, WatchedGenerationFailsWhenGgmlsLoggerIsReplacedMidRun) {
    ContextPtr watched = make_stub();
    ASSERT_EQ(kggml_diffusion_test_set_watch_gpu_log(watched.get(), 1), KGGML_STATUS_OK);
    Image img;
    ASSERT_EQ(simulate_with_fault(watched.get(), KGGML_DIFFUSION_TEST_FAULT_REPLACE_GGML_LOGGER, 1, img),
              KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_EQ(img.img.data, nullptr);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "logger was replaced")) << kggml_diffusion_last_error();
    // Not retired: the next generation re-installs the tap and succeeds.
    Image next;
    EXPECT_EQ(simulate_with_fault(watched.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, next), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();

    // A context that does not watch (CPU, Vulkan, OpenCL) is unaffected.
    ContextPtr unwatched = make_stub();
    Image ok;
    EXPECT_EQ(simulate_with_fault(unwatched.get(), KGGML_DIFFUSION_TEST_FAULT_REPLACE_GGML_LOGGER, 1, ok),
              KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
}

TEST(DiffusionGpuFailure, WatchedGenerationFailsWhenAnotherContextIsCreatedMidRun) {
    // new_sd_ctx() swaps ggml's logger out (and the wrapper puts it back) while it loads: the generation running
    // meanwhile cannot vouch that no nil-buffer line was missed.
    const std::string not_a_model = write_gguf("kggml-diffusion-midrun-", "kggml.test.weight", 64);
    const kggml_diffusion_context_params params = cpu_params(not_a_model);
    ContextPtr watched = make_stub();
    ASSERT_EQ(kggml_diffusion_test_set_watch_gpu_log(watched.get(), 1), KGGML_STATUS_OK);
    MidRun run;
    run.create_at_step_1 = &params;
    Image img;
    ASSERT_EQ(simulate_mid_run(watched.get(), run, KGGML_DIFFUSION_TEST_FAULT_NONE, -1, img),
              KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_EQ(run.create_status, KGGML_STATUS_MODEL_LOAD_FAILED) << "the create reached new_sd_ctx()";
    EXPECT_EQ(img.img.data, nullptr);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "logger was replaced")) << kggml_diffusion_last_error();

    Image next;
    EXPECT_EQ(simulate_with_fault(watched.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, next), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
}

TEST(DiffusionGpuFailure, WatchedGenerationFailsWhenAContextCreateThrowsMidRun) {
    // new_sd_ctx() replaced the logger and then threw: the logger is restored on that path too, and the epoch moves.
    const std::string not_a_model = write_gguf("kggml-diffusion-midrun-throw-", "kggml.test.weight", 64);
    const kggml_diffusion_context_params params = cpu_params(not_a_model);
    ContextPtr watched = make_stub();
    ASSERT_EQ(kggml_diffusion_test_set_watch_gpu_log(watched.get(), 1), KGGML_STATUS_OK);
    MidRun run;
    run.create_at_step_1 = &params;
    kggml_diffusion_test_throw_in_next_sd_ctx();
    Image img;
    ASSERT_EQ(simulate_mid_run(watched.get(), run, KGGML_DIFFUSION_TEST_FAULT_NONE, -1, img),
              KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_EQ(run.create_status, KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(img.img.data, nullptr);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "logger was replaced")) << kggml_diffusion_last_error();

    // The throwing create put the logger back: a nil buffer in the next generation is still caught.
    Image nil;
    EXPECT_EQ(simulate_with_fault(watched.get(), KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER, 1, nil),
              KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "unallocated (nil) GPU buffer")) << kggml_diffusion_last_error();
}

/// Closes the test swap window at progress step 1 (the generation then ends with the logger restored).
static void close_window_at_step_1(int32_t step, int32_t, float, void *) {
    if (step == 1) kggml_diffusion_test_logger_swap_window(0);
}

TEST(DiffusionGpuFailure, WatchedGenerationThatStartsInsideACreateWindowFails) {
    // The interleaving: the window opens, a generation starts (and installs the tap over the replaced logger), the
    // window closes (restoring the logger) before the generation ends. Nothing about the epoch changes during the
    // generation except the close; a generation must not vouch for a log it may have missed at its start.
    ContextPtr watched = make_stub();
    ASSERT_EQ(kggml_diffusion_test_set_watch_gpu_log(watched.get(), 1), KGGML_STATUS_OK);
    Image warm;
    ASSERT_EQ(simulate_with_fault(watched.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, warm), KGGML_STATUS_OK);

    kggml_diffusion_test_logger_swap_window(1);
    Image img;
    const kggml_status s = kggml_diffusion_test_simulate_generate(watched.get(), 4, 8, 8, &close_window_at_step_1,
                                                                  nullptr, nullptr, -1, 0, img.out());
    kggml_diffusion_test_logger_swap_window(0); // already closed at step 1; keeps a failed assertion from leaking it
    ASSERT_EQ(s, KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_EQ(img.img.data, nullptr);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "logger was replaced")) << kggml_diffusion_last_error();

    // Starting and ending inside an open window fails too.
    kggml_diffusion_test_logger_swap_window(1);
    Image inside;
    const kggml_status s2 = simulate_with_fault(watched.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, inside);
    kggml_diffusion_test_logger_swap_window(0);
    EXPECT_EQ(s2, KGGML_STATUS_NATIVE_FAILURE);

    // Once the window has closed, generations succeed again.
    Image after;
    EXPECT_EQ(simulate_with_fault(watched.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, after), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
}

TEST(DiffusionGpuFailure, ContextCreateBetweenGenerationsDoesNotFailTheNextOne) {
    const std::string not_a_model = write_gguf("kggml-diffusion-between-", "kggml.test.weight", 64);
    const kggml_diffusion_context_params params = cpu_params(not_a_model);
    ContextPtr watched = make_stub();
    ASSERT_EQ(kggml_diffusion_test_set_watch_gpu_log(watched.get(), 1), KGGML_STATUS_OK);
    Image first;
    ASSERT_EQ(simulate_with_fault(watched.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, first), KGGML_STATUS_OK);
    kggml_diffusion_context * created = nullptr;
    EXPECT_EQ(kggml_diffusion_context_create(&params, &created), KGGML_STATUS_MODEL_LOAD_FAILED);
    kggml_diffusion_context_free(created);
    kggml_diffusion_test_throw_in_next_sd_ctx();
    EXPECT_EQ(kggml_diffusion_context_create(&params, &created), KGGML_STATUS_MODEL_LOAD_FAILED);
    kggml_diffusion_context_free(created);
    Image next;
    EXPECT_EQ(simulate_with_fault(watched.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, next), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
}

TEST(DiffusionGpuFailure, WatchedGenerationFailsWhenAnotherGenerationReinstallsTheTapMidRun) {
    // Another engine replaces the logger (a nil-buffer line could bypass the tap now), then a generation on another
    // context and thread puts the tap back, all while the watched generation runs: it ends with the tap installed,
    // but must not vouch for the gap.
    struct Interleave {
        kggml_diffusion_context * other = nullptr;
        kggml_status other_status = KGGML_STATUS_UNKNOWN;
        static void progress(int32_t step, int32_t, float, void * opaque) {
            auto * self = static_cast<Interleave *>(opaque);
            if (step == 1) {
                ggml_log_set(nullptr, nullptr);
            } else if (step == 2) {
                std::thread t([self] {
                    Image img;
                    self->other_status = simulate_with_fault(self->other, KGGML_DIFFUSION_TEST_FAULT_NONE, -1, img);
                });
                t.join();
            }
        }
    };
    ContextPtr watched = make_stub();
    ContextPtr other = make_stub();
    ASSERT_EQ(kggml_diffusion_test_set_watch_gpu_log(watched.get(), 1), KGGML_STATUS_OK);
    Interleave run;
    run.other = other.get();
    Image img;
    ASSERT_EQ(kggml_diffusion_test_simulate_generate(watched.get(), 4, 8, 8, &Interleave::progress, nullptr, &run, -1,
                                                     0, img.out()),
              KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_EQ(run.other_status, KGGML_STATUS_OK) << "the other (unwatched) generation re-installed the tap";
    EXPECT_EQ(img.img.data, nullptr);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "logger was replaced")) << kggml_diffusion_last_error();
    Image next;
    EXPECT_EQ(simulate_with_fault(watched.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, next), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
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
    ASSERT_EQ(kggml_diffusion_test_set_watch_gpu_log(c.get(), 1), KGGML_STATUS_OK); // a Metal context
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
    void * current_logger_data = nullptr;
    ggml_log_get(&current, &current_logger_data);
    ASSERT_NE(current, nullptr);
    current(GGML_LOG_LEVEL_WARN, "unrelated warning\n", current_logger_data);
    EXPECT_EQ(recorder.lines().size(), 2u);
    Image still_ok;
    EXPECT_EQ(simulate_with_fault(fresh.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, still_ok), KGGML_STATUS_OK);
}

TEST(DiffusionGpuFailure, DestroyedTestLoggerHandsForwardingBackToTheTapsPreviousTarget) {
    // A long-lived sentinel behind the tap, installed by a first generation.
    RecordingGgmlLogger sentinel;
    ContextPtr c = make_stub();
    Image first;
    ASSERT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, first), KGGML_STATUS_OK);
    ggml_log_callback target = nullptr;
    void * target_user_data = nullptr;
    kggml_diffusion_test_get_ggml_log_tap_target(&target, &target_user_data);
    ASSERT_EQ(target_user_data, static_cast<void *>(&sentinel)) << "the tap forwards to the sentinel";

    {
        RecordingGgmlLogger recorder; // replaces the tap; the next generation puts the tap in front of it
        Image img;
        ASSERT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, img), KGGML_STATUS_OK);
        kggml_diffusion_test_get_ggml_log_tap_target(&target, &target_user_data);
        ASSERT_EQ(target_user_data, static_cast<void *>(&recorder));
    }

    // The tap is ggml's logger again and forwards to the sentinel, never to the destroyed recorder.
    kggml_diffusion_test_get_ggml_log_tap_target(&target, &target_user_data);
    EXPECT_EQ(target_user_data, static_cast<void *>(&sentinel));
    const size_t before = sentinel.lines().size();
    ggml_log_callback current = nullptr;
    void * current_logger_data = nullptr;
    ggml_log_get(&current, &current_logger_data);
    ASSERT_NE(current, nullptr);
    current(GGML_LOG_LEVEL_WARN, "after the recorder\n", current_logger_data);
    ASSERT_EQ(sentinel.lines().size(), before + 1);
    EXPECT_EQ(sentinel.lines().back(), "after the recorder\n");
    Image again;
    EXPECT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, again), KGGML_STATUS_OK);
}

// B037: the nil-buffer count is process-wide, so a context that does not watch ggml's log (any backend but Metal) is
// never retired by a nil-buffer line, e.g. one another engine's Metal backend logged while this CPU generation ran.
TEST(DiffusionGpuFailure, UnwatchedContextIsNotRetiredByANilBufferLine) {
    ContextPtr c = make_stub(); // CPU stub
    ASSERT_EQ(kggml_diffusion_test_set_watch_gpu_log(c.get(), 0), KGGML_STATUS_OK);
    Image img;
    EXPECT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_GPU_NIL_BUFFER, 1, img), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
    EXPECT_NE(img.img.data, nullptr);
    Image next;
    EXPECT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, next), KGGML_STATUS_OK)
        << "context retired: " << kggml_diffusion_last_error();
    EXPECT_NE(next.img.data, nullptr);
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

// #276: a tensor buffer the backend refuses during a generation (stable-diffusion.cpp's cache / control / offloaded
// weight buffers, src/tensor_alloc.cpp) fails it with a typed status instead of aborting, and retires the context.
TEST(DiffusionGpuFailure, RefusedTensorBufferDuringGenerationFailsTypedAndRetiresTheContext) {
    const std::pair<int32_t, kggml_status> cases[] = {
        {KGGML_DIFFUSION_TEST_FAULT_GPU_ALLOC_FAILURE, KGGML_STATUS_BACKEND_UNAVAILABLE},
        {KGGML_DIFFUSION_TEST_FAULT_CPU_ALLOC_FAILURE, KGGML_STATUS_OUT_OF_MEMORY},
    };
    for (const auto & [fault, status] : cases) {
        ContextPtr c = make_stub();
        Image img;
        ASSERT_EQ(simulate_with_fault(c.get(), fault, 1, img), status) << kggml_diffusion_last_error();
        EXPECT_EQ(img.img.data, nullptr);
        const std::string msg = kggml_diffusion_last_error();
        EXPECT_TRUE(contains(msg, "could not be allocated during a generation")) << msg;
        EXPECT_TRUE(contains(msg, fault == KGGML_DIFFUSION_TEST_FAULT_GPU_ALLOC_FAILURE ? "Vulkan0" : "CPU")) << msg;

        Image again;
        EXPECT_EQ(simulate_with_fault(c.get(), KGGML_DIFFUSION_TEST_FAULT_NONE, -1, again),
                  KGGML_STATUS_NATIVE_FAILURE);
        EXPECT_TRUE(contains(kggml_diffusion_last_error(), "can no longer generate")) << kggml_diffusion_last_error();
    }
}
