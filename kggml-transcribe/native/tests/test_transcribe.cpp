// kggml_transcribe C ABI (#402): versions, argument validation, the exception firewall and status mapping, model
// loading errors, and one-shot / streaming transcription with abort on a generated random-weight moonshine_streaming
// model (fixtures.cpp).
#include "fixtures.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

using namespace kggml::test;

namespace {

bool contains(const char * haystack, const char * needle) {
    return haystack != nullptr && std::string(haystack).find(needle) != std::string::npos;
}

struct StreamText {
    std::string committed;
    std::string tentative;
};

StreamText stream_text(const kggml_transcribe_context * ctx) {
    const char * committed = nullptr;
    const char * tentative = nullptr;
    size_t committed_bytes = 0;
    size_t tentative_bytes = 0;
    EXPECT_EQ(kggml_transcribe_stream_text(ctx, &committed, &committed_bytes, &tentative, &tentative_bytes),
              KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    EXPECT_EQ(std::strlen(committed), committed_bytes);
    EXPECT_EQ(std::strlen(tentative), tentative_bytes);
    return {std::string(committed, committed_bytes), std::string(tentative, tentative_bytes)};
}

class TranscribeModel : public ::testing::Test {
protected:
    static void SetUpTestSuite() { path_ = new std::string(write_tiny_moonshine()); }
    static void TearDownTestSuite() {
        std::remove(path_->c_str());
        delete path_;
        path_ = nullptr;
    }
    void SetUp() override {
        ctx_ = load(*path_);
        ASSERT_NE(ctx_, nullptr);
    }
    void TearDown() override {
        ctx_.reset();
        EXPECT_EQ(kggml_transcribe_test_live_contexts(), 0);
    }

    static std::string * path_;
    ContextPtr ctx_;
};

std::string * TranscribeModel::path_ = nullptr;

} // namespace

// ---------------------------------------------------------------------------------------------------------------
// Versions, params and argument validation
// ---------------------------------------------------------------------------------------------------------------

TEST(TranscribeVersion, ReportsPinnedUpstreamAndFamilies) {
    EXPECT_STREQ(kggml_transcribe_version(), KGGML_TEST_EXPECT_TRANSCRIBE_VERSION);
    EXPECT_STREQ(kggml_transcribe_upstream_version(), KGGML_TEST_EXPECT_UPSTREAM_VERSION);
    EXPECT_STREQ(kggml_transcribe_upstream_commit(), KGGML_TEST_EXPECT_UPSTREAM_COMMIT);
    EXPECT_EQ(std::string(kggml_transcribe_upstream_commit()).size(), 40u);
    EXPECT_STREQ(kggml_transcribe_families(), "moonshine_streaming");
}

TEST(TranscribeParams, DefaultsAreCpuAutoThreadsMmap) {
    kggml_transcribe_context_params p{-1, -1, -1};
    ASSERT_EQ(kggml_transcribe_context_default_params(&p), KGGML_STATUS_OK);
    EXPECT_EQ(p.backend, KGGML_BACKEND_CPU);
    EXPECT_EQ(p.n_threads, 0);
    EXPECT_EQ(p.use_mmap, 1);
    EXPECT_EQ(kggml_transcribe_context_default_params(nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "params is NULL")) << kggml_transcribe_last_error();
}

TEST(TranscribeErrors, NullArgumentsAreRejected) {
    kggml_transcribe_context * ctx = reinterpret_cast<kggml_transcribe_context *>(0x1);
    EXPECT_EQ(kggml_transcribe_init_from_file(nullptr, nullptr, &ctx), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(ctx, nullptr) << "out pointer must be cleared on failure";
    EXPECT_EQ(kggml_transcribe_init_from_file("", nullptr, &ctx), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_init_from_file("x.gguf", nullptr, nullptr), KGGML_STATUS_INVALID_ARGUMENT);

    const char * text = nullptr;
    int32_t value = 0;
    EXPECT_EQ(kggml_transcribe_text(nullptr, &text), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "context is NULL")) << kggml_transcribe_last_error();
    EXPECT_EQ(kggml_transcribe_run(nullptr, nullptr, 0, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_begin(nullptr, nullptr, -1, -1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_feed(nullptr, nullptr, 1, &value), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_finalize(nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_reset(nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_segment_count(nullptr, &value), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_chunk_count(nullptr, &value), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_chunk_ms(nullptr, 0, &value), KGGML_STATUS_INVALID_ARGUMENT);

    // NULL contexts are no-ops for the free / abort functions.
    kggml_transcribe_free(nullptr);
    kggml_transcribe_request_abort(nullptr);
    kggml_transcribe_clear_abort(nullptr);
    EXPECT_EQ(kggml_transcribe_abort_requested(nullptr), 0);
}

TEST(TranscribeErrors, LastErrorIsClearedBySuccessAndThreadLocal) {
    EXPECT_EQ(kggml_transcribe_context_default_params(nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_STRNE(kggml_transcribe_last_error(), "");
    std::string other_thread = "unset";
    std::thread([&] { other_thread = kggml_transcribe_last_error(); }).join();
    EXPECT_EQ(other_thread, "");
    kggml_transcribe_context_params p{};
    EXPECT_EQ(kggml_transcribe_context_default_params(&p), KGGML_STATUS_OK);
    EXPECT_STREQ(kggml_transcribe_last_error(), "");
    EXPECT_EQ(kggml_transcribe_context_default_params(nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    kggml_transcribe_clear_last_error();
    EXPECT_STREQ(kggml_transcribe_last_error(), "");
}

TEST(TranscribeErrors, ExceptionsNeverCrossTheBoundary) {
    kggml_transcribe_context_params p{};
    const struct {
        int32_t fault;
        kggml_status expected;
        const char * message;
    } cases[] = {
        {KGGML_TRANSCRIBE_TEST_FAULT_BAD_ALLOC, KGGML_STATUS_OUT_OF_MEMORY, "out of memory"},
        {KGGML_TRANSCRIBE_TEST_FAULT_RUNTIME_ERROR, KGGML_STATUS_NATIVE_FAILURE, "injected runtime_error"},
        {KGGML_TRANSCRIBE_TEST_FAULT_LOGIC_ERROR, KGGML_STATUS_NATIVE_FAILURE, "injected out_of_range"},
        {KGGML_TRANSCRIBE_TEST_FAULT_NON_STD, KGGML_STATUS_UNKNOWN, "unknown non-standard C++ exception"},
    };
    for (const auto & c : cases) {
        kggml_transcribe_test_inject_fault(c.fault);
        EXPECT_EQ(kggml_transcribe_context_default_params(&p), c.expected) << c.message;
        EXPECT_TRUE(contains(kggml_transcribe_last_error(), c.message)) << kggml_transcribe_last_error();
        EXPECT_TRUE(contains(kggml_transcribe_last_error(), "kggml_transcribe_context_default_params"));
    }
    // One-shot: the next call succeeds.
    EXPECT_EQ(kggml_transcribe_context_default_params(&p), KGGML_STATUS_OK);
}

TEST(TranscribeErrors, UpstreamStatusesMapToKggmlStatuses) {
    EXPECT_EQ(kggml_transcribe_test_map_status(0), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_transcribe_test_map_status(1), KGGML_STATUS_INVALID_ARGUMENT);    // INVALID_ARG
    EXPECT_EQ(kggml_transcribe_test_map_status(3), KGGML_STATUS_MODEL_LOAD_FAILED);   // FILE_NOT_FOUND
    EXPECT_EQ(kggml_transcribe_test_map_status(4), KGGML_STATUS_MODEL_LOAD_FAILED);   // GGUF
    EXPECT_EQ(kggml_transcribe_test_map_status(5), KGGML_STATUS_MODEL_LOAD_FAILED);   // UNSUPPORTED_ARCH
    EXPECT_EQ(kggml_transcribe_test_map_status(7), KGGML_STATUS_OUT_OF_MEMORY);       // OOM
    EXPECT_EQ(kggml_transcribe_test_map_status(8), KGGML_STATUS_BACKEND_UNAVAILABLE); // BACKEND
    EXPECT_EQ(kggml_transcribe_test_map_status(10), KGGML_STATUS_INVALID_ARGUMENT);   // UNSUPPORTED_LANGUAGE
    EXPECT_EQ(kggml_transcribe_test_map_status(13), KGGML_STATUS_CANCELLED);          // ABORTED
    EXPECT_EQ(kggml_transcribe_test_map_status(17), KGGML_STATUS_INVALID_ARGUMENT);   // INPUT_TOO_LONG
    EXPECT_EQ(kggml_transcribe_test_map_status(18), KGGML_STATUS_NATIVE_FAILURE);     // OUTPUT_TRUNCATED
    EXPECT_EQ(kggml_transcribe_test_map_status(21), KGGML_STATUS_INVALID_ARGUMENT);   // INPUT_TOO_SHORT
}

TEST(TranscribeLog, UpstreamMessagesNeverThrow) {
    kggml_transcribe_test_emit_log(2, "a warning\n");
    kggml_transcribe_test_emit_log(3, "an error\n");
    kggml_transcribe_test_emit_log(1, "information is dropped");
    kggml_transcribe_test_emit_log(3, nullptr);
    SUCCEED();
}

// ---------------------------------------------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------------------------------------------

TEST(TranscribeLoad, MissingFileFailsToLoad) {
    kggml_transcribe_context * ctx = nullptr;
    const std::string path = temp_path("missing", ".gguf");
    EXPECT_EQ(kggml_transcribe_init_from_file(path.c_str(), nullptr, &ctx), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(ctx, nullptr);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "loading the model failed")) << kggml_transcribe_last_error();
    EXPECT_EQ(kggml_transcribe_test_live_contexts(), 0);
}

TEST(TranscribeLoad, LegacyBinFilesAreRejectedWithTheCompiledFamilies) {
    // ggml's legacy magic 'lmgg' (whisper.cpp .bin) followed by junk.
    const std::string path = write_file("legacy", ".bin", std::string("lmgg", 4) + std::string(64, '\0'));
    kggml_transcribe_context * ctx = nullptr;
    EXPECT_EQ(kggml_transcribe_init_from_file(path.c_str(), nullptr, &ctx), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "moonshine_streaming")) << kggml_transcribe_last_error();
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), ".bin")) << kggml_transcribe_last_error();
    std::remove(path.c_str());
}

TEST(TranscribeLoad, FamiliesThisBuildDidNotCompileAreRejected) {
    TinyMoonshineOptions options;
    options.architecture = "whisper";
    const std::string path = write_tiny_moonshine(options);
    kggml_transcribe_context * ctx = nullptr;
    EXPECT_EQ(kggml_transcribe_init_from_file(path.c_str(), nullptr, &ctx), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "model families available: moonshine_streaming"))
        << kggml_transcribe_last_error();
    std::remove(path.c_str());
}

// #403: a FastConformer model without the add-on names the module to add. (This suite never installs an add-on.)
TEST(TranscribeLoad, AddOnFamiliesNameTheirModule) {
    EXPECT_STREQ(kggml_transcribe_families(), "moonshine_streaming");
    const std::string path = write_tiny_parakeet();
    kggml_transcribe_context * ctx = nullptr;
    EXPECT_EQ(kggml_transcribe_init_from_file(path.c_str(), nullptr, &ctx), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(ctx, nullptr);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "com.donfuldauer:kggml-transcribe-fastconformer"))
        << kggml_transcribe_last_error();
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "FastConformer.install()")) << kggml_transcribe_last_error();
    EXPECT_EQ(kggml_transcribe_test_live_contexts(), 0);
    std::remove(path.c_str());
}

TEST(TranscribeLoad, MissingTensorFailsWithUpstreamReason) {
    TinyMoonshineOptions options;
    options.omit_tensor = "dec.lm_head.weight";
    const std::string path = write_tiny_moonshine(options);
    kggml_transcribe_context * ctx = nullptr;
    EXPECT_EQ(kggml_transcribe_init_from_file(path.c_str(), nullptr, &ctx), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "transcribe.cpp:")) << kggml_transcribe_last_error();
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "dec.lm_head.weight")) << kggml_transcribe_last_error();
    std::remove(path.c_str());
}

TEST(TranscribeLoad, UnsupportedBackendsAreRefusedBeforeLoading) {
    const std::string path = temp_path("never-read", ".gguf");
    kggml_transcribe_context_params p{};
    ASSERT_EQ(kggml_transcribe_context_default_params(&p), KGGML_STATUS_OK);
    kggml_transcribe_context * ctx = nullptr;
    p.backend = KGGML_BACKEND_COREML;
    EXPECT_EQ(kggml_transcribe_init_from_file(path.c_str(), &p, &ctx), KGGML_STATUS_BACKEND_UNAVAILABLE);
    p.backend = KGGML_BACKEND_OPENCL;
    EXPECT_EQ(kggml_transcribe_init_from_file(path.c_str(), &p, &ctx), KGGML_STATUS_BACKEND_UNAVAILABLE);
    p.backend = 42;
    EXPECT_EQ(kggml_transcribe_init_from_file(path.c_str(), &p, &ctx), KGGML_STATUS_INVALID_ARGUMENT);
    p.backend = KGGML_BACKEND_CPU;
    p.n_threads = -1;
    EXPECT_EQ(kggml_transcribe_init_from_file(path.c_str(), &p, &ctx), KGGML_STATUS_INVALID_ARGUMENT);
    int32_t vulkan = 0;
    ASSERT_EQ(kggml_runtime_init(), KGGML_STATUS_OK) << kggml_runtime_last_error();
    EXPECT_EQ(kggml_runtime_backend_available(KGGML_BACKEND_VULKAN, &vulkan), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_runtime_shutdown(), KGGML_STATUS_OK);
    if (vulkan == 0) {
        p.n_threads = 0;
        p.backend = KGGML_BACKEND_VULKAN;
        EXPECT_EQ(kggml_transcribe_init_from_file(path.c_str(), &p, &ctx), KGGML_STATUS_BACKEND_UNAVAILABLE);
        EXPECT_TRUE(contains(kggml_transcribe_last_error(), "Vulkan")) << kggml_transcribe_last_error();
    }
    EXPECT_EQ(ctx, nullptr);
}

TEST(TranscribeLoad, CopiedWeightsLoadToo) {
    const std::string path = write_tiny_moonshine();
    kggml_transcribe_context_params p{};
    ASSERT_EQ(kggml_transcribe_context_default_params(&p), KGGML_STATUS_OK);
    p.use_mmap = 0;
    kggml_transcribe_context * ctx = nullptr;
    ASSERT_EQ(kggml_transcribe_init_from_file(path.c_str(), &p, &ctx), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    kggml_transcribe_free(ctx);
    std::remove(path.c_str());
    EXPECT_EQ(kggml_transcribe_test_live_contexts(), 0);
}

TEST_F(TranscribeModel, ReportsModelInformation) {
    const char * s = nullptr;
    ASSERT_EQ(kggml_transcribe_model_family(ctx_.get(), &s), KGGML_STATUS_OK);
    EXPECT_STREQ(s, "moonshine_streaming");
    ASSERT_EQ(kggml_transcribe_model_variant(ctx_.get(), &s), KGGML_STATUS_OK);
    EXPECT_STREQ(s, "kggml-test-tiny");
    ASSERT_EQ(kggml_transcribe_backend_name(ctx_.get(), &s), KGGML_STATUS_OK);
    EXPECT_STRCASEEQ(s, "cpu");
    int32_t n = 0;
    ASSERT_EQ(kggml_transcribe_language_count(ctx_.get(), &n), KGGML_STATUS_OK);
    ASSERT_EQ(n, 1);
    ASSERT_EQ(kggml_transcribe_language(ctx_.get(), 0, &s), KGGML_STATUS_OK);
    EXPECT_STREQ(s, "en");
    EXPECT_EQ(kggml_transcribe_language(ctx_.get(), 1, &s), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_language(ctx_.get(), -1, &s), KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(kggml_transcribe_detects_language(ctx_.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 0);
    ASSERT_EQ(kggml_transcribe_supports_streaming(ctx_.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 1);
    ASSERT_EQ(kggml_transcribe_stream_chunk_count(ctx_.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 0) << "Moonshine offers no stream chunk sizes";
    EXPECT_EQ(kggml_transcribe_stream_chunk_ms(ctx_.get(), 0, &n), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_test_live_contexts(), 1);
}

// ---------------------------------------------------------------------------------------------------------------
// One-shot runs
// ---------------------------------------------------------------------------------------------------------------

TEST_F(TranscribeModel, EmptyInputGivesAnEmptyResult) {
    ASSERT_EQ(kggml_transcribe_run(ctx_.get(), nullptr, 0, nullptr), KGGML_STATUS_OK);
    const char * text = nullptr;
    ASSERT_EQ(kggml_transcribe_text(ctx_.get(), &text), KGGML_STATUS_OK);
    EXPECT_STREQ(text, "");
    int32_t n = -1;
    ASSERT_EQ(kggml_transcribe_segment_count(ctx_.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 0);
}

TEST_F(TranscribeModel, RunProducesAConsistentResult) {
    const std::vector<float> pcm = noise(1.0);
    ASSERT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), "en"), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    const char * text = nullptr;
    ASSERT_EQ(kggml_transcribe_text(ctx_.get(), &text), KGGML_STATUS_OK);
    const std::string first = text;
    RecordProperty("transcript", first);
    int32_t n = -1;
    ASSERT_EQ(kggml_transcribe_segment_count(ctx_.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n == 0, first.empty());
    for (int32_t i = 0; i < n; ++i) {
        const char * seg = nullptr;
        int64_t t0 = -1;
        int64_t t1 = -1;
        ASSERT_EQ(kggml_transcribe_segment(ctx_.get(), i, &seg, &t0, &t1), KGGML_STATUS_OK);
        EXPECT_NE(seg, nullptr);
        EXPECT_GE(t0, 0);
        EXPECT_LE(t0, t1);
        EXPECT_LE(t1, 1000);
    }
    const char * seg = nullptr;
    int64_t t = 0;
    EXPECT_EQ(kggml_transcribe_segment(ctx_.get(), n, &seg, &t, &t), KGGML_STATUS_INVALID_ARGUMENT);
    const char * language = nullptr;
    EXPECT_EQ(kggml_transcribe_detected_language(ctx_.get(), &language), KGGML_STATUS_OK);
    int32_t truncated = -1;
    EXPECT_EQ(kggml_transcribe_truncated(ctx_.get(), &truncated), KGGML_STATUS_OK);
    EXPECT_TRUE(truncated == 0 || truncated == 1);

    // Deterministic: the same audio gives the same transcript.
    ASSERT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_transcribe_text(ctx_.get(), &text), KGGML_STATUS_OK);
    EXPECT_EQ(first, text);
}

TEST_F(TranscribeModel, ShortInputRuns) {
    for (const size_t n : {size_t{1}, size_t{80}, size_t{1600}}) {
        const std::vector<float> pcm(n, 0.1f);
        const kggml_status s = kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr);
        EXPECT_TRUE(s == KGGML_STATUS_OK || s == KGGML_STATUS_INVALID_ARGUMENT)
            << n << " samples: " << kggml_status_name(s) << " " << kggml_transcribe_last_error();
    }
}

TEST_F(TranscribeModel, InvalidInputIsRejected) {
    std::vector<float> pcm = noise(0.5);
    pcm[100] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), nullptr, 10, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    const std::vector<float> ok = noise(0.5);
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), ok.data(), ok.size(), "xx"), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "transcribe_run failed")) << kggml_transcribe_last_error();
    // The context stays usable.
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), ok.data(), ok.size(), nullptr), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
}

TEST_F(TranscribeModel, LatchedAbortCancelsUntilCleared) {
    const std::vector<float> pcm = noise(0.5);
    kggml_transcribe_request_abort(ctx_.get());
    EXPECT_EQ(kggml_transcribe_abort_requested(ctx_.get()), 1);
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_CANCELLED);
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_CANCELLED);
    EXPECT_EQ(kggml_transcribe_stream_begin(ctx_.get(), nullptr, -1, -1), KGGML_STATUS_CANCELLED);
    kggml_transcribe_clear_abort(ctx_.get());
    EXPECT_EQ(kggml_transcribe_abort_requested(ctx_.get()), 0);
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
}

TEST_F(TranscribeModel, AbortDuringARunCancelsIt) {
    const std::vector<float> pcm = noise(2.0);
    kggml_transcribe_test_abort_after_polls(ctx_.get(), 0);
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_CANCELLED)
        << kggml_transcribe_last_error();
    EXPECT_GE(kggml_transcribe_test_abort_polls(ctx_.get()), 1);
    EXPECT_EQ(kggml_transcribe_abort_requested(ctx_.get()), 1);
    const char * text = nullptr;
    ASSERT_EQ(kggml_transcribe_text(ctx_.get(), &text), KGGML_STATUS_OK);
    EXPECT_STREQ(text, "") << "a cancelled run leaves an empty result";
    kggml_transcribe_test_abort_after_polls(ctx_.get(), -1);
    kggml_transcribe_clear_abort(ctx_.get());
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
}

// ---------------------------------------------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------------------------------------------

TEST_F(TranscribeModel, StreamCommitsAppendOnlyText) {
    int32_t active = -1;
    ASSERT_EQ(kggml_transcribe_stream_active(ctx_.get(), &active), KGGML_STATUS_OK);
    EXPECT_EQ(active, 0);
    EXPECT_EQ(stream_text(ctx_.get()).committed, "");

    ASSERT_EQ(kggml_transcribe_stream_begin(ctx_.get(), "en", 0, -1), KGGML_STATUS_OK) << kggml_transcribe_last_error();
    ASSERT_EQ(kggml_transcribe_stream_active(ctx_.get(), &active), KGGML_STATUS_OK);
    EXPECT_EQ(active, 1);
    const std::vector<float> pcm = noise(2.0, 7);
    constexpr size_t kChunk = 5120; // 320 ms
    std::string committed;
    for (size_t offset = 0; offset < pcm.size(); offset += kChunk) {
        const size_t n = std::min(kChunk, pcm.size() - offset);
        int32_t changed = -1;
        ASSERT_EQ(kggml_transcribe_stream_feed(ctx_.get(), pcm.data() + offset, n, &changed), KGGML_STATUS_OK)
            << kggml_transcribe_last_error();
        EXPECT_TRUE(changed == 0 || changed == 1);
        const StreamText t = stream_text(ctx_.get());
        EXPECT_EQ(t.committed.compare(0, committed.size(), committed), 0) << "committed text is append-only";
        committed = t.committed;
    }
    ASSERT_EQ(kggml_transcribe_stream_finalize(ctx_.get()), KGGML_STATUS_OK) << kggml_transcribe_last_error();
    ASSERT_EQ(kggml_transcribe_stream_active(ctx_.get(), &active), KGGML_STATUS_OK);
    EXPECT_EQ(active, 0);
    const StreamText final_text = stream_text(ctx_.get());
    EXPECT_EQ(final_text.committed.compare(0, committed.size(), committed), 0);
    EXPECT_EQ(final_text.tentative, "");

    // A finished stream takes no more audio; reset clears its text.
    const std::vector<float> more = noise(0.2);
    EXPECT_EQ(kggml_transcribe_stream_feed(ctx_.get(), more.data(), more.size(), nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_finalize(ctx_.get()), KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(kggml_transcribe_stream_reset(ctx_.get()), KGGML_STATUS_OK);
    EXPECT_EQ(stream_text(ctx_.get()).committed, "");
}

TEST_F(TranscribeModel, StreamArgumentsAreValidated) {
    EXPECT_EQ(kggml_transcribe_stream_begin(ctx_.get(), nullptr, -2, -1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_begin(ctx_.get(), nullptr, -1, 0), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_begin(ctx_.get(), nullptr, -1, -2), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_begin(ctx_.get(), nullptr, -1, 320), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "no stream chunk size choice"))
        << kggml_transcribe_last_error();
    const std::vector<float> pcm = noise(0.2);
    EXPECT_EQ(kggml_transcribe_stream_feed(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "no active stream")) << kggml_transcribe_last_error();
    ASSERT_EQ(kggml_transcribe_stream_begin(ctx_.get(), nullptr, -1, -1), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    EXPECT_EQ(kggml_transcribe_stream_feed(ctx_.get(), pcm.data(), 0, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_feed(ctx_.get(), nullptr, 10, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    std::vector<float> bad = pcm;
    bad[3] = std::numeric_limits<float>::infinity();
    EXPECT_EQ(kggml_transcribe_stream_feed(ctx_.get(), bad.data(), bad.size(), nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    int32_t active = 0;
    ASSERT_EQ(kggml_transcribe_stream_active(ctx_.get(), &active), KGGML_STATUS_OK);
    EXPECT_EQ(active, 1) << "malformed input leaves the stream running";
    EXPECT_EQ(kggml_transcribe_stream_feed(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    // A one-shot run abandons the stream.
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_transcribe_stream_active(ctx_.get(), &active), KGGML_STATUS_OK);
    EXPECT_EQ(active, 0);
}

TEST_F(TranscribeModel, AbortEndsAStream) {
    ASSERT_EQ(kggml_transcribe_stream_begin(ctx_.get(), nullptr, 0, -1), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    const std::vector<float> pcm = noise(0.64, 3);
    ASSERT_EQ(kggml_transcribe_stream_feed(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    kggml_transcribe_request_abort(ctx_.get());
    EXPECT_EQ(kggml_transcribe_stream_feed(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_CANCELLED);
    int32_t active = 1;
    ASSERT_EQ(kggml_transcribe_stream_active(ctx_.get(), &active), KGGML_STATUS_OK);
    EXPECT_EQ(active, 0);
    static_cast<void>(stream_text(ctx_.get())); // still readable
    kggml_transcribe_clear_abort(ctx_.get());

    // An abort requested from inside transcribe.cpp's decode loop ends the stream too.
    ASSERT_EQ(kggml_transcribe_stream_begin(ctx_.get(), nullptr, 0, -1), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    kggml_transcribe_test_abort_after_polls(ctx_.get(), 0);
    const std::vector<float> longer = noise(1.28, 5);
    EXPECT_EQ(kggml_transcribe_stream_feed(ctx_.get(), longer.data(), longer.size(), nullptr), KGGML_STATUS_CANCELLED)
        << kggml_transcribe_last_error();
    ASSERT_EQ(kggml_transcribe_stream_active(ctx_.get(), &active), KGGML_STATUS_OK);
    EXPECT_EQ(active, 0);
    kggml_transcribe_test_abort_after_polls(ctx_.get(), -1);
    kggml_transcribe_clear_abort(ctx_.get());
    EXPECT_EQ(kggml_transcribe_stream_begin(ctx_.get(), nullptr, -1, -1), KGGML_STATUS_OK);
}

TEST(TranscribeStreaming, ModelsWithoutStreamingRefuseStreams) {
    TinyMoonshineOptions options;
    options.streaming = false;
    const std::string path = write_tiny_moonshine(options);
    ContextPtr ctx = load(path);
    ASSERT_NE(ctx, nullptr);
    int32_t streams = 1;
    ASSERT_EQ(kggml_transcribe_supports_streaming(ctx.get(), &streams), KGGML_STATUS_OK);
    if (streams == 0) {
        EXPECT_EQ(kggml_transcribe_stream_begin(ctx.get(), nullptr, -1, -1), KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_TRUE(contains(kggml_transcribe_last_error(), "does not support streaming"))
            << kggml_transcribe_last_error();
    }
    ctx.reset();
    std::remove(path.c_str());
}

TEST(TranscribeConcurrency, IndependentContextsRunInParallel) {
    const std::string path = write_tiny_moonshine();
    std::vector<std::string> texts(2);
    std::vector<kggml_status> statuses(2, KGGML_STATUS_UNKNOWN);
    std::vector<std::thread> threads;
    for (size_t i = 0; i < 2; ++i) {
        threads.emplace_back([&, i] {
            kggml_transcribe_context_params p{};
            static_cast<void>(kggml_transcribe_context_default_params(&p));
            p.n_threads = 1;
            kggml_transcribe_context * ctx = nullptr;
            statuses[i] = kggml_transcribe_init_from_file(path.c_str(), &p, &ctx);
            if (statuses[i] != KGGML_STATUS_OK) return;
            const std::vector<float> pcm = noise(1.0, 11);
            statuses[i] = kggml_transcribe_run(ctx, pcm.data(), pcm.size(), nullptr);
            const char * text = nullptr;
            if (kggml_transcribe_text(ctx, &text) == KGGML_STATUS_OK) texts[i] = text;
            kggml_transcribe_free(ctx);
        });
    }
    for (auto & t : threads) t.join();
    EXPECT_EQ(statuses[0], KGGML_STATUS_OK);
    EXPECT_EQ(statuses[1], KGGML_STATUS_OK);
    EXPECT_EQ(texts[0], texts[1]);
    EXPECT_EQ(kggml_transcribe_test_live_contexts(), 0);
    std::remove(path.c_str());
}
