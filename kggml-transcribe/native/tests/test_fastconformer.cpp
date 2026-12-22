// libkggml_transcribe_fastconformer, the FastConformer add-on (#403): registration with libkggml_transcribe, and
// offline and cache-aware streaming transcription on generated random-weight parakeet-family models (fixtures.cpp)
// shaped like Parakeet TDT 0.6B v3 and Nemotron 3.5 ASR streaming.
#include "fixtures.hpp"
#include "kggml_transcribe_addon.h"
#include "kggml_transcribe_fastconformer.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace kggml::test;

namespace {

bool contains(const char * haystack, const char * needle) {
    return haystack != nullptr && std::string(haystack).find(needle) != std::string::npos;
}

std::string committed_text(const kggml_transcribe_context * ctx) {
    const char * committed = nullptr;
    const char * tentative = nullptr;
    size_t committed_bytes = 0;
    size_t tentative_bytes = 0;
    EXPECT_EQ(kggml_transcribe_stream_text(ctx, &committed, &committed_bytes, &tentative, &tentative_bytes),
              KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    return std::string(committed, committed_bytes);
}

void install() {
    ASSERT_EQ(kggml_transcribe_fastconformer_install(), KGGML_STATUS_OK) << kggml_transcribe_last_error();
}

/// A model file generated once per suite, with the add-on installed.
template <bool Streaming>
class FastConformerModel : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        TinyParakeetOptions options;
        options.streaming = Streaming;
        path_ = new std::string(write_tiny_parakeet(options));
    }
    static void TearDownTestSuite() {
        std::remove(path_->c_str());
        delete path_;
        path_ = nullptr;
    }
    void SetUp() override {
        install();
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

template <bool Streaming>
std::string * FastConformerModel<Streaming>::path_ = nullptr;

using ParakeetOffline = FastConformerModel<false>;
using NemotronStreaming = FastConformerModel<true>;

} // namespace

// ---------------------------------------------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------------------------------------------

TEST(FastConformerInstall, RegistersTheParakeetFamilyOnce) {
    EXPECT_STREQ(kggml_transcribe_fastconformer_version(), kggml_transcribe_version());
    EXPECT_STREQ(kggml_transcribe_fastconformer_family(), "parakeet");
    EXPECT_STREQ(kggml_transcribe_families(), "moonshine_streaming");
    install();
    EXPECT_STREQ(kggml_transcribe_families(), "moonshine_streaming,parakeet");
    install(); // idempotent
    EXPECT_STREQ(kggml_transcribe_families(), "moonshine_streaming,parakeet");
}

TEST(FastConformerInstall, ConcurrentInstallsRegisterOnce) {
    std::vector<std::thread> threads;
    std::vector<kggml_status> statuses(8, KGGML_STATUS_UNKNOWN);
    for (size_t i = 0; i < statuses.size(); ++i) {
        threads.emplace_back([&statuses, i] { statuses[i] = kggml_transcribe_fastconformer_install(); });
    }
    for (auto & t : threads) t.join();
    for (const kggml_status s : statuses) EXPECT_EQ(s, KGGML_STATUS_OK);
    EXPECT_STREQ(kggml_transcribe_families(), "moonshine_streaming,parakeet");
}

TEST(FastConformerInstall, RegistrationChecksVersionsAndNames) {
    static const int table = 0; // any static object: these registrations are all refused before it is used
    EXPECT_EQ(kggml_transcribe_addon_interface(), KGGML_TRANSCRIBE_ADDON_INTERFACE);
    EXPECT_EQ(kggml_transcribe_addon_register_family(KGGML_TRANSCRIBE_ADDON_INTERFACE + 1, kggml_transcribe_version(),
                                                     "toy", &table),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "add-on interface")) << kggml_transcribe_last_error();
    EXPECT_EQ(kggml_transcribe_addon_register_family(KGGML_TRANSCRIBE_ADDON_INTERFACE, "0.0.1", "toy", &table),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "same Kggml version")) << kggml_transcribe_last_error();
    EXPECT_EQ(kggml_transcribe_addon_register_family(KGGML_TRANSCRIBE_ADDON_INTERFACE, nullptr, "toy", &table),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_addon_register_family(KGGML_TRANSCRIBE_ADDON_INTERFACE, kggml_transcribe_version(),
                                                     nullptr, &table),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_addon_register_family(KGGML_TRANSCRIBE_ADDON_INTERFACE, kggml_transcribe_version(), "",
                                                     &table),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_addon_register_family(KGGML_TRANSCRIBE_ADDON_INTERFACE, kggml_transcribe_version(),
                                                     "toy", nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_addon_register_family(KGGML_TRANSCRIBE_ADDON_INTERFACE, kggml_transcribe_version(),
                                                     "moonshine_streaming", &table),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "compiled into")) << kggml_transcribe_last_error();
    EXPECT_EQ(kggml_transcribe_addon_register_family(KGGML_TRANSCRIBE_ADDON_INTERFACE, kggml_transcribe_version(),
                                                     "a_family_name_longer_than_the_registry_allows", &table),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "too long")) << kggml_transcribe_last_error();
    install();
    EXPECT_EQ(kggml_transcribe_addon_register_family(KGGML_TRANSCRIBE_ADDON_INTERFACE, kggml_transcribe_version(),
                                                     "parakeet", &table),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "already registered")) << kggml_transcribe_last_error();
    EXPECT_STREQ(kggml_transcribe_families(), "moonshine_streaming,parakeet");
}

// ---------------------------------------------------------------------------------------------------------------
// Offline model (Parakeet TDT v3 shape)
// ---------------------------------------------------------------------------------------------------------------

TEST_F(ParakeetOffline, ReportsModelInformation) {
    const char * s = nullptr;
    ASSERT_EQ(kggml_transcribe_model_family(ctx_.get(), &s), KGGML_STATUS_OK);
    EXPECT_STREQ(s, "parakeet");
    ASSERT_EQ(kggml_transcribe_model_variant(ctx_.get(), &s), KGGML_STATUS_OK);
    EXPECT_STREQ(s, "kggml-test-fastconformer");
    int32_t n = 0;
    ASSERT_EQ(kggml_transcribe_language_count(ctx_.get(), &n), KGGML_STATUS_OK);
    ASSERT_EQ(n, 3);
    ASSERT_EQ(kggml_transcribe_language(ctx_.get(), 1, &s), KGGML_STATUS_OK);
    EXPECT_STREQ(s, "de");
    ASSERT_EQ(kggml_transcribe_detects_language(ctx_.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 1);
    ASSERT_EQ(kggml_transcribe_supports_streaming(ctx_.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 0);
    ASSERT_EQ(kggml_transcribe_stream_chunk_count(ctx_.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 0);
}

TEST_F(ParakeetOffline, RunTranscribesAndRefusesStreams) {
    const std::vector<float> pcm = noise(3.0);
    ASSERT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    const char * text = nullptr;
    ASSERT_EQ(kggml_transcribe_text(ctx_.get(), &text), KGGML_STATUS_OK);
    const std::string first = text;
    int32_t segments = 0;
    ASSERT_EQ(kggml_transcribe_segment_count(ctx_.get(), &segments), KGGML_STATUS_OK);
    EXPECT_EQ(segments == 0, first.empty());
    // Deterministic: the same audio gives the same transcript.
    ASSERT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), "de"), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    ASSERT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_transcribe_text(ctx_.get(), &text), KGGML_STATUS_OK);
    EXPECT_EQ(first, text);

    EXPECT_EQ(kggml_transcribe_stream_begin(ctx_.get(), nullptr, -1, -1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_transcribe_last_error(), "does not support streaming")) << kggml_transcribe_last_error();
}

// The add-on compiles its own copy of transcribe-debug.cpp. Exercise its first use on independent threads
// under TSan, just as TranscribeConcurrency.IndependentContextsRunInParallel does for the base engine (#495).
TEST_F(ParakeetOffline, IndependentContextsRunInParallel) {
    ContextPtr other = load(*path_);
    ASSERT_NE(other, nullptr);
    const std::vector<float> pcm = noise(1.0, 11);
    kggml_status other_status = KGGML_STATUS_UNKNOWN;
    std::thread worker([&] { other_status = kggml_transcribe_run(other.get(), pcm.data(), pcm.size(), nullptr); });
    const kggml_status status = kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr);
    worker.join();
    ASSERT_EQ(status, KGGML_STATUS_OK);
    ASSERT_EQ(other_status, KGGML_STATUS_OK);
    const char * first = nullptr;
    const char * second = nullptr;
    ASSERT_EQ(kggml_transcribe_text(ctx_.get(), &first), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_transcribe_text(other.get(), &second), KGGML_STATUS_OK);
    EXPECT_STREQ(first, second);
}

TEST_F(ParakeetOffline, AbortCancelsARun) {
    const std::vector<float> pcm = noise(2.0);
    kggml_transcribe_request_abort(ctx_.get());
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_CANCELLED);
    kggml_transcribe_clear_abort(ctx_.get());
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
}

// ---------------------------------------------------------------------------------------------------------------
// Cache-aware streaming model (Nemotron 3.5 ASR streaming shape)
// ---------------------------------------------------------------------------------------------------------------

TEST_F(NemotronStreaming, OffersTheTrainedChunkSizes) {
    int32_t n = 0;
    ASSERT_EQ(kggml_transcribe_supports_streaming(ctx_.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 1);
    ASSERT_EQ(kggml_transcribe_stream_chunk_count(ctx_.get(), &n), KGGML_STATUS_OK);
    ASSERT_EQ(n, 4);
    std::vector<int32_t> chunks;
    for (int32_t i = 0; i < n; ++i) {
        int32_t ms = 0;
        ASSERT_EQ(kggml_transcribe_stream_chunk_ms(ctx_.get(), i, &ms), KGGML_STATUS_OK);
        chunks.push_back(ms);
    }
    // (right attention context + 1) encoder frames of 80 ms, the model's default first.
    EXPECT_EQ(chunks, (std::vector<int32_t>{1120, 560, 320, 80}));
    int32_t ms = 0;
    EXPECT_EQ(kggml_transcribe_stream_chunk_ms(ctx_.get(), 4, &ms), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_chunk_ms(ctx_.get(), -1, &ms), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_transcribe_stream_chunk_ms(ctx_.get(), 0, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
}

// parakeet-unified lists its chunk menu smallest first, but transcribe.cpp's default is the largest chunk.
TEST(ParakeetBuffered, ReportsTheDefaultChunkSizeFirst) {
    install();
    TinyParakeetOptions options;
    options.buffered_chunk_frames = {1, 2, 13, 7};
    const std::string path = write_tiny_parakeet(options);
    const ContextPtr ctx = load(path);
    std::remove(path.c_str());
    ASSERT_NE(ctx, nullptr);
    int32_t n = 0;
    ASSERT_EQ(kggml_transcribe_stream_chunk_count(ctx.get(), &n), KGGML_STATUS_OK);
    std::vector<int32_t> chunks;
    for (int32_t i = 0; i < n; ++i) {
        int32_t ms = 0;
        ASSERT_EQ(kggml_transcribe_stream_chunk_ms(ctx.get(), i, &ms), KGGML_STATUS_OK);
        chunks.push_back(ms);
    }
    EXPECT_EQ(chunks, (std::vector<int32_t>{1040, 80, 160, 560}));

    // The feeds after which the hypothesis is decoded tell the chunk sizes apart: the default is the first one.
    const std::vector<float> pcm = noise(4.0);
    const auto decodes = [&](int32_t chunk) {
        std::string trace;
        EXPECT_EQ(kggml_transcribe_stream_begin(ctx.get(), nullptr, -1, chunk), KGGML_STATUS_OK)
            << kggml_transcribe_last_error();
        const size_t step = KGGML_TRANSCRIBE_SAMPLE_RATE * 8 / 100; // one 80 ms encoder frame
        for (size_t offset = 0; offset + step <= pcm.size(); offset += step) {
            int32_t changed = 0;
            EXPECT_EQ(kggml_transcribe_stream_feed(ctx.get(), pcm.data() + offset, step, &changed), KGGML_STATUS_OK)
                << kggml_transcribe_last_error();
            trace += changed != 0 ? '1' : '0';
        }
        EXPECT_EQ(kggml_transcribe_stream_finalize(ctx.get()), KGGML_STATUS_OK) << kggml_transcribe_last_error();
        return trace;
    };
    const std::string by_default = decodes(-1);
    EXPECT_EQ(by_default, decodes(chunks.front()));
    EXPECT_NE(by_default, decodes(chunks[1]));
}

TEST_F(NemotronStreaming, ChunkSizesTheModelDoesNotOfferAreRefused) {
    for (const int32_t chunk : {100, 240, 1200}) {
        EXPECT_EQ(kggml_transcribe_stream_begin(ctx_.get(), "en-US", -1, chunk), KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_TRUE(contains(kggml_transcribe_last_error(), "1120, 560, 320, 80")) << kggml_transcribe_last_error();
    }
    int32_t active = 1;
    ASSERT_EQ(kggml_transcribe_stream_active(ctx_.get(), &active), KGGML_STATUS_OK);
    EXPECT_EQ(active, 0);
}

TEST_F(NemotronStreaming, StreamsAtEveryChunkSize) {
    const std::vector<float> pcm = noise(3.0);
    for (const int32_t chunk : {-1, 1120, 560, 320, 80}) {
        SCOPED_TRACE("chunk " + std::to_string(chunk));
        ASSERT_EQ(kggml_transcribe_stream_begin(ctx_.get(), "en-US", -1, chunk), KGGML_STATUS_OK)
            << kggml_transcribe_last_error();
        std::string previous;
        const size_t step = KGGML_TRANSCRIBE_SAMPLE_RATE * 32 / 100; // 320 ms feeds
        for (size_t offset = 0; offset < pcm.size(); offset += step) {
            const size_t n = std::min(step, pcm.size() - offset);
            ASSERT_EQ(kggml_transcribe_stream_feed(ctx_.get(), pcm.data() + offset, n, nullptr), KGGML_STATUS_OK)
                << kggml_transcribe_last_error();
            const std::string committed = committed_text(ctx_.get());
            EXPECT_EQ(committed.compare(0, previous.size(), previous), 0) << "committed text is append-only";
            previous = committed;
        }
        ASSERT_EQ(kggml_transcribe_stream_finalize(ctx_.get()), KGGML_STATUS_OK) << kggml_transcribe_last_error();
        const std::string final_text = committed_text(ctx_.get());
        EXPECT_EQ(final_text.compare(0, previous.size(), previous), 0);
        int32_t active = 1;
        ASSERT_EQ(kggml_transcribe_stream_active(ctx_.get(), &active), KGGML_STATUS_OK);
        EXPECT_EQ(active, 0);
    }
}

TEST_F(NemotronStreaming, OfflineRunsTakeALanguageOrDetectIt) {
    const std::vector<float> pcm = noise(2.0);
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), "es-ES"), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    EXPECT_EQ(kggml_transcribe_run(ctx_.get(), pcm.data(), pcm.size(), "xx-XX"), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(NemotronStreaming, AbortEndsAStream) {
    const std::vector<float> pcm = noise(1.0);
    ASSERT_EQ(kggml_transcribe_stream_begin(ctx_.get(), "en-US", -1, 320), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    ASSERT_EQ(kggml_transcribe_stream_feed(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    kggml_transcribe_request_abort(ctx_.get());
    EXPECT_EQ(kggml_transcribe_stream_feed(ctx_.get(), pcm.data(), pcm.size(), nullptr), KGGML_STATUS_CANCELLED);
    int32_t active = 1;
    ASSERT_EQ(kggml_transcribe_stream_active(ctx_.get(), &active), KGGML_STATUS_OK);
    EXPECT_EQ(active, 0);
    kggml_transcribe_clear_abort(ctx_.get());
}
