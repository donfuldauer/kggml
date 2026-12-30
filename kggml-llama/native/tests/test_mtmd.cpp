// The multimodal add-on (libkggml_llama_mtmd, kggml_llama_mtmd.h, #450): projector load error handling, argument
// validation and in-memory image evaluation on the tiny model and projector (end-to-end vision inference is covered
// by the :kggml-llama-multimodal integration tests).
#include "fixtures.hpp"
#include "kggml_llama_mtmd.h"
#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_mtmd_testing.h"
#    include "kggml_llama_testing.h"
#endif

#include <kggml/non_ascii_copy.hpp>

#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace kggml::test;

#if defined(KGGML_LLAMA_TEST_HOOKS)
namespace {
/// Live objects of the engine (models, contexts) and of the add-on (projectors, chunks) together.
int64_t live_objects() {
    return kggml_llama_test_live_objects() + kggml_llama_mtmd_test_live_objects();
}
} // namespace
#endif

TEST(LlamaMtmdAddon, VersionMatchesTheEngine) {
    EXPECT_STREQ(kggml_llama_mtmd_version(), kggml_llama_version());
    EXPECT_EQ(kggml_llama_mtmd_check_engine(), KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
    EXPECT_STREQ(kggml_llama_mtmd_default_marker(), "<__media__>");
}

TEST(LlamaMtmdAddon, LoadsAProjectorFromAPathWithNonAsciiCharacters) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    const NonAsciiCopy copy(tiny_mmproj_path());
    kggml_llama_mtmd_params p{};
    ASSERT_EQ(kggml_llama_mtmd_default_params(&p), KGGML_STATUS_OK);
    p.n_threads = 1;
    kggml_llama_mtmd * mt = nullptr;
    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), copy.path().c_str(), &p, &mt), KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    kggml_llama_mtmd_free(mt);
}

TEST(LlamaMtmdAddon, NullArgumentsAreRejectedWithTheAddonsOwnError) {
    kggml_llama_clear_last_error();
    EXPECT_EQ(kggml_llama_mtmd_default_params(nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("params is NULL"), std::string::npos);
    EXPECT_STREQ(kggml_llama_last_error(), "") << "the add-on reports its errors, not the engine";
    int32_t np = 0;
    EXPECT_EQ(kggml_llama_mtmd_eval(nullptr, nullptr, "", nullptr, 0, 0, 0, 1, 1, &np), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_get_caps(nullptr, nullptr, nullptr, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    kggml_llama_mtmd_free(nullptr);
    kggml_llama_mtmd_chunks_free(nullptr);
    kggml_llama_mtmd_clear_last_error();
    EXPECT_STREQ(kggml_llama_mtmd_last_error(), "");
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST(LlamaMtmdAddon, InjectedExceptionsBecomeStatusCodes) {
    kggml_llama_mtmd_params p{};
    kggml_llama_mtmd_test_inject_fault(KGGML_LLAMA_TEST_FAULT_BAD_ALLOC);
    EXPECT_EQ(kggml_llama_mtmd_default_params(&p), KGGML_STATUS_OUT_OF_MEMORY);
    kggml_llama_mtmd_test_inject_fault(KGGML_LLAMA_TEST_FAULT_RUNTIME_ERROR);
    EXPECT_EQ(kggml_llama_mtmd_default_params(&p), KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("injected runtime_error"), std::string::npos);
    kggml_llama_mtmd_test_inject_fault(KGGML_LLAMA_TEST_FAULT_NON_STD);
    EXPECT_EQ(kggml_llama_mtmd_default_params(&p), KGGML_STATUS_UNKNOWN);
    EXPECT_EQ(kggml_llama_mtmd_default_params(&p), KGGML_STATUS_OK);
}

TEST(LlamaMtmdAddon, AFailedModelLoadInTheEngineLeavesNoProjector) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    const int64_t live = live_objects();
    kggml_llama_mtmd * mt = nullptr;
    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), garbage_model_path().c_str(), nullptr, &mt),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(mt, nullptr);
    EXPECT_EQ(live_objects(), live);
}
#endif

TEST(LlamaMtmd, DefaultParams) {
    kggml_llama_mtmd_params p{};
    ASSERT_EQ(kggml_llama_mtmd_default_params(&p), KGGML_STATUS_OK);
    EXPECT_EQ(p.backend, KGGML_BACKEND_CPU);
    EXPECT_EQ(p.n_threads, 0);
    EXPECT_EQ(p.flash_attn, -1);
    EXPECT_EQ(p.warmup, 0);
}

TEST(LlamaMtmd, ProjectorLoadErrors) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    kggml_llama_mtmd * mt = reinterpret_cast<kggml_llama_mtmd *>(0x1);

    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), nullptr, nullptr, &mt), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(mt, nullptr);
    EXPECT_EQ(kggml_llama_mtmd_init(nullptr, tiny_model_path().c_str(), nullptr, &mt), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), tiny_model_path().c_str(), nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);

    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), (::testing::TempDir() + "kggml-no-mmproj.gguf").c_str(), nullptr, &mt),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("cannot open mmproj"), std::string::npos);
    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), garbage_model_path().c_str(), nullptr, &mt),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    // A valid GGUF that is a text model, not a projector: libmtmd's clip loader throws, the bridge reports it.
    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), tiny_model_path().c_str(), nullptr, &mt),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("libmtmd could not load projector"), std::string::npos);
    EXPECT_EQ(mt, nullptr);
}

TEST(LlamaMtmd, ProjectorParamsAreValidated) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    kggml_llama_mtmd * mt = nullptr;
    kggml_llama_mtmd_params p{};
    kggml_llama_mtmd_default_params(&p);
    p.backend = KGGML_BACKEND_COREML;
    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), tiny_model_path().c_str(), &p, &mt), KGGML_STATUS_BACKEND_UNAVAILABLE);
    p.backend = 17;
    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), tiny_model_path().c_str(), &p, &mt), KGGML_STATUS_INVALID_ARGUMENT);
    p.backend = KGGML_BACKEND_KIND_COUNT;
    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), tiny_model_path().c_str(), &p, &mt), KGGML_STATUS_INVALID_ARGUMENT);
    // OpenCL is a known backend kind: unavailable on the host (an Android add-on), never "unknown".
    p.backend = KGGML_BACKEND_OPENCL;
    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), tiny_model_path().c_str(), &p, &mt), KGGML_STATUS_BACKEND_UNAVAILABLE)
        << kggml_llama_mtmd_last_error();
    p.backend = KGGML_BACKEND_CPU;
    p.n_threads = -2;
    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), tiny_model_path().c_str(), &p, &mt), KGGML_STATUS_INVALID_ARGUMENT);
    p.n_threads = 0;
    p.flash_attn = 3;
    EXPECT_EQ(kggml_llama_mtmd_init(model.get(), tiny_model_path().c_str(), &p, &mt), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(mt, nullptr);
}

// ---------------------------------------------------------------------------------------------------------------
// End-to-end in-memory image evaluation with the tiny synthetic projector (tiny_model.hpp).
// ---------------------------------------------------------------------------------------------------------------

namespace {

struct MtmdDeleter {
    void operator()(kggml_llama_mtmd * m) const noexcept { kggml_llama_mtmd_free(m); }
};
struct ChunksDeleter {
    void operator()(kggml_llama_mtmd_chunks * c) const noexcept { kggml_llama_mtmd_chunks_free(c); }
};
using MtmdPtr = std::unique_ptr<kggml_llama_mtmd, MtmdDeleter>;
using ChunksPtr = std::unique_ptr<kggml_llama_mtmd_chunks, ChunksDeleter>;

MtmdPtr load_tiny_mmproj(kggml_llama_model * model, const std::string & path = tiny_mmproj_path()) {
    kggml_llama_mtmd_params p{};
    kggml_llama_mtmd_default_params(&p);
    p.n_threads = 2;
    kggml_llama_mtmd * mt = nullptr;
    const kggml_status s = kggml_llama_mtmd_init(model, path.c_str(), &p, &mt);
    EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
    return MtmdPtr(mt);
}

/// Deterministic packed RGB888 test pattern.
std::vector<uint8_t> rgb_pattern(uint32_t w, uint32_t h, uint32_t seed) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>((i * 37u + seed * 101u + (i / 3) * 7u) & 0xFF);
    return px;
}

/// Encodes packed RGB888 as an uncompressed 24-bit BMP (bottom-up, BGR, rows padded to 4 bytes), in memory.
std::vector<uint8_t> bmp_from_rgb(const std::vector<uint8_t> & rgb, uint32_t w, uint32_t h) {
    const uint32_t row = (w * 3 + 3) & ~3u;
    const uint32_t data_size = row * h;
    std::vector<uint8_t> out(54 + data_size, 0);
    auto put32 = [&](size_t at, uint32_t v) {
        for (int i = 0; i < 4; ++i) out[at + i] = static_cast<uint8_t>(v >> (8 * i));
    };
    auto put16 = [&](size_t at, uint16_t v) {
        out[at] = static_cast<uint8_t>(v);
        out[at + 1] = static_cast<uint8_t>(v >> 8);
    };
    out[0] = 'B';
    out[1] = 'M';
    put32(2, static_cast<uint32_t>(out.size()));
    put32(10, 54);
    put32(14, 40);
    put32(18, w);
    put32(22, h);
    put16(26, 1);
    put16(28, 24);
    put32(34, data_size);
    for (uint32_t y = 0; y < h; ++y) {
        const size_t dst = 54 + static_cast<size_t>(h - 1 - y) * row;
        for (uint32_t x = 0; x < w; ++x) {
            const size_t src = (static_cast<size_t>(y) * w + x) * 3;
            out[dst + x * 3 + 0] = rgb[src + 2];
            out[dst + x * 3 + 1] = rgb[src + 1];
            out[dst + x * 3 + 2] = rgb[src + 0];
        }
    }
    return out;
}

kggml_llama_image rgb_image(const std::vector<uint8_t> & px, uint32_t w, uint32_t h) {
    return kggml_llama_image{px.data(), px.size(), KGGML_LLAMA_IMAGE_RGB, w, h};
}

kggml_llama_image encoded_image(const std::vector<uint8_t> & bytes) {
    return kggml_llama_image{bytes.data(), bytes.size(), KGGML_LLAMA_IMAGE_ENCODED, 0, 0};
}

/// Entries directly in the temp directories (a VLM prompt must not create any). The kggml-* fixtures that test
/// processes running in parallel (CTest -j) write there are ignored.
std::set<std::string> temp_files() {
    std::set<std::string> out;
    for (const auto & dir : {std::filesystem::path(::testing::TempDir()), std::filesystem::temp_directory_path()}) {
        std::error_code ec;
        for (const auto & e : std::filesystem::directory_iterator(dir, ec)) {
            if (e.path().filename().string().rfind("kggml-", 0) != 0) out.insert(e.path().string());
        }
    }
    return out;
}

/// Entries of `after` that are not in `before`.
std::set<std::string> created(const std::set<std::string> & before, const std::set<std::string> & after) {
    std::set<std::string> out;
    for (const auto & f : after) {
        if (before.count(f) == 0) out.insert(f);
    }
    return out;
}

std::string prompt_with(int n_images) {
    std::string p = "ab";
    for (int i = 0; i < n_images; ++i) p += std::string(" ") + kggml_llama_mtmd_default_marker() + " z";
    return p;
}

/// Evaluates `prompt` + `images` on a fresh context and returns the final logits (empty on failure).
std::vector<float> eval_logits(kggml_llama_model * model, kggml_llama_mtmd * mt, const std::string & prompt,
                               const std::vector<kggml_llama_image> & images, int32_t * out_n_past = nullptr) {
    auto ctx = make_context(model, small_context_params());
    int32_t n_past = -1;
    const kggml_status s = kggml_llama_mtmd_eval(mt, ctx.get(), prompt.c_str(), images.data(),
                                                 static_cast<int32_t>(images.size()), 0, 0, 1, 1, &n_past);
    EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
    if (out_n_past != nullptr) *out_n_past = n_past;
    return s == KGGML_STATUS_OK ? last_logits(ctx.get()) : std::vector<float>{};
}

} // namespace

TEST(LlamaMtmd, TinyProjectorLoadsWithVisionCaps) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    int32_t vision = -1, audio = -1, rate = 0;
    ASSERT_EQ(kggml_llama_mtmd_get_caps(mt.get(), &vision, &audio, &rate), KGGML_STATUS_OK);
    EXPECT_EQ(vision, 1);
    EXPECT_EQ(audio, 0);
    EXPECT_STREQ(kggml_llama_mtmd_default_marker(), "<__media__>");
}

TEST(LlamaMtmd, TokenizeReportsChunkSizes) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    const std::vector<kggml_llama_image> images{rgb_image(px, kTinyMmprojImageSize, kTinyMmprojImageSize),
                                                rgb_image(px, kTinyMmprojImageSize, kTinyMmprojImageSize)};
    kggml_llama_mtmd_chunks * raw = nullptr;
    ASSERT_EQ(kggml_llama_mtmd_tokenize(mt.get(), prompt_with(2).c_str(), images.data(), 2, 1, 1, &raw),
              KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    ChunksPtr chunks(raw);

    // Text-only reference: the same prompt without markers.
    kggml_llama_token text[32];
    int32_t n_text = 0;
    const std::string text_only = "ab z z";
    ASSERT_EQ(kggml_llama_tokenize(model.get(), text_only.data(), text_only.size(), 1, 0, text, 32, &n_text),
              KGGML_STATUS_OK);

    int32_t n_tokens = 0, n_pos = 0, n_images = 0;
    ASSERT_EQ(kggml_llama_mtmd_chunks_info(chunks.get(), &n_tokens, &n_pos, &n_images), KGGML_STATUS_OK);
    EXPECT_EQ(n_images, 2);
    EXPECT_EQ(n_pos, n_tokens); // no M-RoPE
    // BOS + the text pieces (split at the markers, so possibly tokenized differently) + 4 embeddings per image.
    EXPECT_GT(n_tokens, 2 * kTinyMmprojImageTokens + 3);
    EXPECT_LE(n_tokens, 2 * kTinyMmprojImageTokens + 2 * n_text);
    EXPECT_EQ(kggml_llama_mtmd_chunks_info(nullptr, &n_tokens, &n_pos, &n_images), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_chunks_info(chunks.get(), nullptr, nullptr, nullptr), KGGML_STATUS_OK);
}

TEST(LlamaMtmd, RgbImageIsEvaluatedInMemoryDeterministically) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    const std::vector<kggml_llama_image> one{rgb_image(px, kTinyMmprojImageSize, kTinyMmprojImageSize)};

    int32_t n_past = 0;
    const auto a = eval_logits(model.get(), mt.get(), prompt_with(1), one, &n_past);
    ASSERT_EQ(a.size(), static_cast<size_t>(kTinyVocab));
    EXPECT_GT(n_past, kTinyMmprojImageTokens);
    const auto b = eval_logits(model.get(), mt.get(), prompt_with(1), one);
    EXPECT_EQ(a, b);

    const auto other = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 2);
    const auto c = eval_logits(model.get(), mt.get(), prompt_with(1),
                               {rgb_image(other, kTinyMmprojImageSize, kTinyMmprojImageSize)});
    ASSERT_EQ(c.size(), a.size());
    EXPECT_NE(a, c) << "the image content reaches the logits";
}

TEST(LlamaMtmd, ChunksBeyondThePositionEmbeddingsAreRejected) {
    // The tiny GPT-2 has embeddings for 64 positions, its context twice as many cells: ggml aborted the process (#559).
    kggml_llama_model * raw_model = nullptr;
    ASSERT_EQ(kggml_llama_model_load(tiny_gpt2_model_path().c_str(), nullptr, &raw_model), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    const ModelPtr model(raw_model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    const auto ctx = make_context(model.get(), small_context_params());
    const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    const auto image = rgb_image(px, kTinyMmprojImageSize, kTinyMmprojImageSize);
    kggml_llama_mtmd_chunks * raw = nullptr;
    ASSERT_EQ(kggml_llama_mtmd_tokenize(mt.get(), prompt_with(1).c_str(), &image, 1, 1, 1, &raw), KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    const ChunksPtr chunks(raw);
    int32_t n_pos = 0;
    ASSERT_EQ(kggml_llama_mtmd_chunks_info(chunks.get(), nullptr, &n_pos, nullptr), KGGML_STATUS_OK);

    const int32_t start = kTinyGpt2CtxTrain - n_pos; // the last start the chunks fit from
    const auto prompt = letter_prompt(start + 1);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), start + 1, 0, 0, 0), KGGML_STATUS_OK);
    int32_t n_past = -1;
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), start + 1, 0, 1, &n_past),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("64"), std::string::npos)
        << kggml_llama_mtmd_last_error();
    EXPECT_EQ(n_past, start + 1);
    ASSERT_EQ(kggml_llama_memory_seq_rm(ctx.get(), 0, start, -1), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), start, 0, 1, &n_past), KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    EXPECT_EQ(n_past, kTinyGpt2CtxTrain);
}

TEST(LlamaMtmd, EncodedImageDecodesInMemoryLikeTheRawPixels) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    const auto before = temp_files();
    for (const auto & [w, h] : {std::pair<uint32_t, uint32_t>{28, 28}, {45, 19}}) {
        const auto px = rgb_pattern(w, h, 3);
        const auto bmp = bmp_from_rgb(px, w, h);
        const auto raw = eval_logits(model.get(), mt.get(), prompt_with(1), {rgb_image(px, w, h)});
        const auto decoded = eval_logits(model.get(), mt.get(), prompt_with(1), {encoded_image(bmp)});
        ASSERT_FALSE(raw.empty());
        EXPECT_EQ(raw, decoded) << w << "x" << h << ": BMP is lossless, so the decoded bitmap equals the raw one";
    }
    EXPECT_TRUE(created(before, temp_files()).empty()) << "images are decoded in memory, no temporary files";
}

TEST(LlamaMtmd, TopDownBmpPassesTheSizeCheck) {
    // #387: a top-down BMP declares a negative height; the pixel limit must read its magnitude, not 2^32 - 8.
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    const auto px = rgb_pattern(8, 8, 1);
    auto bmp = bmp_from_rgb(px, 8, 8);
    const uint32_t minus_eight = static_cast<uint32_t>(-8);
    for (int i = 0; i < 4; ++i) bmp[22 + static_cast<size_t>(i)] = static_cast<uint8_t>(minus_eight >> (8 * i));
    const kggml_llama_image image = encoded_image(bmp);
    kggml_llama_mtmd_chunks * chunks = nullptr;
    ASSERT_EQ(kggml_llama_mtmd_tokenize(mt.get(), prompt_with(1).c_str(), &image, 1, 1, 1, &chunks), KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    kggml_llama_mtmd_chunks_free(chunks);
}

TEST(LlamaMtmd, InvalidImagesAreRejectedWithErrorCodes) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    const auto px = rgb_pattern(8, 8, 1);
    const std::vector<uint8_t> garbage{'n', 'o', 't', ' ', 'a', 'n', ' ', 'i', 'm', 'a', 'g', 'e'};
    auto bmp = bmp_from_rgb(px, 8, 8);
    bmp[28] = 13; // corrupt header: 13 bits per pixel
    // fuzz_llama_image regression (#204): a BMP header declaring height 0 decodes to a 0-row bitmap.
    auto flat = bmp_from_rgb(px, 8, 8);
    for (int i = 22; i < 26; ++i) flat[static_cast<size_t>(i)] = 0;
    // A 54-byte header declaring 16000x16000 pixels is a decompression bomb: rejected before decoding (#387).
    auto bomb = bmp_from_rgb(px, 1, 1);
    bomb.resize(54);
    for (const size_t at : {size_t{18}, size_t{22}}) {
        bomb[at] = 0x80;
        bomb[at + 1] = 0x3E; // 16000
        bomb[at + 2] = 0;
        bomb[at + 3] = 0;
    }

    struct Case {
        kggml_llama_image image;
        const char * expect;
    };
    const Case cases[] = {
        {{nullptr, 12, KGGML_LLAMA_IMAGE_ENCODED, 0, 0}, "data is NULL or empty"},
        {{px.data(), 0, KGGML_LLAMA_IMAGE_RGB, 8, 8}, "data is NULL or empty"},
        {{px.data(), px.size(), KGGML_LLAMA_IMAGE_RGB, 0, 8}, "width and height must be > 0"},
        {{px.data(), px.size(), KGGML_LLAMA_IMAGE_RGB, 8, 7}, "RGB size"},
        {{px.data(), px.size(), 7, 8, 8}, "unknown format"},
        {{garbage.data(), garbage.size(), KGGML_LLAMA_IMAGE_ENCODED, 0, 0}, "could not decode"},
        {{bmp.data(), bmp.size(), KGGML_LLAMA_IMAGE_ENCODED, 0, 0}, "could not decode"},
        {{flat.data(), flat.size(), KGGML_LLAMA_IMAGE_ENCODED, 0, 0}, "zero width or height"},
        {{bomb.data(), bomb.size(), KGGML_LLAMA_IMAGE_ENCODED, 0, 0}, "declares 16000x16000 pixels"},
    };
    for (const auto & c : cases) {
        kggml_llama_mtmd_chunks * chunks = reinterpret_cast<kggml_llama_mtmd_chunks *>(0x1);
        EXPECT_EQ(kggml_llama_mtmd_tokenize(mt.get(), prompt_with(1).c_str(), &c.image, 1, 1, 1, &chunks),
                  KGGML_STATUS_INVALID_ARGUMENT)
            << c.expect << " (case " << (&c - cases) << ")";
        EXPECT_EQ(chunks, nullptr);
        EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find(c.expect), std::string::npos)
            << kggml_llama_mtmd_last_error();
    }

    // Marker / image count mismatch, both ways.
    const auto ok = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    const kggml_llama_image image = rgb_image(ok, kTinyMmprojImageSize, kTinyMmprojImageSize);
    kggml_llama_mtmd_chunks * chunks = nullptr;
    EXPECT_EQ(kggml_llama_mtmd_tokenize(mt.get(), prompt_with(2).c_str(), &image, 1, 1, 1, &chunks),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("media markers"), std::string::npos);
    EXPECT_EQ(kggml_llama_mtmd_tokenize(mt.get(), "ab", &image, 1, 1, 1, &chunks), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(chunks, nullptr);

    // Argument checks.
    EXPECT_EQ(kggml_llama_mtmd_tokenize(nullptr, "ab", nullptr, 0, 1, 1, &chunks), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tokenize(mt.get(), nullptr, nullptr, 0, 1, 1, &chunks), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tokenize(mt.get(), "ab", nullptr, 1, 1, 1, &chunks), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tokenize(mt.get(), "ab", nullptr, -1, 1, 1, &chunks), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tokenize(mt.get(), "ab", nullptr, 0, 1, 1, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    // Text-only prompts are fine.
    ASSERT_EQ(kggml_llama_mtmd_tokenize(mt.get(), "ab", nullptr, 0, 1, 1, &chunks), KGGML_STATUS_OK);
    kggml_llama_mtmd_chunks_free(chunks);
    kggml_llama_mtmd_chunks_free(nullptr);
}

TEST(LlamaMtmd, APromptEndingInAnImageHasNoLogits) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    const kggml_llama_image image = rgb_image(px, kTinyMmprojImageSize, kTinyMmprojImageSize);
    auto ctx = make_context(model.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const std::string prompt = std::string("ab ") + kggml_llama_mtmd_default_marker();
    int32_t n_past = -1;
    ASSERT_EQ(kggml_llama_mtmd_eval(mt.get(), ctx.get(), prompt.c_str(), &image, 1, 0, 0, 0, 1, &n_past),
              KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    // The image chunk computes no logits: asking for them is an argument error, not a native failure (#387).
    const float * logits = nullptr;
    int32_t n_vocab = 0;
    EXPECT_EQ(kggml_llama_get_logits(ctx.get(), &logits, &n_vocab), KGGML_STATUS_INVALID_ARGUMENT)
        << kggml_llama_last_error();
}

TEST(LlamaMtmd, EvalChecksContextCapacityAndOwnership) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    auto other = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt && other);
    const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    const kggml_llama_image image = rgb_image(px, kTinyMmprojImageSize, kTinyMmprojImageSize);
    kggml_llama_mtmd_chunks * raw = nullptr;
    ASSERT_EQ(kggml_llama_mtmd_tokenize(mt.get(), prompt_with(1).c_str(), &image, 1, 1, 1, &raw), KGGML_STATUS_OK);
    ChunksPtr chunks(raw);
    int32_t n_pos = 0;
    ASSERT_EQ(kggml_llama_mtmd_chunks_info(chunks.get(), nullptr, &n_pos, nullptr), KGGML_STATUS_OK);

    auto ctx = make_context(model.get(), small_context_params());
    ASSERT_TRUE(ctx);
    int32_t n_ctx_u = 0;
    {
        uint32_t n = 0;
        ASSERT_EQ(kggml_llama_context_n_ctx(ctx.get(), &n), KGGML_STATUS_OK);
        n_ctx_u = static_cast<int32_t>(n);
    }
    int32_t n_past = -1;
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), n_ctx_u - n_pos + 1, 0, 1, &n_past),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(n_past, n_ctx_u - n_pos + 1);
    int32_t pos_max = 0;
    ASSERT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 0, &pos_max), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max, -1) << "nothing was evaluated";

    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(other.get(), ctx.get(), chunks.get(), 0, 0, 1, &n_past),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), nullptr, 0, 0, 1, &n_past),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), -1, 0, 1, &n_past),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), 0, 3, 1, &n_past),
              KGGML_STATUS_INVALID_ARGUMENT);
    // A negative sequence id is rejected up front, like kggml_llama_decode() does (libmtmd would abort on it).
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), 0, -1, 1, &n_past),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("seq_id"), std::string::npos)
        << kggml_llama_mtmd_last_error();
    EXPECT_EQ(kggml_llama_mtmd_eval(mt.get(), ctx.get(), prompt_with(1).c_str(), &image, 1, 0, -1, 1, 1, &n_past),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), 0, 0, 1, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);

    // Evaluating appends at n_past; the chunks can be evaluated again (e.g. after clearing the cache).
    ASSERT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), 0, 0, 1, &n_past), KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    EXPECT_EQ(n_past, n_pos);
    ASSERT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 0, &pos_max), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max, n_pos - 1);
    const auto first = last_logits(ctx.get());
    ASSERT_EQ(kggml_llama_memory_clear(ctx.get()), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), 0, 0, 1, &n_past), KGGML_STATUS_OK);
    EXPECT_EQ(last_logits(ctx.get()), first);

    // Generation continues from the image prompt with ordinary decodes.
    const kggml_llama_token next = kTinySpaceZ;
    EXPECT_EQ(kggml_llama_decode(ctx.get(), &next, 1, n_past, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
}

TEST(LlamaMtmd, PositionsThatDoNotContinueTheSequenceAreInvalidArguments) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    kggml_llama_mtmd_chunks * raw = nullptr;
    ASSERT_EQ(kggml_llama_mtmd_tokenize(mt.get(), "abc", nullptr, 0, 1, 1, &raw), KGGML_STATUS_OK);
    ChunksPtr chunks(raw);
    auto ctx = make_context(model.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const auto stored = letter_prompt(4);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), stored.data(), 4, 0, 0, 1), KGGML_STATUS_OK);
    // A gap after the 4 stored positions and an overlap with them, as kggml_llama_decode() reports them.
    for (const int32_t at : {10, 2}) {
        SCOPED_TRACE(at);
        EXPECT_EQ(kggml_llama_decode(ctx.get(), stored.data(), 4, at, 0, 1), KGGML_STATUS_INVALID_ARGUMENT);
        int32_t n_past = -1;
        EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), at, 0, 1, &n_past),
                  KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("position"), std::string::npos)
            << kggml_llama_mtmd_last_error();
        EXPECT_EQ(n_past, at);
        int32_t pos_max = -2;
        ASSERT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 0, &pos_max), KGGML_STATUS_OK);
        EXPECT_EQ(pos_max, 3) << "what the sequence held stays";
    }
    int32_t n_past = -1;
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), 4, 0, 1, &n_past), KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
}

TEST(LlamaMtmd, AFullCacheIsBufferTooSmallAndDropsThePartialChunk) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    // Sequence 1 holds half of the 512 cells: 300 text positions pass the n_ctx check and fill the cache mid-chunk.
    auto p = small_context_params();
    p.n_ctx = 512;
    p.n_seq_max = 2;
    auto ctx = make_context(model.get(), p);
    ASSERT_TRUE(ctx);
    const auto other = letter_prompt(256);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), other.data(), 256, 0, 1, 0), KGGML_STATUS_OK) << kggml_llama_last_error();
    const auto pos_max = [&] {
        int32_t pos = -2;
        EXPECT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 0, &pos), KGGML_STATUS_OK);
        return pos;
    };
    const auto tokenize = [&](const std::string & prompt, const std::vector<kggml_llama_image> & images) {
        kggml_llama_mtmd_chunks * raw = nullptr;
        EXPECT_EQ(kggml_llama_mtmd_tokenize(mt.get(), prompt.c_str(), images.data(),
                                            static_cast<int32_t>(images.size()), 1, 1, &raw),
                  KGGML_STATUS_OK)
            << kggml_llama_mtmd_last_error();
        return ChunksPtr(raw);
    };

    const auto text = tokenize(std::string(300, 'q'), {});
    int32_t n_past = -1;
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), text.get(), 0, 0, 1, &n_past),
              KGGML_STATUS_BUFFER_TOO_SMALL)
        << kggml_llama_mtmd_last_error();
    EXPECT_EQ(n_past, 0);
    EXPECT_EQ(pos_max(), -1) << "the stored part of the failed chunk was dropped";

    // What the sequence held before the failing chunk stays, and decoding continues at out_n_past.
    const auto prompt = letter_prompt(4);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 4, 0, 0, 1), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), text.get(), 4, 0, 1, &n_past),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(n_past, 4);
    EXPECT_EQ(pos_max(), 3);

    // The same for an image chunk (kTinyMmprojImageTokens cells) after a text chunk that still fits.
    const auto filler = letter_prompt(250);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), filler.data(), 250, n_past, 0, 1), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    const auto image =
        tokenize(kggml_llama_mtmd_default_marker(), {rgb_image(px, kTinyMmprojImageSize, kTinyMmprojImageSize)});
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), image.get(), 254, 0, 1, &n_past),
              KGGML_STATUS_BUFFER_TOO_SMALL)
        << kggml_llama_mtmd_last_error();
    EXPECT_EQ(n_past, pos_max() + 1);
    ASSERT_LT(n_past, 256);
    const kggml_llama_token next = kTinySpaceZ;
    EXPECT_EQ(kggml_llama_decode(ctx.get(), &next, 1, n_past, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST(LlamaMtmd, AnAbortInsideAChunkDropsItsStoredPart) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    kggml_llama_mtmd_chunks * raw = nullptr;
    ASSERT_EQ(kggml_llama_mtmd_tokenize(mt.get(), std::string(60, 'q').c_str(), nullptr, 0, 1, 1, &raw),
              KGGML_STATUS_OK); // four n_batch slices
    const ChunksPtr chunks(raw);
    int32_t cancelled = 0;
    for (int32_t polls = 1; polls < 10000; ++polls) {
        auto ctx = make_context(model.get(), small_context_params());
        ASSERT_TRUE(ctx);
        ASSERT_EQ(kggml_llama_test_abort_after_polls(ctx.get(), polls), KGGML_STATUS_OK);
        int32_t n_past = -1;
        const kggml_status s = kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), 0, 0, 1, &n_past);
        if (s == KGGML_STATUS_OK) break;
        ++cancelled;
        ASSERT_EQ(s, KGGML_STATUS_CANCELLED) << kggml_llama_mtmd_last_error();
        EXPECT_EQ(n_past, 0);
        int32_t pos_max = 0;
        ASSERT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 0, &pos_max), KGGML_STATUS_OK);
        ASSERT_EQ(pos_max, -1) << "after " << polls << " polls";
        ASSERT_EQ(kggml_llama_test_abort_after_polls(ctx.get(), -1), KGGML_STATUS_OK);
        kggml_llama_clear_abort(ctx.get());
        ASSERT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), n_past, 0, 1, &n_past),
                  KGGML_STATUS_OK)
            << kggml_llama_mtmd_last_error();
    }
    EXPECT_GE(cancelled, 2);
}
#endif

TEST(LlamaMtmd, ANonCausalImageNeedsItsTokensInOneMicroBatch) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get(), tiny_gemma3_mmproj_path());
    ASSERT_TRUE(mt);
    const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    const kggml_llama_image image = rgb_image(px, kTinyMmprojImageSize, kTinyMmprojImageSize);
    const auto eval = [&](kggml_llama_context * ctx, int32_t * n_past) {
        return kggml_llama_mtmd_eval(mt.get(), ctx, prompt_with(1).c_str(), &image, 1, 0, 0, 1, 1, n_past);
    };

    kggml_llama_context_params p = small_context_params();
    p.n_ubatch = kTinyMmprojImageTokens - 1;
    auto small = make_context(model.get(), p);
    ASSERT_TRUE(small);
    int32_t n_past = -1;
    EXPECT_EQ(eval(small.get(), &n_past), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("microBatchSize"), std::string::npos)
        << kggml_llama_mtmd_last_error();
    EXPECT_EQ(n_past, 0);
    int32_t pos_max = 0;
    ASSERT_EQ(kggml_llama_memory_seq_pos_max(small.get(), 0, &pos_max), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max, -1) << "the text before the image must not be decoded";

    p.n_ubatch = kTinyMmprojImageTokens;
    auto enough = make_context(model.get(), p);
    ASSERT_TRUE(enough);
    EXPECT_EQ(eval(enough.get(), &n_past), KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();

    // An image of more than n_batch tokens is decoded n_batch tokens at a time: only a slice must fit.
    p.n_batch = kTinyMmprojImageTokens / 2;
    p.n_ubatch = 0;
    auto sliced = make_context(model.get(), p);
    ASSERT_TRUE(sliced);
    EXPECT_EQ(eval(sliced.get(), &n_past), KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST(LlamaMtmd, ACancelledEvaluationThatDecodedAppliesThePendingShift) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    const kggml_llama_image image = rgb_image(px, kTinyMmprojImageSize, kTinyMmprojImageSize);
    kggml_llama_mtmd_chunks * raw = nullptr;
    ASSERT_EQ(kggml_llama_mtmd_tokenize(mt.get(), prompt_with(1).c_str(), &image, 1, 0, 1, &raw), KGGML_STATUS_OK);
    const ChunksPtr chunks(raw);
    auto ctx = make_context(model.get(), small_context_params());
    ASSERT_TRUE(ctx);
    const auto prompt = letter_prompt(12);
    ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 12, 0, 0, 1), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 0, 4, 4), KGGML_STATUS_OK) << kggml_llama_last_error();
    size_t size = 0;
    ASSERT_EQ(kggml_llama_state_size(ctx.get(), 0, &size), KGGML_STATUS_OK);
    std::vector<uint8_t> state(size * 4);
    size_t written = 0;

    // Cancelled before anything was decoded: the shift is still pending.
    kggml_llama_request_abort(ctx.get());
    int32_t n_past = -1;
    ASSERT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), 8, 0, 1, &n_past),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(n_past, 8);
    kggml_llama_clear_abort(ctx.get());
    EXPECT_EQ(kggml_llama_state_save(ctx.get(), 0, state.data(), state.size(), &written),
              KGGML_STATUS_INVALID_ARGUMENT);

    // Cancelled after the first chunk, whose decode applied it.
    kggml_llama_mtmd_test_abort_after_chunks(1);
    ASSERT_EQ(kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), 8, 0, 1, &n_past),
              KGGML_STATUS_CANCELLED);
    ASSERT_GT(n_past, 8);
    kggml_llama_clear_abort(ctx.get());
    EXPECT_EQ(kggml_llama_state_save(ctx.get(), 0, state.data(), state.size(), &written), KGGML_STATUS_OK)
        << kggml_llama_last_error();
}

TEST(LlamaMtmd, AnAbortInsideTheFirstChunkAppliesThePendingShift) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    kggml_llama_mtmd_chunks * raw = nullptr;
    ASSERT_EQ(kggml_llama_mtmd_tokenize(mt.get(), std::string(60, 'q').c_str(), nullptr, 0, 1, 1, &raw),
              KGGML_STATUS_OK); // four n_batch slices
    const ChunksPtr chunks(raw);
    const auto prompt = letter_prompt(12);
    int32_t applied = 0;
    for (int32_t polls = 1; polls < 10000; ++polls) {
        auto ctx = make_context(model.get(), small_context_params());
        ASSERT_TRUE(ctx);
        ASSERT_EQ(kggml_llama_decode(ctx.get(), prompt.data(), 12, 0, 0, 1), KGGML_STATUS_OK);
        ASSERT_EQ(kggml_llama_memory_seq_shift(ctx.get(), 0, 4, 4), KGGML_STATUS_OK) << kggml_llama_last_error();
        ASSERT_EQ(kggml_llama_test_abort_after_polls(ctx.get(), polls), KGGML_STATUS_OK);
        int32_t n_past = -1;
        const kggml_status s = kggml_llama_mtmd_eval_chunks(mt.get(), ctx.get(), chunks.get(), 8, 0, 1, &n_past);
        if (s == KGGML_STATUS_OK) break;
        ASSERT_EQ(s, KGGML_STATUS_CANCELLED) << kggml_llama_mtmd_last_error();
        ASSERT_EQ(kggml_llama_test_abort_after_polls(ctx.get(), -1), KGGML_STATUS_OK);
        kggml_llama_clear_abort(ctx.get());
        size_t size = 0;
        ASSERT_EQ(kggml_llama_state_size(ctx.get(), 0, &size), KGGML_STATUS_OK);
        std::vector<uint8_t> state(size);
        size_t written = 0;
        if (kggml_llama_state_save(ctx.get(), 0, state.data(), state.size(), &written) == KGGML_STATUS_OK) ++applied;
    }
    EXPECT_GE(applied, 1) << "an abort after the first slice comes after the shift was applied";
}
#endif

TEST(LlamaMtmd, AbortRequestCancelsEvaluation) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto mt = load_tiny_mmproj(model.get());
    ASSERT_TRUE(mt);
    const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    const kggml_llama_image image = rgb_image(px, kTinyMmprojImageSize, kTinyMmprojImageSize);
    auto ctx = make_context(model.get(), small_context_params());
    kggml_llama_request_abort(ctx.get());
    int32_t n_past = -1;
    EXPECT_EQ(kggml_llama_mtmd_eval(mt.get(), ctx.get(), prompt_with(1).c_str(), &image, 1, 0, 0, 1, 1, &n_past),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(n_past, 0);
    kggml_llama_clear_abort(ctx.get());
    EXPECT_EQ(kggml_llama_mtmd_eval(mt.get(), ctx.get(), prompt_with(1).c_str(), &image, 1, 0, 0, 1, 1, &n_past),
              KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST(LlamaMtmd, ProjectorAndChunksAreFreedDeterministically) {
    const int64_t baseline = live_objects();
    {
        auto model = load_tiny_model();
        ASSERT_TRUE(model);
        auto mt = load_tiny_mmproj(model.get());
        ASSERT_TRUE(mt);
        EXPECT_EQ(live_objects(), baseline + 2);
        const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
        const kggml_llama_image image = rgb_image(px, kTinyMmprojImageSize, kTinyMmprojImageSize);
        kggml_llama_mtmd_chunks * raw = nullptr;
        ASSERT_EQ(kggml_llama_mtmd_tokenize(mt.get(), prompt_with(1).c_str(), &image, 1, 1, 1, &raw), KGGML_STATUS_OK);
        EXPECT_EQ(live_objects(), baseline + 3);
        kggml_llama_mtmd_chunks_free(raw);
        EXPECT_EQ(live_objects(), baseline + 2);
        // A failed tokenize leaves nothing behind.
        const kggml_llama_image bad{px.data(), 3, KGGML_LLAMA_IMAGE_ENCODED, 0, 0};
        EXPECT_EQ(kggml_llama_mtmd_tokenize(mt.get(), prompt_with(1).c_str(), &bad, 1, 1, 1, &raw),
                  KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_EQ(live_objects(), baseline + 2);
        // So does the one-shot eval, on success and on cancellation.
        auto ctx = make_context(model.get(), small_context_params());
        int32_t n_past = 0;
        EXPECT_EQ(kggml_llama_mtmd_eval(mt.get(), ctx.get(), prompt_with(1).c_str(), &image, 1, 0, 0, 1, 1, &n_past),
                  KGGML_STATUS_OK);
        kggml_llama_request_abort(ctx.get());
        EXPECT_EQ(
            kggml_llama_mtmd_eval(mt.get(), ctx.get(), prompt_with(1).c_str(), &image, 1, n_past, 0, 1, 1, &n_past),
            KGGML_STATUS_CANCELLED);
        EXPECT_EQ(live_objects(), baseline + 3); // model, mtmd, context
    }
    EXPECT_EQ(live_objects(), baseline);
}
// #276: a projector weight buffer the backend refuses fails the load with a typed status instead of hitting
// GGML_ASSERT(buffer) in libmtmd's loader, frees everything, and leaves the model able to load the projector again.
TEST(LlamaMtmd, RefusedProjectorWeightBufferFailsTheLoadInsteadOfAborting) {
    const int64_t baseline = live_objects();
    {
        auto model = load_tiny_model();
        ASSERT_TRUE(model);
        kggml_llama_mtmd_params p{};
        ASSERT_EQ(kggml_llama_mtmd_default_params(&p), KGGML_STATUS_OK);
        p.n_threads = 2;
        kggml_llama_mtmd * mt = reinterpret_cast<kggml_llama_mtmd *>(0x1);
        kggml_llama_mtmd_test_fail_projector_allocs(1);
        EXPECT_EQ(kggml_llama_mtmd_init(model.get(), tiny_mmproj_path().c_str(), &p, &mt), KGGML_STATUS_OUT_OF_MEMORY);
        kggml_llama_mtmd_test_fail_projector_allocs(0);
        EXPECT_EQ(mt, nullptr);
        const std::string message = kggml_llama_mtmd_last_error();
        EXPECT_NE(message.find("could not allocate the CPU projector weight buffer"), std::string::npos) << message;
        EXPECT_NE(message.find("out of memory"), std::string::npos) << message;
        EXPECT_EQ(live_objects(), baseline + 1); // the model only

        // The failure is not sticky: the next load succeeds and works.
        auto loaded = load_tiny_mmproj(model.get());
        ASSERT_TRUE(loaded);
        int32_t vision = -1;
        ASSERT_EQ(kggml_llama_mtmd_get_caps(loaded.get(), &vision, nullptr, nullptr), KGGML_STATUS_OK);
        EXPECT_EQ(vision, 1);
    }
    EXPECT_EQ(live_objects(), baseline);
}
#endif
