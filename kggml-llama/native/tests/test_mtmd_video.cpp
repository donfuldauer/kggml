// Video input of the multimodal add-on (KGGML_LLAMA_MEDIA_VIDEO_RGB, #420): the caller's RGB frames through libmtmd's
// video helper on tiny synthetic projectors - one that merges frame pairs (Qwen3-VL) and one that does not ("mlp").
#include "fixtures.hpp"
#include "kggml_llama_mtmd.h"
#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_mtmd_testing.h"
#endif

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace kggml::test;

namespace {

struct MtmdDeleter {
    void operator()(kggml_llama_mtmd * m) const noexcept { kggml_llama_mtmd_free(m); }
};
struct ChunksDeleter {
    void operator()(kggml_llama_mtmd_chunks * c) const noexcept { kggml_llama_mtmd_chunks_free(c); }
};
using MtmdPtr = std::unique_ptr<kggml_llama_mtmd, MtmdDeleter>;
using ChunksPtr = std::unique_ptr<kggml_llama_mtmd_chunks, ChunksDeleter>;

constexpr uint32_t kSide = 56;          // 2x2 merged tokens of 28 pixels, large enough not to be scaled up
constexpr int32_t kTokensPerFrame = 4;  // of kSide, for both projectors
constexpr int32_t kModelFrameCap = 768; // Qwen3-VL's sampling, and KGGML_LLAMA_MAX_VIDEO_FRAMES

/// The frames of one video and the C descriptors pointing at them.
class Video {
public:
    Video(int32_t n_frames, float fps, uint32_t width = kSide, uint32_t height = kSide)
        : width_(width), height_(height), fps_(fps) {
        for (int32_t i = 0; i < n_frames; ++i) {
            std::vector<uint8_t> px(static_cast<size_t>(width) * height * 3);
            for (size_t k = 0; k < px.size(); ++k) {
                px[k] = static_cast<uint8_t>((k * 37u + static_cast<size_t>(i) * 101u + (k / 3) * 7u) & 0xFFu);
            }
            frames_.push_back(std::move(px));
        }
    }

    std::vector<uint8_t> & frame(size_t i) { return frames_[i]; }

    /// Valid until the next call or change of this object.
    kggml_llama_media media() {
        pointers_.clear();
        for (const auto & f : frames_) pointers_.push_back(f.data());
        desc = kggml_llama_video{pointers_.data(), static_cast<size_t>(width_) * height_ * 3,
                                 static_cast<int32_t>(frames_.size()), fps_};
        return {&desc, sizeof desc, KGGML_LLAMA_MEDIA_VIDEO_RGB, width_, height_, 0, 0};
    }

    kggml_llama_video desc{};

private:
    uint32_t width_;
    uint32_t height_;
    float fps_;
    std::vector<std::vector<uint8_t>> frames_;
    std::vector<const uint8_t *> pointers_;
};

const std::string & prompt() {
    static const std::string text = std::string("ab ") + kggml_llama_mtmd_default_marker() + " z";
    return text;
}

class LlamaVideo : public ::testing::Test {
protected:
    void SetUp() override {
        model = load_tiny_model();
        ASSERT_TRUE(model);
        merging = load(tiny_qwen3vl_mmproj_path());
        plain = load(tiny_mmproj_path());
        ASSERT_TRUE(merging && plain);
    }

    MtmdPtr load(const std::string & path) const {
        kggml_llama_mtmd_params p{};
        EXPECT_EQ(kggml_llama_mtmd_default_params(&p), KGGML_STATUS_OK);
        p.n_threads = 2;
        kggml_llama_mtmd * mt = nullptr;
        EXPECT_EQ(kggml_llama_mtmd_init(model.get(), path.c_str(), &p, &mt), KGGML_STATUS_OK)
            << kggml_llama_mtmd_last_error();
        return MtmdPtr(mt);
    }

    static kggml_status tokenize(kggml_llama_mtmd * mt, const kggml_llama_media & item, ChunksPtr & out) {
        kggml_llama_mtmd_chunks * raw = nullptr;
        const kggml_status s = kggml_llama_mtmd_tokenize_media(mt, prompt().c_str(), &item, 1, 1, 1, &raw);
        out.reset(raw);
        return s;
    }

    static void expect_rejected(kggml_llama_mtmd * mt, const kggml_llama_media & item, const std::string & expect) {
        ChunksPtr chunks;
        EXPECT_EQ(tokenize(mt, item, chunks), KGGML_STATUS_INVALID_ARGUMENT) << expect;
        EXPECT_EQ(chunks, nullptr);
        const std::string message = kggml_llama_mtmd_last_error();
        EXPECT_NE(message.find("media 0: "), std::string::npos) << message;
        EXPECT_NE(message.find(expect), std::string::npos) << "expected '" << expect << "', got: " << message;
    }

    /// The final logits after evaluating prompt() with `item` (empty on failure).
    std::vector<float> logits(kggml_llama_mtmd * mt, const kggml_llama_media & item) const {
        ChunksPtr chunks;
        EXPECT_EQ(tokenize(mt, item, chunks), KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
        auto ctx = make_context(model.get(), small_context_params());
        if (!chunks || !ctx) return {};
        int32_t n_past = 0;
        const kggml_status s = kggml_llama_mtmd_eval_chunks(mt, ctx.get(), chunks.get(), 0, 0, 1, &n_past);
        EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
        return s == KGGML_STATUS_OK ? last_logits(ctx.get()) : std::vector<float>{};
    }

#if defined(KGGML_LLAMA_TEST_HOOKS)
    /// Token counts of the media chunks `item` becomes, in order.
    static std::vector<int32_t> media_chunks(kggml_llama_mtmd * mt, const kggml_llama_media & item) {
        ChunksPtr chunks;
        EXPECT_EQ(tokenize(mt, item, chunks), KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
        if (!chunks) return {};
        int32_t n = 0;
        EXPECT_EQ(kggml_llama_mtmd_test_chunks(chunks.get(), nullptr, nullptr, 0, &n), KGGML_STATUS_OK);
        std::vector<int32_t> types(static_cast<size_t>(n));
        std::vector<int32_t> tokens(static_cast<size_t>(n));
        EXPECT_EQ(kggml_llama_mtmd_test_chunks(chunks.get(), types.data(), tokens.data(), n, &n), KGGML_STATUS_OK);
        std::vector<int32_t> out;
        for (size_t i = 0; i < types.size(); ++i) {
            if (types[i] != 0) out.push_back(tokens[i]);
        }
        return out;
    }
#endif

    ModelPtr model;
    MtmdPtr merging; // Qwen3-VL
    MtmdPtr plain;   // LLaVA
};

} // namespace

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST_F(LlamaVideo, TwoFramesBecomeOneChunkWithMergedTokens) {
    Video video(2, 2.0f);
    EXPECT_EQ(media_chunks(merging.get(), video.media()), std::vector<int32_t>{kTokensPerFrame});
}

TEST_F(LlamaVideo, EveryFramePairIsOneChunk) {
    Video eight(8, 2.0f);
    EXPECT_EQ(media_chunks(merging.get(), eight.media()), std::vector<int32_t>(4, kTokensPerFrame));
    Video five(5, 2.0f); // the last frame has no partner
    EXPECT_EQ(media_chunks(merging.get(), five.media()), std::vector<int32_t>(3, kTokensPerFrame));
    Video one(1, 2.0f);
    EXPECT_EQ(media_chunks(merging.get(), one.media()).size(), 1u);
}

TEST_F(LlamaVideo, DenserFramesAreSampledAtTheModelsRate) {
    Video video(32, 8.0f); // 4 s: 8 frames at 2 fps, 4 pairs
    EXPECT_EQ(media_chunks(merging.get(), video.media()).size(), 4u);
}

TEST_F(LlamaVideo, AProjectorWithoutMergingGetsEveryFrame) {
    Video video(5, 30.0f, kTinyMmprojImageSize, kTinyMmprojImageSize);
    EXPECT_EQ(media_chunks(plain.get(), video.media()), std::vector<int32_t>(5, kTinyMmprojImageTokens));
}

TEST_F(LlamaVideo, TokenizingAndEvaluatingLeaksNothing) {
    const int64_t live = kggml_llama_mtmd_test_live_objects();
    Video video(4, 2.0f);
    EXPECT_FALSE(logits(merging.get(), video.media()).empty());
    EXPECT_EQ(kggml_llama_mtmd_test_live_objects(), live);
}
#endif

TEST_F(LlamaVideo, AVideoIsOneMediaItem) {
    Video video(6, 2.0f);
    ChunksPtr chunks;
    ASSERT_EQ(tokenize(merging.get(), video.media(), chunks), KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
    int32_t n_media = 0;
    int32_t n_tokens = 0;
    ASSERT_EQ(kggml_llama_mtmd_chunks_info(chunks.get(), &n_tokens, nullptr, &n_media), KGGML_STATUS_OK);
    EXPECT_EQ(n_media, 1);
    EXPECT_GT(n_tokens, 3 * kTokensPerFrame) << "the pairs plus their timestamps and the prompt";
}

TEST_F(LlamaVideo, EveryFrameReachesTheLogits) {
    for (kggml_llama_mtmd * mt : {merging.get(), plain.get()}) {
        Video video(4, 2.0f);
        const auto reference = logits(mt, video.media());
        ASSERT_EQ(reference.size(), static_cast<size_t>(kTinyVocab));
        EXPECT_EQ(logits(mt, video.media()), reference) << "deterministic";
        for (size_t i = 0; i < 4; ++i) {
            Video changed(4, 2.0f);
            for (auto & v : changed.frame(i)) v = static_cast<uint8_t>(255 - v);
            EXPECT_NE(logits(mt, changed.media()), reference) << "frame " << i;
        }
    }
}

TEST_F(LlamaVideo, SkippedFramesDoNotReachTheLogits) {
    Video video(16, 8.0f); // 2 s: 4 of 16 frames are sampled, 0, 5, 10 and 15
    const auto reference = logits(merging.get(), video.media());
    ASSERT_FALSE(reference.empty());
    Video changed(16, 8.0f);
    for (auto & v : changed.frame(7)) v = 0;
    EXPECT_EQ(logits(merging.get(), changed.media()), reference);
    for (auto & v : changed.frame(10)) v = 0;
    EXPECT_NE(logits(merging.get(), changed.media()), reference);
}

TEST_F(LlamaVideo, FramesAreScaledToTheModelsSize) {
    // Not multiples of 28, and below the model's minimum: scaled down in one axis and up in the other.
    for (const auto & [w, h] : {std::pair<uint32_t, uint32_t>{101, 75}, {16, 200}, {7, 5}}) {
        Video gray(2, 2.0f, w, h);
        Video striped(2, 2.0f, w, h);
        for (size_t i = 0; i < 2; ++i) {
            for (auto & v : gray.frame(i)) v = 128;
        }
        const auto a = logits(merging.get(), gray.media());
        const auto b = logits(merging.get(), striped.media());
        ASSERT_FALSE(a.empty()) << w << "x" << h;
        EXPECT_NE(a, b) << w << "x" << h;
    }
    // Scaling keeps a flat color exactly: two flat videos whose frames both end at 56x56 give the same logits.
    Video native(2, 2.0f, 56, 56);
    Video scaled(2, 2.0f, 60, 60);
    for (size_t i = 0; i < 2; ++i) {
        for (auto & v : native.frame(i)) v = 200;
        for (auto & v : scaled.frame(i)) v = 200;
    }
    EXPECT_EQ(logits(merging.get(), native.media()), logits(merging.get(), scaled.media()));
}

TEST_F(LlamaVideo, TooManyFramesNameTheCap) {
    for (kggml_llama_mtmd * mt : {merging.get(), plain.get()}) {
        Video video(kModelFrameCap + 1, 30.0f, 2, 2);
        expect_rejected(mt, video.media(), "has 769 frames; this model takes at most 768");
    }
}

TEST_F(LlamaVideo, MalformedVideosAreRejected) {
    Video video(2, 2.0f);
    kggml_llama_media m = video.media();
    m.size = sizeof(kggml_llama_video) - 1;
    expect_rejected(merging.get(), m, "sizeof(kggml_llama_video)");
    m = video.media();
    m.data = nullptr;
    expect_rejected(merging.get(), m, "data is NULL or empty");
    m = video.media();
    m.width = 0;
    expect_rejected(merging.get(), m, "width and height must be > 0");
    m = video.media();
    m.height = KGGML_LLAMA_MAX_IMAGE_SIDE + 1;
    expect_rejected(merging.get(), m, "at most 16384 per side");
    m = video.media();
    m.height -= 1;
    expect_rejected(merging.get(), m, "RGB frame size 9408 != width * height * 3 = 9240");
    m = video.media();
    video.desc.n_frames = 0;
    expect_rejected(merging.get(), m, "no frames");
    m = video.media();
    video.desc.frames = nullptr;
    expect_rejected(merging.get(), m, "no frames");
    m = video.media();
    const uint8_t * with_null[2] = {video.frame(0).data(), nullptr};
    video.desc.frames = with_null;
    expect_rejected(merging.get(), m, "frame 1 is NULL");
    for (const float fps : {0.0f, -1.0f, 1001.0f, std::numeric_limits<float>::infinity(), std::nanf("")}) {
        m = video.media();
        video.desc.fps = fps;
        expect_rejected(merging.get(), m, "fps ");
    }
}

TEST_F(LlamaVideo, AnAudioOnlyProjectorRejectsVideo) {
    auto audio = load(tiny_audio_mmproj_path());
    ASSERT_TRUE(audio);
    Video video(2, 2.0f);
    expect_rejected(audio.get(), video.media(), "no vision encoder; it takes no images or videos");
}
