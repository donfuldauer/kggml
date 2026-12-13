// Audio input of the multimodal add-on (kggml_llama_mtmd_tokenize_media(), #297): capabilities, every media kind and
// its errors, PCM conversion (S16 scaling, channel average, resampling), mixed image / audio prompts, cancellation
// between 30 s windows and generation after an audio prompt, on the tiny model with the tiny Qwen2-Audio projector
// (tiny_model.hpp). Clips are synthesized sine sweeps; WAV files are built in memory, never written to disk.
#include "audio_clips.hpp"
#include "fixtures.hpp"
#include "kggml_llama_mtmd.h"
#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_mtmd_testing.h"
#    include "kggml_llama_testing.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <set>
#include <string>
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

constexpr int32_t kTextTypeChunk = 0; // MTMD_INPUT_CHUNK_TYPE_TEXT
constexpr int32_t kImageChunk = 1;    // MTMD_INPUT_CHUNK_TYPE_IMAGE
constexpr int32_t kAudioChunk = 2;    // MTMD_INPUT_CHUNK_TYPE_AUDIO

MtmdPtr load_projector(kggml_llama_model * model, const std::string & path) {
    kggml_llama_mtmd_params p{};
    kggml_llama_mtmd_default_params(&p);
    p.n_threads = 2;
    kggml_llama_mtmd * mt = nullptr;
    const kggml_status s = kggml_llama_mtmd_init(model, path.c_str(), &p, &mt);
    EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
    return MtmdPtr(mt);
}

/// A context large enough for `windows` 30 s audio windows plus some text.
ContextPtr audio_context(kggml_llama_model * model, int32_t windows) {
    auto p = small_context_params();
    p.n_ctx = static_cast<uint32_t>(windows * kTinyAudioChunkTokens + 256);
    p.n_batch = 256;
    return make_context(model, p);
}

kggml_llama_media pcm_f32(const std::vector<float> & samples, int32_t rate, int32_t channels = 1) {
    return kggml_llama_media{samples.data(), samples.size() * sizeof(float), KGGML_LLAMA_MEDIA_AUDIO_PCM_F32, 0, 0,
                             rate, channels};
}

kggml_llama_media pcm_s16(const std::vector<int16_t> & samples, int32_t rate, int32_t channels = 1) {
    return kggml_llama_media{samples.data(), samples.size() * sizeof(int16_t), KGGML_LLAMA_MEDIA_AUDIO_PCM_S16, 0, 0,
                             rate, channels};
}

kggml_llama_media encoded_audio(const std::vector<uint8_t> & bytes) {
    return kggml_llama_media{bytes.data(), bytes.size(), KGGML_LLAMA_MEDIA_AUDIO_ENCODED, 0, 0, 0, 0};
}

kggml_llama_media encoded_image(const std::vector<uint8_t> & bytes) {
    return kggml_llama_media{bytes.data(), bytes.size(), KGGML_LLAMA_MEDIA_IMAGE_ENCODED, 0, 0, 0, 0};
}

kggml_llama_media rgb(const std::vector<uint8_t> & px, uint32_t w, uint32_t h) {
    return kggml_llama_media{px.data(), px.size(), KGGML_LLAMA_MEDIA_IMAGE_RGB, w, h, 0, 0};
}

std::vector<uint8_t> rgb_pattern(uint32_t w, uint32_t h, uint32_t seed) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>((i * 37u + seed * 101u + (i / 3) * 7u) & 0xFF);
    return px;
}

/// A minimal uncompressed 24-bit BMP of a 2x2 image (an image that is not audio).
std::vector<uint8_t> tiny_bmp() {
    std::vector<uint8_t> out(54 + 16, 0);
    auto put32 = [&](size_t at, uint32_t v) {
        for (int i = 0; i < 4; ++i) out[at + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
    };
    out[0] = 'B';
    out[1] = 'M';
    put32(2, static_cast<uint32_t>(out.size()));
    put32(10, 54);
    put32(14, 40);
    put32(18, 2);
    put32(22, 2);
    out[26] = 1;
    out[28] = 24;
    put32(34, 16);
    for (size_t i = 54; i < out.size(); ++i) out[i] = static_cast<uint8_t>(i * 13);
    return out;
}

std::string marker() {
    return kggml_llama_mtmd_default_marker();
}

std::string prompt_with(int n_media) {
    std::string p = "ab";
    for (int i = 0; i < n_media; ++i) p += " " + marker() + " z";
    return p;
}

/// Tokenizes `prompt` + `media`; returns the status and (on success) the chunks.
kggml_status tokenize(kggml_llama_mtmd * mt, const std::string & prompt, const std::vector<kggml_llama_media> & media,
                      ChunksPtr & out) {
    kggml_llama_mtmd_chunks * raw = reinterpret_cast<kggml_llama_mtmd_chunks *>(0x1);
    const kggml_status s = kggml_llama_mtmd_tokenize_media(mt, prompt.c_str(), media.data(),
                                                           static_cast<int32_t>(media.size()), 1, 1, &raw);
    if (s != KGGML_STATUS_OK) {
        EXPECT_EQ(raw, nullptr);
    }
    out.reset(s == KGGML_STATUS_OK ? raw : nullptr);
    return s;
}

int32_t n_tokens_of(const kggml_llama_mtmd_chunks * chunks) {
    int32_t n = -1;
    EXPECT_EQ(kggml_llama_mtmd_chunks_info(chunks, &n, nullptr, nullptr), KGGML_STATUS_OK);
    return n;
}

/// Tokenizes "ab <marker> z" with one item and returns the token count (-1 on failure).
int32_t tokens_for(kggml_llama_mtmd * mt, const kggml_llama_media & item) {
    ChunksPtr chunks;
    const kggml_status s = tokenize(mt, prompt_with(1), {item}, chunks);
    EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
    return s == KGGML_STATUS_OK ? n_tokens_of(chunks.get()) : -1;
}

void expect_rejected(kggml_llama_mtmd * mt, const kggml_llama_media & item, const std::string & expect,
                     const std::string & prompt = prompt_with(1)) {
    ChunksPtr chunks;
    EXPECT_EQ(tokenize(mt, prompt, {item}, chunks), KGGML_STATUS_INVALID_ARGUMENT) << expect;
    EXPECT_EQ(chunks, nullptr);
    const std::string message = kggml_llama_mtmd_last_error();
    EXPECT_NE(message.find(expect), std::string::npos) << "expected '" << expect << "', got: " << message;
}

/// Entries directly in the temp directories (no audio prompt may create any; see test_mtmd.cpp).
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

struct Fixture {
    ModelPtr model = load_tiny_model();
    MtmdPtr audio = model ? load_projector(model.get(), tiny_audio_mmproj_path()) : nullptr;
    [[nodiscard]] bool ok() const { return model && audio; }
};

} // namespace

TEST(LlamaMtmdAudio, TheTinyAudioProjectorHasItsDocumentedSize) {
    // The byte-for-byte Kotlin port (TinyAudioMmproj) asserts the SHA-256 documented in tiny_model.hpp.
    EXPECT_EQ(static_cast<int64_t>(std::filesystem::file_size(tiny_audio_mmproj_path())), kTinyAudioMmprojBytes);
}

TEST(LlamaMtmdAudio, CapabilitiesOfTheAudioVisionAndOmniProjectors) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    struct Case {
        const std::string & path;
        int32_t vision;
        int32_t audio;
        int32_t rate;
    };
    const Case cases[] = {
        {tiny_audio_mmproj_path(), 0, 1, kTinyAudioSampleRate},
        {tiny_mmproj_path(), 1, 0, -1},
        {tiny_omni_mmproj_path(), 1, 1, kTinyAudioSampleRate},
    };
    for (const auto & c : cases) {
        auto mt = load_projector(model.get(), c.path);
        ASSERT_TRUE(mt) << c.path;
        int32_t vision = -2, audio = -2, rate = -2;
        ASSERT_EQ(kggml_llama_mtmd_get_caps(mt.get(), &vision, &audio, &rate), KGGML_STATUS_OK);
        EXPECT_EQ(vision, c.vision) << c.path;
        EXPECT_EQ(audio, c.audio) << c.path;
        EXPECT_EQ(rate, c.rate) << c.path;
    }
}

TEST(LlamaMtmdAudio, EveryStartedThirtySecondWindowCostsOneEncoderChunk) {
    Fixture f;
    ASSERT_TRUE(f.ok());
    const auto one = sweep(1.0, kTinyAudioSampleRate);
    const auto thirty_one = sweep(31.0, kTinyAudioSampleRate);
    const int32_t short_clip = tokens_for(f.audio.get(), pcm_f32(one, kTinyAudioSampleRate));
    const int32_t two_windows = tokens_for(f.audio.get(), pcm_f32(thirty_one, kTinyAudioSampleRate));
    EXPECT_GT(short_clip, kTinyAudioChunkTokens);
    EXPECT_EQ(two_windows - short_clip, kTinyAudioChunkTokens) << "a 1 s clip already costs a full 30 s window";

#if defined(KGGML_LLAMA_TEST_HOOKS)
    ChunksPtr chunks;
    ASSERT_EQ(tokenize(f.audio.get(), prompt_with(1), {pcm_f32(thirty_one, kTinyAudioSampleRate)}, chunks),
              KGGML_STATUS_OK);
    int32_t types[16] = {}, tokens[16] = {}, n = 0;
    ASSERT_EQ(kggml_llama_mtmd_test_chunks(chunks.get(), types, tokens, 16, &n), KGGML_STATUS_OK);
    std::vector<int32_t> audio_tokens;
    for (int32_t i = 0; i < n; ++i) {
        if (types[i] == kAudioChunk) audio_tokens.push_back(tokens[i]);
    }
    EXPECT_EQ(audio_tokens, (std::vector<int32_t>{kTinyAudioChunkTokens, kTinyAudioChunkTokens}));
#endif
}

TEST(LlamaMtmdAudio, EveryKindOfTheSameClipGivesTheSameTokenCount) {
    Fixture f;
    ASSERT_TRUE(f.ok());
    const auto before = temp_files();
    const double seconds = 2.0;
    const auto f32_16k = sweep(seconds, kTinyAudioSampleRate);
    const auto s16_16k = to_s16(f32_16k);
    const auto f32_48k_stereo = duplicate_channels(sweep(seconds, 48000), 2);
    const auto s16_44k_stereo = duplicate_channels(to_s16(sweep(seconds, 44100)), 2);
    const auto wav_16k = wav_s16(s16_16k, kTinyAudioSampleRate, 1);
    const auto wav_48k_stereo = wav_s16(duplicate_channels(to_s16(sweep(seconds, 48000)), 2), 48000, 2);

    const int32_t reference = tokens_for(f.audio.get(), pcm_f32(f32_16k, kTinyAudioSampleRate));
    ASSERT_GT(reference, kTinyAudioChunkTokens);
    EXPECT_EQ(tokens_for(f.audio.get(), pcm_s16(s16_16k, kTinyAudioSampleRate)), reference);
    EXPECT_EQ(tokens_for(f.audio.get(), pcm_f32(f32_48k_stereo, 48000, 2)), reference);
    EXPECT_EQ(tokens_for(f.audio.get(), pcm_s16(s16_44k_stereo, 44100, 2)), reference);
    EXPECT_EQ(tokens_for(f.audio.get(), encoded_audio(wav_16k)), reference);
    EXPECT_EQ(tokens_for(f.audio.get(), encoded_audio(wav_48k_stereo)), reference);
    EXPECT_EQ(tokens_for(f.audio.get(), encoded_audio(flac_mono_s16(s16_16k, kTinyAudioSampleRate))), reference);
    EXPECT_TRUE(temp_files() == before) << "clips are converted and decoded in memory, no temporary files";
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
namespace {

/// The samples tokenizing `item` hands to libmtmd (one conversion: the test hooks count conversions).
std::vector<float> converted(kggml_llama_mtmd * mt, const kggml_llama_media & item) {
    std::vector<float> out(item.size * 16 + 1024); // >= any conversion of these test clips (at most 16x upsampling)
    size_t n = 0;
    EXPECT_EQ(kggml_llama_mtmd_test_audio_samples(mt, &item, out.data(), out.size(), &n), KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    EXPECT_LE(n, out.size());
    out.resize(std::min(n, out.size()));
    return out;
}

/// RMS difference of `a` and `b` at the best lag in [-16, 16] samples (the resampler's filter delays its output by a
/// few samples), over the overlap without 64 samples at either end.
double aligned_rms_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double best = std::numeric_limits<double>::max();
    for (int lag = -16; lag <= 16; ++lag) {
        double sum = 0.0;
        size_t n = 0;
        for (size_t i = 64; i + 64 < a.size(); ++i) {
            const auto j = static_cast<int64_t>(i) + lag;
            if (j < 0 || static_cast<size_t>(j) >= b.size()) continue;
            const double d = static_cast<double>(a[i]) - b[static_cast<size_t>(j)];
            sum += d * d;
            ++n;
        }
        if (n > 0) best = std::min(best, std::sqrt(sum / static_cast<double>(n)));
    }
    return best;
}

} // namespace

TEST(LlamaMtmdAudio, PcmConversionScalesAveragesAndResamples) {
    Fixture f;
    ASSERT_TRUE(f.ok());

    // S16 -> F32 divides by 32768.
    const std::vector<int16_t> s16{16384, -32768, 32767, 0, -1, 1};
    const auto scaled = converted(f.audio.get(), pcm_s16(s16, kTinyAudioSampleRate));
    ASSERT_EQ(scaled.size(), s16.size());
    for (size_t i = 0; i < s16.size(); ++i) EXPECT_EQ(scaled[i], static_cast<float>(s16[i]) / 32768.0f) << i;

    // Channels are averaged.
    const std::vector<float> stereo{0.2f, 0.6f, -1.0f, 1.0f, 0.5f, 0.5f, -0.25f, -0.75f};
    const auto averaged = converted(f.audio.get(), pcm_f32(stereo, kTinyAudioSampleRate, 2));
    ASSERT_EQ(averaged.size(), 4u);
    const float expected[] = {0.4f, 0.0f, 0.5f, -0.5f};
    for (size_t i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(averaged[i], expected[i]) << i;
    const std::vector<int16_t> quad{100, 200, 300, 400, -4, -4, -4, -4};
    const auto quad_avg = converted(f.audio.get(), pcm_s16(quad, kTinyAudioSampleRate, 4));
    ASSERT_EQ(quad_avg.size(), 2u);
    EXPECT_FLOAT_EQ(quad_avg[0], 250.0f / 32768.0f);
    EXPECT_FLOAT_EQ(quad_avg[1], -4.0f / 32768.0f);

    // 48 kHz -> 16 kHz: a third of the samples, within 1 %.
    const auto in_48k = sweep(2.0, 48000);
    const auto resampled = converted(f.audio.get(), pcm_f32(in_48k, 48000));
    const double want = static_cast<double>(in_48k.size()) / 3.0;
    EXPECT_NEAR(static_cast<double>(resampled.size()), want, want * 0.01);
    // 8 kHz -> 16 kHz doubles it.
    const auto in_8k = sweep(1.0, 8000);
    const auto upsampled = converted(f.audio.get(), pcm_f32(in_8k, 8000));
    EXPECT_NEAR(static_cast<double>(upsampled.size()), 16000.0, 160.0);
}

TEST(LlamaMtmdAudio, MonoFloatAtTheModelRateIsCopiedOnceStraightFromTheCaller) {
    Fixture f;
    ASSERT_TRUE(f.ok());
    const auto clip = sweep(0.5, kTinyAudioSampleRate);
    const int64_t direct = kggml_llama_mtmd_test_audio_direct();
    const int64_t conv = kggml_llama_mtmd_test_audio_converted();
    const auto out = converted(f.audio.get(), pcm_f32(clip, kTinyAudioSampleRate));
    EXPECT_EQ(out, clip) << "the bitmap holds the caller's samples unchanged";
    EXPECT_EQ(kggml_llama_mtmd_test_audio_direct(), direct + 1);
    EXPECT_EQ(kggml_llama_mtmd_test_audio_converted(), conv) << "no intermediate buffer";

    // S16, another rate or more channels go through one conversion buffer.
    const auto s16 = to_s16(clip);
    (void)converted(f.audio.get(), pcm_s16(s16, kTinyAudioSampleRate));
    const auto stereo = duplicate_channels(clip, 2);
    (void)converted(f.audio.get(), pcm_f32(stereo, kTinyAudioSampleRate, 2));
    EXPECT_EQ(kggml_llama_mtmd_test_audio_direct(), direct + 1);
    EXPECT_EQ(kggml_llama_mtmd_test_audio_converted(), conv + 2);
}

TEST(LlamaMtmdAudio, EveryEncodingOfTheSameClipConvertsToTheSameSamples) {
    Fixture f;
    ASSERT_TRUE(f.ok());
    const double seconds = 1.0;
    const auto reference = converted(f.audio.get(), pcm_f32(sweep(seconds, kTinyAudioSampleRate), 16000));
    ASSERT_EQ(reference.size(), static_cast<size_t>(kTinyAudioSampleRate));

    const auto s16 = to_s16(sweep(seconds, kTinyAudioSampleRate));
    const auto from_s16 = converted(f.audio.get(), pcm_s16(s16, kTinyAudioSampleRate));
    ASSERT_EQ(from_s16.size(), reference.size());
    for (size_t i = 0; i < reference.size(); ++i) ASSERT_NEAR(from_s16[i], reference[i], 1.0f / 32768.0f) << i;

    const auto from_48k_stereo =
        converted(f.audio.get(), pcm_f32(duplicate_channels(sweep(seconds, 48000), 2), 48000, 2));
    EXPECT_NEAR(static_cast<double>(from_48k_stereo.size()), reference.size(), reference.size() * 0.01);
    EXPECT_LT(aligned_rms_diff(reference, from_48k_stereo), 0.05);

    const auto wav = wav_s16(s16, kTinyAudioSampleRate, 1);
    const auto from_wav = converted(f.audio.get(), encoded_audio(wav));
    ASSERT_EQ(from_wav.size(), reference.size());
    for (size_t i = 0; i < reference.size(); ++i) ASSERT_NEAR(from_wav[i], reference[i], 1.0f / 32768.0f) << i;

    const auto wav_48k = wav_s16(duplicate_channels(to_s16(sweep(seconds, 48000)), 2), 48000, 2);
    const auto from_wav_48k = converted(f.audio.get(), encoded_audio(wav_48k));
    EXPECT_NEAR(static_cast<double>(from_wav_48k.size()), reference.size(), reference.size() * 0.01);
    EXPECT_LT(aligned_rms_diff(reference, from_wav_48k), 0.05);

    const auto flac = flac_mono_s16(s16, kTinyAudioSampleRate);
    const auto from_flac = converted(f.audio.get(), encoded_audio(flac));
    ASSERT_EQ(from_flac.size(), reference.size());
    for (size_t i = 0; i < reference.size(); ++i) ASSERT_NEAR(from_flac[i], reference[i], 1.0f / 32768.0f) << i;
}

TEST(LlamaMtmdAudio, AudioOnAProjectorWithoutUsableAudioIsRejectedBeforeLibmtmd) {
    // Stands in for a realtime-only (Voxtral Realtime) or speech-generation projector: libmtmd would GGML_ASSERT
    // (abort) on their audio, so it must never see it.
    Fixture f;
    ASSERT_TRUE(f.ok());
    kggml_llama_mtmd_test_set_audio_ok(f.audio.get(), 0);
    int32_t audio = -1, rate = 0;
    ASSERT_EQ(kggml_llama_mtmd_get_caps(f.audio.get(), nullptr, &audio, &rate), KGGML_STATUS_OK);
    EXPECT_EQ(audio, 0);
    EXPECT_EQ(rate, kTinyAudioSampleRate) << "the raw rate is still reported";
    const auto clip = sweep(1.0, kTinyAudioSampleRate);
    const auto wav = wav_s16(to_s16(clip), kTinyAudioSampleRate, 1);
    const int64_t calls = kggml_llama_mtmd_test_tokenize_calls();
    expect_rejected(f.audio.get(), pcm_f32(clip, kTinyAudioSampleRate), "media 0: the projector takes no audio");
    expect_rejected(f.audio.get(), encoded_audio(wav), "takes no audio");
    EXPECT_EQ(kggml_llama_mtmd_test_tokenize_calls(), calls) << "rejected before mtmd_tokenize()";
    kggml_llama_mtmd_test_set_audio_ok(f.audio.get(), 1);
    EXPECT_GT(tokens_for(f.audio.get(), pcm_f32(clip, kTinyAudioSampleRate)), 0);
    EXPECT_EQ(kggml_llama_mtmd_test_tokenize_calls(), calls + 1);
}

TEST(LlamaMtmdAudio, MixedPromptsKeepMarkerOrder) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto omni = load_projector(model.get(), tiny_omni_mmproj_path());
    ASSERT_TRUE(omni);
    const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    const auto clip = sweep(1.0, kTinyAudioSampleRate);
    const auto long_clip = sweep(31.0, kTinyAudioSampleRate);
    const auto image = rgb(px, kTinyMmprojImageSize, kTinyMmprojImageSize);
    struct Case {
        std::vector<kggml_llama_media> media;
        std::vector<int32_t> want; // non-text chunk types, in order
    };
    const Case cases[] = {
        {{image, pcm_f32(clip, kTinyAudioSampleRate), image}, {kImageChunk, kAudioChunk, kImageChunk}},
        {{pcm_f32(clip, kTinyAudioSampleRate), image, pcm_f32(long_clip, kTinyAudioSampleRate)},
         {kAudioChunk, kImageChunk, kAudioChunk, kAudioChunk}},
    };
    for (const auto & c : cases) {
        ChunksPtr chunks;
        ASSERT_EQ(tokenize(omni.get(), prompt_with(3), c.media, chunks), KGGML_STATUS_OK)
            << kggml_llama_mtmd_last_error();
        int32_t types[32] = {}, tokens[32] = {}, n = 0;
        ASSERT_EQ(kggml_llama_mtmd_test_chunks(chunks.get(), types, tokens, 32, &n), KGGML_STATUS_OK);
        ASSERT_LE(n, 32);
        std::vector<int32_t> media_types;
        int32_t total = 0;
        for (int32_t i = 0; i < n; ++i) {
            total += tokens[i];
            if (types[i] != kTextTypeChunk) media_types.push_back(types[i]);
            if (types[i] == kImageChunk) {
                EXPECT_EQ(tokens[i], kTinyMmprojImageTokens);
            }
            if (types[i] == kAudioChunk) {
                EXPECT_EQ(tokens[i], kTinyAudioChunkTokens);
            }
        }
        EXPECT_EQ(media_types, c.want);
        int32_t n_tokens = 0, n_pos = 0, n_media = 0;
        ASSERT_EQ(kggml_llama_mtmd_chunks_info(chunks.get(), &n_tokens, &n_pos, &n_media), KGGML_STATUS_OK);
        EXPECT_EQ(n_media, 3) << "chunks_info counts media items, images and clips alike";
        EXPECT_EQ(n_tokens, total);
        EXPECT_EQ(n_pos, n_tokens);
    }
}

TEST(LlamaMtmdAudio, CancellationStopsAtAWindowBoundary) {
    Fixture f;
    ASSERT_TRUE(f.ok());
    const auto clip = sweep(61.0, kTinyAudioSampleRate); // 3 windows
    ChunksPtr chunks;
    ASSERT_EQ(tokenize(f.audio.get(), prompt_with(1), {pcm_f32(clip, kTinyAudioSampleRate)}, chunks),
              KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    int32_t types[16] = {}, tokens[16] = {}, n = 0;
    ASSERT_EQ(kggml_llama_mtmd_test_chunks(chunks.get(), types, tokens, 16, &n), KGGML_STATUS_OK);
    int32_t first_audio = -1, audio_chunks = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (types[i] == kAudioChunk && first_audio < 0) first_audio = i;
        if (types[i] == kAudioChunk) ++audio_chunks;
    }
    ASSERT_EQ(audio_chunks, 3);
    // The position after the first audio window: everything before it plus its tokens.
    int32_t boundary = 0;
    for (int32_t i = 0; i <= first_audio; ++i) boundary += tokens[i];

    auto ctx = audio_context(f.model.get(), 3);
    ASSERT_TRUE(ctx);
    kggml_llama_mtmd_test_abort_after_chunks(first_audio + 1);
    int32_t n_past = -1;
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(f.audio.get(), ctx.get(), chunks.get(), 0, 0, 1, &n_past),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(n_past, boundary) << "stopped right after the first window, before the second";
    int32_t pos_max = 0;
    ASSERT_EQ(kggml_llama_memory_seq_pos_max(ctx.get(), 0, &pos_max), KGGML_STATUS_OK);
    EXPECT_EQ(pos_max, boundary - 1);

    // A cleared abort lets the same chunks evaluate completely.
    kggml_llama_clear_abort(ctx.get());
    ASSERT_EQ(kggml_llama_memory_clear(ctx.get()), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_mtmd_eval_chunks(f.audio.get(), ctx.get(), chunks.get(), 0, 0, 1, &n_past), KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    EXPECT_EQ(n_past, n_tokens_of(chunks.get()));
}
#endif // KGGML_LLAMA_TEST_HOOKS

TEST(LlamaMtmdAudio, AnAbortBeforeEvaluationCancelsALongClip) {
    Fixture f;
    ASSERT_TRUE(f.ok());
    const auto clip = sweep(61.0, kTinyAudioSampleRate);
    ChunksPtr chunks;
    ASSERT_EQ(tokenize(f.audio.get(), prompt_with(1), {pcm_f32(clip, kTinyAudioSampleRate)}, chunks),
              KGGML_STATUS_OK);
    auto ctx = audio_context(f.model.get(), 3);
    ASSERT_TRUE(ctx);
    kggml_llama_request_abort(ctx.get());
    int32_t n_past = -1;
    EXPECT_EQ(kggml_llama_mtmd_eval_chunks(f.audio.get(), ctx.get(), chunks.get(), 0, 0, 1, &n_past),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(n_past, 0);
}

TEST(LlamaMtmdAudio, GenerationContinuesAfterAnAudioPrompt) {
    Fixture f;
    ASSERT_TRUE(f.ok());
    auto eval = [&](const std::vector<float> & clip, int32_t * out_n_past) {
        auto ctx = audio_context(f.model.get(), 1);
        const kggml_llama_media item = pcm_f32(clip, kTinyAudioSampleRate);
        ChunksPtr chunks;
        EXPECT_EQ(tokenize(f.audio.get(), prompt_with(1), {item}, chunks), KGGML_STATUS_OK);
        int32_t n_past = -1;
        EXPECT_EQ(kggml_llama_mtmd_eval_chunks(f.audio.get(), ctx.get(), chunks.get(), 0, 0, 1, &n_past),
                  KGGML_STATUS_OK)
            << kggml_llama_mtmd_last_error();
        EXPECT_EQ(n_past, n_tokens_of(chunks.get()));
        auto logits = last_logits(ctx.get());
        // Generation continues with ordinary decodes after the audio prompt.
        const kggml_llama_token next = kTinySpaceZ;
        EXPECT_EQ(kggml_llama_decode(ctx.get(), &next, 1, n_past, 0, 1), KGGML_STATUS_OK) << kggml_llama_last_error();
        EXPECT_EQ(last_logits(ctx.get()).size(), static_cast<size_t>(kTinyVocab));
        if (out_n_past != nullptr) *out_n_past = n_past;
        return logits;
    };
    const auto clip = sweep(1.0, kTinyAudioSampleRate);
    int32_t n_past = 0;
    const auto a = eval(clip, &n_past);
    ASSERT_EQ(a.size(), static_cast<size_t>(kTinyVocab));
    EXPECT_GT(n_past, kTinyAudioChunkTokens);
    EXPECT_EQ(eval(clip, nullptr), a) << "deterministic";
    std::vector<float> other(clip.size());
    for (size_t i = 0; i < clip.size(); ++i) other[i] = 0.9f * std::sin(static_cast<float>(i) * 0.37f);
    EXPECT_NE(eval(other, nullptr), a) << "the audio content reaches the logits";
}

TEST(LlamaMtmdAudio, InvalidMediaIsRejectedWithItsIndex) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto audio = load_projector(model.get(), tiny_audio_mmproj_path());
    auto vision = load_projector(model.get(), tiny_mmproj_path());
    auto omni = load_projector(model.get(), tiny_omni_mmproj_path());
    ASSERT_TRUE(audio && vision && omni);
    const auto clip = sweep(0.25, kTinyAudioSampleRate);
    const auto s16 = to_s16(clip);
    const auto wav = wav_s16(s16, kTinyAudioSampleRate, 1);
    const std::vector<uint8_t> random{0x13, 0x37, 0xC0, 0xDE, 0x42, 0x00, 0x99, 0x7F, 0x01, 0x02, 0x03, 0x04,
                                      0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10};
    const auto bmp = tiny_bmp();
    const std::vector<float> one_sample{0.5f};
    const std::vector<int16_t> one_s16{100};
    const std::vector<float> two_at_48k{0.5f, -0.5f};
    const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    // FLAC headers (STREAMINFO) declaring 2 hours in ~8 KB, and 60 s in ~200 bytes: rejected before the decoder allocates their
    // output. (A WAV header cannot do this: miniaudio clamps its length to the bytes present.)
    const auto hours = flac_mono_s16(s16, kTinyAudioSampleRate, uint64_t{2} * 3600 * kTinyAudioSampleRate);
    const auto minute = flac_mono_s16(std::vector<int16_t>(s16.begin(), s16.begin() + 64), kTinyAudioSampleRate,
                                      uint64_t{60} * kTinyAudioSampleRate);

    struct Case {
        kggml_llama_mtmd * mt;
        kggml_llama_media item;
        const char * expect;
    };
    const Case cases[] = {
        {audio.get(), {nullptr, 16, KGGML_LLAMA_MEDIA_AUDIO_PCM_F32, 0, 0, 16000, 1}, "media 0: data is NULL or empty"},
        {audio.get(), {clip.data(), 0, KGGML_LLAMA_MEDIA_AUDIO_PCM_F32, 0, 0, 16000, 1}, "data is NULL or empty"},
        {audio.get(), {wav.data(), 0, KGGML_LLAMA_MEDIA_AUDIO_ENCODED, 0, 0, 0, 0}, "data is NULL or empty"},
        {audio.get(), pcm_f32(clip, 999), "sample_rate 999 is outside 1000..384000"},
        {audio.get(), pcm_f32(clip, 384001), "sample_rate 384001 is outside"},
        {audio.get(), pcm_f32(clip, 16000, 0), "channels 0 is outside 1..8"},
        {audio.get(), pcm_f32(clip, 16000, 9), "channels 9 is outside"},
        {audio.get(), {clip.data(), 6, KGGML_LLAMA_MEDIA_AUDIO_PCM_F32, 0, 0, 16000, 1}, "not a multiple"},
        {audio.get(), {clip.data(), 12, KGGML_LLAMA_MEDIA_AUDIO_PCM_F32, 0, 0, 16000, 2}, "not a multiple"},
        {audio.get(), {s16.data(), 3, KGGML_LLAMA_MEDIA_AUDIO_PCM_S16, 0, 0, 16000, 1}, "not a multiple"},
        {audio.get(), pcm_f32(one_sample, 16000), "1 sample(s) at the projector's rate; at least 2"},
        {audio.get(), pcm_s16(one_s16, 16000), "at least 2 are needed"},
        {audio.get(), pcm_f32(two_at_48k, 48000), "at least 2 are needed"},
        {audio.get(), encoded_audio(random), "not WAV / MP3 / FLAC audio"},
        {audio.get(), encoded_audio(bmp), "not WAV / MP3 / FLAC audio"},
        {audio.get(), encoded_audio(hours), "at most 3600 s are decoded"},
        {audio.get(), encoded_audio(minute), "samples per byte are decoded"},
        {audio.get(), rgb(px, kTinyMmprojImageSize, kTinyMmprojImageSize), "the projector has no vision encoder"},
        {audio.get(), encoded_image(bmp), "no vision encoder"},
        {vision.get(), pcm_f32(clip, 16000), "media 0: the projector takes no audio"},
        {vision.get(), pcm_s16(s16, 44100, 2), "takes no audio"},
        {vision.get(), encoded_audio(wav), "takes no audio"},
        {vision.get(), encoded_image(wav), "audio bytes passed as an image; use LlamaAudio.Encoded"},
        {omni.get(), encoded_image(wav), "audio bytes passed as an image"},
        {audio.get(), {clip.data(), 16, 5, 0, 0, 16000, 1}, "media 0: unknown kind 5"},
        {audio.get(), {clip.data(), 16, -1, 0, 0, 16000, 1}, "unknown kind -1"},
    };
    for (const auto & c : cases) expect_rejected(c.mt, c.item, c.expect);

    // The index names the failing item; a marker / media count mismatch is reported as such.
    const std::vector<kggml_llama_media> two{pcm_f32(clip, 16000), pcm_f32(clip, 7)};
    ChunksPtr chunks;
    EXPECT_EQ(tokenize(audio.get(), prompt_with(2), two, chunks), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("media 1: sample_rate 7"), std::string::npos)
        << kggml_llama_mtmd_last_error();
    expect_rejected(audio.get(), pcm_f32(clip, 16000), "does not match n_media = 1", prompt_with(2));
    expect_rejected(audio.get(), pcm_f32(clip, 16000), "media markers", "no marker");

    // Argument checks of the entry point itself.
    kggml_llama_mtmd_chunks * raw = nullptr;
    EXPECT_EQ(kggml_llama_mtmd_tokenize_media(nullptr, "ab", nullptr, 0, 1, 1, &raw), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tokenize_media(audio.get(), nullptr, nullptr, 0, 1, 1, &raw),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tokenize_media(audio.get(), "ab", nullptr, 1, 1, 1, &raw),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("media is NULL or n_media < 0"), std::string::npos);
    EXPECT_EQ(kggml_llama_mtmd_tokenize_media(audio.get(), "ab", nullptr, -1, 1, 1, &raw),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tokenize_media(audio.get(), "ab", nullptr, 0, 1, 1, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(kggml_llama_mtmd_tokenize_media(audio.get(), "ab", nullptr, 0, 1, 1, &raw), KGGML_STATUS_OK);
    kggml_llama_mtmd_chunks_free(raw);
}

TEST(LlamaMtmdAudio, TheImageEntryPointRejectsAudioAndNonImageFormats) {
    auto model = load_tiny_model();
    ASSERT_TRUE(model);
    auto omni = load_projector(model.get(), tiny_omni_mmproj_path());
    ASSERT_TRUE(omni);
    const auto wav = wav_s16(to_s16(sweep(0.25, kTinyAudioSampleRate)), kTinyAudioSampleRate, 1);
    const std::string prompt = prompt_with(1);
    kggml_llama_mtmd_chunks * chunks = reinterpret_cast<kggml_llama_mtmd_chunks *>(0x1);
    // The undocumented path of #297's predecessor: encoded audio passed as an "image" no longer becomes audio.
    const kggml_llama_image as_image{wav.data(), wav.size(), KGGML_LLAMA_IMAGE_ENCODED, 0, 0};
    EXPECT_EQ(kggml_llama_mtmd_tokenize(omni.get(), prompt.c_str(), &as_image, 1, 1, 1, &chunks),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(chunks, nullptr);
    EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("image 0: audio bytes passed as an image"),
              std::string::npos)
        << kggml_llama_mtmd_last_error();
    // An audio media kind number is not an image format.
    const auto pcm = sweep(0.25, kTinyAudioSampleRate);
    const kggml_llama_image pcm_as_image{reinterpret_cast<const uint8_t *>(pcm.data()), pcm.size() * sizeof(float),
                                         KGGML_LLAMA_MEDIA_AUDIO_PCM_F32, 0, 0};
    EXPECT_EQ(kggml_llama_mtmd_tokenize(omni.get(), prompt.c_str(), &pcm_as_image, 1, 1, 1, &chunks),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_mtmd_last_error()).find("image 0: unknown format 2"), std::string::npos)
        << kggml_llama_mtmd_last_error();
    // Images still work through it on the omni projector.
    const auto px = rgb_pattern(kTinyMmprojImageSize, kTinyMmprojImageSize, 1);
    const kggml_llama_image image{px.data(), px.size(), KGGML_LLAMA_IMAGE_RGB, kTinyMmprojImageSize,
                                  kTinyMmprojImageSize};
    ASSERT_EQ(kggml_llama_mtmd_tokenize(omni.get(), prompt.c_str(), &image, 1, 1, 1, &chunks), KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    kggml_llama_mtmd_chunks_free(chunks);
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST(LlamaMtmdAudio, FailedAudioTokenizeLeavesNothingBehind) {
    const int64_t baseline = kggml_llama_test_live_objects() + kggml_llama_mtmd_test_live_objects();
    {
        Fixture f;
        ASSERT_TRUE(f.ok());
        const std::vector<float> one{0.1f};
        ChunksPtr chunks;
        EXPECT_EQ(tokenize(f.audio.get(), prompt_with(1), {pcm_f32(one, kTinyAudioSampleRate)}, chunks),
                  KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_EQ(kggml_llama_test_live_objects() + kggml_llama_mtmd_test_live_objects(), baseline + 2);
    }
    EXPECT_EQ(kggml_llama_test_live_objects() + kggml_llama_mtmd_test_live_objects(), baseline);
}
#endif
