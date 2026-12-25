// Speech synthesis of the multimodal add-on (kggml_llama_mtmd_tts.h, #414) with the tiny Kokoro and Pocket TTS models
// of tiny_tts_model.hpp: model info, voices, exact sample counts, streaming, text templates and their budget, voice
// cloning, cancellation inside the graphs, and every error.
#include "kggml_llama_mtmd_tts.h"
#include "tiny_model.hpp"
#include "tiny_tts_model.hpp"
#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_mtmd_testing.h"
#endif

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace kggml::test;

namespace {

struct TtsDeleter {
    void operator()(kggml_llama_mtmd_tts * t) const noexcept { kggml_llama_mtmd_tts_free(t); }
};
using TtsPtr = std::unique_ptr<kggml_llama_mtmd_tts, TtsDeleter>;

kggml_llama_mtmd_tts_params params() {
    kggml_llama_mtmd_tts_params p{};
    EXPECT_EQ(kggml_llama_mtmd_tts_default_params(&p), KGGML_STATUS_OK);
    p.n_threads = 2;
    return p;
}

TtsPtr load(const std::string & model, const std::string & mmproj) {
    const auto p = params();
    kggml_llama_mtmd_tts * tts = nullptr;
    EXPECT_EQ(kggml_llama_mtmd_tts_load(model.c_str(), mmproj.c_str(), &p, &tts), KGGML_STATUS_OK)
        << kggml_llama_mtmd_last_error();
    return TtsPtr(tts);
}
TtsPtr load(const TinySpeechModel & pair) {
    return load(pair.model, pair.mmproj);
}

kggml_llama_mtmd_tts_options options(uint32_t seed = 1) {
    kggml_llama_mtmd_tts_options o{};
    o.seed = seed;
    return o;
}

kggml_status begin(kggml_llama_mtmd_tts * tts, const std::string & text, const kggml_llama_mtmd_tts_options & o) {
    return kggml_llama_mtmd_tts_begin(tts, text.data(), text.size(), &o);
}

struct Speech {
    kggml_status status = KGGML_STATUS_OK;
    std::vector<float> samples;
    std::vector<size_t> chunks;
};

/// Everything the started segment still generates.
Speech drain(kggml_llama_mtmd_tts * tts) {
    Speech out;
    int32_t done = 0;
    while (done == 0) {
        const float * data = nullptr;
        size_t n = 0;
        out.status = kggml_llama_mtmd_tts_next(tts, &data, &n, &done);
        if (out.status != KGGML_STATUS_OK) {
            EXPECT_EQ(done, 1);
            EXPECT_EQ(n, 0u);
            break;
        }
        out.chunks.push_back(n);
        if (n > 0) out.samples.insert(out.samples.end(), data, data + n);
    }
    return out;
}

Speech speak(kggml_llama_mtmd_tts * tts, const std::string & text, const kggml_llama_mtmd_tts_options & o) {
    const kggml_status s = begin(tts, text, o);
    EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
    if (s != KGGML_STATUS_OK) return Speech{s, {}, {}};
    Speech out = drain(tts);
    EXPECT_EQ(out.status, KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
    return out;
}

void expect_audio(const Speech & speech) {
    EXPECT_EQ(speech.status, KGGML_STATUS_OK) << kggml_llama_mtmd_last_error();
    EXPECT_TRUE(std::all_of(speech.samples.begin(), speech.samples.end(),
                            [](float v) { return std::isfinite(v) && v >= -1.0f && v <= 1.0f; }));
    EXPECT_TRUE(std::any_of(speech.samples.begin(), speech.samples.end(), [](float v) { return v != 0.0f; }));
}

std::string last_error() {
    return kggml_llama_mtmd_last_error();
}

#define EXPECT_ERROR(call, status, text)                                                                               \
    do {                                                                                                               \
        EXPECT_EQ(call, status) << last_error();                                                                       \
        EXPECT_NE(last_error().find(text), std::string::npos) << last_error();                                         \
    } while (false)

} // namespace

TEST(MtmdTts, DescribesBothFamilies) {
    kggml_llama_mtmd_tts_info info{};
    const TtsPtr kokoro = load(tiny_kokoro());
    ASSERT_TRUE(kokoro);
    ASSERT_EQ(kggml_llama_mtmd_tts_get_info(kokoro.get(), &info), KGGML_STATUS_OK);
    EXPECT_EQ(info.sample_rate, kTinyTtsSampleRate);
    EXPECT_EQ(info.n_voices, 2);
    EXPECT_EQ(info.speaker_reference, 0);
    EXPECT_STREQ(kggml_llama_mtmd_tts_voice_name(kokoro.get(), 0), "af_tiny");
    EXPECT_STREQ(kggml_llama_mtmd_tts_voice_name(kokoro.get(), 1), "am_tiny");
    EXPECT_EQ(kggml_llama_mtmd_tts_voice_name(kokoro.get(), 2), nullptr);
    EXPECT_EQ(kggml_llama_mtmd_tts_voice_name(kokoro.get(), -1), nullptr);

    const TtsPtr pocket = load(tiny_pocket());
    ASSERT_TRUE(pocket);
    ASSERT_EQ(kggml_llama_mtmd_tts_get_info(pocket.get(), &info), KGGML_STATUS_OK);
    EXPECT_EQ(info.sample_rate, kTinyTtsSampleRate);
    EXPECT_EQ(info.n_voices, 2);
    EXPECT_EQ(info.speaker_reference, 1);

    const TtsPtr voices_only = load(tiny_pocket().model, tiny_pocket_voices_only_mmproj());
    ASSERT_TRUE(voices_only);
    ASSERT_EQ(kggml_llama_mtmd_tts_get_info(voices_only.get(), &info), KGGML_STATUS_OK);
    EXPECT_EQ(info.speaker_reference, 0);
}

TEST(MtmdTts, KokoroSpeaksASegmentAtOnce) {
    const TtsPtr tts = load(tiny_kokoro());
    ASSERT_TRUE(tts);
    // Characters without a token (here the capital, the digit and "é") have no sound.
    for (const auto & [text, known] :
         {std::pair<std::string, int32_t>{"hello there.", 12}, std::pair<std::string, int32_t>{"A1\xC3\xA9 b", 2}}) {
        const Speech speech = speak(tts.get(), text, options());
        expect_audio(speech);
        EXPECT_EQ(static_cast<int64_t>(speech.samples.size()), tiny_kokoro_samples(known)) << text;
        EXPECT_EQ(speech.chunks.size(), 1u);
    }
}

TEST(MtmdTts, KokoroSplitsWhatItsContextCannotHold) {
    const TtsPtr tts = load(tiny_kokoro());
    ASSERT_TRUE(tts);
    // 41 + 40 characters: over the model's 62 per pass, cut after the full stop; the space at the cut is dropped.
    const std::string text = std::string(40, 'a') + ". " + std::string(39, 'b') + ".";
    const Speech speech = speak(tts.get(), text, options());
    expect_audio(speech);
    EXPECT_EQ(static_cast<int64_t>(speech.samples.size()), tiny_kokoro_samples(41) + tiny_kokoro_samples(40));
}

TEST(MtmdTts, PocketStreamsWindowsOfEightFrames) {
    const TtsPtr tts = load(tiny_pocket());
    ASSERT_TRUE(tts);
    const Speech speech = speak(tts.get(), "one two three four five", options());
    expect_audio(speech);
    ASSERT_GT(speech.chunks.size(), 2u);
    constexpr size_t kWindow = size_t{kTinyPocketFramesPerChunk} * kTinyPocketSamplesPerFrame;
    for (size_t i = 0; i + 1 < speech.chunks.size(); ++i) EXPECT_EQ(speech.chunks[i], kWindow);
    // "▁One▁two▁three▁four▁five." is 25 tokens: ceil((25 / 3 + 2) * 12.5) = 130 frames.
    EXPECT_EQ(speech.samples.size(), size_t{130} * kTinyPocketSamplesPerFrame);
}

TEST(MtmdTts, TheSeedAndTheVoiceDecideTheAudio) {
    for (const TinySpeechModel & pair : {tiny_kokoro(), tiny_pocket()}) {
        const TtsPtr tts = load(pair);
        ASSERT_TRUE(tts);
        const Speech first = speak(tts.get(), "hi", options(7));
        const Speech again = speak(tts.get(), "hi", options(7));
        const Speech other_seed = speak(tts.get(), "hi", options(8));
        EXPECT_EQ(first.samples, again.samples);
        EXPECT_NE(first.samples, other_seed.samples);

        auto o = options(7);
        o.voice = kggml_llama_mtmd_tts_voice_name(tts.get(), 0);
        EXPECT_EQ(speak(tts.get(), "hi", o).samples, first.samples); // the default voice, named
        o.voice = kggml_llama_mtmd_tts_voice_name(tts.get(), 1);
        EXPECT_NE(speak(tts.get(), "hi", o).samples, first.samples);
    }
}

TEST(MtmdTts, ClonesASpeakerClip) {
    const TtsPtr tts = load(tiny_pocket());
    ASSERT_TRUE(tts);
    std::vector<float> clip(16000);
    for (size_t i = 0; i < clip.size(); ++i) clip[i] = 0.5f * std::sin(static_cast<float>(i) * 0.1f);
    kggml_llama_media media{};
    media.kind = KGGML_LLAMA_MEDIA_AUDIO_PCM_F32;
    media.data = clip.data();
    media.size = clip.size() * sizeof(float);
    media.sample_rate = 16000; // resampled to the model's 24 kHz
    media.channels = 1;
    auto o = options(3);
    o.speaker = &media;
    const Speech cloned = speak(tts.get(), "hi", o);
    expect_audio(cloned);
    EXPECT_NE(cloned.samples, speak(tts.get(), "hi", options(3)).samples);

    o.voice = "alba";
    EXPECT_ERROR(begin(tts.get(), "hi", o), KGGML_STATUS_INVALID_ARGUMENT, "both set");
    o.voice = nullptr;
    media.kind = KGGML_LLAMA_MEDIA_AUDIO_ENCODED;
    EXPECT_ERROR(begin(tts.get(), "hi", o), KGGML_STATUS_INVALID_ARGUMENT, "must be PCM");
    media.kind = KGGML_LLAMA_MEDIA_AUDIO_PCM_F32;
    media.size = 0;
    EXPECT_ERROR(begin(tts.get(), "hi", o), KGGML_STATUS_INVALID_ARGUMENT, "speaker: data");
    clip.assign(size_t{16000} * (KGGML_LLAMA_MTMD_TTS_MAX_SPEAKER_SECONDS + 1), 0.1f);
    media.data = clip.data();
    media.size = clip.size() * sizeof(float);
    EXPECT_ERROR(begin(tts.get(), "hi", o), KGGML_STATUS_INVALID_ARGUMENT, "longer than 30 s");

    // The longest clip still leaves room for the text.
    media.size = size_t{16000} * KGGML_LLAMA_MTMD_TTS_MAX_SPEAKER_SECONDS * sizeof(float);
    expect_audio(speak(tts.get(), "hi", o));

    const TtsPtr voices_only = load(tiny_pocket().model, tiny_pocket_voices_only_mmproj());
    ASSERT_TRUE(voices_only);
    EXPECT_ERROR(begin(voices_only.get(), "hi", o), KGGML_STATUS_INVALID_ARGUMENT, "cannot clone a voice");

    const TtsPtr clone_only = load(tiny_pocket().model, tiny_pocket_clone_only_mmproj());
    ASSERT_TRUE(clone_only);
    EXPECT_ERROR(begin(clone_only.get(), "hi", options()), KGGML_STATUS_INVALID_ARGUMENT, "no predefined voices");
    expect_audio(speak(clone_only.get(), "hi", o));
}

TEST(MtmdTts, TheLongestTextFitsWithoutPunctuation) {
    // Pocket TTS keeps an unpunctuated text in one chunk, so its prompt and frame budget must fit the context.
    const TtsPtr tts = load(tiny_pocket());
    ASSERT_TRUE(tts);
    const Speech speech = speak(tts.get(), std::string(KGGML_LLAMA_MTMD_TTS_MAX_TEXT_BYTES, 'a'), options());
    expect_audio(speech);
    // "▁" + 300 letters + ".": ceil((302 / 3 + 2) * 12.5) frames.
    EXPECT_EQ(speech.samples.size(), size_t{1284} * kTinyPocketSamplesPerFrame);
}

TEST(MtmdTts, RendersTheTextTemplateWithItsDictionaries) {
    const std::string path =
        write_tiny_kokoro_with_template("{%- set text = messages[0]['content'] -%}{{ tts_dict('words', text) or text }}"
                                        "{%- if language == 'xx' %}, {{ voice[:2] }}{% endif -%}");
    {
        const TtsPtr tts = load(path, tiny_kokoro().mmproj);
        ASSERT_TRUE(tts);
        // "hi" is "hello" in the dictionary; other words are spoken as they are.
        EXPECT_EQ(static_cast<int64_t>(speak(tts.get(), "hi", options()).samples.size()), tiny_kokoro_samples(5));
        EXPECT_EQ(static_cast<int64_t>(speak(tts.get(), "abc", options()).samples.size()), tiny_kokoro_samples(3));
        auto o = options();
        o.language = "xx";
        EXPECT_EQ(static_cast<int64_t>(speak(tts.get(), "abc", o).samples.size()), tiny_kokoro_samples(7)); // "abc, af"
    }
    static_cast<void>(std::remove(path.c_str()));
}

TEST(MtmdTts, ATemplateCannotRunForever) {
    const std::string endless = write_tiny_kokoro_with_template(
        "{% for a in range(100000) %}{% for b in range(100000) %}{% endfor %}{% endfor %}hi");
    const std::string broken = write_tiny_kokoro_with_template("{{ tts_dict('missing', 'hi') }}");
    const std::string invalid = write_tiny_kokoro_with_template("{% if %}");
    {
        const TtsPtr tts = load(endless, tiny_kokoro().mmproj);
        ASSERT_TRUE(tts);
        EXPECT_ERROR(begin(tts.get(), "hi", options()), KGGML_STATUS_INVALID_ARGUMENT, "\"tts\" template");
        const TtsPtr tts2 = load(broken, tiny_kokoro().mmproj);
        ASSERT_TRUE(tts2);
        EXPECT_ERROR(begin(tts2.get(), "hi", options()), KGGML_STATUS_INVALID_ARGUMENT, "unknown dictionary");
        kggml_llama_mtmd_tts * out = nullptr;
        EXPECT_ERROR(kggml_llama_mtmd_tts_load(invalid.c_str(), tiny_kokoro().mmproj.c_str(), nullptr, &out),
                     KGGML_STATUS_MODEL_LOAD_FAILED, "\"tts\" template");
        EXPECT_EQ(out, nullptr);
    }
    for (const auto & path : {endless, broken, invalid}) static_cast<void>(std::remove(path.c_str()));
}

TEST(MtmdTts, TextNormalisationIsMeteredBeforeItAllocates) {
    struct Case {
        const char * what;
        std::string source;
        const char * error;
    };
    // `s` is 1 MiB and `t` 1 KiB: within the budget by themselves, gigabytes once every character is replaced.
    const std::string big = "{% set s = 'a' * 1048576 %}{% set t = 'a' * 1024 %}";
    const std::string deep = std::string(1000, '(') + "a" + std::string(1000, ')');
    const std::vector<Case> cases = {
        {"literal", big + "{{ tts_norm_sub(t, '.', s) }}", "execution budget"},
        {"whole match", big + "{{ tts_norm_sub(s, '.+', '%0' * 1024) }}", "execution budget"},
        {"group", big + "{{ tts_norm_sub(s, '(.+)', '%1' * 1024) }}", "execution budget"},
        // The expression alone stays within the budget; its parsed pieces do not.
        {"replacement pieces", "{{ tts_norm_sub('a', 'b', '%0' * 1048576) }}", "bytes of strings"},
        {"decoded text", big + "{{ tts_norm_scan(s * 16, 'b') | length }}", "execution budget"},
        {"groups",
         big + "{{ tts_norm_scan(s, '" + std::string(60, '(') + ".+" + std::string(60, ')') +
             "') | length }}{{ tts_norm_scan(s, '" + std::string(60, '(') + ".+" + std::string(60, ')') +
             "') | length }}",
         "execution budget"},
        {"rule names", "{{ tts_norm_scan('a' * 2048, [['r' * 60000, 'a']]) | length }}", "execution budget"},
        {"nesting", "{{ tts_norm_sub('a', '" + deep + "', 'b') }}", "nested too deeply"},
        {"rules",
         "{% set ns = namespace(r=[]) %}{% for i in range(20) %}{% set ns.r = ns.r + [['r', 'a' * 4000]] %}"
         "{% endfor %}{{ tts_norm_scan('a', ns.r) | length }}",
         "too many or too long rules"},
    };
    for (const Case & c : cases) {
        SCOPED_TRACE(c.what);
        const std::string path = write_tiny_kokoro_with_template(c.source.c_str());
        {
            const TtsPtr tts = load(path, tiny_kokoro().mmproj);
            ASSERT_TRUE(tts);
            EXPECT_ERROR(begin(tts.get(), "hi", options()), KGGML_STATUS_INVALID_ARGUMENT, c.error);
        }
        static_cast<void>(std::remove(path.c_str()));
    }
}

TEST(MtmdTts, CancelsAndSpeaksAgain) {
    for (const TinySpeechModel & pair : {tiny_kokoro(), tiny_pocket()}) {
        const TtsPtr tts = load(pair);
        ASSERT_TRUE(tts);
        const Speech reference = speak(tts.get(), "hello", options());

        // A latched request stops the next call, whichever it is.
        kggml_llama_mtmd_tts_request_abort(tts.get());
        EXPECT_ERROR(begin(tts.get(), "hello", options()), KGGML_STATUS_CANCELLED, "cancelled");
        kggml_llama_mtmd_tts_clear_abort(tts.get());
        ASSERT_EQ(begin(tts.get(), "hello", options()), KGGML_STATUS_OK) << last_error();
        kggml_llama_mtmd_tts_request_abort(tts.get());
        EXPECT_EQ(drain(tts.get()).status, KGGML_STATUS_CANCELLED);
        kggml_llama_mtmd_tts_clear_abort(tts.get());
        EXPECT_EQ(drain(tts.get()).status, KGGML_STATUS_INVALID_ARGUMENT); // the segment is over

        // Cut short graphs leave nothing behind.
        EXPECT_EQ(speak(tts.get(), "hello", options()).samples, reference.samples);
    }
}

TEST(MtmdTts, CancelsFromAnotherThread) {
    const TtsPtr tts = load(tiny_pocket());
    ASSERT_TRUE(tts);
    // About 100 s of audio: far more work than the delay.
    ASSERT_EQ(begin(tts.get(), std::string(KGGML_LLAMA_MTMD_TTS_MAX_TEXT_BYTES, 'a'), options()), KGGML_STATUS_OK);
    std::thread canceller([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        kggml_llama_mtmd_tts_request_abort(tts.get());
    });
    const Speech speech = drain(tts.get());
    canceller.join();
    EXPECT_EQ(speech.status, KGGML_STATUS_CANCELLED);
    EXPECT_LT(speech.samples.size(), size_t{1284} * kTinyPocketSamplesPerFrame);
}

TEST(MtmdTts, ABeginDropsTheUnfinishedSegment) {
    const TtsPtr tts = load(tiny_pocket());
    ASSERT_TRUE(tts);
    const Speech reference = speak(tts.get(), "hello", options());
    ASSERT_EQ(begin(tts.get(), "something else", options()), KGGML_STATUS_OK);
    const float * data = nullptr;
    size_t n = 0;
    int32_t done = 0;
    ASSERT_EQ(kggml_llama_mtmd_tts_next(tts.get(), &data, &n, &done), KGGML_STATUS_OK);
    ASSERT_EQ(done, 0);
    EXPECT_EQ(speak(tts.get(), "hello", options()).samples, reference.samples);
}

TEST(MtmdTts, RejectsInvalidInput) {
    const TtsPtr tts = load(tiny_kokoro());
    ASSERT_TRUE(tts);
    const auto o = options();
    EXPECT_ERROR(kggml_llama_mtmd_tts_begin(tts.get(), nullptr, 3, &o), KGGML_STATUS_INVALID_ARGUMENT, "text is NULL");
    EXPECT_ERROR(begin(tts.get(), "", o), KGGML_STATUS_INVALID_ARGUMENT, "empty");
    EXPECT_ERROR(begin(tts.get(), std::string(KGGML_LLAMA_MTMD_TTS_MAX_TEXT_BYTES + 1, 'a'), o),
                 KGGML_STATUS_INVALID_ARGUMENT, "at most 300");
    EXPECT_ERROR(begin(tts.get(), "123", o), KGGML_STATUS_INVALID_ARGUMENT, "no sounds");
    auto named = o;
    named.voice = "nobody";
    EXPECT_ERROR(begin(tts.get(), "hi", named), KGGML_STATUS_INVALID_ARGUMENT, "no voice 'nobody'");
    EXPECT_EQ(kggml_llama_mtmd_tts_begin(tts.get(), "hi", 2, nullptr), KGGML_STATUS_OK); // options are optional

    const float * data = nullptr;
    size_t n = 0;
    int32_t done = 0;
    EXPECT_EQ(kggml_llama_mtmd_tts_next(tts.get(), nullptr, &n, &done), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tts_next(nullptr, &data, &n, &done), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(done, 1);
    EXPECT_EQ(kggml_llama_mtmd_tts_begin(nullptr, "hi", 2, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tts_get_info(nullptr, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tts_get_info(tts.get(), nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tts_default_params(nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tts_voice_name(nullptr, 0), nullptr);
    kggml_llama_mtmd_tts_free(nullptr);
    kggml_llama_mtmd_tts_request_abort(nullptr);
    kggml_llama_mtmd_tts_clear_abort(nullptr);
}

TEST(MtmdTts, RejectsOtherModels) {
    const auto p = params();
    kggml_llama_mtmd_tts * tts = nullptr;
    EXPECT_EQ(kggml_llama_mtmd_tts_load("/no/such.gguf", tiny_kokoro().mmproj.c_str(), &p, &tts),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_ERROR(kggml_llama_mtmd_tts_load(tiny_kokoro().model.c_str(), "/no/such.gguf", &p, &tts),
                 KGGML_STATUS_MODEL_LOAD_FAILED, "/no/such.gguf");
    EXPECT_EQ(kggml_llama_mtmd_tts_load(nullptr, nullptr, &p, &tts), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_mtmd_tts_load(tiny_kokoro().model.c_str(), tiny_kokoro().mmproj.c_str(), &p, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    // A vision model is a valid pair, but not a speech model.
    EXPECT_ERROR(kggml_llama_mtmd_tts_load(tiny_model_path().c_str(), tiny_mmproj_path().c_str(), &p, &tts),
                 KGGML_STATUS_MODEL_LOAD_FAILED, "not a supported speech model");
    // Both tiny backbones are equally wide, which is all llama.cpp compares.
    EXPECT_ERROR(kggml_llama_mtmd_tts_load(tiny_pocket().model.c_str(), tiny_kokoro().mmproj.c_str(), &p, &tts),
                 KGGML_STATUS_MODEL_LOAD_FAILED, "not of a 'pockettts' model");
    EXPECT_EQ(tts, nullptr);
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST(MtmdTts, FreesEverything) {
    const auto before = kggml_llama_mtmd_test_live_objects();
    {
        const TtsPtr tts = load(tiny_pocket());
        ASSERT_TRUE(tts);
        ASSERT_EQ(begin(tts.get(), "hi", options()), KGGML_STATUS_OK); // freed with a segment in progress
        EXPECT_EQ(kggml_llama_mtmd_test_live_objects(), before + 1);
    }
    EXPECT_EQ(kggml_llama_mtmd_test_live_objects(), before);
}
#endif
