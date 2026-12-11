// Language ABI (#301): language tables, model-aware validation, abortable detection, and the language a transcription
// decoded with, on the English-only and the multilingual (99 languages) tiny fixtures.
#include "kggml_whisper.h"
#include "tiny_model.hpp"
#include "whisper.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if defined(KGGML_WHISPER_TEST_HOOKS)
#    include "kggml_whisper_testing.h"
#endif

namespace {

using ContextPtr = std::unique_ptr<kggml_whisper_context, decltype(&kggml_whisper_free)>;
using StatePtr = std::unique_ptr<kggml_whisper_state, decltype(&kggml_whisper_state_free)>;

constexpr int32_t kTinyLanguages = 99;

ContextPtr make_context(const std::string & path) {
    kggml_whisper_context * ctx = nullptr;
    EXPECT_EQ(kggml_whisper_init_from_file(path.c_str(), nullptr, &ctx), KGGML_STATUS_OK) << kggml_whisper_last_error();
    return ContextPtr(ctx, kggml_whisper_free);
}

ContextPtr english() {
    return make_context(kggml::test::tiny_model_path());
}

ContextPtr multilingual() {
    return make_context(kggml::test::tiny_multilingual_model_path());
}

kggml_whisper_transcribe_params fast_params(const char * language) {
    kggml_whisper_transcribe_params p{};
    EXPECT_EQ(kggml_whisper_transcribe_default_params(&p), KGGML_STATUS_OK);
    p.language = language;
    p.n_threads = 2;
    p.temperature_inc = 0.0f;
    p.max_tokens = 8;
    p.no_context = 1;
    return p;
}

std::vector<float> sawtooth(size_t n = 16000 * 2) {
    std::vector<float> pcm(n);
    for (size_t i = 0; i < n; ++i) pcm[i] = 0.1f * static_cast<float>((i % 100) / 50.0 - 1.0);
    return pcm;
}

struct DetectResult {
    kggml_status status = KGGML_STATUS_UNKNOWN;
    std::vector<float> probs;
    int32_t count = 0;
    int32_t top = -1;
};

DetectResult detect(kggml_whisper_context * ctx, const std::vector<float> & pcm, int32_t capacity = 100) {
    DetectResult r;
    r.probs.assign(static_cast<size_t>(capacity), -1.0f);
    r.status = kggml_whisper_detect_language(ctx, pcm.data(), pcm.size(), 2, capacity > 0 ? r.probs.data() : nullptr,
                                             capacity, &r.count, &r.top);
    return r;
}

TEST(Language, TablesMatchWhisperForEveryId) {
    const int32_t n = kggml_whisper_lang_table_size();
    ASSERT_EQ(n, whisper_lang_max_id() + 1);
    ASSERT_EQ(n, 100);
    for (int32_t id = 0; id < n; ++id) {
        const char * code = nullptr;
        const char * name = nullptr;
        ASSERT_EQ(kggml_whisper_lang_code(id, &code), KGGML_STATUS_OK);
        ASSERT_EQ(kggml_whisper_lang_name(id, &name), KGGML_STATUS_OK);
        EXPECT_STREQ(code, whisper_lang_str(id)) << id;
        EXPECT_STREQ(name, whisper_lang_str_full(id)) << id;
    }
    const char * code = nullptr;
    EXPECT_EQ(kggml_whisper_lang_code(-1, &code), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_lang_code(n, &code), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_lang_name(n, &code), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_lang_code(0, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(Language, CountFollowsTheVocabulary) {
    auto en = english();
    auto ml = multilingual();
    ASSERT_TRUE(en && ml);
    int32_t count = 0;
    ASSERT_EQ(kggml_whisper_lang_count(en.get(), &count), KGGML_STATUS_OK);
    EXPECT_EQ(count, 1);
    ASSERT_EQ(kggml_whisper_lang_count(ml.get(), &count), KGGML_STATUS_OK);
    EXPECT_EQ(count, kTinyLanguages);
    int32_t is_ml = -1;
    ASSERT_EQ(kggml_whisper_is_multilingual(ml.get(), &is_ml), KGGML_STATUS_OK);
    EXPECT_EQ(is_ml, 1);
    EXPECT_EQ(kggml_whisper_lang_count(nullptr, &count), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(Language, IdAcceptsCodesAndNamesCaseInsensitively) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    for (const char * spelling : {"de", "DE", "German", "GERMAN", "german"}) {
        int32_t id = -1;
        ASSERT_EQ(kggml_whisper_lang_id(ml.get(), spelling, &id), KGGML_STATUS_OK) << spelling;
        EXPECT_EQ(id, 2) << spelling;
    }
    int32_t id = 7;
    EXPECT_EQ(kggml_whisper_lang_id(ml.get(), "xx-not-a-language", &id), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(id, -1);
    EXPECT_EQ(kggml_whisper_lang_id(ml.get(), "auto", &id), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_lang_id(ml.get(), "", &id), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_lang_id(ml.get(), nullptr, &id), KGGML_STATUS_INVALID_ARGUMENT);
    // id 98 ("su", sundanese) is the last language of a 99-language model; 99 ("yue") needs large-v3.
    ASSERT_EQ(kggml_whisper_lang_id(ml.get(), "Sundanese", &id), KGGML_STATUS_OK);
    EXPECT_EQ(id, 98);
    EXPECT_EQ(kggml_whisper_lang_id(ml.get(), "yue", &id), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_whisper_last_error()).find("99 languages"), std::string::npos)
        << kggml_whisper_last_error();
}

TEST(Language, EnglishOnlyModelAcceptsOnlyEnglish) {
    auto en = english();
    ASSERT_TRUE(en);
    int32_t id = -1;
    ASSERT_EQ(kggml_whisper_lang_id(en.get(), "EN", &id), KGGML_STATUS_OK);
    EXPECT_EQ(id, 0);
    ASSERT_EQ(kggml_whisper_lang_id(en.get(), "english", &id), KGGML_STATUS_OK);
    EXPECT_EQ(kggml_whisper_lang_id(en.get(), "de", &id), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_whisper_last_error()).find("English-only"), std::string::npos);

    const auto pcm = sawtooth();
    auto de = fast_params("de");
    EXPECT_EQ(kggml_whisper_transcribe(en.get(), pcm.data(), pcm.size(), &de), KGGML_STATUS_INVALID_ARGUMENT);

    const auto r = detect(en.get(), pcm);
    EXPECT_EQ(r.status, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_whisper_last_error()).find("English-only"), std::string::npos);
}

TEST(Language, DetectionInvariants) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    const auto r = detect(ml.get(), sawtooth());
    ASSERT_EQ(r.status, KGGML_STATUS_OK) << kggml_whisper_last_error();
    ASSERT_EQ(r.count, kTinyLanguages);
    ASSERT_GE(r.top, 0);
    ASSERT_LT(r.top, kTinyLanguages);
    double sum = 0.0;
    for (int32_t i = 0; i < r.count; ++i) {
        const float p = r.probs[static_cast<size_t>(i)];
        EXPECT_GE(p, 0.0f);
        EXPECT_LE(p, 1.0f);
        EXPECT_LE(p, r.probs[static_cast<size_t>(r.top)]);
        sum += p;
    }
    EXPECT_NEAR(sum, 1.0, 1e-3);
    // Nothing is written past the model's languages.
    EXPECT_FLOAT_EQ(r.probs[kTinyLanguages], -1.0f);
    // Deterministic: the same audio detects the same language.
    const auto again = detect(ml.get(), sawtooth());
    ASSERT_EQ(again.status, KGGML_STATUS_OK);
    EXPECT_EQ(again.top, r.top);
}

TEST(Language, DetectionReportsTheRequiredCapacity) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    const auto pcm = sawtooth();
    int32_t count = 0;
    int32_t top = 5;
    EXPECT_EQ(kggml_whisper_detect_language(ml.get(), pcm.data(), pcm.size(), 0, nullptr, 0, &count, &top),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(count, kTinyLanguages);
    EXPECT_EQ(top, -1);
    const auto small = detect(ml.get(), pcm, kTinyLanguages - 1);
    EXPECT_EQ(small.status, KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(small.count, kTinyLanguages);
    const auto exact = detect(ml.get(), pcm, kTinyLanguages);
    EXPECT_EQ(exact.status, KGGML_STATUS_OK) << kggml_whisper_last_error();
}

TEST(Language, DetectionRejectsInvalidInput) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    const std::vector<float> empty;
    EXPECT_EQ(detect(ml.get(), empty).status, KGGML_STATUS_INVALID_ARGUMENT);
    std::vector<float> probs(100);
    int32_t count = 0;
    int32_t top = 0;
    EXPECT_EQ(kggml_whisper_detect_language(ml.get(), nullptr, 10, 0, probs.data(), 100, &count, &top),
              KGGML_STATUS_INVALID_ARGUMENT);
    const auto pcm = sawtooth();
    EXPECT_EQ(kggml_whisper_detect_language(ml.get(), pcm.data(), pcm.size(), -1, probs.data(), 100, &count, &top),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_detect_language(ml.get(), pcm.data(), pcm.size(), 0, probs.data(), 100, nullptr, &top),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_detect_language(nullptr, pcm.data(), pcm.size(), 0, probs.data(), 100, &count, &top),
              KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(Language, ShortInputIsPadded) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    const auto r = detect(ml.get(), sawtooth(1600)); // 100 ms
    ASSERT_EQ(r.status, KGGML_STATUS_OK) << kggml_whisper_last_error();
    EXPECT_EQ(r.count, kTinyLanguages);
}

TEST(Language, LongInputUsesTheFirstWindow) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    auto pcm = sawtooth(16000 * 30);
    const auto first = detect(ml.get(), pcm);
    ASSERT_EQ(first.status, KGGML_STATUS_OK) << kggml_whisper_last_error();
    pcm.resize(16000 * 45, 0.5f); // 15 s more of something else: ignored
    const auto longer = detect(ml.get(), pcm);
    ASSERT_EQ(longer.status, KGGML_STATUS_OK) << kggml_whisper_last_error();
    EXPECT_EQ(longer.top, first.top);
    for (int32_t i = 0; i < kTinyLanguages; ++i) {
        EXPECT_FLOAT_EQ(longer.probs[static_cast<size_t>(i)], first.probs[static_cast<size_t>(i)]) << i;
    }
}

TEST(Language, RequestedAbortCancelsDetection) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    kggml_whisper_request_abort(ml.get());
    EXPECT_EQ(detect(ml.get(), sawtooth()).status, KGGML_STATUS_CANCELLED);
    kggml_whisper_clear_abort(ml.get());
    EXPECT_EQ(detect(ml.get(), sawtooth()).status, KGGML_STATUS_OK) << kggml_whisper_last_error();
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
TEST(Language, MidDetectionAbortReturnsCancelled) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    ASSERT_EQ(kggml_whisper_test_abort_after_polls(ml.get(), 1), KGGML_STATUS_OK);
    EXPECT_EQ(detect(ml.get(), sawtooth()).status, KGGML_STATUS_CANCELLED);
    int64_t polls = 0;
    ASSERT_EQ(kggml_whisper_test_abort_poll_count(ml.get(), &polls), KGGML_STATUS_OK);
    EXPECT_GE(polls, 1); // the abort callback reached upstream's encoder / decoder
    ASSERT_EQ(kggml_whisper_test_abort_after_polls(ml.get(), -1), KGGML_STATUS_OK);
    kggml_whisper_clear_abort(ml.get());
    EXPECT_EQ(detect(ml.get(), sawtooth()).status, KGGML_STATUS_OK) << kggml_whisper_last_error();
}

TEST(Language, MidDetectionAbortCancelsAnAutoTranscription) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    ASSERT_EQ(kggml_whisper_test_abort_after_polls(ml.get(), 1), KGGML_STATUS_OK);
    const auto pcm = sawtooth();
    auto p = fast_params("auto");
    EXPECT_EQ(kggml_whisper_transcribe(ml.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_CANCELLED);
    int32_t id = 0;
    float prob = 0.0f;
    ASSERT_EQ(kggml_whisper_result_language(ml.get(), &id, &prob), KGGML_STATUS_OK);
    EXPECT_EQ(id, -1);
    ASSERT_EQ(kggml_whisper_test_abort_after_polls(ml.get(), -1), KGGML_STATUS_OK);
    kggml_whisper_clear_abort(ml.get());
}
#endif

TEST(Language, AutoTranscriptionReportsTheDetectedLanguage) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    const auto pcm = sawtooth();
    const auto detection = detect(ml.get(), pcm);
    ASSERT_EQ(detection.status, KGGML_STATUS_OK);

    for (const char * automatic : {"auto", static_cast<const char *>(nullptr), "AUTO"}) {
        auto p = fast_params(automatic);
        ASSERT_EQ(kggml_whisper_transcribe(ml.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
            << kggml_whisper_last_error();
        int32_t id = -2;
        float prob = 0.0f;
        ASSERT_EQ(kggml_whisper_result_language(ml.get(), &id, &prob), KGGML_STATUS_OK);
        EXPECT_EQ(id, detection.top);
        EXPECT_FLOAT_EQ(prob, detection.probs[static_cast<size_t>(detection.top)]);
    }
}

TEST(Language, ExplicitTranscriptionReportsTheGivenLanguage) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    const auto pcm = sawtooth();
    auto p = fast_params("German");
    ASSERT_EQ(kggml_whisper_transcribe(ml.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    int32_t id = -2;
    float prob = 0.0f;
    ASSERT_EQ(kggml_whisper_result_language(ml.get(), &id, &prob), KGGML_STATUS_OK);
    EXPECT_EQ(id, 2);
    EXPECT_FLOAT_EQ(prob, -1.0f);

    auto yue = fast_params("yue");
    EXPECT_EQ(kggml_whisper_transcribe(ml.get(), pcm.data(), pcm.size(), &yue), KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(kggml_whisper_result_language(ml.get(), &id, &prob), KGGML_STATUS_OK);
    EXPECT_EQ(id, -1);
}

TEST(Language, EnglishOnlyAutoMeansEnglishWithoutDetection) {
    auto en = english();
    ASSERT_TRUE(en);
    const auto pcm = sawtooth();
    for (const char * language : {"auto", static_cast<const char *>(nullptr), "en"}) {
        auto p = fast_params(language);
        ASSERT_EQ(kggml_whisper_transcribe(en.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
            << kggml_whisper_last_error();
        int32_t id = -2;
        float prob = 0.0f;
        ASSERT_EQ(kggml_whisper_result_language(en.get(), &id, &prob), KGGML_STATUS_OK);
        EXPECT_EQ(id, 0);
        EXPECT_FLOAT_EQ(prob, -1.0f);
    }
}

std::vector<std::string> transcript(kggml_whisper_context * ctx, const std::vector<float> & pcm,
                                    const char * language) {
    auto p = fast_params(language);
    EXPECT_EQ(kggml_whisper_transcribe(ctx, pcm.data(), pcm.size(), &p), KGGML_STATUS_OK) << kggml_whisper_last_error();
    int32_t n = 0;
    EXPECT_EQ(kggml_whisper_segment_count(ctx, &n), KGGML_STATUS_OK);
    std::vector<std::string> texts;
    for (int32_t i = 0; i < n; ++i) {
        kggml_whisper_segment seg{};
        EXPECT_EQ(kggml_whisper_get_segment(ctx, i, &seg), KGGML_STATUS_OK);
        texts.emplace_back(seg.text);
    }
    return texts;
}

TEST(Language, DetectionDoesNotChangeTheOutputOfTheDetectedLanguage) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    const auto pcm = sawtooth();
    const auto detection = detect(ml.get(), pcm);
    ASSERT_EQ(detection.status, KGGML_STATUS_OK);
    const char * code = nullptr;
    ASSERT_EQ(kggml_whisper_lang_code(detection.top, &code), KGGML_STATUS_OK);
    // "auto" decodes exactly like the detected code given explicitly, and a detection in between leaves no trace.
    const auto automatic = transcript(ml.get(), pcm, "auto");
    const auto explicit_code = transcript(ml.get(), pcm, code);
    EXPECT_EQ(automatic, explicit_code);
    int32_t n = -1;
    ASSERT_EQ(detect(ml.get(), pcm).status, KGGML_STATUS_OK);
    ASSERT_EQ(kggml_whisper_segment_count(ml.get(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 0); // a detection invalidates the previous transcription's segments
    EXPECT_EQ(transcript(ml.get(), pcm, code), explicit_code);
}

TEST(Language, StreamingStateRecordsItsLanguage) {
    auto ml = multilingual();
    ASSERT_TRUE(ml);
    kggml_whisper_state * raw = nullptr;
    ASSERT_EQ(kggml_whisper_state_create(ml.get(), &raw), KGGML_STATUS_OK);
    const StatePtr st(raw, kggml_whisper_state_free);
    const auto pcm = sawtooth();
    const auto detection = detect(ml.get(), pcm);
    ASSERT_EQ(detection.status, KGGML_STATUS_OK);

    int32_t id = -2;
    float prob = 0.0f;
    ASSERT_EQ(kggml_whisper_state_result_language(st.get(), &id, &prob), KGGML_STATUS_OK);
    EXPECT_EQ(id, -1); // nothing transcribed yet

    auto automatic = fast_params("auto");
    ASSERT_EQ(kggml_whisper_transcribe_with_state(ml.get(), st.get(), pcm.data(), pcm.size(), &automatic, nullptr, 0,
                                                  nullptr, nullptr),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    ASSERT_EQ(kggml_whisper_state_result_language(st.get(), &id, &prob), KGGML_STATUS_OK);
    EXPECT_EQ(id, detection.top);
    EXPECT_FLOAT_EQ(prob, detection.probs[static_cast<size_t>(detection.top)]);

    auto de = fast_params("de");
    ASSERT_EQ(kggml_whisper_transcribe_with_state(ml.get(), st.get(), pcm.data(), pcm.size(), &de, nullptr, 0, nullptr,
                                                  nullptr),
              KGGML_STATUS_OK);
    ASSERT_EQ(kggml_whisper_state_result_language(st.get(), &id, &prob), KGGML_STATUS_OK);
    EXPECT_EQ(id, 2);
    EXPECT_FLOAT_EQ(prob, -1.0f);

    auto yue = fast_params("yue");
    EXPECT_EQ(kggml_whisper_transcribe_with_state(ml.get(), st.get(), pcm.data(), pcm.size(), &yue, nullptr, 0, nullptr,
                                                  nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(kggml_whisper_state_result_language(st.get(), &id, &prob), KGGML_STATUS_OK);
    EXPECT_EQ(id, -1);
    EXPECT_EQ(kggml_whisper_state_result_language(nullptr, &id, &prob), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_result_language(ml.get(), nullptr, &prob), KGGML_STATUS_INVALID_ARGUMENT);
}

} // namespace
