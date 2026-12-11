// Token data, token-level timestamps and DTW alignment heads (#303): kggml_whisper_get_segment_token_data /
// kggml_whisper_state_get_segment_token_data, the token_timestamps / thold_pt / thold_ptsum / max_len /
// split_on_word fields of kggml_whisper_transcribe_params, and kggml_whisper_context_params.alignment_heads (model
// header peek, preset resolution and validation, flash attention forced off, new-segment callback ranges with DTW).
#include "kggml_whisper.h"
#include "tiny_model.hpp"
#include "whisper.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#if defined(KGGML_WHISPER_TEST_HOOKS)
#    include "kggml_whisper_testing.h"
#endif

namespace {

using ContextPtr = std::unique_ptr<kggml_whisper_context, decltype(&kggml_whisper_free)>;
using StatePtr = std::unique_ptr<kggml_whisper_state, decltype(&kggml_whisper_state_free)>;

/// First special id of the tiny (English-only, 51864 ids) model's vocabulary.
constexpr int32_t kEnglishEot = 50256;

ContextPtr make_context(int32_t alignment_heads = KGGML_WHISPER_AHEADS_NONE) {
    kggml_whisper_context_params cp{};
    EXPECT_EQ(kggml_whisper_context_default_params(&cp), KGGML_STATUS_OK);
    cp.alignment_heads = alignment_heads;
    kggml_whisper_context * ctx = nullptr;
    EXPECT_EQ(kggml_whisper_init_from_file(kggml::test::tiny_model_path().c_str(), &cp, &ctx), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    return ContextPtr(ctx, kggml_whisper_free);
}

StatePtr make_state(kggml_whisper_context * ctx) {
    kggml_whisper_state * st = nullptr;
    EXPECT_EQ(kggml_whisper_state_create(ctx, &st), KGGML_STATUS_OK) << kggml_whisper_last_error();
    return StatePtr(st, kggml_whisper_state_free);
}

kggml_whisper_transcribe_params fast_params() {
    kggml_whisper_transcribe_params p{};
    EXPECT_EQ(kggml_whisper_transcribe_default_params(&p), KGGML_STATUS_OK);
    p.n_threads = 2;
    p.temperature_inc = 0.0f;
    p.max_tokens = 16;
    p.no_context = 1;
    return p;
}

/// A deterministic sawtooth; the tiny random model decodes text segments from it.
std::vector<float> speechlike(size_t n = 16000 * 2) {
    std::vector<float> pcm(n);
    for (size_t i = 0; i < n; ++i) pcm[i] = 0.1f * static_cast<float>((i % 100) / 50.0 - 1.0);
    return pcm;
}

/// Every token of segment `index` of the context's last transcription (size query, then fill).
std::vector<kggml_whisper_token> context_tokens(const kggml_whisper_context * ctx, int32_t index) {
    int32_t n = -1;
    const auto q = kggml_whisper_get_segment_token_data(ctx, index, nullptr, 0, &n);
    EXPECT_TRUE(q == KGGML_STATUS_OK || q == KGGML_STATUS_BUFFER_TOO_SMALL) << kggml_whisper_last_error();
    std::vector<kggml_whisper_token> tokens(static_cast<size_t>(n));
    int32_t got = -1;
    EXPECT_EQ(kggml_whisper_get_segment_token_data(ctx, index, tokens.data(), n, &got), KGGML_STATUS_OK);
    EXPECT_EQ(got, n);
    return tokens;
}

std::vector<kggml_whisper_token> state_tokens(const kggml_whisper_state * st, int32_t index) {
    int32_t n = -1;
    const auto q = kggml_whisper_state_get_segment_token_data(st, index, nullptr, 0, &n);
    EXPECT_TRUE(q == KGGML_STATUS_OK || q == KGGML_STATUS_BUFFER_TOO_SMALL) << kggml_whisper_last_error();
    std::vector<kggml_whisper_token> tokens(static_cast<size_t>(n));
    int32_t got = -1;
    EXPECT_EQ(kggml_whisper_state_get_segment_token_data(st, index, tokens.data(), n, &got), KGGML_STATUS_OK);
    EXPECT_EQ(got, n);
    return tokens;
}

int32_t segment_count(const kggml_whisper_context * ctx) {
    int32_t n = -1;
    EXPECT_EQ(kggml_whisper_segment_count(ctx, &n), KGGML_STATUS_OK);
    return n;
}

/// Checks the invariants every token holds whatever the timing mode.
void expect_well_formed(const kggml_whisper_token & t) {
    EXPECT_GE(t.id, 0);
    EXPECT_EQ(t.flags, t.id >= kEnglishEot ? KGGML_WHISPER_TOKEN_SPECIAL : 0) << "id " << t.id;
    ASSERT_NE(t.text, nullptr);
    EXPECT_GE(t.p, 0.0f);
    EXPECT_LE(t.p, 1.0f);
    EXPECT_LE(t.plog, 0.0f);
    if ((t.flags & KGGML_WHISPER_TOKEN_SPECIAL) != 0) {
        EXPECT_EQ(t.dtw_t0_ms, -1) << "DTW never times special tokens";
        EXPECT_EQ(t.dtw_t1_ms, -1);
    }
}

/// Number of UTF-8 characters (non-continuation bytes) of `s`, as whisper.cpp's max_len counts them.
size_t utf8_chars(const char * s) {
    size_t n = 0;
    for (const char * p = s; *p != '\0'; ++p) {
        if ((static_cast<unsigned char>(*p) & 0xC0U) != 0x80U) ++n;
    }
    return n;
}

/// Writes a file holding only a whisper ggml header with these hyper-parameters (no tensors).
std::string header_only_model(const std::string & name, int32_t n_vocab, int32_t n_audio_layer, int32_t n_text_layer,
                              int32_t n_state, int32_t n_mels, int32_t n_head = -1) {
    const std::string path = ::testing::TempDir() + "kggml-whisper-header-" + name + ".bin";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    // Released Whisper models have 64-wide attention heads.
    const int32_t heads = n_head >= 0 ? n_head : std::max(1, n_state / 64);
    const int32_t values[] = {0x67676d6c, n_vocab, 1500,  n_state,      heads,  n_audio_layer,
                              448,        n_state, heads, n_text_layer, n_mels, 1};
    out.write(reinterpret_cast<const char *>(values), sizeof(values));
    return path;
}

kggml_status init_status(const std::string & path, int32_t heads) {
    kggml_whisper_context_params cp{};
    EXPECT_EQ(kggml_whisper_context_default_params(&cp), KGGML_STATUS_OK);
    cp.alignment_heads = heads;
    kggml_whisper_context * ctx = nullptr;
    const kggml_status s = kggml_whisper_init_from_file(path.c_str(), &cp, &ctx);
    if (s == KGGML_STATUS_OK) {
        kggml_whisper_free(ctx);
    } else {
        EXPECT_EQ(ctx, nullptr);
    }
    return s;
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
/// `heads` resolves on the model at `path` to whisper.cpp's `preset` (and `n_top`) and reports `resolved`.
void expect_resolves(const std::string & path, int32_t heads, whisper_alignment_heads_preset preset, int32_t resolved,
                     int32_t n_top = 0) {
    int32_t out_preset = -1;
    int32_t out_n_top = -1;
    int32_t out_resolved = -1;
    ASSERT_EQ(kggml_whisper_test_resolve_alignment_heads(path.c_str(), heads, &out_preset, &out_n_top, &out_resolved),
              KGGML_STATUS_OK)
        << path << " heads " << heads << ": " << kggml_whisper_last_error();
    EXPECT_EQ(out_preset, static_cast<int32_t>(preset)) << path << " heads " << heads;
    EXPECT_EQ(out_n_top, n_top) << path << " heads " << heads;
    EXPECT_EQ(out_resolved, resolved) << path << " heads " << heads;
}

/// `heads` does not fit the model at `path`: INVALID_ARGUMENT before anything is loaded.
void expect_rejected(const std::string & path, int32_t heads) {
    int32_t preset = -1;
    int32_t n_top = -1;
    int32_t resolved = -1;
    EXPECT_EQ(kggml_whisper_test_resolve_alignment_heads(path.c_str(), heads, &preset, &n_top, &resolved),
              KGGML_STATUS_INVALID_ARGUMENT)
        << path << " heads " << heads;
}
#endif

struct CallbackLog {
    int calls = 0;
    int next_expected = 0;
    bool contiguous = true;
    bool tokens_readable = true;
};

int32_t record_segments(kggml_whisper_state * st, int32_t first, int32_t n_new, void * user_data) {
    auto * log = static_cast<CallbackLog *>(user_data);
    ++log->calls;
    if (first != log->next_expected || n_new <= 0) log->contiguous = false;
    log->next_expected = first + n_new;
    for (int32_t i = first; i < first + n_new; ++i) {
        int32_t n = 0;
        const auto q = kggml_whisper_state_get_segment_token_data(st, i, nullptr, 0, &n);
        if (q != KGGML_STATUS_OK && q != KGGML_STATUS_BUFFER_TOO_SMALL) log->tokens_readable = false;
    }
    return KGGML_STATUS_OK;
}

} // namespace

TEST(Tokens, DefaultsLeaveTimestampsAndDtwOff) {
    kggml_whisper_transcribe_params p{};
    ASSERT_EQ(kggml_whisper_transcribe_default_params(&p), KGGML_STATUS_OK);
    EXPECT_EQ(p.token_timestamps, 0);
    EXPECT_FLOAT_EQ(p.thold_pt, 0.01f);
    EXPECT_FLOAT_EQ(p.thold_ptsum, 0.01f);
    EXPECT_EQ(p.max_len, 0);
    EXPECT_EQ(p.split_on_word, 1);

    kggml_whisper_context_params cp{};
    ASSERT_EQ(kggml_whisper_context_default_params(&cp), KGGML_STATUS_OK);
    EXPECT_EQ(cp.alignment_heads, KGGML_WHISPER_AHEADS_NONE);

    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    int32_t heads = -1;
    ASSERT_EQ(kggml_whisper_get_alignment_heads(ctx.get(), &heads), KGGML_STATUS_OK);
    EXPECT_EQ(heads, KGGML_WHISPER_AHEADS_NONE);
    EXPECT_EQ(kggml_whisper_get_alignment_heads(ctx.get(), nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_get_alignment_heads(nullptr, &heads), KGGML_STATUS_INVALID_ARGUMENT);
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
TEST(Tokens, DefaultParamsKeepWhisperDefaultsByteForByte) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    kggml_whisper_test_full_params w{};
    ASSERT_EQ(kggml_whisper_test_effective_full_params(ctx.get(), nullptr, &w), KGGML_STATUS_OK);
    // whisper_full_default_params(): token timestamps off with its own thresholds, no wrapping, split on tokens.
    EXPECT_EQ(w.token_timestamps, 0);
    EXPECT_FLOAT_EQ(w.thold_pt, 0.01f);
    EXPECT_FLOAT_EQ(w.thold_ptsum, 0.01f);
    EXPECT_EQ(w.max_len, 0);
    EXPECT_EQ(w.split_on_word, 0) << "the kggml default (1) must not leak into a call without timestamps";

    auto p = fast_params();
    p.token_timestamps = 1;
    p.thold_pt = 0.25f;
    p.thold_ptsum = 0.5f;
    ASSERT_EQ(kggml_whisper_test_effective_full_params(ctx.get(), &p, &w), KGGML_STATUS_OK);
    EXPECT_EQ(w.token_timestamps, 1);
    EXPECT_FLOAT_EQ(w.thold_pt, 0.25f);
    EXPECT_FLOAT_EQ(w.thold_ptsum, 0.5f);
    EXPECT_EQ(w.max_len, 0);
    EXPECT_EQ(w.split_on_word, 1);

    p = fast_params();
    p.max_len = 12;
    p.split_on_word = 0;
    ASSERT_EQ(kggml_whisper_test_effective_full_params(ctx.get(), &p, &w), KGGML_STATUS_OK);
    EXPECT_EQ(w.token_timestamps, 1) << "max_len implies token timestamps";
    EXPECT_EQ(w.max_len, 12);
    EXPECT_EQ(w.split_on_word, 0);

    int32_t flash = -1;
    ASSERT_EQ(kggml_whisper_test_flash_attn(ctx.get(), &flash), KGGML_STATUS_OK);
    EXPECT_EQ(flash, 1);
}
#endif

TEST(Tokens, RejectsOutOfRangeTimestampParams) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = speechlike(16000);
    const auto expect_rejected = [&](const kggml_whisper_transcribe_params & p, const char * field) {
        EXPECT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_INVALID_ARGUMENT)
            << field;
        EXPECT_NE(std::string(kggml_whisper_last_error()).find(field), std::string::npos) << kggml_whisper_last_error();
    };
    auto p = fast_params();
    p.max_len = -1;
    expect_rejected(p, "max_len");
    p = fast_params();
    p.thold_pt = 1.5f;
    expect_rejected(p, "thold_pt");
    p = fast_params();
    p.thold_ptsum = std::numeric_limits<float>::quiet_NaN();
    expect_rejected(p, "thold_ptsum");
    p = fast_params();
    p.thold_pt = -0.1f;
    expect_rejected(p, "thold_pt");
}

TEST(Tokens, TokenDataWithoutTimestampsHasNoTimes) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = speechlike();
    const auto p = fast_params();
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    const int32_t n = segment_count(ctx.get());
    ASSERT_GT(n, 0) << "the tiny model is expected to decode at least one segment from this input";
    bool any_text = false;
    for (int32_t i = 0; i < n; ++i) {
        for (const auto & t : context_tokens(ctx.get(), i)) {
            expect_well_formed(t);
            EXPECT_EQ(t.t0_ms, -1) << "heuristic times are not computed without token_timestamps";
            EXPECT_EQ(t.t1_ms, -1);
            EXPECT_EQ(t.dtw_t0_ms, -1) << "no DTW without alignment heads";
            EXPECT_EQ(t.dtw_t1_ms, -1);
            any_text = any_text || (t.flags & KGGML_WHISPER_TOKEN_SPECIAL) == 0;
        }
    }
    EXPECT_TRUE(any_text);
}

TEST(Tokens, TokenTimestampsTimeEveryTextTokenInsideTheBuffer) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = speechlike();
    auto p = fast_params();
    p.token_timestamps = 1;
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    const int32_t n = segment_count(ctx.get());
    ASSERT_GT(n, 0);
    for (int32_t i = 0; i < n; ++i) {
        for (const auto & t : context_tokens(ctx.get(), i)) {
            expect_well_formed(t);
            if ((t.flags & KGGML_WHISPER_TOKEN_SPECIAL) != 0) continue;
            EXPECT_GE(t.t0_ms, 0) << "token " << t.id;
            EXPECT_GE(t.t1_ms, t.t0_ms);
            EXPECT_LE(t.t1_ms, 2000 + 10) << "within the 2 s buffer";
            EXPECT_EQ(t.t0_ms % 10, 0) << "centiseconds converted to milliseconds";
        }
    }
}

TEST(Tokens, BufferTooSmallProtocolAndIndexChecks) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = speechlike();
    const auto p = fast_params();
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK);
    const int32_t n = segment_count(ctx.get());
    ASSERT_GT(n, 0);

    int32_t needed = -1;
    const auto q = kggml_whisper_get_segment_token_data(ctx.get(), 0, nullptr, 0, &needed);
    ASSERT_GT(needed, 0);
    EXPECT_EQ(q, KGGML_STATUS_BUFFER_TOO_SMALL);
    std::vector<kggml_whisper_token> small(static_cast<size_t>(needed - 1));
    int32_t got = -1;
    EXPECT_EQ(kggml_whisper_get_segment_token_data(ctx.get(), 0, small.data(), needed - 1, &got),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(got, needed);
    EXPECT_EQ(kggml_whisper_get_segment_token_data(ctx.get(), 0, small.data(), -1, &got),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_get_segment_token_data(ctx.get(), 0, small.data(), 0, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_get_segment_token_data(ctx.get(), n, nullptr, 0, &got), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(got, 0);
    EXPECT_EQ(kggml_whisper_get_segment_token_data(ctx.get(), -1, nullptr, 0, &got), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_get_segment_token_data(nullptr, 0, nullptr, 0, &got), KGGML_STATUS_INVALID_ARGUMENT);

    // States follow the same protocol, and their tokens match the text-token read-back used for prompts.
    auto st = make_state(ctx.get());
    ASSERT_NE(st, nullptr);
    ASSERT_EQ(kggml_whisper_transcribe_with_state(ctx.get(), st.get(), pcm.data(), pcm.size(), &p, nullptr, 0, nullptr,
                                                  nullptr),
              KGGML_STATUS_OK);
    int32_t sn = -1;
    ASSERT_EQ(kggml_whisper_state_segment_count(st.get(), &sn), KGGML_STATUS_OK);
    ASSERT_GT(sn, 0);
    for (int32_t i = 0; i < sn; ++i) {
        std::vector<int32_t> text_ids;
        for (const auto & t : state_tokens(st.get(), i)) {
            expect_well_formed(t);
            if ((t.flags & KGGML_WHISPER_TOKEN_SPECIAL) == 0) text_ids.push_back(t.id);
        }
        int32_t count = 0;
        const auto tq = kggml_whisper_state_get_segment_tokens(st.get(), i, nullptr, 0, &count);
        ASSERT_TRUE(tq == KGGML_STATUS_OK || tq == KGGML_STATUS_BUFFER_TOO_SMALL);
        std::vector<int32_t> ids(static_cast<size_t>(count));
        ASSERT_EQ(kggml_whisper_state_get_segment_tokens(st.get(), i, ids.data(), count, &count), KGGML_STATUS_OK);
        EXPECT_EQ(ids, text_ids);
    }
    EXPECT_EQ(kggml_whisper_state_get_segment_token_data(st.get(), sn, nullptr, 0, &got),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_state_get_segment_token_data(nullptr, 0, nullptr, 0, &got), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(Tokens, MaxLenResplitsSegments) {
    auto ctx = make_context();
    ASSERT_NE(ctx, nullptr);
    const auto pcm = speechlike();
    auto p = fast_params();
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK);
    const int32_t unsplit = segment_count(ctx.get());

    p.max_len = 4;
    p.split_on_word = 0;
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    const int32_t n = segment_count(ctx.get());
    EXPECT_GE(n, unsplit);
    for (int32_t i = 0; i < n; ++i) {
        kggml_whisper_segment seg{};
        ASSERT_EQ(kggml_whisper_get_segment(ctx.get(), i, &seg), KGGML_STATUS_OK);
        int text_tokens = 0;
        for (const auto & t : context_tokens(ctx.get(), i)) {
            if ((t.flags & KGGML_WHISPER_TOKEN_SPECIAL) == 0) ++text_tokens;
        }
        // whisper.cpp never splits inside a token: a longer segment is one token that is longer on its own.
        EXPECT_TRUE(utf8_chars(seg.text) <= 4 || text_tokens <= 1)
            << "segment " << i << " has " << utf8_chars(seg.text) << " chars in " << text_tokens << " tokens";
    }
}

TEST(Tokens, DtwAutoOnTheTinyModelUsesTheTopDecoderLayerWithoutFlashAttention) {
    auto ctx = make_context(KGGML_WHISPER_AHEADS_AUTO);
    ASSERT_NE(ctx, nullptr);
    int32_t heads = -1;
    ASSERT_EQ(kggml_whisper_get_alignment_heads(ctx.get(), &heads), KGGML_STATUS_OK);
    EXPECT_EQ(heads, KGGML_WHISPER_AHEADS_AUTO) << "the tiny fixture fits no family: N_TOP_MOST is reported as AUTO";
#if defined(KGGML_WHISPER_TEST_HOOKS)
    int32_t flash = -1;
    ASSERT_EQ(kggml_whisper_test_flash_attn(ctx.get(), &flash), KGGML_STATUS_OK);
    EXPECT_EQ(flash, 0) << "DTW forces flash attention off";
#endif

    const auto pcm = speechlike();
    const auto p = fast_params();
    ASSERT_EQ(kggml_whisper_transcribe(ctx.get(), pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    const int32_t n = segment_count(ctx.get());
    ASSERT_GT(n, 0);
    int dtw_timed = 0;
    for (int32_t i = 0; i < n; ++i) {
        for (const auto & t : context_tokens(ctx.get(), i)) {
            expect_well_formed(t);
            if ((t.flags & KGGML_WHISPER_TOKEN_SPECIAL) != 0 || t.dtw_t0_ms < 0) continue;
            ++dtw_timed;
            EXPECT_GE(t.dtw_t1_ms, t.dtw_t0_ms);
        }
    }
    EXPECT_GT(dtw_timed, 0) << "text tokens carry DTW times";
}

TEST(Tokens, ExplicitPresetsMustFitTheModel) {
    const std::string tiny = kggml::test::tiny_model_path();
    EXPECT_EQ(init_status(tiny, KGGML_WHISPER_AHEADS_LARGE_V3), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_whisper_last_error()).find("large-v3"), std::string::npos)
        << kggml_whisper_last_error();
    EXPECT_EQ(init_status(tiny, KGGML_WHISPER_AHEADS_TINY_EN), KGGML_STATUS_INVALID_ARGUMENT)
        << "the tiny fixture is 16 wide, not tiny.en's 384";
    EXPECT_EQ(init_status(tiny, 14), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(init_status(tiny, -1), KGGML_STATUS_INVALID_ARGUMENT);

#if defined(KGGML_WHISPER_TEST_HOOKS)
    // Header-only files, resolved without loading anything (a header-only file may even load as a full-size model).
    const auto base_en = header_only_model("base-en", 51864, 6, 6, 512, 80);
    expect_resolves(base_en, KGGML_WHISPER_AHEADS_BASE_EN, WHISPER_AHEADS_BASE_EN, KGGML_WHISPER_AHEADS_BASE_EN);
    expect_resolves(base_en, KGGML_WHISPER_AHEADS_AUTO, WHISPER_AHEADS_BASE_EN, KGGML_WHISPER_AHEADS_BASE_EN);
    expect_rejected(base_en, KGGML_WHISPER_AHEADS_BASE); // multilingual preset
    expect_rejected(base_en, KGGML_WHISPER_AHEADS_SMALL_EN);

    const auto large_v2 = header_only_model("large-v2", 51865, 32, 32, 1280, 80);
    expect_resolves(large_v2, KGGML_WHISPER_AHEADS_AUTO, WHISPER_AHEADS_LARGE_V2, KGGML_WHISPER_AHEADS_LARGE_V2);
    expect_resolves(large_v2, KGGML_WHISPER_AHEADS_LARGE_V1, WHISPER_AHEADS_LARGE_V1, KGGML_WHISPER_AHEADS_LARGE_V1);
    expect_rejected(large_v2, KGGML_WHISPER_AHEADS_LARGE_V3); // 80 mels

    const auto large_v3 = header_only_model("large-v3", 51866, 32, 32, 1280, 128);
    expect_resolves(large_v3, KGGML_WHISPER_AHEADS_AUTO, WHISPER_AHEADS_LARGE_V3, KGGML_WHISPER_AHEADS_LARGE_V3);
    expect_rejected(large_v3, KGGML_WHISPER_AHEADS_LARGE_V2);
    expect_rejected(large_v3, KGGML_WHISPER_AHEADS_LARGE_V3_TURBO);

    const auto turbo = header_only_model("turbo", 51866, 32, 4, 1280, 128);
    expect_resolves(turbo, KGGML_WHISPER_AHEADS_AUTO, WHISPER_AHEADS_LARGE_V3_TURBO,
                    KGGML_WHISPER_AHEADS_LARGE_V3_TURBO);
    expect_rejected(turbo, KGGML_WHISPER_AHEADS_LARGE_V3);

    // tiny.en's shape with a single decoder head: the preset (heads up to index 5) does not fit, and AUTO uses the
    // top half of the decoder layers instead.
    const auto one_head = header_only_model("tiny-en-one-head", 51864, 4, 4, 384, 80, 1);
    expect_rejected(one_head, KGGML_WHISPER_AHEADS_TINY_EN);
    EXPECT_NE(std::string(kggml_whisper_last_error()).find("1 decoder heads"), std::string::npos)
        << kggml_whisper_last_error();
    expect_resolves(one_head, KGGML_WHISPER_AHEADS_AUTO, WHISPER_AHEADS_N_TOP_MOST, KGGML_WHISPER_AHEADS_AUTO, 2);
    expect_resolves(kggml::test::tiny_model_path(), KGGML_WHISPER_AHEADS_AUTO, WHISPER_AHEADS_N_TOP_MOST,
                    KGGML_WHISPER_AHEADS_AUTO, 1);
#endif
}

TEST(Tokens, HeaderPeekRejectsMissingGarbageAndTruncatedFiles) {
    EXPECT_EQ(init_status(kggml::test::garbage_model_path(), KGGML_WHISPER_AHEADS_AUTO),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(init_status(::testing::TempDir() + "kggml-whisper-no-such-model.bin", KGGML_WHISPER_AHEADS_AUTO),
              KGGML_STATUS_MODEL_LOAD_FAILED);

    const std::string truncated = ::testing::TempDir() + "kggml-whisper-truncated.bin";
    {
        std::ifstream in(kggml::test::tiny_model_path(), std::ios::binary);
        std::vector<char> head(20);
        in.read(head.data(), static_cast<std::streamsize>(head.size()));
        std::ofstream out(truncated, std::ios::binary | std::ios::trunc);
        out.write(head.data(), static_cast<std::streamsize>(head.size()));
    }
    EXPECT_EQ(init_status(truncated, KGGML_WHISPER_AHEADS_AUTO), KGGML_STATUS_MODEL_LOAD_FAILED);

    const auto no_decoder = header_only_model("no-decoder", 51864, 1, 0, 16, 80);
    EXPECT_EQ(init_status(no_decoder, KGGML_WHISPER_AHEADS_AUTO), KGGML_STATUS_MODEL_LOAD_FAILED);
}

TEST(Tokens, NewSegmentCallbackAnnouncesEachSegmentOnceWithDtw) {
    auto ctx = make_context(KGGML_WHISPER_AHEADS_AUTO);
    ASSERT_NE(ctx, nullptr);
    auto st = make_state(ctx.get());
    ASSERT_NE(st, nullptr);
    const auto pcm = speechlike(16000 * 45); // two 30 s encoder windows
    const auto p = fast_params();
    CallbackLog log;
    ASSERT_EQ(kggml_whisper_transcribe_with_state(ctx.get(), st.get(), pcm.data(), pcm.size(), &p, nullptr, 0,
                                                  record_segments, &log),
              KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    int32_t n = -1;
    ASSERT_EQ(kggml_whisper_state_segment_count(st.get(), &n), KGGML_STATUS_OK);
    ASSERT_GT(n, 0);
    EXPECT_GE(log.calls, 1);
    EXPECT_TRUE(log.contiguous) << "every announced range starts where the previous one ended";
    EXPECT_TRUE(log.tokens_readable);
    EXPECT_LE(log.next_expected, n) << "never announces a segment that does not exist";
    EXPECT_GT(log.next_expected, 0);
}
