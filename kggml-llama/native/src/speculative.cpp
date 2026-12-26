// speculative.cpp - speculative decoding of kggml_llama (#299): a draft model proposes tokens greedily, the target
// verifies them in one batched decode with the caller's own sampler.
//
// This is llama.cpp's DRAFT_SIMPLE scheme (common/speculative.cpp, examples/speculative-simple/speculative-simple.cpp
// at the pinned commit) written against libllama directly: kggml does not build common/, whose common_sampler could
// not use kggml's sampler (grammar, penalties, the #298 log-probability records). The vocabulary check is a port of
// common_speculative_are_compatible() with the same constants; the KV handling follows speculative-simple (decode
// [id_last, draft...] with logits for every position, accept with sample-and-accept-n semantics, drop the rejected
// tail with llama_memory_seq_rm). Recurrent / hybrid memories, which cannot drop a tail, are rejected instead of
// using upstream's checkpoints.
#include "compute_lock.hpp"
#include "guard.hpp"
#include "internal.hpp"

#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_testing.h"
#endif

#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using kggml::llama::fail;
using kggml::llama::guarded;

struct kggml_llama_speculative {
    kggml::llama::LiveCounter live;
    kggml_llama_context * target = nullptr;
    kggml_llama_context * draft = nullptr;
    int32_t n_draft_max = 3;
    float p_min = 0.0f;
    std::vector<llama_token> target_history; // the target's sequence 0, as synced and extended by the steps
    std::vector<llama_token> draft_history;  // what the draft's sequence 0 holds while draft->drafted_by is this
    std::vector<llama_token> want;           // scratch: target history + pending
    std::vector<llama_token> batch;          // scratch: [pending, drafts...]
    bool drafting = true;                    // false after a draft failure, until the next sync
#if defined(KGGML_LLAMA_TEST_HOOKS)
    int32_t fail_draft_decodes = 0; // kggml_llama_test_speculative_fail_draft()
#endif

    kggml_llama_speculative() = default;
    kggml_llama_speculative(const kggml_llama_speculative &) = delete;
    kggml_llama_speculative & operator=(const kggml_llama_speculative &) = delete;
    kggml_llama_speculative(kggml_llama_speculative &&) = delete;
    kggml_llama_speculative & operator=(kggml_llama_speculative &&) = delete;
    ~kggml_llama_speculative() {
        if (draft == nullptr) return;
        if (draft->drafted_by == this) draft->drafted_by = nullptr;
        // Another object may have linked the draft to its own target since: leave that link alone.
        const std::atomic<bool> * own = &target->abort;
        static_cast<void>(draft->linked_abort.compare_exchange_strong(own, nullptr, std::memory_order_release,
                                                                      std::memory_order_relaxed));
    }

    /// Makes the draft stop on the target's abort flag. Repeated by every call that decodes on the draft: objects may
    /// share a draft context, and the last one freed or created decides the link otherwise.
    void link_abort() const noexcept { draft->linked_abort.store(&target->abort, std::memory_order_release); }
};

namespace kggml::llama {
namespace {

// common/speculative.cpp: SPEC_VOCAB_MAX_SIZE_DIFFERENCE, SPEC_VOCAB_CHECK_START_TOKEN_ID.
constexpr int32_t kVocabMaxSizeDifference = 128;
constexpr int32_t kVocabCheckStartTokenId = 5;

// The draft property kggml_llama_test_speculative_perturb() changes (KGGML_LLAMA_TEST_SPEC_PERTURB_* values).
enum Perturb : int32_t {
    PERTURB_NONE = 0,
    PERTURB_VOCAB_TYPE = 1,
    PERTURB_ADD_BOS = 2,
    PERTURB_BOS = 3,
    PERTURB_ADD_EOS = 4,
    PERTURB_SIZE = 5,
    PERTURB_TEXT = 6,
    PERTURB_RECURRENT = 7,
};

#if defined(KGGML_LLAMA_TEST_HOOKS)
std::atomic<int32_t> g_perturb{PERTURB_NONE};
#endif

int32_t perturbation() noexcept {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    return g_perturb.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}

/// Why `draft` cannot draft for `target` (common_speculative_are_compatible(), common/speculative.cpp at the pinned
/// llama.cpp), or "" when it can. The test hook perturbs the draft's view of one property.
std::string vocab_incompatibility(const llama_vocab * vt, const llama_vocab * vd) {
    const int32_t perturb = perturbation();
    const auto type_t = static_cast<int32_t>(llama_vocab_type(vt));
    const int32_t type_d = static_cast<int32_t>(llama_vocab_type(vd)) + (perturb == PERTURB_VOCAB_TYPE ? 1 : 0);
    if (type_t != type_d) {
        return "vocabulary types differ (target " + std::to_string(type_t) + ", draft " + std::to_string(type_d) + ")";
    }
    const bool add_bos_t = llama_vocab_get_add_bos(vt);
    const bool add_bos_d = llama_vocab_get_add_bos(vd) != (perturb == PERTURB_ADD_BOS);
    const llama_token bos_t = llama_vocab_bos(vt);
    const llama_token bos_d = llama_vocab_bos(vd) + (perturb == PERTURB_BOS ? 1 : 0);
    if (add_bos_t != add_bos_d || (add_bos_t && bos_t != bos_d)) {
        return "BOS tokens differ (add_bos " + std::to_string(add_bos_t ? 1 : 0) + " / " +
               std::to_string(add_bos_d ? 1 : 0) + ", id " + std::to_string(bos_t) + " / " + std::to_string(bos_d) +
               ")";
    }
    const bool add_eos_t = llama_vocab_get_add_eos(vt);
    const bool add_eos_d = llama_vocab_get_add_eos(vd) != (perturb == PERTURB_ADD_EOS);
    const llama_token eos_t = llama_vocab_eos(vt);
    const llama_token eos_d = llama_vocab_eos(vd);
    if (add_eos_t != add_eos_d || (add_eos_t && eos_t != eos_d)) {
        return "EOS tokens differ (add_eos " + std::to_string(add_eos_t ? 1 : 0) + " / " +
               std::to_string(add_eos_d ? 1 : 0) + ", id " + std::to_string(eos_t) + " / " + std::to_string(eos_d) +
               ")";
    }
    const int32_t n_t = llama_vocab_n_tokens(vt);
    const int32_t n_d = llama_vocab_n_tokens(vd) + (perturb == PERTURB_SIZE ? kVocabMaxSizeDifference + 1 : 0);
    if (std::abs(n_t - n_d) > kVocabMaxSizeDifference) {
        return "vocabulary sizes differ by more than " + std::to_string(kVocabMaxSizeDifference) + " (target " +
               std::to_string(n_t) + ", draft " + std::to_string(n_d) + ")";
    }
    const int32_t n_common = std::min(n_t, llama_vocab_n_tokens(vd));
    for (int32_t i = kVocabCheckStartTokenId; i < n_common; ++i) {
        const char * text_t = llama_vocab_get_text(vt, i);
        const char * text_d = llama_vocab_get_text(vd, i);
        const bool differs = text_t == nullptr || text_d == nullptr || std::strcmp(text_t, text_d) != 0 ||
                             (perturb == PERTURB_TEXT && i == kVocabCheckStartTokenId);
        if (differs) return "the text of token " + std::to_string(i) + " differs";
    }
    return {};
}

/// True when `model`'s memory cannot remove the end of a sequence (recurrent or hybrid).
bool lacks_partial_removal(const llama_model * model, bool forced) {
    return forced || llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
}

/// Empties the draft's sequence 0 and history (after a draft failure, whose partial state is unknown).
void reset_draft(kggml_llama_speculative * spec) noexcept {
    try {
        clear_memory_data(spec->draft);
    } catch (...) { // NOLINT(bugprone-empty-catch): best effort, the next sync starts over anyway
    }
    spec->draft->logits_valid = false;
    spec->draft->outputs_count = 0;
    spec->draft_history.clear();
}

/// Drops positions >= `keep` of sequence 0 of `context`; clears the whole memory if a partial removal is refused.
void truncate_seq0(kggml_llama_context * context, size_t keep) {
    llama_memory_t memory = llama_get_memory(context->ctx);
    const bool removed = [&] {
        const ComputeLock lock = memory_lock(context);
        return llama_memory_seq_rm(memory, 0, static_cast<llama_pos>(keep), -1);
    }();
    if (!removed) clear_memory_data(context);
    context->logits_valid = false;
    context->outputs_count = 0;
}

/// decode_tokens() on the draft, with the forced failures of the test hook.
kggml_status draft_decode(kggml_llama_speculative * spec, const llama_token * tokens, int32_t n, int32_t pos0,
                          DecodeOutputs outputs) {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    if (spec->fail_draft_decodes > 0) {
        --spec->fail_draft_decodes;
        return fail(KGGML_STATUS_NATIVE_FAILURE, "injected draft decode failure (test hook)");
    }
#endif
    const kggml_status s = decode_tokens(spec->draft, tokens, n, pos0, 0, outputs);
    if (s == KGGML_STATUS_OK) spec->draft->shift_pending = false;
    return s;
}

/// Brings the draft's sequence 0 to `want`, reusing the common prefix; with `logits` the last token's logits are
/// computed (at least that token is decoded). CANCELLED leaves the draft at the prefix it kept; any other failure is
/// returned for the caller to turn drafting off.
kggml_status catch_up(kggml_llama_speculative * spec, const std::vector<llama_token> & want, bool logits) {
    auto & have = spec->draft_history;
    if (spec->draft->drafted_by != spec) {
        // First use, or another object sharing the draft context used it since: sequence 0 is not this history.
        have.clear();
        truncate_seq0(spec->draft, 0);
        spec->draft->drafted_by = spec;
    }
    size_t keep = 0;
    const size_t common = std::min(have.size(), want.size());
    while (keep < common && have[keep] == want[keep]) ++keep;
    if (logits && keep == want.size() && keep > 0) --keep; // logits are not part of the KV cache
    if (keep < have.size()) {
        truncate_seq0(spec->draft, keep);
        // `keep` positions are left, or none when the memory refused the partial removal and was cleared
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(spec->draft->ctx), 0);
        const size_t held = pos_max < 0 ? 0 : static_cast<size_t>(pos_max) + 1;
        have.resize(std::min(keep, held));
        keep = have.size();
    }
    const auto n = static_cast<int32_t>(want.size() - keep);
    if (n == 0) return KGGML_STATUS_OK;
    if (want.size() > static_cast<size_t>(usable_positions(spec->draft))) {
        return fail(KGGML_STATUS_NATIVE_FAILURE, "the history does not fit the draft context");
    }
    const int32_t n_vocab_d = llama_vocab_n_tokens(spec->draft->owner->vocab);
    for (size_t i = keep; i < want.size(); ++i) {
        if (want[i] < 0 || want[i] >= n_vocab_d) {
            return fail(KGGML_STATUS_NATIVE_FAILURE, "a target token is outside the draft's vocabulary");
        }
    }
    const kggml_status s = draft_decode(spec, want.data() + keep, n, static_cast<int32_t>(keep),
                                        logits ? DecodeOutputs::LAST : DecodeOutputs::NONE);
    if (s != KGGML_STATUS_OK) {
        if (s == KGGML_STATUS_CANCELLED) {
            try {
                truncate_seq0(spec->draft, keep); // drop the partial batch, keep the prefix
            } catch (...) {                       // NOLINT(bugprone-empty-catch): reset below
                reset_draft(spec);
            }
        }
        return s;
    }
    have.assign(want.begin(), want.end());
    return KGGML_STATUS_OK;
}

/// The draft's greedy choice after its last decode: the most likely token (lowest id on ties) and its softmax
/// probability.
bool draft_argmax(kggml_llama_context * draft, llama_token & out_token, float & out_prob) {
    const float * logits = llama_get_logits_ith(draft->ctx, -1);
    if (logits == nullptr) return false;
    const int32_t n_vocab = llama_vocab_n_tokens(draft->owner->vocab);
    int32_t best = -1;
    float max_logit = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (!std::isnan(logits[i]) && (best < 0 || logits[i] > max_logit)) {
            best = i;
            max_logit = logits[i];
        }
    }
    if (best < 0 || !std::isfinite(max_logit)) return false;
    double sum = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (!std::isnan(logits[i])) sum += std::exp(static_cast<double>(logits[i]) - max_logit);
    }
    out_token = best;
    out_prob = static_cast<float>(1.0 / sum);
    return true;
}

/// Proposes up to `k` tokens after `spec->want` (history + pending) into `drafts`. CANCELLED is returned; any other
/// failure turns drafting off and keeps the drafts proposed so far.
kggml_status propose(kggml_llama_speculative * spec, int32_t k, std::vector<llama_token> & drafts) {
    drafts.clear();
    if (k <= 0 || !spec->drafting) return KGGML_STATUS_OK;
    if (const auto s = catch_up(spec, spec->want, true); s != KGGML_STATUS_OK) {
        if (s == KGGML_STATUS_CANCELLED) return s;
        reset_draft(spec);
        spec->drafting = false;
        return KGGML_STATUS_OK;
    }
    const llama_vocab * vd = spec->draft->owner->vocab;
    const int32_t n_vocab_t = llama_vocab_n_tokens(spec->target->owner->vocab);
    while (static_cast<int32_t>(drafts.size()) < k) {
        llama_token token = -1;
        float prob = 0.0f;
        if (!draft_argmax(spec->draft, token, prob)) break;
        if (prob < spec->p_min || llama_vocab_is_eog(vd, token) || token >= n_vocab_t) break;
        drafts.push_back(token);
        if (static_cast<int32_t>(drafts.size()) == k) break; // the last draft is never decoded on the draft
        const auto pos = static_cast<int32_t>(spec->draft_history.size());
        if (pos + 1 > usable_positions(spec->draft)) break;
        const kggml_status s = draft_decode(spec, &token, 1, pos, DecodeOutputs::LAST);
        if (s == KGGML_STATUS_CANCELLED) {
            truncate_seq0(spec->draft, spec->draft_history.size());
            return s;
        }
        if (s != KGGML_STATUS_OK) {
            reset_draft(spec);
            spec->drafting = false;
            break;
        }
        spec->draft_history.push_back(token);
    }
    return KGGML_STATUS_OK;
}

kggml_status check_spec(const kggml_llama_speculative * spec) noexcept {
    if (spec == nullptr || spec->target == nullptr || spec->draft == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "spec is NULL");
    }
    return KGGML_STATUS_OK;
}

} // namespace
} // namespace kggml::llama

extern "C" {

KGGML_LLAMA_API kggml_status kggml_llama_speculative_create(kggml_llama_context * target, kggml_llama_context * draft,
                                                            const kggml_llama_speculative_params * params,
                                                            kggml_llama_speculative ** out_spec) {
    return guarded(__func__, [&]() -> kggml_status {
        if (out_spec == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_spec is NULL");
        *out_spec = nullptr;
        if (const auto s = kggml::llama::check_context(target); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::llama::check_context(draft); s != KGGML_STATUS_OK) return s;
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        if (target == draft) return fail(KGGML_STATUS_INVALID_ARGUMENT, "target and draft are the same context");
        if (params->n_draft_max < 1 || params->n_draft_max > KGGML_LLAMA_SPECULATIVE_MAX_DRAFT) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("n_draft_max must be in 1.." + std::to_string(KGGML_LLAMA_SPECULATIVE_MAX_DRAFT) + ", was " +
                         std::to_string(params->n_draft_max))
                            .c_str());
        }
        if (std::isnan(params->p_min) || params->p_min < 0.0f || params->p_min > 1.0f) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "p_min must be in 0..1");
        }
        if (target->n_seq_max != 1 || draft->n_seq_max != 1) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "speculative decoding needs contexts of one sequence (n_seq_max = 1)");
        }
        if (const auto n_batch = static_cast<int32_t>(llama_n_batch(draft->ctx)); n_batch < params->n_draft_max + 1) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("the draft context's n_batch (" + std::to_string(n_batch) + ") is below n_draft_max + 1 (" +
                         std::to_string(params->n_draft_max + 1) + ")")
                            .c_str());
        }
        if (target->embeddings || draft->embeddings) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "speculative decoding needs generation contexts (embeddings = 0)");
        }
        const bool forced = kggml::llama::perturbation() == kggml::llama::PERTURB_RECURRENT;
        if (kggml::llama::lacks_partial_removal(target->owner->model, false) ||
            kggml::llama::lacks_partial_removal(draft->owner->model, forced)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "speculative decoding needs a transformer target and draft (recurrent / hybrid memory cannot "
                        "drop a rejected tail)");
        }
        const std::string why = kggml::llama::vocab_incompatibility(target->owner->vocab, draft->owner->vocab);
        if (!why.empty()) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("draft model vocabulary is incompatible with the target: " + why).c_str());
        }
        auto spec = std::make_unique<kggml_llama_speculative>();
        spec->target = target;
        spec->n_draft_max = params->n_draft_max;
        spec->p_min = params->p_min;
        spec->draft = draft;
        spec->link_abort();
        *out_spec = spec.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API void kggml_llama_speculative_free(kggml_llama_speculative * spec) {
    try {
        delete spec; // NOLINT(cppcoreguidelines-owning-memory): the C ABI hands out owning raw pointers
    } catch (...) {  // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
    }
}

KGGML_LLAMA_API kggml_status kggml_llama_speculative_sync(kggml_llama_speculative * spec,
                                                          const kggml_llama_token * tokens, int32_t n_tokens) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_spec(spec); s != KGGML_STATUS_OK) return s;
        if (n_tokens < 0 || (n_tokens > 0 && tokens == nullptr)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_tokens must be >= 0, and tokens non-NULL when it is > 0");
        }
        spec->link_abort();
        spec->target_history.assign(tokens, tokens + n_tokens);
        spec->drafting = true;
        const kggml_status s = kggml::llama::catch_up(spec, spec->target_history, false);
        if (s == KGGML_STATUS_OK || s == KGGML_STATUS_CANCELLED) return s;
        kggml::llama::reset_draft(spec);
        spec->drafting = false;
        kggml::llama::clear_last_error();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_speculative_step(kggml_llama_speculative * spec, kggml_llama_sampler * sampler,
                                                          kggml_llama_token pending, int32_t n_past, int32_t n_max_out,
                                                          kggml_llama_token * out_tokens, int32_t out_capacity,
                                                          int32_t * out_count, int32_t * out_drafted) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_spec(spec); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::llama::check_live_sampler(sampler); s != KGGML_STATUS_OK) return s;
        if (out_tokens == nullptr || out_count == nullptr || out_drafted == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_tokens / out_count / out_drafted is NULL");
        }
        *out_count = 0;
        *out_drafted = 0;
        kggml_llama_context * target = spec->target;
        if (n_past < 0 || static_cast<size_t>(n_past) > spec->target_history.size()) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("n_past " + std::to_string(n_past) + " out of range [0, " +
                                                        std::to_string(spec->target_history.size()) + "]")
                                                           .c_str());
        }
        if (n_max_out < 1) return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_max_out must be >= 1");
        const int32_t n_vocab_t = llama_vocab_n_tokens(target->owner->vocab);
        if (pending < 0 || pending >= n_vocab_t) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("pending token " + std::to_string(pending) + " out of range").c_str());
        }
        const int32_t n_ctx = kggml::llama::usable_positions(target);
        if (n_past + 1 > n_ctx) return fail(KGGML_STATUS_BUFFER_TOO_SMALL, "the context is full");
        const auto n_batch = static_cast<int32_t>(llama_n_batch(target->ctx));
        const int32_t k_max = std::min({spec->n_draft_max, n_max_out - 1, n_ctx - n_past - 2, n_batch - 1,
                                        static_cast<int32_t>(target->n_outputs_max) - 1});
        const int32_t needed = std::min(n_max_out, spec->n_draft_max + 1);
        if (out_capacity < needed) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("out_capacity must be >= " + std::to_string(needed)).c_str());
        }

        spec->link_abort();
        spec->target_history.resize(static_cast<size_t>(n_past));
        spec->want.assign(spec->target_history.begin(), spec->target_history.end());
        spec->want.push_back(pending);
        std::vector<llama_token> drafts;
        if (const auto s = kggml::llama::propose(spec, std::max(k_max, 0), drafts); s != KGGML_STATUS_OK) return s;
        const auto k = static_cast<int32_t>(drafts.size());

        // Verify: [pending, drafts...] at n_past.., logits for every position.
        spec->batch.assign(1, pending);
        spec->batch.insert(spec->batch.end(), drafts.begin(), drafts.end());
        kggml::llama::truncate_seq0(target, static_cast<size_t>(n_past));
        const auto roll_back = [&]() noexcept {
            try {
                kggml::llama::truncate_seq0(target, static_cast<size_t>(n_past));
            } catch (...) { // NOLINT(bugprone-empty-catch): best effort, the original failure is reported
            }
        };
        kggml_status s = KGGML_STATUS_OK;
        try {
            s = kggml::llama::decode_tokens(target, spec->batch.data(), k + 1, n_past, 0,
                                            kggml::llama::DecodeOutputs::ALL);
        } catch (...) {
            roll_back();
            throw;
        }
        if (s != KGGML_STATUS_OK) {
            roll_back();
            return s;
        }
        target->shift_pending = false;

        // Accept: sample at output i until a sample differs from draft i + 1 (or ends the generation).
        kggml::llama::clear_sample_records(sampler);
        const llama_vocab * vt = target->owner->vocab;
        int32_t m = 0;
        for (int32_t i = 0; i <= k; ++i) {
            llama_token token = -1;
            if (const auto st = kggml::llama::sample_into(sampler, target, i, &token); st != KGGML_STATUS_OK) {
                if (i > 0) {
                    // Samples 0 .. i - 1 are already accepted into the sampler (grammar, penalties): deliver them, as
                    // plain decoding would. The last one is the next `pending`, so it is not kept in the cache, and
                    // the next step samples after it and reports this failure.
                    m = i - 1;
                    kggml::llama::clear_last_error();
                    break;
                }
                roll_back();
                return st;
            }
            out_tokens[i] = token;
            *out_count = i + 1;
            if (i < k && token == drafts[static_cast<size_t>(i)] && !llama_vocab_is_eog(vt, token)) {
                ++m;
                continue;
            }
            break;
        }
        // Keep pending and the m accepted drafts.
        kggml::llama::truncate_seq0(target, static_cast<size_t>(n_past) + static_cast<size_t>(m) + 1);
        spec->target_history.push_back(pending);
        spec->target_history.insert(spec->target_history.end(), drafts.begin(), drafts.begin() + m);
        *out_drafted = k;
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------
// Test hooks
// ---------------------------------------------------------------------------------------------------------

#if defined(KGGML_LLAMA_TEST_HOOKS)

KGGML_LLAMA_API void kggml_llama_test_speculative_perturb(int32_t what) {
    kggml::llama::g_perturb.store(what, std::memory_order_relaxed);
}

KGGML_LLAMA_API kggml_status kggml_llama_test_speculative_fail_draft(kggml_llama_speculative * spec, int32_t n) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_spec(spec); s != KGGML_STATUS_OK) return s;
        spec->fail_draft_decodes = std::max(n, 0);
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_test_speculative_drafting(const kggml_llama_speculative * spec,
                                                                   int32_t * out_drafting,
                                                                   int32_t * out_draft_history) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_spec(spec); s != KGGML_STATUS_OK) return s;
        if (out_drafting == nullptr || out_draft_history == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out pointer is NULL");
        }
        *out_drafting = spec->drafting ? 1 : 0;
        *out_draft_history = static_cast<int32_t>(spec->draft_history.size());
        return KGGML_STATUS_OK;
    });
}

#endif

} // extern "C"
