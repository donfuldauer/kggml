// fuzz_sampler.cpp - libFuzzer target for kggml_llama_sampler_params (issue #298).
//
// GenerationOptions / SamplerOptions reach kggml_llama_sampler_create() after the Kotlin checks, but the C ABI is
// public, so every field is fuzzed as raw bits (NaN, infinities, negative counts). Input layout (missing bytes read
// as 0):
//   byte 0 flags: bits 0-1 mirostat (3 is invalid), bit 2 greedy (temperature 0), bit 3 GBNF grammar
//     "root ::= [a-z]+", bits 4-6 how many tokens to sample (0-7), bit 7 NULL DRY breakers (llama.cpp's defaults);
//   16 little-endian float32: temperature, top_p, min_p, repeat_penalty, frequency_penalty, presence_penalty,
//     dry_multiplier, dry_base, xtc_probability, xtc_threshold, typical_p, top_n_sigma, dynatemp_range,
//     dynatemp_exponent, mirostat_tau, mirostat_eta;
//   6 little-endian int32: top_k, repeat_last_n, dry_allowed_length, dry_penalty_last_n, n_top_logprobs,
//     n_logit_bias (at most 32 entries are read);
//   n_logit_bias entries of (int32 token, float32 bias);
//   the rest: DRY sequence breakers separated by NUL bytes (at most 70, so the 64 limit is exercised).
// Invariants: creation returns OK or INVALID_ARGUMENT (with a last error); with a sampler, every sample returns OK with
// an in-vocabulary token (or NATIVE_FAILURE when the grammar admits no token), log-probabilities are readable after
// each sample when requested, and bulk-accepting the sampled tokens returns OK or INVALID_ARGUMENT.
#include "fuzz_fixture.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace f = kggml::llama::fuzz;

namespace {

kggml_llama_context * primed_context() {
    static kggml_llama_context * ctx = [] {
        kggml_llama_context * c = f::new_context();
        const auto prompt = f::letter_prompt(4);
        f::require(kggml_llama_decode(c, prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1), "decode");
        return c;
    }();
    return ctx;
}

/// Reads little-endian values from the input, 0 past its end.
class Reader {
public:
    Reader(const uint8_t * data, size_t size) : data_(data), size_(size) {}

    uint32_t u32() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(byte()) << (8 * i);
        return v;
    }

    int32_t i32() {
        const uint32_t v = u32();
        int32_t out = 0;
        std::memcpy(&out, &v, sizeof(out));
        return out;
    }

    float f32() {
        const uint32_t v = u32();
        float out = 0.0f;
        std::memcpy(&out, &v, sizeof(out));
        return out;
    }

    uint8_t byte() { return pos_ < size_ ? data_[pos_++] : 0; }

    std::string rest() {
        const std::string out(pos_ < size_ ? reinterpret_cast<const char *>(data_ + pos_) : "",
                              size_ - std::min(pos_, size_));
        pos_ = size_;
        return out;
    }

private:
    const uint8_t * data_;
    size_t size_;
    size_t pos_ = 0;
};

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    if (size > 4096) {
        return -1;
    }
    Reader in(data, size);
    const uint8_t flags = in.byte();
    kggml_llama_sampler_params p{};
    f::require(kggml_llama_sampler_default_params(&p), "sampler_default_params");
    p.seed = 1234;
    p.mirostat = flags & 3;
    float * floats[] = {
        &p.temperature,      &p.top_p,          &p.min_p,          &p.repeat_penalty,    &p.frequency_penalty,
        &p.presence_penalty, &p.dry_multiplier, &p.dry_base,       &p.xtc_probability,   &p.xtc_threshold,
        &p.typical_p,        &p.top_n_sigma,    &p.dynatemp_range, &p.dynatemp_exponent, &p.mirostat_tau,
        &p.mirostat_eta};
    for (float * field : floats) *field = in.f32();
    if ((flags & 4) != 0) p.temperature = 0.0f;
    int32_t * ints[] = {&p.top_k, &p.repeat_last_n, &p.dry_allowed_length, &p.dry_penalty_last_n, &p.n_top_logprobs};
    for (int32_t * field : ints) *field = in.i32();
    const int32_t n_bias = in.i32();
    std::vector<kggml_llama_logit_bias> biases;
    for (int32_t i = 0; i < n_bias && i < 32; ++i) {
        const int32_t token = in.i32();
        biases.push_back(kggml_llama_logit_bias{token, in.f32()});
    }
    p.logit_bias = biases.empty() ? nullptr : biases.data();
    p.n_logit_bias = n_bias < 0 ? n_bias : static_cast<int32_t>(biases.size());
    if ((flags & 8) != 0) p.grammar = "root ::= [a-z]+";

    const std::string rest = in.rest();
    std::vector<std::string> breakers;
    for (size_t start = 0; start < rest.size() && breakers.size() < 70;) {
        const size_t end = std::min(rest.find('\0', start), rest.size());
        breakers.push_back(rest.substr(start, end - start));
        start = end + 1;
    }
    std::vector<const char *> breaker_ptrs;
    for (const auto & b : breakers) breaker_ptrs.push_back(b.c_str());
    if ((flags & 128) == 0) {
        p.dry_sequence_breakers = breaker_ptrs.empty() ? nullptr : breaker_ptrs.data();
        p.n_dry_sequence_breakers = static_cast<int32_t>(breaker_ptrs.size());
    }

    kggml_llama_sampler * sampler = nullptr;
    const kggml_status created = kggml_llama_sampler_create(f::tiny_model(), &p, &sampler);
    KGGML_LLAMA_FUZZ_CHECK(created == KGGML_STATUS_OK || created == KGGML_STATUS_INVALID_ARGUMENT);
    KGGML_LLAMA_FUZZ_CHECK((created == KGGML_STATUS_OK) == (sampler != nullptr));
    if (sampler == nullptr) {
        KGGML_LLAMA_FUZZ_CHECK(std::strlen(kggml_llama_last_error()) > 0);
        return 0;
    }
    kggml_llama_context * ctx = primed_context();
    std::vector<kggml_llama_token> sampled;
    const int steps = (flags >> 4) & 7;
    for (int i = 0; i < steps; ++i) {
        kggml_llama_token token = -1;
        const kggml_status s = kggml_llama_sampler_sample(sampler, ctx, -1, &token);
        KGGML_LLAMA_FUZZ_CHECK(s == KGGML_STATUS_OK || s == KGGML_STATUS_NATIVE_FAILURE);
        if (s != KGGML_STATUS_OK) break;
        KGGML_LLAMA_FUZZ_CHECK(token >= 0 && token < kggml::test::kTinyVocab);
        sampled.push_back(token);
        if (p.n_top_logprobs > 0) {
            float logprob = 1.0f;
            kggml_llama_token top[KGGML_LLAMA_MAX_TOP_LOGPROBS];
            float top_lp[KGGML_LLAMA_MAX_TOP_LOGPROBS];
            int32_t count = 0;
            KGGML_LLAMA_FUZZ_CHECK(kggml_llama_sampler_get_logprobs(sampler, 0, &logprob, top, top_lp,
                                                                    KGGML_LLAMA_MAX_TOP_LOGPROBS,
                                                                    &count) == KGGML_STATUS_OK);
            KGGML_LLAMA_FUZZ_CHECK(count == p.n_top_logprobs && logprob <= 0.0f);
        }
    }
    const kggml_status accepted =
        kggml_llama_sampler_accept_tokens(sampler, sampled.data(), static_cast<int32_t>(sampled.size()), 0);
    KGGML_LLAMA_FUZZ_CHECK(accepted == KGGML_STATUS_OK || accepted == KGGML_STATUS_INVALID_ARGUMENT);
    KGGML_LLAMA_FUZZ_CHECK(kggml_llama_sampler_reset(sampler) == KGGML_STATUS_OK);
    kggml_llama_sampler_free(sampler);
    return 0;
}
