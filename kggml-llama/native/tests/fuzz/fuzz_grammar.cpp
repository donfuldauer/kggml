// fuzz_grammar.cpp - libFuzzer target for GBNF constraint strings (issue #204).
//
// A grammar reaches kggml_llama_sampler_create() from LlamaEngine's GBNF / JSON-schema constraints (the Kotlin
// JsonSchemaToGbnf output, or a caller's own GBNF), so it is untrusted text. Input layout: one flags byte, then the
// grammar text (copied to a NUL-terminated string; an embedded NUL ends it early, as it would for a C caller).
//   flags bit 0: grammar_root NULL ("root") or "root" spelled out; bit 1: a non-default start symbol "start";
//   bits 2-4: how many tokens to sample under the grammar (0-7).
// Invariants: creation returns OK or INVALID_ARGUMENT (with a last error); with a sampler, every sample returns OK
// with an in-vocabulary token, or NATIVE_FAILURE when the grammar admits no token; accepting a token the grammar
// rejects returns INVALID_ARGUMENT; reset always succeeds.
#include "fuzz_fixture.hpp"

#include <cstdint>
#include <cstring>
#include <string>

namespace f = kggml::llama::fuzz;

namespace {

kggml_llama_context * primed_context() {
    // Logits of a short prompt, sampled from by every input (sampling does not change them).
    static kggml_llama_context * ctx = [] {
        kggml_llama_context * c = f::new_context();
        const auto prompt = f::letter_prompt(4);
        f::require(kggml_llama_decode(c, prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1), "decode");
        return c;
    }();
    return ctx;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    if (size > 8192) {
        return -1; // a grammar this long adds nothing the parser has not seen at 8 KiB; keeps runs fast
    }
    const uint8_t flags = size > 0 ? data[0] : 0;
    const std::string text(size > 1 ? reinterpret_cast<const char *>(data + 1) : "", size > 1 ? size - 1 : 0);
    const std::string grammar(text.c_str()); // up to the first NUL
    kggml_llama_context * ctx = primed_context();

    kggml_llama_sampler_params p{};
    f::require(kggml_llama_sampler_default_params(&p), "sampler_default_params");
    p.temperature = 0.0f; // greedy: deterministic for the replay tests
    p.grammar = grammar.c_str();
    p.grammar_root = (flags & 2) != 0 ? "start" : ((flags & 1) != 0 ? "root" : nullptr);
    kggml_llama_sampler * sampler = nullptr;
    const kggml_status created = kggml_llama_sampler_create(f::tiny_model(), &p, &sampler);
    KGGML_LLAMA_FUZZ_CHECK(created == KGGML_STATUS_OK || created == KGGML_STATUS_INVALID_ARGUMENT);
    KGGML_LLAMA_FUZZ_CHECK((created == KGGML_STATUS_OK) == (sampler != nullptr));
    if (sampler == nullptr) {
        KGGML_LLAMA_FUZZ_CHECK(std::strlen(kggml_llama_last_error()) > 0);
        return 0;
    }
    const int steps = (flags >> 2) & 7;
    for (int i = 0; i < steps; ++i) {
        kggml_llama_token token = -1;
        const kggml_status s = kggml_llama_sampler_sample(sampler, ctx, -1, &token);
        KGGML_LLAMA_FUZZ_CHECK(s == KGGML_STATUS_OK || s == KGGML_STATUS_NATIVE_FAILURE);
        if (s != KGGML_STATUS_OK) {
            break;
        }
        KGGML_LLAMA_FUZZ_CHECK(token >= 0 && token < kggml::test::kTinyVocab);
    }
    // Force-feeding a token: admitted or rejected, never anything else.
    const auto forced = static_cast<kggml_llama_token>(kggml::test::kTinyLetterBase + flags % 26);
    const kggml_status accepted = kggml_llama_sampler_accept(sampler, forced, 1);
    KGGML_LLAMA_FUZZ_CHECK(accepted == KGGML_STATUS_OK || accepted == KGGML_STATUS_INVALID_ARGUMENT);
    KGGML_LLAMA_FUZZ_CHECK(kggml_llama_sampler_reset(sampler) == KGGML_STATUS_OK);
    kggml_llama_sampler_free(sampler);
    return 0;
}
