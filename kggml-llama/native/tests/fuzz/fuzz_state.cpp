// fuzz_state.cpp - libFuzzer target for KV-cache snapshot restore (issue #204).
//
// LlamaEngine restores session snapshots an app may have persisted (KV-cache state bytes), so
// kggml_llama_state_load() must reject corrupt, truncated or foreign data instead of reading out of bounds.
// Input layout: one byte whose low two bits select the scope (whole context, sequence 0, sequence 1, or the
// out-of-range sequence 7) and whose bit 2 selects the context (0: F16 KV cache on the tiny model, 1: Q8_0 KV cache on
// its head-32 variant, #295), then the state bytes. Invariants: load returns OK or INVALID_ARGUMENT; afterwards the context is still usable:
// clearing the memory and decoding a fresh prompt succeeds and yields logits.
#include "fuzz_fixture.hpp"

#include <cstdint>
#include <vector>

namespace f = kggml::llama::fuzz;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    static kggml_llama_context * f16 = f::new_context();
    static kggml_llama_context * q8_0 = f::new_context(true);
    static const std::vector<kggml_llama_token> prompt = f::letter_prompt(3);
    if (size > (1u << 20)) {
        return -1; // the tiny context's states are a few KiB
    }
    static const int32_t kScopes[] = {-1, 0, 1, 7};
    const int32_t seq = size > 0 ? kScopes[data[0] % 4] : -1;
    kggml_llama_context * ctx = size > 0 && (data[0] & 4) != 0 ? q8_0 : f16;
    const uint8_t * state = size > 1 ? data + 1 : nullptr;
    const size_t state_size = size > 1 ? size - 1 : 0;

    const kggml_status loaded = kggml_llama_state_load(ctx, seq, state, state_size);
    KGGML_LLAMA_FUZZ_CHECK(loaded == KGGML_STATUS_OK || loaded == KGGML_STATUS_INVALID_ARGUMENT);
    if (seq == 7 || state == nullptr) {
        KGGML_LLAMA_FUZZ_CHECK(loaded == KGGML_STATUS_INVALID_ARGUMENT);
    }

    // The context survives whatever was loaded.
    KGGML_LLAMA_FUZZ_CHECK(kggml_llama_memory_clear(ctx) == KGGML_STATUS_OK);
    KGGML_LLAMA_FUZZ_CHECK(kggml_llama_decode(ctx, prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1) ==
                           KGGML_STATUS_OK);
    const float * logits = nullptr;
    int32_t n = 0;
    KGGML_LLAMA_FUZZ_CHECK(kggml_llama_get_logits(ctx, &logits, &n) == KGGML_STATUS_OK);
    KGGML_LLAMA_FUZZ_CHECK(logits != nullptr && n == kggml::test::kTinyVocab);
    return 0;
}
