// fuzz_fixture.hpp - the tiny model / context / projector shared by the kggml-llama fuzz targets (issue #204).
//
// Each target loads the generated tiny GGUF fixtures (tests/tiny_model.cpp: nothing is committed) once per process
// and keeps them for every input; a setup failure aborts, since no input could be tested without them.
#pragma once

#include "../tiny_model.hpp"
#include "kggml_llama.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace kggml::llama::fuzz {

/// A setup step that must succeed: print the error and abort (libFuzzer reports it as a crash of every input).
inline void require(kggml_status status, const char * what) {
    if (status != KGGML_STATUS_OK) {
        std::fprintf(stderr, "fuzz setup failed: %s: status %d: %s\n", what, static_cast<int>(status),
                     kggml_llama_last_error());
        std::abort();
    }
}

inline kggml_llama_model * tiny_model() {
    static kggml_llama_model * model = [] {
        kggml_llama_model * m = nullptr;
        require(kggml_llama_model_load(kggml::test::tiny_model_path().c_str(), nullptr, &m), "model_load");
        return m;
    }();
    return model;
}

/// A small two-sequence context (sequence ids 0 and 1).
inline kggml_llama_context * new_context() {
    kggml_llama_context_params p{};
    require(kggml_llama_context_default_params(&p), "context_default_params");
    p.n_ctx = 128;
    p.n_batch = 16;
    p.n_seq_max = 2;
    p.n_threads = 1;
    kggml_llama_context * c = nullptr;
    require(kggml_llama_context_create(tiny_model(), &p, &c), "context_create");
    return c;
}

/// Deterministic prompt of `n` tokens (BOS, then letters).
inline std::vector<kggml_llama_token> letter_prompt(int32_t n) {
    std::vector<kggml_llama_token> t{kggml::test::kTinyBos};
    for (int32_t i = 1; i < n; ++i) {
        t.push_back(kggml::test::kTinyLetterBase + (i * 7) % 26);
    }
    return t;
}

/// A violated invariant is a finding: print it and abort so libFuzzer saves the input.
#define KGGML_LLAMA_FUZZ_CHECK(cond)                                                                                   \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::fprintf(stderr, "%s:%d: invariant failed: %s (last error: %s)\n", __FILE__, __LINE__, #cond,          \
                         kggml_llama_last_error());                                                                    \
            std::abort();                                                                                              \
        }                                                                                                              \
    } while (0)

} // namespace kggml::llama::fuzz
