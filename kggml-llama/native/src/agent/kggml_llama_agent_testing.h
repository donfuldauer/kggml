/*
 * kggml_llama_agent_testing.h - INTERNAL fault-injection and introspection hooks for the kggml_llama_agent test suite.
 *
 * Only compiled in when KGGML_LLAMA_AGENT_TEST_HOOKS is ON (with KGGML_LLAMA_BUILD_TESTS). Release and packaging
 * builds never export these symbols. Not part of the public include/ directory.
 */
#ifndef KGGML_LLAMA_AGENT_TESTING_H
#define KGGML_LLAMA_AGENT_TESTING_H

#include "kggml_llama_agent.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Arms a one-shot fault (a kggml_llama_test_fault value): the next guarded kggml_llama_agent_* call throws it. */
KGGML_LLAMA_AGENT_API void kggml_llama_agent_test_inject_fault(int32_t fault);

/** Number of kggml_llama_agent templates and sessions currently alive. */
KGGML_LLAMA_AGENT_API int64_t kggml_llama_agent_test_live_objects(void);

/**
 * Templates from `source_len` bytes of Jinja `source` without a model (as llama.cpp's own chat tests do): `bos` / `eos`
 * are the BOS / EOS texts (NULL: ""), and the `n_specials` `specials` texts stand for the vocabulary's special tokens
 * (fake token ids), so token-aware formats such as gpt-oss's channels parse. Sessions created from them have no
 * vocabulary: feed them with kggml_llama_agent_test_session_feed_text().
 */
KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_test_templates_init_source(
    const char * source, size_t source_len, const char * bos, const char * eos, const char * const * specials,
    int32_t n_specials, kggml_llama_agent_templates ** out_templates);

/**
 * kggml_llama_agent_session_feed() with `text_len` bytes of reply text instead of tokens: the texts of the templates'
 * specials become their fake tokens, everything else plain text.
 */
KGGML_LLAMA_AGENT_API kggml_status kggml_llama_agent_test_session_feed_text(kggml_llama_agent_session * session,
                                                                            const char * text, size_t text_len,
                                                                            int32_t is_final,
                                                                            size_t * out_reasoning_length,
                                                                            size_t * out_content_length);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_LLAMA_AGENT_TESTING_H */
