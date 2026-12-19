// fuzz_chat_template.cpp - libFuzzer target for chat templates (issue #289).
//
// A chat template is untrusted text: it comes from a GGUF downloaded from the internet (tokenizer.chat_template) or
// from a caller's override, and llama.cpp's Jinja engine (common/jinja/) lexes, parses, probes and runs it inside
// kggml_llama. Input layout:
//   byte 0  flags: bit 0 add_generation_prompt; bits 1-2 enable_thinking (0 / 3: -1 undefined, 1: false, 2: true);
//           bit 3 kind KGGML_LLAMA_CHAT_TEMPLATE_BUILTIN (else AUTO); bit 4 pass extra template variables;
//           bits 5-6 role of the fuzzed message (3 = an invalid role).
//   bytes 1-2  u16 little-endian length of the message content (clamped to what follows)
//   then the message content, then the rest of the input is the template source.
// Each input renders a three-message conversation (a system message, a user message, the fuzzed message) with the
// tiny model's vocabulary (BOS "<s>", EOS "</s>").
// Invariants: init returns OK, INVALID_ARGUMENT or OUT_OF_MEMORY, and a failure leaves a last error and no template;
// apply returns the same set (INVALID_ARGUMENT also for the invalid role) and a failure leaves an empty result; on OK
// the result reads back with exactly the reported length, through the BUFFER_TOO_SMALL protocol.
#include "fuzz_fixture.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

namespace f = kggml::llama::fuzz;

namespace {

bool expected(kggml_status s) {
    return s == KGGML_STATUS_OK || s == KGGML_STATUS_INVALID_ARGUMENT || s == KGGML_STATUS_OUT_OF_MEMORY;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    if (size < 3 || size > 65536) {
        return -1; // the real templates in the seed corpus are all below 64 KiB but one; longer inputs add only time
    }
    const uint8_t flags = data[0];
    const size_t msg_len =
        std::min<size_t>(static_cast<size_t>(data[1]) | (static_cast<size_t>(data[2]) << 8), size - 3);
    const std::string content(reinterpret_cast<const char *>(data + 3), msg_len);
    const std::string source(reinterpret_cast<const char *>(data + 3 + msg_len), size - 3 - msg_len);

    const int32_t kind = (flags & 8) != 0 ? KGGML_LLAMA_CHAT_TEMPLATE_BUILTIN : KGGML_LLAMA_CHAT_TEMPLATE_AUTO;
    kggml_llama_chat_template * tmpl = nullptr;
    const kggml_status created =
        kggml_llama_chat_template_init(f::tiny_model(), source.data(), source.size(), kind, &tmpl);
    KGGML_LLAMA_FUZZ_CHECK(expected(created));
    KGGML_LLAMA_FUZZ_CHECK((created == KGGML_STATUS_OK) == (tmpl != nullptr));
    if (tmpl == nullptr) {
        KGGML_LLAMA_FUZZ_CHECK(std::strlen(kggml_llama_last_error()) > 0);
        return 0;
    }
    int32_t is_jinja = -1;
    KGGML_LLAMA_FUZZ_CHECK(kggml_llama_chat_template_is_jinja(tmpl, &is_jinja) == KGGML_STATUS_OK);
    KGGML_LLAMA_FUZZ_CHECK(is_jinja == 0 || is_jinja == 1);
    KGGML_LLAMA_FUZZ_CHECK(kind != KGGML_LLAMA_CHAT_TEMPLATE_BUILTIN || is_jinja == 0);

    static const std::string system = "You are a fuzzer.";
    static const std::string user = "Hello <__media__> world";
    const int32_t role = (flags >> 5) & 3;
    const kggml_llama_chat_message messages[] = {
        {KGGML_LLAMA_CHAT_ROLE_SYSTEM, system.data(), system.size(), nullptr, 0},
        {KGGML_LLAMA_CHAT_ROLE_USER, user.data(), user.size(), nullptr, 0},
        {role == 3 ? 42 : role, content.data(), content.size(), nullptr, 0},
    };
    static const int32_t thinking_of[] = {-1, 0, 1, -1};
    static const std::string variables = R"({"date_string":"26 Jul 2024","tools":[{"type":"function"}],"x":null})";
    const bool with_vars = (flags & 16) != 0;
    size_t length = 0;
    const kggml_status applied = kggml_llama_chat_template_apply(
        tmpl, messages, 3, flags & 1, thinking_of[(flags >> 1) & 3], with_vars ? variables.data() : nullptr,
        with_vars ? variables.size() : 0, &length);
    KGGML_LLAMA_FUZZ_CHECK(expected(applied));
    KGGML_LLAMA_FUZZ_CHECK(role != 3 || applied == KGGML_STATUS_INVALID_ARGUMENT);
    if (applied != KGGML_STATUS_OK) {
        KGGML_LLAMA_FUZZ_CHECK(std::strlen(kggml_llama_last_error()) > 0);
        KGGML_LLAMA_FUZZ_CHECK(length == 0);
    }
    size_t reported = 0;
    const kggml_status probed = kggml_llama_chat_template_result(tmpl, nullptr, 0, &reported);
    KGGML_LLAMA_FUZZ_CHECK(reported == length);
    KGGML_LLAMA_FUZZ_CHECK(probed == (length == 0 ? KGGML_STATUS_OK : KGGML_STATUS_BUFFER_TOO_SMALL));
    if (length > 0) {
        std::string out(length, '\0');
        size_t got = 0;
        KGGML_LLAMA_FUZZ_CHECK(kggml_llama_chat_template_result(tmpl, out.data(), out.size(), &got) == KGGML_STATUS_OK);
        KGGML_LLAMA_FUZZ_CHECK(got == length);
    }
    kggml_llama_chat_template_free(tmpl);
    return 0;
}
