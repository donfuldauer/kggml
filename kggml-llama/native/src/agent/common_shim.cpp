// common_shim.cpp - the few functions of llama.cpp's common/common.cpp, common/sampling.cpp and common/log.cpp that
// its chat layer (common/chat*.cpp, peg-parser.cpp, json-schema-to-grammar.cpp, parsers/) calls (#407).
//
// Those three files are not compiled into the agent add-on: common.cpp includes llama.cpp's internal src/llama-ext.h
// and pulls in model loading, speculative decoding, downloads and file locks; sampling.cpp the whole sampler stack;
// log.cpp a logging thread. The chat layer needs only the string helpers, tokenization through the public vocabulary
// API, two sampling-parameter helpers and the logging entry points, so this file defines exactly those (the set is the
// chat layer's undefined symbols at the pinned llama.cpp b12816, 7b74cb92d). Each definition cites the upstream
// lines it reproduces. Logging is off: the add-on never writes to stderr (an app reads failures from
// kggml_llama_agent_last_error()). Hidden like the rest of the add-on.
#include "common.h"
#include "log.h"
#include "sampling.h"

#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <climits>
#include <cstdarg>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__clang__) && !defined(__GNUC__)
// Clang targeting the MSVC ABI (Windows arm64) defines no __GNUC__, so common.h's LLAMA_COMMON_ATTRIBUTE_FORMAT is
// empty there and -Wmissing-format-attribute flags the vsnprintf calls below: redeclare it with the attribute.
// NOLINTNEXTLINE(cert-dcl50-cpp): the variadic signature common/common.h declares.
__attribute__((format(printf, 1, 2))) std::string string_format(const char * fmt, ...);
#endif

// common/common.cpp:464-477.
// NOLINTNEXTLINE(cert-dcl50-cpp): the variadic signature common/common.h declares and the chat layer calls.
std::string string_format(const char * fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    const int size = vsnprintf(nullptr, 0, fmt, ap); // NOLINT(clang-analyzer-valist.Uninitialized): va_start above
    va_end(ap);
    if (size < 0 || size == INT_MAX) {
        va_end(ap2);
        throw std::runtime_error("string_format: invalid format");
    }
    std::vector<char> buf(static_cast<size_t>(size) + 1);
    const int size2 = vsnprintf(buf.data(), buf.size(), fmt, ap2);
    va_end(ap2);
    if (size2 != size) throw std::runtime_error("string_format: inconsistent length");
    return {buf.data(), static_cast<size_t>(size)};
}

// common/common.cpp:528-542.
void string_replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) return;
    std::string builder;
    builder.reserve(s.length());
    size_t pos = 0;
    size_t last_pos = 0;
    while ((pos = s.find(search, last_pos)) != std::string::npos) {
        builder.append(s, last_pos, pos - last_pos);
        builder.append(replace);
        last_pos = pos + search.length();
    }
    builder.append(s, last_pos, std::string::npos);
    s = std::move(builder);
}

// common/common.cpp:545-548, without <regex>: upstream replaces every match of "[.^$|()*+?\\[\\]{}\\\\]" with "\\$&",
// i.e. puts a backslash before each of those characters, which this loop does byte by byte. Building a std::regex here
// made GCC 15's -Wmaybe-uninitialized fire inside libstdc++'s <regex> (std::function moves in _NFA) under ASan and
// -Werror (#482), and the chat layer needs only the escaped string.
std::string regex_escape(const std::string & s) {
    static constexpr std::string_view special_chars = ".^$|()*+?[]{}\\";
    std::string escaped;
    escaped.reserve(s.size());
    for (const char c : s) {
        if (special_chars.find(c) != std::string_view::npos) escaped.push_back('\\');
        escaped.push_back(c);
    }
    return escaped;
}

// common/common.cpp:550-559.
std::string string_join(const std::vector<std::string> & values, const std::string & separator) {
    std::ostringstream result;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) result << separator;
        result << values[i];
    }
    return result.str();
}

// common/common.cpp:561-575.
std::vector<std::string> string_split(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);
    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }
    parts.push_back(str.substr(start));
    return parts;
}

// common/common.cpp:577-590.
std::string string_repeat(const std::string & str, size_t n) {
    std::string result;
    result.reserve(str.length() * n);
    for (size_t i = 0; i < n; ++i) result += str;
    return result;
}

// common/common.cpp:1871-1891 (the vocabulary overload; a failed retry throws instead of GGML_ASSERT).
std::vector<llama_token> common_tokenize(const struct llama_vocab * vocab, const std::string & text, bool add_special,
                                         bool parse_special) {
    if (text.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max() - 2)) {
        throw std::runtime_error("Tokenization failed: input text too large");
    }
    const auto text_len = static_cast<int32_t>(text.size());
    std::vector<llama_token> result(static_cast<size_t>(text_len) + (add_special ? 2U : 0U));
    int32_t n_tokens = llama_tokenize(vocab, text.data(), text_len, result.data(), static_cast<int32_t>(result.size()),
                                      add_special, parse_special);
    if (n_tokens == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error(
            "Tokenization failed: input text too large, tokenization result exceeds int32_t limit");
    }
    if (n_tokens < 0) {
        result.resize(static_cast<size_t>(-n_tokens));
        const int32_t check = llama_tokenize(vocab, text.data(), text_len, result.data(),
                                             static_cast<int32_t>(result.size()), add_special, parse_special);
        if (check != -n_tokens) throw std::runtime_error("Tokenization failed: inconsistent token count");
        n_tokens = check;
    }
    result.resize(static_cast<size_t>(n_tokens));
    return result;
}

// common/common.cpp:1899-1913 (a failed retry throws instead of GGML_ASSERT).
std::string common_token_to_piece(const struct llama_vocab * vocab, llama_token token, bool special) {
    std::string piece(16, '\0');
    int32_t n_chars = llama_token_to_piece(vocab, token, piece.data(), static_cast<int32_t>(piece.size()), 0, special);
    if (n_chars < 0) {
        piece.resize(static_cast<size_t>(-n_chars));
        const int32_t check =
            llama_token_to_piece(vocab, token, piece.data(), static_cast<int32_t>(piece.size()), 0, special);
        if (check != -n_chars) throw std::runtime_error("token_to_piece: inconsistent piece length");
        n_chars = check;
    }
    piece.resize(static_cast<size_t>(n_chars));
    return piece;
}

// common/sampling.cpp:1063-1071.
void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab,
                                          const std::vector<std::string> & tokens) {
    if (vocab == nullptr) throw std::invalid_argument("common_sampling_add_preserved_tokens: vocab is NULL");
    for (const auto & t : tokens) {
        const auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) sampling.preserved_tokens.insert(ids[0]);
    }
}

// common/sampling.cpp:1073-1099.
void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab,
                                          std::vector<common_grammar_trigger> triggers) {
    if (vocab == nullptr) throw std::invalid_argument("common_sampling_add_grammar_triggers: vocab is NULL");
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            const auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                const llama_token token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), token) ==
                    sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}

// common/log.h: LOG_TMPL logs when its verbosity <= common_log_get_verbosity_thold(). Every level is >= 0
// (LOG_LEVEL_OUTPUT), so a threshold of -1 turns all logging off and common_log_add() is never reached.
int common_log_get_verbosity_thold() {
    return -1;
}

struct common_log * common_log_main() {
    return nullptr;
}

// NOLINTNEXTLINE(cert-dcl50-cpp): the variadic signature common/log.h declares for its LOG_* macros.
void common_log_add(struct common_log * /* log */, enum ggml_log_level /* level */, const char * /* fmt */, ...) {}
