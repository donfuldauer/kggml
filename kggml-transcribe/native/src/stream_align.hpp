#pragma once

// Aligns a stream's committed text with the model's latest raw hypothesis (#402).
//
// transcribe.cpp commits a stream's text append-only, but moonshine_streaming re-attends over the growing audio and
// can revise text it already committed (punctuation or casing, e.g. "And so my" committed, "And so, my" now). From
// then on the committed text is no longer a prefix of the raw hypothesis: upstream's tentative text is cut at a stale
// byte offset ("s, ask not" instead of " ask not") and its finalize commits nothing more, dropping the rest of the
// stream. remainder_after() finds the part of the hypothesis that follows the committed text by words instead of bytes.

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace kggml::transcribe {

namespace align_detail {

inline bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

// Letters and digits in ASCII, and every byte of a multi-byte UTF-8 sequence: the characters a word is compared by.
inline bool is_word_char(char c) noexcept {
    const auto u = static_cast<unsigned char>(c);
    return (u >= '0' && u <= '9') || (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || u >= 0x80U;
}

inline char fold(char c) noexcept {
    const auto u = static_cast<unsigned char>(c);
    return (u >= 'A' && u <= 'Z') ? static_cast<char>(u - 'A' + 'a') : c;
}

struct Word {
    std::size_t begin = 0; // byte offsets of the whitespace-separated word in its text
    std::size_t end = 0;
    std::string key; // its word characters, ASCII lower-cased; empty for punctuation alone
};

inline std::vector<Word> words(std::string_view text) {
    std::vector<Word> out;
    std::size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && is_space(text[i])) ++i;
        if (i == text.size()) break;
        Word word;
        word.begin = i;
        while (i < text.size() && !is_space(text[i])) {
            if (is_word_char(text[i])) word.key.push_back(fold(text[i]));
            ++i;
        }
        word.end = i;
        if (!word.key.empty()) out.push_back(std::move(word)); // punctuation alone does not count as a word
    }
    return out;
}

} // namespace align_detail

/**
 * The part of `hypothesis` after the words of `committed`: the bytes after `committed` when it is a prefix, otherwise
 * what follows the hypothesis word at the committed word count (words compared by their letters and digits, so a
 * revised comma or capital does not shift the alignment). A committed text ending inside a word ("Americ") continues
 * inside the matching hypothesis word ("ans, ask"). Empty when the hypothesis has no more words than `committed`.
 */
inline std::string remainder_after(std::string_view committed, std::string_view hypothesis) {
    using namespace align_detail;
    if (hypothesis.substr(0, committed.size()) == committed) return std::string(hypothesis.substr(committed.size()));
    const std::vector<Word> done = words(committed);
    if (done.empty()) return std::string(hypothesis);
    const std::vector<Word> all = words(hypothesis);
    if (all.size() < done.size()) return {};
    const Word & last_done = done.back();
    const Word & match = all[done.size() - 1];
    std::size_t cut = match.end;
    const bool partial =
        match.key.size() > last_done.key.size() && match.key.compare(0, last_done.key.size(), last_done.key) == 0;
    if (partial) {
        // Continue after as many word characters of the hypothesis word as the committed word had.
        std::size_t seen = 0;
        for (std::size_t i = match.begin; i < match.end; ++i) {
            if (is_word_char(hypothesis[i]) && ++seen == last_done.key.size()) {
                cut = i + 1;
                // Never split a multi-byte UTF-8 character: skip its continuation bytes.
                while (cut < match.end && (static_cast<unsigned char>(hypothesis[cut]) & 0xC0U) == 0x80U) ++cut;
                break;
            }
        }
    } else {
        // A committed word ends where its word characters end: the punctuation after them in the hypothesis follows,
        // unless the committed word carried punctuation of its own.
        const bool committed_trailing_punct = !is_word_char(committed[last_done.end - 1]);
        if (!committed_trailing_punct) {
            std::size_t last_char = match.end;
            for (std::size_t i = match.begin; i < match.end; ++i) {
                if (is_word_char(hypothesis[i])) last_char = i + 1;
            }
            cut = last_char;
        }
    }
    return std::string(hypothesis.substr(cut));
}

} // namespace kggml::transcribe
