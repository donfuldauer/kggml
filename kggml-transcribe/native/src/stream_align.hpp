#pragma once

// Aligns a stream's committed text with the model's latest raw hypothesis (#402).
//
// transcribe.cpp commits a stream's text append-only, but moonshine_streaming re-attends over the growing audio and
// can revise text it already committed (punctuation or casing, e.g. "And so my" committed, "And so, my" now). From
// then on the committed text is no longer a prefix of the raw hypothesis: upstream's tentative text is cut at a stale
// byte offset ("s, ask not" instead of " ask not"), and neither its per-feed commit nor its finalize commits anything
// more in that stream. remainder_after() finds the part of the hypothesis that follows the committed text by words
// instead of bytes, and Kggml keeps the stream's committed text itself (#501): token_prefix_bytes() locates the family's
// stable prefix (its committed tokens) in the hypothesis, and commit_stable_prefix() appends what that prefix adds.

#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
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

/// The end of up to `count` punctuation-only tokens of `text` that follow `pos`; stops before the first real word.
inline std::size_t skip_punctuation_tokens(std::string_view text, std::size_t pos, std::size_t count) noexcept {
    for (; count > 0; --count) {
        std::size_t i = pos;
        while (i < text.size() && is_space(text[i])) ++i;
        const std::size_t begin = i;
        while (i < text.size() && !is_space(text[i])) {
            if (is_word_char(text[i])) return pos;
            ++i;
        }
        if (i == begin) return pos;
        pos = i;
    }
    return pos;
}

/// How many punctuation-only tokens `text` ends with after `pos` (the end of its last real word).
inline std::size_t punctuation_tokens_after(std::string_view text, std::size_t pos) noexcept {
    std::size_t count = 0;
    while (true) {
        const std::size_t next = skip_punctuation_tokens(text, pos, 1);
        if (next == pos) return count;
        pos = next;
        ++count;
    }
}

inline bool starts_with(std::string_view text, std::string_view prefix) noexcept {
    return text.substr(0, prefix.size()) == prefix;
}

/// Where the committed words end in the hypothesis: after `chars` word characters of its word `match`.
struct End {
    bool found = false; // false: the hypothesis ends before the committed words do
    std::size_t match = 0;
    std::size_t chars = 0;
};

/**
 * Finds the hypothesis word the committed words `done` (not empty) end in. Words pair one to one, a pair that differs
 * costs 1, and a revision may also have joined committed words ("every one" -> "everyone") or split one ("cannot" ->
 * "can not"), which costs nothing when the letters agree. The cheapest alignment wins, on a tie the one that keeps the
 * word count. Only joins and splits leave the one-to-one diagonal, so few alignments are followed.
 */
class WordAligner {
public:
    WordAligner(std::vector<Word> done, std::vector<Word> all)
        : done_(std::move(done)), all_(std::move(all)), reached_(done_.size() + 1) {}

    End run() {
        reached_[0][0] = 0;
        for (std::size_t i = 0; i < done_.size(); ++i) {
            for (const auto & [j, cost] : reached_[i]) {
                if (j == all_.size()) {
                    offer(End{}, cost);
                    continue;
                }
                pair(i, j, cost);
                join(i, j, cost);
                split(i, j, cost);
            }
        }
        return best_;
    }

private:
    // Committed words up to and including `i` correspond to hypothesis words up to `j`, `chars` characters into it.
    void advance(std::size_t i, std::size_t j, std::size_t chars, std::size_t cost) {
        if (i + 1 == done_.size()) {
            offer(End{true, j, chars}, cost);
            return;
        }
        const auto [entry, inserted] = reached_[i + 1].try_emplace(j + 1, cost);
        if (!inserted) entry->second = std::min(entry->second, cost);
    }

    void offer(const End & end, std::size_t cost) {
        const bool same_count = end.found && end.match + 1 == done_.size();
        const std::size_t rank = 2 * cost + (same_count ? 0 : 1);
        if (rank >= best_rank_) return;
        best_rank_ = rank;
        best_ = end;
    }

    void pair(std::size_t i, std::size_t j, std::size_t cost) {
        const std::string & have = done_[i].key;
        // The last committed word may be cut short ("Americ").
        const bool same = i + 1 == done_.size() ? starts_with(all_[j].key, have) : all_[j].key == have;
        advance(i, j, same ? have.size() : all_[j].key.size(), cost + (same ? 0 : 1));
    }

    void join(std::size_t i, std::size_t j, std::size_t cost) {
        const std::string & target = all_[j].key;
        std::string joined = done_[i].key;
        for (std::size_t last = i + 1; last < done_.size() && joined.size() < target.size(); ++last) {
            joined += done_[last].key;
            if (!starts_with(target, joined)) return;
            if (joined.size() == target.size()) {
                advance(last, j, joined.size(), cost);
            } else if (last + 1 == done_.size()) {
                // Ends inside the joined word ("every o"); weaker evidence than whole words ("be a" is not "bear").
                advance(last, j, joined.size(), cost + 1);
            }
        }
    }

    void split(std::size_t i, std::size_t j, std::size_t cost) {
        const std::string & target = done_[i].key;
        std::string joined = all_[j].key;
        for (std::size_t last = j + 1; joined.size() < target.size(); ++last) {
            if (!starts_with(target, joined)) return;
            if (last == all_.size()) {
                // The hypothesis ends inside the split word ("can n"): nothing follows it yet. One word that is only
                // shorter ("can") is a pair.
                if (last > j + 1) offer(End{}, cost);
                return;
            }
            joined += all_[last].key;
            if (joined == target) advance(i, last, all_[last].key.size(), cost);
        }
    }

    std::vector<Word> done_;
    std::vector<Word> all_;
    std::vector<std::map<std::size_t, std::size_t>> reached_; // [committed words] -> hypothesis words -> cost
    End best_;
    std::size_t best_rank_ = std::numeric_limits<std::size_t>::max();
};

} // namespace align_detail

/**
 * The part of `hypothesis` after the words of `committed`: the bytes after `committed` when it is a prefix, otherwise
 * what follows the hypothesis word the committed words end in (words compared by their letters and digits, so a revised
 * comma or capital does not shift the alignment; nor do words the revision joined or split). A committed text ending inside a word ("Americ") continues
 * inside the matching hypothesis word ("ans, ask"). Standalone punctuation at the end of `committed` ("yes -") stands
 * for the hypothesis' punctuation at that place, which is not repeated. Empty when the hypothesis has no more words than `committed`.
 */
inline std::string remainder_after(std::string_view committed, std::string_view hypothesis) {
    using namespace align_detail;
    if (hypothesis.substr(0, committed.size()) == committed) return std::string(hypothesis.substr(committed.size()));
    const std::vector<Word> done = words(committed);
    if (done.empty()) return std::string(hypothesis);
    const std::vector<Word> all = words(hypothesis);
    const End end = WordAligner(done, all).run();
    if (!end.found) return {};
    const Word & last_done = done.back();
    const Word & match = all[end.match];
    std::size_t cut = match.end;
    if (end.chars < match.key.size()) {
        // Continue after as many word characters of the hypothesis word as the committed word had.
        std::size_t seen = 0;
        for (std::size_t i = match.begin; i < match.end; ++i) {
            if (is_word_char(hypothesis[i]) && ++seen == end.chars) {
                cut = i + 1;
                // Never split a multi-byte UTF-8 character: skip its continuation bytes.
                while (cut < match.end && (static_cast<unsigned char>(hypothesis[cut]) & 0xC0U) == 0x80U) ++cut;
                break;
            }
        }
    } else {
        // A committed word ends where its word characters end: the punctuation after them in the hypothesis follows,
        // unless the committed word carried punctuation of its own.
        const std::size_t standalone = punctuation_tokens_after(committed, last_done.end);
        const bool committed_trailing_punct = standalone > 0 || !is_word_char(committed[last_done.end - 1]);
        if (committed_trailing_punct) {
            cut = skip_punctuation_tokens(hypothesis, match.end, standalone);
        } else {
            std::size_t last_char = match.end;
            for (std::size_t i = match.begin; i < match.end; ++i) {
                if (is_word_char(hypothesis[i])) last_char = i + 1;
            }
            cut = last_char;
        }
    }
    return std::string(hypothesis.substr(cut));
}

/// `pos` moved back to the start of the UTF-8 character it falls in (`text.size()` when past the end).
inline std::size_t utf8_floor(std::string_view text, std::size_t pos) noexcept {
    if (pos >= text.size()) return text.size();
    while (pos > 0 && (static_cast<unsigned char>(text[pos]) & 0xC0U) == 0x80U) --pos;
    return pos;
}

/**
 * How many bytes of `hypothesis` its first tokens cover, given their concatenated text `token_prefix` (as transcribe.cpp
 * locates a family's committed tokens in its text): the whole prefix when the hypothesis starts with it, without its
 * leading space when the hypothesis was trimmed, otherwise the common prefix. Never splits a UTF-8 character.
 */
inline std::size_t token_prefix_bytes(std::string_view hypothesis, std::string_view token_prefix) noexcept {
    if (token_prefix.empty()) return 0;
    if (hypothesis.substr(0, token_prefix.size()) == token_prefix) return token_prefix.size();
    if (token_prefix.front() == ' ' && (hypothesis.empty() || hypothesis.front() != ' ')) token_prefix.remove_prefix(1);
    const std::size_t n = std::min(hypothesis.size(), token_prefix.size());
    std::size_t i = 0;
    while (i < n && hypothesis[i] == token_prefix[i]) ++i;
    return utf8_floor(hypothesis, i);
}

/**
 * Appends to `committed` what the stable prefix `stable` of the latest hypothesis adds after it (remainder_after()), so
 * the committed text keeps growing append-only after the model revised part of it (#501). A `stable` ending inside a
 * UTF-8 character is cut before it. Returns whether `committed` grew.
 */
inline bool commit_stable_prefix(std::string & committed, std::string_view stable) {
    // Drop a multi-byte character the stable prefix ends inside of.
    std::size_t lead = stable.size();
    while (lead > 0 && (static_cast<unsigned char>(stable[lead - 1]) & 0xC0U) == 0x80U) --lead;
    if (lead > 0) {
        const auto first = static_cast<unsigned char>(stable[lead - 1]);
        const std::size_t length = first >= 0xF0U ? 4 : first >= 0xE0U ? 3 : first >= 0xC0U ? 2 : 1;
        if (stable.size() - (lead - 1) < length) stable = stable.substr(0, lead - 1);
    }
    const std::string rest = remainder_after(committed, stable);
    if (rest.empty()) return false;
    committed += rest;
    return true;
}

} // namespace kggml::transcribe
