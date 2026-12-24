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
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kggml::transcribe {

namespace align_detail {

inline bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

inline bool is_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

/// An inclusive range of code points.
struct CodeRange {
    unsigned first;
    unsigned last;
};

/// Punctuation among the three-byte UTF-8 characters: General Punctuation (dashes, curly quotes, ellipsis), and the CJK
/// and full-width marks.
inline constexpr std::array<CodeRange, 8> kWidePunctuation = {{
    {0x2000U, 0x206FU},
    {0x3000U, 0x3003U},
    {0x3008U, 0x3011U},
    {0x3014U, 0x301FU},
    {0xFF01U, 0xFF0FU},
    {0xFF1AU, 0xFF20U},
    {0xFF3BU, 0xFF40U},
    {0xFF5BU, 0xFF65U},
}};

/// Whether the three-byte UTF-8 character `code` is punctuation.
inline bool is_wide_punctuation(unsigned code) noexcept {
    return std::any_of(kWidePunctuation.begin(), kWidePunctuation.end(),
                       [code](const CodeRange & range) { return code >= range.first && code <= range.last; });
}

/**
 * The byte length of the punctuation character of `text` at `pos`, 0 when a word character is there: the characters a
 * word is compared by are the ASCII letters and digits and every byte of a multi-byte UTF-8 character that is not
 * punctuation (or is cut short). Spaces are the caller's to check.
 */
inline std::size_t punctuation_length(std::string_view text, std::size_t pos) noexcept {
    const auto byte = [&](std::size_t i) -> unsigned {
        return i < text.size() ? static_cast<unsigned char>(text[i]) : 0U;
    };
    const unsigned first = byte(pos);
    if (first < 0x80U) {
        const bool letter = (first >= 'a' && first <= 'z') || (first >= 'A' && first <= 'Z');
        return letter || is_digit(text[pos]) ? 0 : 1;
    }
    const unsigned second = byte(pos + 1);
    if (first == 0xC2U) {
        // Latin-1: no-break space, inverted marks, section sign, soft hyphen, pilcrow, middle dot, guillemets.
        constexpr std::string_view marks = "\xA0\xA1\xA7\xAB\xAD\xB6\xB7\xBB\xBF";
        return second != 0U && marks.find(static_cast<char>(second)) != std::string_view::npos ? 2 : 0;
    }
    const unsigned third = byte(pos + 2);
    if ((first & 0xF0U) != 0xE0U || (second & 0xC0U) != 0x80U || (third & 0xC0U) != 0x80U) return 0;
    return is_wide_punctuation(((first & 0x0FU) << 12U) | ((second & 0x3FU) << 6U) | (third & 0x3FU)) ? 3 : 0;
}

inline char fold(char c) noexcept {
    const auto u = static_cast<unsigned char>(c);
    return (u >= 'A' && u <= 'Z') ? static_cast<char>(u - 'A' + 'a') : c;
}

struct Word {
    std::size_t begin = 0; // byte offsets of the whitespace-separated word in its text
    std::size_t end = 0;
    std::size_t letters_end = 0; // the end of its last word character: only punctuation follows up to `end`
    std::size_t digits = 0;      // how many ASCII digits `key` has
    std::string key;             // its word characters, ASCII lower-cased; empty for punctuation alone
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
            if (const std::size_t mark = punctuation_length(text, i); mark > 0) {
                i += mark;
                continue;
            }
            word.key.push_back(fold(text[i]));
            if (is_digit(text[i])) ++word.digits;
            word.letters_end = ++i;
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
            const std::size_t mark = punctuation_length(text, i);
            if (mark == 0) return pos;
            i += mark;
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
 * Finds the hypothesis word the committed words (not empty) end in: a word-level edit distance between all committed
 * words and the start of the hypothesis. The moves and their costs:
 * - two equal words: free;
 * - a word replaced, inserted or removed by the revision: one edit;
 * - words joined ("every one" -> "everyone") or a word split ("cannot" -> "can not"), the letters agreeing: free;
 * - number words rewritten as digits ("twenty five" -> "25") or back: one edit, as for a single word.
 * The last committed word may be cut short, so it also equals a word it only starts. Of the alignments with the fewest
 * edits the one with the most equal words wins ("And my" is found in "And so my fellow" as "And [so] my"), then the
 * one that inserts and removes the fewest words (a last word without any match was replaced, not removed), then the
 * one that ends first.
 *
 * Only a band of the hypothesis words around the best alignment so far is followed, so the time grows with the number
 * of committed words and the cost table has a constant size. The band moves along: any number of revisions stays aligned, as long
 * as no single one inserts or removes more than kBand words in a row.
 */
class WordAligner {
public:
    WordAligner(std::vector<Word> done, std::vector<Word> all) : done_(std::move(done)), all_(std::move(all)) {}

    End run() {
        std::size_t center = 0;
        for (std::size_t i = 0; i <= done_.size(); ++i) center = fill_row(i, center);
        return best_;
    }

private:
    // One number compares edits first, then equal words, then insertions and removals.
    using Cost = std::int64_t;
    static constexpr Cost kGap = 1;
    static constexpr Cost kEqual = -(Cost{1} << 20);
    static constexpr Cost kEdit = Cost{1} << 40;
    static constexpr Cost kNone = std::numeric_limits<Cost>::max() / 2;

    static constexpr std::size_t kBand = 32;
    static constexpr std::size_t kMaxRun = 8; // the most words joined into or split from one

    struct Row {
        std::size_t first = 0; // hypothesis word count of cost[0]
        std::array<Cost, 2 * kBand + 1> cost{};
    };

    /// The cheapest way to align the first `i` committed words with the first `j` hypothesis words.
    [[nodiscard]] Cost at(std::size_t i, std::size_t j) const {
        const Row & row = rows_[i % rows_.size()];
        return j >= row.first && j - row.first < row.cost.size() ? row.cost[j - row.first] : kNone;
    }

    /// Computes row `i` around `center` and returns the center of the next one.
    std::size_t fill_row(std::size_t i, std::size_t center) {
        Row & row = rows_[i % rows_.size()];
        row.first = center > kBand ? center - kBand : 0;
        row.cost.fill(kNone);
        std::size_t best = 0;
        for (std::size_t c = 0; c < row.cost.size() && row.first + c <= all_.size(); ++c) {
            const std::size_t j = row.first + c;
            Cost cost = i == 0 && j == 0 ? 0 : kNone;
            if (i > 0) cost = std::min(cost, remove(i, j));
            if (i > 0 && j > 0) cost = std::min({cost, pair(i, j), join(i, j), split(i, j)});
            if (c > 0) cost = std::min(cost, row.cost[c - 1] + kEdit + kGap);
            row.cost[c] = cost;
            if (cost < row.cost[best]) best = c;
        }
        return row.first + best + 1;
    }

    /// `cost`, noted as an end of the alignment when all committed words are used.
    Cost reach(std::size_t i, Cost cost, const End & end) {
        if (i == done_.size() && cost < best_cost_) {
            best_cost_ = cost;
            best_ = end;
        }
        return cost;
    }

    Cost remove(std::size_t i, std::size_t j) {
        const Cost cost = at(i - 1, j) + kEdit + kGap;
        // Before the hypothesis' end, replacing the last committed word is always as cheap.
        return j == all_.size() ? reach(i, cost, End{}) : cost;
    }

    Cost pair(std::size_t i, std::size_t j) {
        const std::string & have = done_[i - 1].key;
        const std::string & word = all_[j - 1].key;
        const Cost before = at(i - 1, j - 1);
        if (word == have) return reach(i, before + kEqual, End{true, j - 1, word.size()});
        if (i == done_.size() && starts_with(word, have)) return reach(i, before, End{true, j - 1, have.size()});
        return reach(i, before + kEdit, End{true, j - 1, word.size()});
    }

    /// Several committed words that became the hypothesis word `j`.
    Cost join(std::size_t i, std::size_t j) {
        const Word & word = all_[j - 1];
        const End end{true, j - 1, word.key.size()};
        Cost cost = kNone;
        if (const std::size_t n = run_length(done_, i, word.key); n > 1) {
            cost = reach(i, at(i - n, j - 1) + kEqual, end);
        }
        for (std::size_t n = 2; n <= number_words(done_, i, word); ++n) {
            cost = std::min(cost, reach(i, at(i - n, j - 1) + kEdit + static_cast<Cost>(n - 1) * kGap, end));
        }
        if (i < done_.size()) return cost;
        // The committed text may end inside the joined word ("every o"); weaker evidence than whole words ("be a" is
        // not "bear").
        std::string joined = done_[i - 1].key;
        for (std::size_t n = 2; n <= std::min(i, kMaxRun); ++n) {
            joined.insert(0, done_[i - n].key);
            if (joined.size() >= word.key.size()) break;
            if (!starts_with(word.key, joined)) continue;
            cost = std::min(cost, reach(i, at(i - n, j - 1) + kEdit, End{true, j - 1, joined.size()}));
        }
        return cost;
    }

    /// The committed word `i` that became several hypothesis words.
    Cost split(std::size_t i, std::size_t j) {
        const Word & word = done_[i - 1];
        const End end{true, j - 1, all_[j - 1].key.size()};
        Cost cost = kNone;
        if (const std::size_t n = run_length(all_, j, word.key); n > 1) {
            cost = reach(i, at(i - 1, j - n) + kEqual, end);
        }
        for (std::size_t n = 2; n <= number_words(all_, j, word); ++n) {
            cost = std::min(cost, reach(i, at(i - 1, j - n) + kEdit + static_cast<Cost>(n - 1) * kGap, end));
        }
        if (j < all_.size()) return cost;
        // The hypothesis may end inside the split word ("can n"): nothing follows it yet.
        std::string joined;
        for (std::size_t n = 1; n <= std::min(j, kMaxRun); ++n) {
            joined.insert(0, all_[j - n].key);
            if (joined.size() >= word.key.size()) break;
            if (starts_with(word.key, joined)) cost = std::min(cost, reach(i, at(i - 1, j - n), End{}));
        }
        return cost;
    }

    /// How many of the last words of `words[0, end)` spell `key` together, 0 when they do not.
    static std::size_t run_length(const std::vector<Word> & words, std::size_t end, std::string_view key) {
        for (std::size_t n = 1; n <= std::min(end, kMaxRun); ++n) {
            const std::string & last = words[end - n].key;
            if (last.size() > key.size() || key.substr(key.size() - last.size()) != last) return 0;
            key.remove_suffix(last.size());
            if (key.empty()) return n;
        }
        return 0;
    }

    /// How many of the last words of `words[0, end)` can be the number `number` in words, 0 when it is no number.
    /// A number of d digits takes at most 2d - 1 words ("125": "one hundred twenty five").
    static std::size_t number_words(const std::vector<Word> & words, std::size_t end, const Word & number) {
        if (number.digits == 0 || !is_digit(number.key.front())) return 0;
        const std::size_t limit = std::min({2 * number.digits - 1, end, kMaxRun});
        std::size_t n = 0;
        while (n < limit && words[end - n - 1].digits == 0) ++n;
        return n;
    }

    std::vector<Word> done_;
    std::vector<Word> all_;
    std::array<Row, kMaxRun + 1> rows_{}; // row i is needed until row i + kMaxRun
    End best_;
    Cost best_cost_ = kNone;
};

} // namespace align_detail

/**
 * The part of `hypothesis` after the words of `committed`: the bytes after `committed` when it is a prefix, otherwise
 * what follows the hypothesis word the committed words end in (align_detail::WordAligner; words are compared by their
 * letters and digits, so a revised comma or capital does not shift the alignment, nor do words the revision replaced,
 * inserted, removed, joined or split). A committed text ending inside a word ("Americ") continues inside the matching
 * hypothesis word ("ans, ask"). Standalone punctuation at the end of `committed` ("yes -") stands for the hypothesis'
 * punctuation at that place, which is not repeated. Empty when the hypothesis ends before the committed words do.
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
    std::size_t cut = match.begin;
    if (end.chars < match.key.size()) {
        // Continue after as many word characters of the hypothesis word as the committed word had.
        for (std::size_t seen = 0; seen < end.chars;) {
            const std::size_t mark = punctuation_length(hypothesis, cut);
            if (mark == 0) ++seen;
            cut += std::max<std::size_t>(mark, 1);
        }
        // Never split a multi-byte UTF-8 character: skip its continuation bytes.
        while (cut < match.end && (static_cast<unsigned char>(hypothesis[cut]) & 0xC0U) == 0x80U) ++cut;
    } else {
        // A committed word ends where its word characters end: the punctuation after them in the hypothesis follows,
        // unless the committed word carried punctuation of its own.
        const std::size_t standalone = punctuation_tokens_after(committed, last_done.end);
        const bool committed_trailing_punct = standalone > 0 || last_done.letters_end < last_done.end;
        cut = committed_trailing_punct ? skip_punctuation_tokens(hypothesis, match.end, standalone) : match.letters_end;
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
