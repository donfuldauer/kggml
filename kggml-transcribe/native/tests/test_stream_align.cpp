// remainder_after() (stream_align.hpp): the hypothesis after a stream's committed text, aligned by words (#402).
#include "stream_align.hpp"

#include <gtest/gtest.h>

using kggml::transcribe::remainder_after;

TEST(StreamAlign, APrefixContinuesAtItsBytes) {
    EXPECT_EQ(remainder_after("And so", "And so, my fellow"), ", my fellow");
    EXPECT_EQ(remainder_after("", "And so"), "And so");
    EXPECT_EQ(remainder_after("And so", "And so"), "");
}

TEST(StreamAlign, RevisedPunctuationDoesNotShiftTheRest) {
    // What moonshine_streaming does on the JFK clip: "And so my" committed, then the hypothesis adds a comma.
    EXPECT_EQ(remainder_after("And so my fellow Americans, ask not",
                              "And so, my fellow Americans, ask not what your country can do for you."),
              " what your country can do for you.");
    EXPECT_EQ(remainder_after("And so my fellow Americans", "And so, my fellow Americans, ask not"), ", ask not");
    EXPECT_EQ(remainder_after("And so, my fellow", "And so my fellow Americans"), " Americans");
}

TEST(StreamAlign, RevisedCasingAndStandalonePunctuationAreIgnored) {
    EXPECT_EQ(remainder_after("and so my", "And so , my fellow"), " fellow");
    EXPECT_EQ(remainder_after("And so - my", "And so my fellow"), " fellow");
}

TEST(StreamAlign, ACommittedWordCutShortContinuesInsideTheWord) {
    EXPECT_EQ(remainder_after("my fellow Americ", "my fellow, Americans, ask"), "ans, ask");
    EXPECT_EQ(remainder_after("Caf", "caf\xC3\xA9s au lait"), "\xC3\xA9s au lait");
    // Words compare by bytes; a cut never splits a multi-byte character.
    EXPECT_EQ(remainder_after("ca\xC3", "Ca\xC3\xA9 au lait"), " au lait");
}

TEST(StreamAlign, AShorterHypothesisLeavesNothing) {
    EXPECT_EQ(remainder_after("And so my fellow", "And so, my"), "");
    EXPECT_EQ(remainder_after("And so my", ""), "");
}

TEST(StreamAlign, CommittedPunctuationOnlyAlignsNothing) {
    EXPECT_EQ(remainder_after(", ", "And so"), "And so");
}
