// stream_align.hpp: the hypothesis after a stream's committed text, aligned by words (#402), and Kggml's own
// append-only committed text that keeps growing after the model revised part of it (#501).
#include "stream_align.hpp"

#include <gtest/gtest.h>

#include <string>

using kggml::transcribe::commit_stable_prefix;
using kggml::transcribe::remainder_after;
using kggml::transcribe::token_prefix_bytes;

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

TEST(StreamAlign, TokenPrefixesAreLocatedInTheHypothesis) {
    EXPECT_EQ(token_prefix_bytes("And so, my fellow", "And so,"), 7u);
    // transcribe.cpp trims the hypothesis' leading space; its first token keeps it.
    EXPECT_EQ(token_prefix_bytes("And so, my fellow", " And so,"), 7u);
    EXPECT_EQ(token_prefix_bytes(" And so", " And"), 4u);
    EXPECT_EQ(token_prefix_bytes("And so", ""), 0u);
    // Tokens that differ from the text count up to the first difference, never inside a UTF-8 character.
    EXPECT_EQ(token_prefix_bytes("And so, my", "And so my"), 6u);
    EXPECT_EQ(token_prefix_bytes("caf\xC3\xA9s", "caf\xC3\xA8"), 3u);
    EXPECT_EQ(token_prefix_bytes("And", "And so"), 3u);
}

TEST(StreamAlign, StablePrefixesAppendToTheCommittedText) {
    std::string committed;
    EXPECT_TRUE(commit_stable_prefix(committed, "And so"));
    EXPECT_EQ(committed, "And so");
    EXPECT_TRUE(commit_stable_prefix(committed, "And so my fellow"));
    EXPECT_EQ(committed, "And so my fellow");
    // A shorter or equal stable prefix commits nothing.
    EXPECT_FALSE(commit_stable_prefix(committed, "And so my"));
    EXPECT_FALSE(commit_stable_prefix(committed, "And so my fellow"));
    EXPECT_FALSE(commit_stable_prefix(committed, ""));
    EXPECT_EQ(committed, "And so my fellow");
}

TEST(StreamAlign, CommittingContinuesAfterARevision) {
    // #501, moonshine_streaming on the JFK clip: "And so my fellow Americans" was committed, then the model revised it
    // ("And so, my") and transcribe.cpp committed nothing more. The words after the committed ones still commit.
    std::string committed = "And so my fellow Americans";
    EXPECT_TRUE(commit_stable_prefix(committed, "And so, my fellow Americans, ask not"));
    EXPECT_EQ(committed, "And so my fellow Americans, ask not");
    EXPECT_FALSE(commit_stable_prefix(committed, "And so, my fellow Americans, ask"));
    EXPECT_TRUE(commit_stable_prefix(committed, "And so, my fellow Americans, ask not what your country"));
    EXPECT_EQ(committed, "And so my fellow Americans, ask not what your country");
    // Revised again in a later word: the committed text keeps its first form, the rest follows the hypothesis.
    EXPECT_TRUE(commit_stable_prefix(committed, "And so, my fellow Americans. Ask not what your country can do"));
    EXPECT_EQ(committed, "And so my fellow Americans, ask not what your country can do");
    // A stable prefix ending inside a word continues inside it.
    EXPECT_TRUE(commit_stable_prefix(committed, "And so, my fellow Americans. Ask not what your country can do for y"));
    EXPECT_TRUE(
        commit_stable_prefix(committed, "And so my fellow Americans, ask not what your country can do for you."));
    EXPECT_EQ(committed, "And so my fellow Americans, ask not what your country can do for you.");
}

TEST(StreamAlign, ARevisionThatJoinsCommittedWordsKeepsTheWordsAfterThem) {
    std::string committed = "see you every one";
    EXPECT_FALSE(commit_stable_prefix(committed, "see you everyone"));
    EXPECT_TRUE(commit_stable_prefix(committed, "see you everyone today at noon"));
    EXPECT_EQ(committed, "see you every one today at noon");
    // The joined words stay aligned as the text grows, next to other revisions.
    EXPECT_TRUE(commit_stable_prefix(committed, "See you, everyone, today at noon. Bye"));
    EXPECT_EQ(committed, "see you every one today at noon. Bye");

    EXPECT_EQ(remainder_after("I can not", "I cannot go there"), " go there");
    EXPECT_EQ(remainder_after("a b c d", "abc d e"), " e");
    // A committed text ending inside the joined word continues inside it.
    EXPECT_EQ(remainder_after("see you every o", "see you everyone today"), "ne today");
    // Letters that only happen to continue are no join.
    EXPECT_EQ(remainder_after("to be a", "to bear a grudge"), " grudge");
}

TEST(StreamAlign, ARevisionThatSplitsACommittedWordRepeatsNothing) {
    std::string committed = "I cannot";
    EXPECT_FALSE(commit_stable_prefix(committed, "I can"));
    EXPECT_FALSE(commit_stable_prefix(committed, "I can n"));
    EXPECT_FALSE(commit_stable_prefix(committed, "I can not"));
    EXPECT_TRUE(commit_stable_prefix(committed, "I can not go"));
    EXPECT_EQ(committed, "I cannot go");
    EXPECT_FALSE(commit_stable_prefix(committed, "I can not"));
    EXPECT_TRUE(commit_stable_prefix(committed, "I can not go there"));
    EXPECT_EQ(committed, "I cannot go there");
    // Other words that replace the committed one are no split.
    EXPECT_EQ(remainder_after("I saw an", "I saw a nice dog"), " nice dog");
    EXPECT_EQ(remainder_after("so, some", "so some times"), " times");
}

TEST(StreamAlign, CommittedStandalonePunctuationIsNotCommittedAgain) {
    std::string committed = "yes -";
    EXPECT_TRUE(commit_stable_prefix(committed, "Yes, - no"));
    EXPECT_EQ(committed, "yes - no");
    EXPECT_EQ(remainder_after("yes -", "Yes, -"), "");
    // Punctuation the model dropped or changed after it was committed leaves the words after it.
    EXPECT_EQ(remainder_after("yes -", "Yes, no"), " no");
    EXPECT_EQ(remainder_after("yes -", "Yes , no"), " no");
    // Only as many punctuation tokens as were committed are skipped.
    EXPECT_EQ(remainder_after("yes -", "Yes, - - no"), " - no");
    EXPECT_EQ(remainder_after("yes", "Yes, - no"), ", - no");
}

TEST(StreamAlign, ARevisionThatRemovesACommittedWordLosesNoneAfterIt) {
    std::string committed = "And uh my fellow";
    EXPECT_TRUE(commit_stable_prefix(committed, "And my fellow Americans ask"));
    EXPECT_EQ(committed, "And uh my fellow Americans ask");
    EXPECT_FALSE(commit_stable_prefix(committed, "And my fellow"));
    EXPECT_FALSE(commit_stable_prefix(committed, "And my fellow Americans, ask"));
    EXPECT_TRUE(commit_stable_prefix(committed, "And my fellow Americans, ask not what"));
    EXPECT_EQ(committed, "And uh my fellow Americans ask not what");
    // The last committed word is cut short.
    EXPECT_EQ(remainder_after("And uh my fell", "And my fellow Americans"), "ow Americans");
}

TEST(StreamAlign, ARevisionThatInsertsAWordRepeatsNothing) {
    std::string committed = "And my fellow";
    EXPECT_TRUE(commit_stable_prefix(committed, "And so my fellow Americans"));
    EXPECT_EQ(committed, "And my fellow Americans");
    EXPECT_FALSE(commit_stable_prefix(committed, "And so my fellow"));
    // One matching word is enough to tell an inserted word from a replaced one, the start of a word is not.
    EXPECT_EQ(remainder_after("And my", "And so my fellow"), " fellow");
    EXPECT_EQ(remainder_after("I saw a", "I saw the animal"), " animal");
    // A word replaced after an inserted or a removed one is still a replacement.
    EXPECT_EQ(remainder_after("And I saw an", "And so I saw a nice dog"), " nice dog");
    EXPECT_EQ(remainder_after("And uh I saw an", "And I saw a nice dog"), " nice dog");
    EXPECT_EQ(remainder_after("the cat sat", "the dog ran off"), " off");
}

TEST(StreamAlign, ARevisionBetweenNumberWordsAndDigitsKeepsTheWordsAfterThem) {
    EXPECT_EQ(remainder_after("I have twenty five", "I have 25 dollars now"), " dollars now");
    EXPECT_EQ(remainder_after("in two thousand and twenty six", "In 2026, we met"), ", we met");
    EXPECT_EQ(remainder_after("I have 25 dollars", "I have twenty five dollars now"), " now");
    EXPECT_EQ(remainder_after("there were many people", "there were 50 people here"), " here");
}

TEST(StreamAlign, ALongStreamStaysAlignedThroughManyRevisions) {
    std::string committed;
    std::string hypothesis;
    for (int i = 0; i < 5000; ++i) {
        const std::string word = " w" + std::to_string(i);
        committed += word;
        hypothesis += word;
        // Far more removed words in total than the aligner's band is wide.
        if (i % 20 == 0) committed += " uh";
    }
    EXPECT_EQ(remainder_after(committed, hypothesis), "");
    EXPECT_EQ(remainder_after(committed, hypothesis + " the end"), " the end");
    EXPECT_EQ(remainder_after(hypothesis, committed + " the end"), " the end");
}

TEST(StreamAlign, NonAsciiPunctuationIsNoWord) {
    for (const std::string mark : {"\xE2\x80\x94", "\xE2\x80\xA6", "\xC2\xBB", "\xE3\x80\x82", "\xEF\xBC\x81"}) {
        std::string committed = "yes " + mark;
        EXPECT_TRUE(commit_stable_prefix(committed, "Yes, no thanks"));
        EXPECT_EQ(committed, "yes " + mark + " no thanks");
        EXPECT_EQ(remainder_after("yes " + mark, "Yes, " + mark + " no"), " no");
        EXPECT_EQ(remainder_after("yes no", "Yes " + mark + " no thanks"), " thanks");
        // Attached to the word it is the word's own punctuation.
        EXPECT_EQ(remainder_after("yes" + mark, "Yes, no"), " no");
        EXPECT_EQ(remainder_after("yes", "Yes" + mark + " no"), mark + " no");
    }
    // A typographic apostrophe is the ASCII one.
    EXPECT_EQ(remainder_after("I don't", "i don\xE2\x80\x99t know"), " know");
    // Letters that share a lead byte with punctuation stay letters.
    EXPECT_EQ(remainder_after("a \xC2\xB5 b", "A, \xC2\xB5 b c"), " c");
    EXPECT_EQ(remainder_after("\xE3\x81\x82", "\xE3\x81\x82\xE3\x81\x84"), "\xE3\x81\x84");
}

TEST(StreamAlign, AStablePrefixNeverCommitsHalfACharacter) {
    std::string committed = "caf";
    EXPECT_FALSE(commit_stable_prefix(committed, "caf\xC3"));
    EXPECT_EQ(committed, "caf");
    EXPECT_TRUE(commit_stable_prefix(committed, "caf\xC3\xA9 au"));
    EXPECT_EQ(committed, "caf\xC3\xA9 au");
    std::string emoji = "ok";
    EXPECT_TRUE(commit_stable_prefix(emoji, "ok \xF0\x9F\x98"));
    EXPECT_EQ(emoji, "ok ");
}
