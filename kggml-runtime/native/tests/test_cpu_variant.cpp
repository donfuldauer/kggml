// CPU backend variant choice (cpu_variant.hpp, issue #159).
#include "cpu_variant.hpp"

#include <gtest/gtest.h>

#include <vector>

using kggml::runtime::choose_cpu_variant;
using kggml::runtime::cpu_variant_candidate;
using kggml::runtime::load_cpu_variant;

namespace {

// Scores as ggml's arm cpu-feats would report them on a phone with dotprod + fp16 + i8mm but no SVE2 / SME.
std::vector<cpu_variant_candidate> android_arm64() {
    return {
        {"libggml-cpu-android_armv8.0_1.so", 1}, {"libggml-cpu-android_armv8.2_1.so", 3},
        {"libggml-cpu-android_armv8.2_2.so", 7}, {"libggml-cpu-android_armv8.6_1.so", 15},
        {"libggml-cpu-android_armv9.0_1.so", 0}, {"libggml-cpu-android_armv9.2_1.so", 0},
        {"libggml-cpu-android_armv9.2_2.so", 0},
    };
}

TEST(CpuVariantTest, HighestSupportedScoreWins) {
    const auto choice = choose_cpu_variant(android_arm64(), nullptr);
    EXPECT_EQ(choice.index, 3);
    EXPECT_FALSE(choice.override_ignored);
}

TEST(CpuVariantTest, OldCoreWithoutDotprodGetsTheBaseline) {
    auto c = android_arm64();
    for (size_t i = 1; i < c.size(); ++i) c[i].score = 0; // ARMv8.0 (Cortex-A53): only armv8.0_1 is usable
    EXPECT_EQ(choose_cpu_variant(c, nullptr).index, 0);
}

TEST(CpuVariantTest, NothingSupportedOrEmpty) {
    auto c = android_arm64();
    for (auto & v : c) v.score = 0;
    EXPECT_EQ(choose_cpu_variant(c, nullptr).index, -1);
    EXPECT_EQ(choose_cpu_variant({}, nullptr).index, -1);
    EXPECT_EQ(choose_cpu_variant({}, "armv8").index, -1);
}

// An app may drop CPU variant modules from its APK (packaging { jniLibs { excludes += ... } }, issue #450): the loader
// gives a module it cannot open score 0, so the best variant that is present and supported wins, down to armv8.0.
TEST(CpuVariantTest, DroppedModulesFallBackToTheBestPresentVariant) {
    auto c = android_arm64();
    c[3].score = 0; // armv8.6_1 excluded from the APK
    EXPECT_EQ(choose_cpu_variant(c, nullptr).index, 2);
    for (size_t i = 1; i < c.size(); ++i) c[i].score = 0; // only the armv8.0 floor packaged
    EXPECT_EQ(choose_cpu_variant(c, nullptr).index, 0);
    // An override naming a dropped variant is ignored, not fatal.
    c = android_arm64();
    c[3].score = 0;
    const auto choice = choose_cpu_variant(c, "armv8.6_1");
    EXPECT_EQ(choice.index, 2);
    EXPECT_TRUE(choice.override_ignored);
}

TEST(CpuVariantTest, TieKeepsTheFirst) {
    EXPECT_EQ(choose_cpu_variant({{"a", 2}, {"b", 2}}, nullptr).index, 0);
}

TEST(CpuVariantTest, SingleUnscoredModuleIsUsable) {
    EXPECT_EQ(choose_cpu_variant({{"libggml-cpu.so", 1}}, nullptr).index, 0);
}

TEST(CpuVariantTest, OverrideSelectsASupportedVariant) {
    const auto choice = choose_cpu_variant(android_arm64(), "armv8.2_1");
    EXPECT_EQ(choice.index, 1);
    EXPECT_FALSE(choice.override_ignored);
    // A substring matching several supported variants takes the best of them.
    EXPECT_EQ(choose_cpu_variant(android_arm64(), "armv8.2").index, 2);
}

TEST(CpuVariantTest, OverrideOfAnUnsupportedVariantIsIgnored) {
    const auto choice = choose_cpu_variant(android_arm64(), "armv9.2_1");
    EXPECT_EQ(choice.index, 3);
    EXPECT_TRUE(choice.override_ignored);
    const auto unknown = choose_cpu_variant(android_arm64(), "no-such-variant");
    EXPECT_EQ(unknown.index, 3);
    EXPECT_TRUE(unknown.override_ignored);
}

TEST(CpuVariantTest, EmptyOverrideIsNoOverride) {
    const auto choice = choose_cpu_variant(android_arm64(), "");
    EXPECT_EQ(choice.index, 3);
    EXPECT_FALSE(choice.override_ignored);
}

// A supported module can still fail to register (ggml_backend_load: a broken or incompatible file): the loader then
// registers the next best supported one instead of leaving the process without a CPU backend.
TEST(CpuVariantTest, ModuleThatFailsToLoadFallsBackToTheNextBest) {
    auto c = android_arm64();
    std::vector<size_t> tried;
    const auto choice = load_cpu_variant(c, nullptr, [&](size_t i) {
        tried.push_back(i);
        return i != 3; // armv8.6_1 is supported but cannot be registered
    });
    EXPECT_EQ(choice.index, 2);
    EXPECT_FALSE(choice.override_ignored);
    EXPECT_EQ(tried, (std::vector<size_t>{3, 2}));
    EXPECT_EQ(c[3].score, 0);
}

TEST(CpuVariantTest, EveryModuleFailingToLoadLeavesNone) {
    auto c = android_arm64();
    size_t attempts = 0;
    const auto choice = load_cpu_variant(c, nullptr, [&](size_t) {
        ++attempts;
        return false;
    });
    EXPECT_EQ(choice.index, -1);
    EXPECT_EQ(attempts, 4u); // each supported module once; unsupported ones are never loaded
}

TEST(CpuVariantTest, OverriddenModuleThatFailsToLoadFallsBackWithoutAnIgnoredOverride) {
    auto c = android_arm64();
    const auto choice = load_cpu_variant(c, "armv8.2_1", [](size_t i) { return i != 1; });
    EXPECT_EQ(choice.index, 3); // the override matched (and failed to load): the normal best choice is used
    EXPECT_FALSE(choice.override_ignored);
    auto fresh = android_arm64();
    const auto loaded = load_cpu_variant(fresh, "armv8.2_1", [](size_t) { return true; });
    EXPECT_EQ(loaded.index, 1);
}

} // namespace
