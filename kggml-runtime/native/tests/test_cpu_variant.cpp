// choose_cpu_variant: which ggml CPU backend module kggml_runtime_load_cpu_backend() loads (issue #159).
#include "cpu_variant.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

using kggml::runtime::choose_cpu_variant;

namespace {

const std::vector<std::string> kAndroid = {
    "libggml-cpu-android_armv8.0_1.so", "libggml-cpu-android_armv8.2_1.so", "libggml-cpu-android_armv8.2_2.so",
    "libggml-cpu-android_armv8.6_1.so", "libggml-cpu-android_armv9.0_1.so", "libggml-cpu-android_armv9.2_1.so",
    "libggml-cpu-android_armv9.2_2.so"};

// Scores as ggml reports them on a core with dotprod + fp16 + i8mm but no SVE / SME (e.g. Cortex-X2 under Android).
const std::vector<int> kI8mmCore = {1, 5, 7, 15, 0, 0, 0};

auto scores(const std::vector<int> & values, int * calls = nullptr) {
    return [values, calls](size_t i) {
        if (calls != nullptr) ++*calls;
        return values.at(i);
    };
}

} // namespace

TEST(CpuVariant, PicksHighestScore) {
    int calls = 0;
    const auto choice = choose_cpu_variant(kAndroid, scores(kI8mmCore, &calls), nullptr);
    EXPECT_EQ(choice.index, 3);
    EXPECT_EQ(choice.score, 15);
    EXPECT_FALSE(choice.forced);
    EXPECT_TRUE(choice.warning.empty());
    EXPECT_EQ(calls, 7) << "every module is scored exactly once";
}

TEST(CpuVariant, ArmV80CoreFallsBackToBaseline) {
    // Cortex-A53 / A73: no dot product, so every variant except armv8.0_1 scores 0 (previously a SIGILL).
    const auto choice = choose_cpu_variant(kAndroid, scores({1, 0, 0, 0, 0, 0, 0}), "");
    EXPECT_EQ(choice.index, 0);
    EXPECT_EQ(choice.score, 1);
    EXPECT_TRUE(choice.warning.empty()) << "an empty override is no override";
}

TEST(CpuVariant, NothingUsable) {
    EXPECT_EQ(choose_cpu_variant(kAndroid, scores({0, 0, 0, 0, 0, 0, 0}), nullptr).index, -1);
    EXPECT_EQ(choose_cpu_variant(kAndroid, scores({-1, -1, -1, -1, -1, -1, -1}), nullptr).index, -1);
    EXPECT_EQ(choose_cpu_variant({}, scores({}), nullptr).index, -1);
}

TEST(CpuVariant, UnloadableModulesAreSkipped) {
    const auto choice = choose_cpu_variant(kAndroid, scores({1, 5, 7, -1, 0, 0, 0}), nullptr);
    EXPECT_EQ(choice.index, 2);
}

TEST(CpuVariant, TiesKeepTheFirst) {
    const auto choice = choose_cpu_variant({"a.so", "b.so"}, scores({3, 3}), nullptr);
    EXPECT_EQ(choice.index, 0);
}

TEST(CpuVariant, OverrideHonouredWhenSupported) {
    const auto choice = choose_cpu_variant(kAndroid, scores(kI8mmCore), "armv8.2_1");
    EXPECT_EQ(choice.index, 1);
    EXPECT_EQ(choice.score, 5);
    EXPECT_TRUE(choice.forced);
    EXPECT_TRUE(choice.warning.empty());
}

TEST(CpuVariant, OverrideIgnoredWhenUnsupported) {
    const auto choice = choose_cpu_variant(kAndroid, scores(kI8mmCore), "armv9.2_2");
    EXPECT_EQ(choice.index, 3) << "falls back to the best supported variant";
    EXPECT_FALSE(choice.forced);
    EXPECT_NE(choice.warning.find("KGGML_CPU_VARIANT=armv9.2_2"), std::string::npos) << choice.warning;
    EXPECT_NE(choice.warning.find("not supported"), std::string::npos) << choice.warning;
}

TEST(CpuVariant, OverrideIgnoredWhenUnknown) {
    const auto choice = choose_cpu_variant(kAndroid, scores(kI8mmCore), "x86_haswell");
    EXPECT_EQ(choice.index, 3);
    EXPECT_FALSE(choice.forced);
    EXPECT_NE(choice.warning.find("matches no"), std::string::npos) << choice.warning;
}

TEST(CpuVariant, OverrideTakesFirstSupportedMatch) {
    // "armv8.2" matches armv8.2_1 and armv8.2_2; the first one that scores above 0 wins.
    const auto choice = choose_cpu_variant(kAndroid, scores({1, 0, 7, 15, 0, 0, 0}), "armv8.2");
    EXPECT_EQ(choice.index, 2);
    EXPECT_TRUE(choice.forced);
}
