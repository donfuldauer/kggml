// LoRA adapters (#411): the request validation of kggml_diffusion_generate() (on stub contexts, which reach every file
// check before "context has no model"), the lora_apply_mode context parameter, and the check and merge of LoRA files
// against a fake model (kggml_diffusion_test_check_lora() / _merge_lora()), which run stable-diffusion.cpp's real LoRA
// loader, name conversion and delta graph with generated tiny LoRA files.
#include "fixtures.hpp"

#include "ggml.h"

#include <kggml/non_ascii_copy.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace kggml::test;

namespace {

kggml_diffusion_generate_params lora_params(const std::vector<kggml_diffusion_lora> & loras) {
    kggml_diffusion_generate_params p{};
    EXPECT_EQ(kggml_diffusion_generate_default_params(&p), KGGML_STATUS_OK);
    p.prompt = "a lighthouse";
    p.width = 64;
    p.height = 64;
    p.sample_steps = 2;
    p.loras = loras.data();
    p.lora_count = static_cast<uint32_t>(loras.size());
    return p;
}

std::pair<kggml_status, std::string> generate(kggml_diffusion_context * c, const kggml_diffusion_generate_params & p) {
    Image img;
    const kggml_status s = kggml_diffusion_generate(c, &p, nullptr, nullptr, nullptr, img.out());
    return {s, kggml_diffusion_last_error()};
}

void expect_invalid(const std::vector<kggml_diffusion_lora> & loras, const char * needle) {
    const ContextPtr c = make_stub();
    const auto [status, message] = generate(c.get(), lora_params(loras));
    EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT) << message;
    EXPECT_NE(message.find(needle), std::string::npos) << message;
}

std::pair<kggml_status, std::string> check(const std::string & path) {
    const kggml_status s = kggml_diffusion_test_check_lora(path.c_str());
    return {s, kggml_diffusion_last_error()};
}

std::vector<float> merged(const char * path, float multiplier) {
    std::vector<float> out(KGGML_DIFFUSION_TEST_LORA_LINEAR_FLOATS);
    EXPECT_EQ(kggml_diffusion_test_merge_lora(path, multiplier, out.data(), out.size()), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
    return out;
}

ContextPtr merge_model(ggml_type type = GGML_TYPE_F32) {
    kggml_diffusion_context * c = nullptr;
    EXPECT_EQ(kggml_diffusion_test_context_create_merge_model(type, &c), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
    return ContextPtr(c);
}

std::vector<float> weight_of(const ContextPtr & c) {
    std::vector<float> out(KGGML_DIFFUSION_TEST_MODEL_WEIGHT_FLOATS);
    EXPECT_EQ(kggml_diffusion_test_merge_model_weight(c.get(), out.data(), out.size()), KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
    return out;
}

kggml_status generate_merged(const ContextPtr & c, const std::vector<kggml_diffusion_lora> & loras,
                             const char * remove_file = nullptr, bool fail_compute = false) {
    return kggml_diffusion_test_generate_with_loras(c.get(), loras.data(), static_cast<uint32_t>(loras.size()),
                                                    remove_file, fail_compute ? 1 : 0);
}

float max_difference(const std::vector<float> & a, const std::vector<float> & b) {
    float max = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        max = std::max(max, std::fabs(a[i] - b[i]));
    }
    return max;
}

} // namespace

TEST(DiffusionLora, DefaultsHaveNoLorasAndAutoApplyMode) {
    kggml_diffusion_generate_params g{};
    std::memset(&g, 0xAB, sizeof(g));
    ASSERT_EQ(kggml_diffusion_generate_default_params(&g), KGGML_STATUS_OK);
    EXPECT_EQ(g.loras, nullptr);
    EXPECT_EQ(g.lora_count, 0u);

    kggml_diffusion_context_params c{};
    std::memset(&c, 0xAB, sizeof(c));
    ASSERT_EQ(kggml_diffusion_context_default_params(&c), KGGML_STATUS_OK);
    EXPECT_EQ(c.lora_apply_mode, KGGML_DIFFUSION_LORA_APPLY_AUTO);
}

TEST(DiffusionLora, UnknownApplyModeIsRejectedBeforeLoading) {
    // cpu_params keeps model_path's c_str(): the string must outlive the call, never a temporary.
    const std::string model = "/nonexistent/model.safetensors";
    for (const int32_t mode : {-1, 3, 100}) {
        kggml_diffusion_context_params p = cpu_params(model);
        p.lora_apply_mode = mode;
        kggml_diffusion_context * c = nullptr;
        EXPECT_EQ(kggml_diffusion_context_create(&p, &c), KGGML_STATUS_INVALID_ARGUMENT) << mode;
        EXPECT_NE(std::string(kggml_diffusion_last_error()).find("lora_apply_mode"), std::string::npos);
        EXPECT_EQ(c, nullptr);
    }
}

TEST(DiffusionLora, ValidFilesPassTheRequestChecks) {
    const std::string a = write_tiny_lora(TinyLora::Valid);
    const std::string b = write_tiny_lora(TinyLora::WrongArch); // only checked against a model later
    // A stub has no model: a request whose LoRAs pass every file check reaches "context has no model".
    expect_invalid({{a.c_str(), 0.8f}, {b.c_str(), -0.5f}}, "context has no model");
    expect_invalid({{a.c_str(), 0.0f}}, "context has no model");
}

TEST(DiffusionLora, MalformedEntriesAreRejected) {
    const std::string a = write_tiny_lora(TinyLora::Valid);
    expect_invalid({{nullptr, 1.0f}}, "loras[0].path is empty");
    expect_invalid({{a.c_str(), 1.0f}, {"", 1.0f}}, "loras[1].path is empty");
    expect_invalid({{a.c_str(), std::numeric_limits<float>::quiet_NaN()}}, "must be finite");
    expect_invalid({{a.c_str(), std::numeric_limits<float>::infinity()}}, "must be finite");
    expect_invalid({{a.c_str(), 1.0f}, {a.c_str(), 0.5f}}, "more than once");

    const std::vector<kggml_diffusion_lora> many(KGGML_DIFFUSION_MAX_LORAS + 1, kggml_diffusion_lora{a.c_str(), 1.0f});
    expect_invalid(many, "at most 16 LoRAs");

    const ContextPtr c = make_stub();
    kggml_diffusion_generate_params p = lora_params({});
    p.lora_count = 1; // loras is NULL
    const auto [status, message] = generate(c.get(), p);
    EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(message.find("loras is NULL"), std::string::npos) << message;
}

TEST(DiffusionLora, UnusableFilesAreRejectedNamingThePath) {
    const std::string missing = temp_path("kggml-diffusion-missing-lora-", ".safetensors");
    expect_invalid({{missing.c_str(), 1.0f}}, "does not exist");

    const std::string directory = temp_path("kggml-diffusion-lora-dir-", "");
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    expect_invalid({{directory.c_str(), 1.0f}}, "is not a regular file");

    const std::string empty = write_file("kggml-diffusion-empty-lora-", ".safetensors", "");
    expect_invalid({{empty.c_str(), 1.0f}}, "is empty");
    expect_invalid({{empty.c_str(), 1.0f}}, empty.c_str());
}

TEST(DiffusionLora, MatchingLoraPassesTheModelCheck) {
    const auto [status, message] = check(write_tiny_lora(TinyLora::Valid));
    EXPECT_EQ(status, KGGML_STATUS_OK) << message;
}

TEST(DiffusionLora, LoadsFromAPathWithNonAsciiCharacters) {
    const NonAsciiCopy copy(write_tiny_lora(TinyLora::Valid));
    expect_invalid({{copy.path().c_str(), 1.0f}}, "context has no model"); // passes every file check
    const auto [status, message] = check(copy.path());                     // read by stable-diffusion.cpp
    EXPECT_EQ(status, KGGML_STATUS_OK) << message;
}

TEST(DiffusionLora, WrongShapeFailsTypedInsteadOfAsserting) {
    const std::string path = write_tiny_lora(TinyLora::WrongShape);
    const auto [status, message] = check(path);
    EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(message.find("does not fit this model"), std::string::npos) << message;
    EXPECT_NE(message.find("192 elements"), std::string::npos) << message;
    EXPECT_NE(message.find(path), std::string::npos) << message;
}

TEST(DiffusionLora, LoraForAnotherArchitectureFailsTyped) {
    const auto [status, message] = check(write_tiny_lora(TinyLora::WrongArch));
    EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(message.find("matches none of this model's weights"), std::string::npos) << message;
}

TEST(DiffusionLora, InconsistentRanksFailTypedInsteadOfAborting) {
    const auto [status, message] = check(write_tiny_lora(TinyLora::WrongRank));
    EXPECT_EQ(status, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(message.find("is malformed"), std::string::npos) << message;
}

TEST(DiffusionLora, FilesWithoutLoraTensorsFailTyped) {
    const auto [empty_status, empty_message] = check(write_tiny_lora(TinyLora::NoTensors));
    EXPECT_EQ(empty_status, KGGML_STATUS_INVALID_ARGUMENT) << empty_message;

    const auto [junk_status, junk_message] =
        check(write_file("kggml-diffusion-junk-lora-", ".safetensors", std::string(256, '\x5A')));
    EXPECT_EQ(junk_status, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(junk_message.find("is not a LoRA file"), std::string::npos) << junk_message;

    const auto [model_status, model_message] = check(write_truncated_gguf());
    EXPECT_EQ(model_status, KGGML_STATUS_INVALID_ARGUMENT) << model_message;
}

TEST(DiffusionLora, WeightZeroLeavesTheWeightsBitForBit) {
    const std::string path = write_tiny_lora(TinyLora::Valid);
    const std::vector<float> base = merged(nullptr, 0.0f);
    const std::vector<float> zero = merged(path.c_str(), 0.0f);
    ASSERT_EQ(base.size(), zero.size());
    EXPECT_EQ(std::memcmp(base.data(), zero.data(), base.size() * sizeof(float)), 0);
}

TEST(DiffusionLora, NonZeroWeightAddsTheScaledDelta) {
    const std::string path = write_tiny_lora(TinyLora::Valid);
    const std::vector<float> base = merged(nullptr, 0.0f);
    std::vector<float> up;
    std::vector<float> down;
    tiny_lora_up_down(up, down);
    for (const float weight : {1.0f, -0.5f}) {
        const std::vector<float> patched = merged(path.c_str(), weight);
        // weight[out][in] += multiplier * (alpha / rank = 1) * sum_r up[out][r] * down[r][in]
        for (int out = 0; out < 8; ++out) {
            for (int in = 0; in < 16; ++in) {
                float delta = 0.0f;
                for (int r = 0; r < 4; ++r) {
                    delta += up[static_cast<size_t>(out * 4 + r)] * down[static_cast<size_t>(r * 16 + in)];
                }
                const auto i = static_cast<size_t>(out * 16 + in);
                EXPECT_NEAR(patched[i], base[i] + weight * delta, 1e-5f) << "out " << out << " in " << in;
            }
        }
        EXPECT_NE(std::memcmp(base.data(), patched.data(), base.size() * sizeof(float)), 0);
    }
}

TEST(DiffusionLoraMerge, LoraThatFailsToLoadKeepsTrackOfTheOnesAlreadyMerged) {
    const std::string a = write_tiny_lora(TinyLora::Valid, 256);
    // stable-diffusion.cpp merges in hash order, so several names cover "A first" as well as "B first".
    for (int attempt = 0; attempt < 8; ++attempt) {
        const std::string b = write_tiny_lora(TinyLora::Valid, 256);
        const ContextPtr c = merge_model();
        const std::vector<float> base = weight_of(c);
        EXPECT_EQ(generate_merged(c, {{a.c_str(), 1.0f}, {b.c_str(), 1.0f}}, b.c_str()), KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_NE(std::string(kggml_diffusion_last_error()).find(b), std::string::npos) << kggml_diffusion_last_error();

        ASSERT_EQ(generate_merged(c, {}), KGGML_STATUS_OK) << kggml_diffusion_last_error();
        EXPECT_LT(max_difference(weight_of(c), base), 1e-5f) << "a LoRA stayed merged";
    }
}

TEST(DiffusionLoraMerge, FailedMergeComputeFailsTheGenerationAndRetiresTheContext) {
    const std::string a = write_tiny_lora(TinyLora::Valid, 256);
    const ContextPtr c = merge_model();
    EXPECT_EQ(generate_merged(c, {{a.c_str(), 1.0f}}, nullptr, true), KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_NE(std::string(kggml_diffusion_last_error()).find(a), std::string::npos) << kggml_diffusion_last_error();

    // The weights may hold part of the LoRA: no later generation may use them.
    EXPECT_EQ(generate_merged(c, {}), KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_NE(std::string(kggml_diffusion_last_error()).find("can no longer generate"), std::string::npos)
        << kggml_diffusion_last_error();
}

TEST(DiffusionLoraMerge, UnchangedLorasAreNotMergedAgain) {
    const std::string a = write_tiny_lora(TinyLora::Valid, 256);
    const ContextPtr c = merge_model();
    const std::vector<float> base = weight_of(c);
    ASSERT_EQ(generate_merged(c, {{a.c_str(), 0.5f}}), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    const std::vector<float> with_a = weight_of(c);
    EXPECT_GT(max_difference(with_a, base), 1e-3f);

    // Every graph compute fails, so this passes only when nothing is merged.
    EXPECT_EQ(generate_merged(c, {{a.c_str(), 0.5f}}, nullptr, true), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    EXPECT_EQ(weight_of(c), with_a);

    ASSERT_EQ(generate_merged(c, {}), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    EXPECT_LT(max_difference(weight_of(c), base), 1e-5f);
}

TEST(DiffusionLoraMerge, QuantizedWeightsAreRequantizedInsteadOfAborting) {
    const std::string a = write_tiny_lora(TinyLora::Valid, 256);
    const ContextPtr f32 = merge_model();
    ASSERT_EQ(generate_merged(f32, {{a.c_str(), 1.0f}}), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    const std::vector<float> expected = weight_of(f32);
    for (const auto & [type, tolerance] : {std::pair{GGML_TYPE_Q8_0, 0.02f}, std::pair{GGML_TYPE_Q4_0, 0.3f}}) {
        const ContextPtr c = merge_model(type);
        ASSERT_EQ(generate_merged(c, {{a.c_str(), 1.0f}}), KGGML_STATUS_OK) << kggml_diffusion_last_error();
        EXPECT_LT(max_difference(weight_of(c), expected), tolerance) << ggml_type_name(type);
    }
}

TEST(DiffusionLoraMerge, WeightTypeTheBackendCannotWriteFailsTypedBeforeMerging) {
    const std::string a = write_tiny_lora(TinyLora::Valid, 256);
    const ContextPtr c = merge_model(GGML_TYPE_IQ3_XXS); // the CPU backend cannot quantize to it at run time
    const std::vector<float> base = weight_of(c);
    EXPECT_EQ(generate_merged(c, {{a.c_str(), 1.0f}}), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_diffusion_last_error()).find("RUNTIME"), std::string::npos)
        << kggml_diffusion_last_error();
    EXPECT_EQ(weight_of(c), base);
    EXPECT_EQ(generate_merged(c, {}), KGGML_STATUS_OK) << kggml_diffusion_last_error();
}

TEST(DiffusionLoraMerge, WeightZeroIsAcceptedForAWeightTypeTheBackendCannotWrite) {
    const std::string a = write_tiny_lora(TinyLora::Valid, 256);
    const ContextPtr c = merge_model(GGML_TYPE_IQ3_XXS); // the CPU backend cannot quantize to it at run time
    const std::vector<float> base = weight_of(c);
    // Twice: the second generation finds the file already checked. Every graph compute fails, so nothing is merged.
    for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(generate_merged(c, {{a.c_str(), 0.0f}}, nullptr, true), KGGML_STATUS_OK)
            << kggml_diffusion_last_error();
    }
    EXPECT_EQ(weight_of(c), base);

    // Passing at weight 0 does not vouch for merging the file at another weight, nor for any other file.
    EXPECT_EQ(generate_merged(c, {{a.c_str(), 1.0f}}), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_diffusion_last_error()).find("cannot be merged"), std::string::npos)
        << kggml_diffusion_last_error();
    EXPECT_EQ(weight_of(c), base);

    const std::string junk = write_file("kggml-diffusion-junk-lora-", ".safetensors", std::string(256, '\x5A'));
    const std::string wrong_shape = write_tiny_lora(TinyLora::WrongShape, 256);
    for (const std::string & bad : {junk, wrong_shape}) {
        EXPECT_EQ(generate_merged(c, {{bad.c_str(), 0.0f}}), KGGML_STATUS_INVALID_ARGUMENT) << bad;
    }
}

TEST(DiffusionLoraMerge, LoraAtWeightZeroIsNotMergedSoItsFileMayDisappear) {
    const std::string never_merged = write_tiny_lora(TinyLora::Valid, 256);
    const ContextPtr c = merge_model();
    ASSERT_EQ(generate_merged(c, {{never_merged.c_str(), 0.0f}}), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    ASSERT_TRUE(std::filesystem::remove(never_merged));
    EXPECT_EQ(generate_merged(c, {}), KGGML_STATUS_OK) << kggml_diffusion_last_error();

    const std::string lowered = write_tiny_lora(TinyLora::Valid, 256);
    const ContextPtr other = merge_model();
    ASSERT_EQ(generate_merged(other, {{lowered.c_str(), 1.0f}}), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    ASSERT_EQ(generate_merged(other, {{lowered.c_str(), 0.0f}}), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    ASSERT_TRUE(std::filesystem::remove(lowered));
    EXPECT_EQ(generate_merged(other, {}), KGGML_STATUS_OK) << kggml_diffusion_last_error();
}

TEST(DiffusionLoraMerge, DeletedFileOfAMergedLoraIsStillRefused) {
    const std::string a = write_tiny_lora(TinyLora::Valid, 256);
    const ContextPtr c = merge_model();
    ASSERT_EQ(generate_merged(c, {{a.c_str(), 1.0f}}), KGGML_STATUS_OK) << kggml_diffusion_last_error();
    ASSERT_TRUE(std::filesystem::remove(a));
    EXPECT_EQ(generate_merged(c, {}), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_diffusion_last_error()).find("changed or deleted"), std::string::npos)
        << kggml_diffusion_last_error();
}

TEST(DiffusionLoraMerge, LatchedAbortAndRetiredContextComeBeforeTheModelCheck) {
    const std::string a = write_tiny_lora(TinyLora::Valid, 256);
    const std::string bad = write_tiny_lora(TinyLora::WrongShape, 256);
    const ContextPtr c = merge_model();
    kggml_diffusion_request_abort(c.get());
    const auto [aborted, abort_message] = generate(c.get(), lora_params({{bad.c_str(), 1.0f}}));
    EXPECT_EQ(aborted, KGGML_STATUS_CANCELLED) << abort_message;
    kggml_diffusion_clear_abort(c.get());

    ASSERT_EQ(generate_merged(c, {{a.c_str(), 1.0f}}, nullptr, true), KGGML_STATUS_NATIVE_FAILURE);
    const auto [retired, retired_message] = generate(c.get(), lora_params({{bad.c_str(), 1.0f}}));
    EXPECT_EQ(retired, KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_NE(retired_message.find("can no longer generate"), std::string::npos) << retired_message;
}

TEST(DiffusionLoraMerge, ReentrantGenerationIsRefusedBeforeTheModelCheck) {
    const std::string bad = write_tiny_lora(TinyLora::WrongShape, 256);
    const ContextPtr outer = merge_model();
    const ContextPtr inner = merge_model();
    struct Nested {
        const std::string & lora;
        kggml_diffusion_context * context;
        kggml_status status;
        std::string message;
    } nested{bad, inner.get(), KGGML_STATUS_OK, {}};
    int32_t held = 0;
    // The abort callback is first polled before the generation starts: the last poll, inside it, is the one checked.
    ASSERT_EQ(kggml_diffusion_test_run_model_phase(
                  outer.get(), KGGML_DIFFUSION_PHASE_DENOISING,
                  [](void * user_data) -> int32_t {
                      auto & n = *static_cast<Nested *>(user_data);
                      std::tie(n.status, n.message) = generate(n.context, lora_params({{n.lora.c_str(), 1.0f}}));
                      return 0;
                  },
                  &nested, &held),
              KGGML_STATUS_OK)
        << kggml_diffusion_last_error();
    EXPECT_EQ(nested.status, KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(nested.message.find("re-entrantly"), std::string::npos) << nested.message;
}

TEST(DiffusionSeed, RandomSeedsDifferWithinASecondAndGivenSeedsAreKept) {
    const ContextPtr c = merge_model();
    kggml_diffusion_generate_params p = lora_params({});
    // The abort callback cancels at its second poll, right before stable-diffusion.cpp runs (the first poll precedes the
    // LoRA checks): the fake model has no text encoder.
    const auto seed_for = [&](int64_t requested) {
        p.seed = requested;
        Image img;
        int polls = 0;
        const auto abort_at_second_poll = [](void * user_data) -> int32_t {
            return ++*static_cast<int *>(user_data) > 1 ? 1 : 0;
        };
        EXPECT_EQ(kggml_diffusion_generate(c.get(), &p, nullptr, abort_at_second_poll, &polls, img.out()),
                  KGGML_STATUS_CANCELLED)
            << kggml_diffusion_last_error();
        return kggml_diffusion_test_last_seed();
    };
    std::set<int64_t> seeds;
    for (const int64_t requested : {int64_t{-1}, int64_t{-1}, int64_t{-7}, std::numeric_limits<int64_t>::min()}) {
        const int64_t seed = seed_for(requested);
        EXPECT_GE(seed, 0) << requested; // stable-diffusion.cpp seeds rand() with the time for a negative one
        seeds.insert(seed);
    }
    EXPECT_EQ(seeds.size(), 4u);
    EXPECT_EQ(seed_for(0), 0);
    EXPECT_EQ(seed_for(1234567890123), 1234567890123);
}
