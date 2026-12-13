// Tokenizer vocabularies (#450): libkggml_diffusion embeds only CLIP; the T5, UMT5, Qwen2 and Mistral vocabularies
// come from the add-on libraries (libkggml_diffusion_vocab_<name>) through kggml_diffusion_register_vocab(). A model
// that needs an unregistered one fails to load with MODEL_LOAD_FAILED naming the add-on, never a crash.
#include "fixtures.hpp"

#include "kggml_diffusion_vocab_addons.h"

#include <array>
#include <string>
#include <utility>

using namespace kggml::test;

namespace {

bool contains(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

using Accessor = const kggml_diffusion_vocab_data * (*) ();

struct Addon {
    int32_t kind;
    Accessor accessor;
    const char * coordinate;
    const char * install;
};

constexpr std::array<Addon, KGGML_DIFFUSION_VOCAB_COUNT> kAddons{{
    {KGGML_DIFFUSION_VOCAB_T5, &kggml_diffusion_vocab_t5, "com.donfuldauer:kggml-diffusion-tokenizer-t5",
     "T5Tokenizer.install()"},
    {KGGML_DIFFUSION_VOCAB_UMT5, &kggml_diffusion_vocab_umt5, "com.donfuldauer:kggml-diffusion-tokenizer-umt5",
     "Umt5Tokenizer.install()"},
    {KGGML_DIFFUSION_VOCAB_QWEN2, &kggml_diffusion_vocab_qwen, "com.donfuldauer:kggml-diffusion-tokenizer-qwen",
     "QwenTokenizer.install()"},
    {KGGML_DIFFUSION_VOCAB_MISTRAL, &kggml_diffusion_vocab_mistral, "com.donfuldauer:kggml-diffusion-tokenizer-mistral",
     "MistralTokenizer.install()"},
}};

/// Every test starts with no vocabulary registered (registration is process-wide).
class DiffusionVocab : public ::testing::Test {
protected:
    void SetUp() override { kggml_diffusion_test_unregister_vocabs(); }

    void TearDown() override { kggml_diffusion_test_unregister_vocabs(); }
};

std::pair<kggml_status, size_t> read_vocab(int32_t kind, int32_t secondary = 0) {
    size_t size = 0;
    const kggml_status status = kggml_diffusion_test_read_vocab(kind, secondary, &size);
    return {status, size};
}

} // namespace

TEST_F(DiffusionVocab, ClipIsEmbedded) {
    const auto [status, size] = read_vocab(KGGML_DIFFUSION_VOCAB_COUNT);
    ASSERT_EQ(status, KGGML_STATUS_OK) << kggml_diffusion_last_error();
    EXPECT_GT(size, 100000U); // the CLIP BPE merges (~500 KB)
}

TEST_F(DiffusionVocab, AnUnregisteredVocabularyNamesItsAddon) {
    for (const Addon & addon : kAddons) {
        EXPECT_EQ(kggml_diffusion_vocab_registered(addon.kind), 0);
        const auto [status, size] = read_vocab(addon.kind);
        EXPECT_EQ(status, KGGML_STATUS_MODEL_LOAD_FAILED);
        EXPECT_EQ(size, 0U);
        const std::string message = kggml_diffusion_last_error();
        EXPECT_TRUE(contains(message, addon.coordinate)) << message;
        EXPECT_TRUE(contains(message, addon.install)) << message;
    }
}

TEST_F(DiffusionVocab, EachAddonProvidesItsVocabulary) {
    for (const Addon & addon : kAddons) {
        const kggml_diffusion_vocab_data * data = addon.accessor();
        ASSERT_NE(data, nullptr);
        EXPECT_EQ(data->abi_version, KGGML_DIFFUSION_VOCAB_ABI_VERSION);
        EXPECT_EQ(data->kind, addon.kind);
        EXPECT_EQ(addon.accessor(), data) << "the data is static";
        EXPECT_GT(data->primary_size, 1000000U) << addon.coordinate; // 1.7 MB (Qwen2 merges) to 9 MB (UMT5)
        ASSERT_EQ(kggml_diffusion_register_vocab(data), KGGML_STATUS_OK) << kggml_diffusion_last_error();
        EXPECT_EQ(kggml_diffusion_vocab_registered(addon.kind), 1);
        const auto [status, size] = read_vocab(addon.kind);
        ASSERT_EQ(status, KGGML_STATUS_OK) << kggml_diffusion_last_error();
        EXPECT_EQ(size, data->primary_size);
    }
    const kggml_diffusion_vocab_data * mistral = kggml_diffusion_vocab_mistral();
    ASSERT_NE(mistral->secondary, nullptr);
    const auto [status, size] = read_vocab(KGGML_DIFFUSION_VOCAB_MISTRAL, 1);
    ASSERT_EQ(status, KGGML_STATUS_OK);
    EXPECT_EQ(size, mistral->secondary_size);
    // The text vocabularies start like upstream's: a JSON object (T5) and BPE merges ("Ġ Ġ", Qwen2).
    EXPECT_EQ(kggml_diffusion_vocab_t5()->primary[0], '{');
    EXPECT_EQ(kggml_diffusion_vocab_qwen()->secondary, nullptr);
}

TEST_F(DiffusionVocab, RegisteringAgainReplacesTheData) {
    const kggml_diffusion_vocab_data * t5 = kggml_diffusion_vocab_t5();
    ASSERT_EQ(kggml_diffusion_register_vocab(t5), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_diffusion_register_vocab(t5), KGGML_STATUS_OK);
    EXPECT_EQ(read_vocab(KGGML_DIFFUSION_VOCAB_T5).second, t5->primary_size);
    // Registering T5 provides nothing else.
    EXPECT_EQ(read_vocab(KGGML_DIFFUSION_VOCAB_UMT5).first, KGGML_STATUS_MODEL_LOAD_FAILED);
}

TEST_F(DiffusionVocab, RejectsMalformedData) {
    EXPECT_EQ(kggml_diffusion_register_vocab(nullptr), KGGML_STATUS_INVALID_ARGUMENT);

    kggml_diffusion_vocab_data data = *kggml_diffusion_vocab_t5();
    data.abi_version = KGGML_DIFFUSION_VOCAB_ABI_VERSION + 1;
    EXPECT_EQ(kggml_diffusion_register_vocab(&data), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "kggml-bom")) << kggml_diffusion_last_error();

    for (const int32_t kind : {-1, static_cast<int32_t>(KGGML_DIFFUSION_VOCAB_COUNT)}) {
        data = *kggml_diffusion_vocab_t5();
        data.kind = kind;
        EXPECT_EQ(kggml_diffusion_register_vocab(&data), KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_EQ(kggml_diffusion_vocab_registered(kind), 0);
    }

    data = *kggml_diffusion_vocab_t5();
    data.primary_size = 0;
    EXPECT_EQ(kggml_diffusion_register_vocab(&data), KGGML_STATUS_INVALID_ARGUMENT);
    data = *kggml_diffusion_vocab_t5();
    data.primary = nullptr;
    EXPECT_EQ(kggml_diffusion_register_vocab(&data), KGGML_STATUS_INVALID_ARGUMENT);

    data = *kggml_diffusion_vocab_mistral();
    data.secondary = nullptr;
    EXPECT_EQ(kggml_diffusion_register_vocab(&data), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_diffusion_last_error(), "vocab.json")) << kggml_diffusion_last_error();

    for (const Addon & addon : kAddons) {
        EXPECT_EQ(kggml_diffusion_vocab_registered(addon.kind), 0) << "a rejected registration must not stick";
    }
}

TEST_F(DiffusionVocab, AModelNeedingAMissingVocabularyFailsToLoadWithoutFallback) {
    // The tokenizer constructors run inside new_sd_ctx(): VocabularyMissing is MODEL_LOAD_FAILED (no GPU fallback),
    // on the CPU and on a GPU backend alike, and the context is freed.
    const std::string path = write_gguf("kggml-diffusion-vocab-", "kggml.test.weight", 16);
    for (const int32_t gpu : {KGGML_BACKEND_CPU, KGGML_BACKEND_VULKAN}) {
        kggml_diffusion_test_throw_in_next_sd_ctx_as(KGGML_DIFFUSION_TEST_SD_CTX_THROW_VOCABULARY_MISSING, gpu);
        kggml_diffusion_context_params p = cpu_params(path);
        const int32_t refs = kggml_runtime_ref_count();
        const int64_t live = kggml_diffusion_test_live_objects();
        kggml_diffusion_context * c = nullptr;
        EXPECT_EQ(kggml_diffusion_context_create(&p, &c), KGGML_STATUS_MODEL_LOAD_FAILED);
        EXPECT_EQ(c, nullptr);
        EXPECT_EQ(kggml_runtime_ref_count(), refs);
        EXPECT_EQ(kggml_diffusion_test_live_objects(), live);
        const std::string message = kggml_diffusion_last_error();
        EXPECT_TRUE(contains(message, "com.donfuldauer:kggml-diffusion-tokenizer-t5")) << message;
        EXPECT_TRUE(contains(message, "SD3 / 3.5, FLUX.1")) << message;
    }
}
