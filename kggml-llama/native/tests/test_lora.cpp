// LoRA adapters (#296): the typed pre-check of kggml_llama_lora_load(), identity / info, kggml_llama_context_set_loras()
// argument validation, the effect of an adapter on logits and embeddings, and deterministic freeing.
#include "fixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

using namespace kggml::test;

namespace {

struct LoraDeleter {
    void operator()(kggml_llama_lora * l) const noexcept { kggml_llama_lora_free(l); }
};
using LoraPtr = std::unique_ptr<kggml_llama_lora, LoraDeleter>;

LoraPtr load_lora(kggml_llama_model * model, const std::string & path) {
    kggml_llama_lora * l = nullptr;
    const kggml_status s = kggml_llama_lora_load(model, path.c_str(), &l);
    EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_last_error();
    return LoraPtr(l);
}

/// The status and last error of a load expected to fail; checks nothing was returned.
std::pair<kggml_status, std::string> load_failure(kggml_llama_model * model, const char * path) {
    kggml_llama_lora * l = reinterpret_cast<kggml_llama_lora *>(static_cast<uintptr_t>(1));
    const kggml_status s = kggml_llama_lora_load(model, path, &l);
    std::string error = kggml_llama_last_error();
    EXPECT_EQ(l, nullptr);
    kggml_llama_lora_free(s == KGGML_STATUS_OK ? l : nullptr);
    return {s, error};
}

std::vector<float> logits_after_prompt(kggml_llama_context * ctx) {
    EXPECT_EQ(kggml_llama_memory_clear(ctx), KGGML_STATUS_OK);
    const auto prompt = letter_prompt(8);
    EXPECT_EQ(kggml_llama_decode(ctx, prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    return last_logits(ctx);
}

std::vector<float> embedding_of(kggml_llama_context * ctx) {
    EXPECT_EQ(kggml_llama_memory_clear(ctx), KGGML_STATUS_OK);
    const auto prompt = letter_prompt(8);
    EXPECT_EQ(kggml_llama_decode(ctx, prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    std::vector<float> out(static_cast<size_t>(kTinyEmbd));
    int32_t n = 0;
    EXPECT_EQ(kggml_llama_get_embeddings(ctx, 0, 0, out.data(), static_cast<int32_t>(out.size()), &n), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    out.resize(static_cast<size_t>(n));
    return out;
}

kggml_status set_one(kggml_llama_context * ctx, kggml_llama_lora * lora, float scale) {
    kggml_llama_lora * const loras[1] = {lora};
    const float scales[1] = {scale};
    return kggml_llama_context_set_loras(ctx, loras, scales, 1);
}

/// Copies `from` to a temp file named `stem`, letting `patch` change the bytes first.
std::string copy_to(const std::string & from, const char * stem, void (*patch)(std::vector<char> &) = nullptr) {
    std::ifstream in(from, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (patch != nullptr) patch(bytes);
    const std::string to = ::testing::TempDir() + stem;
    std::ofstream out(to, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return to;
}

class LlamaLoraTest : public ::testing::Test {
protected:
    void SetUp() override {
        for (auto v : {TinyLora::VALID, TinyLora::WRONG_SHAPE, TinyLora::WRONG_ARCH, TinyLora::NOT_ADAPTER,
                       TinyLora::ALORA, TinyLora::TRUNCATED}) {
            static_cast<void>(tiny_lora_path(v)); // written before the live-object baseline
        }
#if defined(KGGML_LLAMA_TEST_HOOKS)
        baseline_ = kggml_llama_test_live_objects();
#endif
        model_ = load_tiny_model();
        ASSERT_TRUE(model_);
    }
    void TearDown() override {
        model_.reset();
#if defined(KGGML_LLAMA_TEST_HOOKS)
        EXPECT_EQ(kggml_llama_test_live_objects(), baseline_) << "every model / context / adapter was freed";
#endif
    }
    ModelPtr model_;
#if defined(KGGML_LLAMA_TEST_HOOKS)
    int64_t baseline_ = 0;
#endif
};

TEST_F(LlamaLoraTest, ValidAdapterLoadsWithItsInfo) {
    LoraPtr lora = load_lora(model_.get(), tiny_lora_path(TinyLora::VALID));
    ASSERT_TRUE(lora);
    kggml_llama_lora_info info{};
    ASSERT_EQ(kggml_llama_lora_get_info(lora.get(), &info), KGGML_STATUS_OK);
    EXPECT_FLOAT_EQ(info.alpha, 8.0f);
    EXPECT_EQ(info.size_bytes, 4U * 4U * 32U * 4U); // four rank-4 x 32 F32 matrices
    EXPECT_NE(info.identity, 0U);
}

TEST_F(LlamaLoraTest, IdentityIsPathIndependentAndContentDependent) {
    LoraPtr a = load_lora(model_.get(), tiny_lora_path(TinyLora::VALID));
    const std::string copy = copy_to(tiny_lora_path(TinyLora::VALID), "kggml-llama-lora-copy.gguf");
    LoraPtr b = load_lora(model_.get(), copy);
    ASSERT_TRUE(a && b);
    kggml_llama_lora_info ia{};
    kggml_llama_lora_info ib{};
    ASSERT_EQ(kggml_llama_lora_get_info(a.get(), &ia), KGGML_STATUS_OK);
    ASSERT_EQ(kggml_llama_lora_get_info(b.get(), &ib), KGGML_STATUS_OK);
    EXPECT_EQ(ia.identity, ib.identity);
    b.reset();
    static_cast<void>(std::remove(copy.c_str()));

    // The same layout (size, alpha, tensor names and shapes) with one other weight: another adapter.
    const std::string changed = copy_to(tiny_lora_path(TinyLora::VALID), "kggml-llama-lora-changed.gguf",
                                        [](std::vector<char> & bytes) { bytes[bytes.size() - 1] ^= 0x01; });
    LoraPtr c = load_lora(model_.get(), changed);
    ASSERT_TRUE(c);
    kggml_llama_lora_info ic{};
    ASSERT_EQ(kggml_llama_lora_get_info(c.get(), &ic), KGGML_STATUS_OK);
    EXPECT_NE(ia.identity, ic.identity);
    EXPECT_EQ(ia.size_bytes, ic.size_bytes);
    c.reset();
    static_cast<void>(std::remove(changed.c_str()));

    kggml_llama_lora_info none{};
    EXPECT_EQ(kggml_llama_lora_get_info(nullptr, &none), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_lora_get_info(a.get(), nullptr), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(LlamaLoraTest, ArgumentErrorsAreInvalidArgument) {
    kggml_llama_lora * l = nullptr;
    EXPECT_EQ(kggml_llama_lora_load(model_.get(), nullptr, &l), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_lora_load(model_.get(), "", &l), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_lora_load(nullptr, tiny_lora_path(TinyLora::VALID).c_str(), &l),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_lora_load(model_.get(), tiny_lora_path(TinyLora::VALID).c_str(), nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(l, nullptr);
    kggml_llama_lora_free(nullptr); // no-op
}

TEST_F(LlamaLoraTest, EveryPrecheckRowHasItsStatusAndMessage) {
    struct Row {
        std::string path;
        kggml_status status;
        const char * fragment;
    };
    const std::string missing = ::testing::TempDir() + "kggml-llama-no-such-lora.gguf";
    std::vector<Row> rows = {
        {missing, KGGML_STATUS_MODEL_LOAD_FAILED, "cannot open adapter file"},
        {garbage_model_path(), KGGML_STATUS_MODEL_LOAD_FAILED, "not a readable GGUF file"},
        {tiny_lora_path(TinyLora::NOT_ADAPTER), KGGML_STATUS_INVALID_ARGUMENT,
         "is not a LoRA adapter (general.type = 'model')"},
        {tiny_model_path(), KGGML_STATUS_INVALID_ARGUMENT, "is not a LoRA adapter (general.type = '')"},
        {tiny_lora_path(TinyLora::WRONG_ARCH), KGGML_STATUS_INVALID_ARGUMENT,
         "adapter is for 'gpt2', the model is 'llama'"},
        {tiny_lora_path(TinyLora::ALORA), KGGML_STATUS_INVALID_ARGUMENT,
         "activated LoRA (aLoRA) adapters are not supported"},
        {tiny_lora_path(TinyLora::WRONG_SHAPE), KGGML_STATUS_INVALID_ARGUMENT, "llama.cpp rejected the adapter"},
        {tiny_lora_path(TinyLora::TRUNCATED), KGGML_STATUS_INVALID_ARGUMENT, "llama.cpp rejected the adapter"},
    };
    // adapter.lora.alpha patched to NaN (its f32 value follows the key and its u32 type).
    const std::string nan_alpha =
        copy_to(tiny_lora_path(TinyLora::VALID), "kggml-llama-lora-nan-alpha.gguf", [](std::vector<char> & bytes) {
            const std::string key = "adapter.lora.alpha";
            const auto at = std::search(bytes.begin(), bytes.end(), key.begin(), key.end());
            ASSERT_NE(at, bytes.end());
            const auto value = static_cast<size_t>(at - bytes.begin()) + key.size() + 4;
            const unsigned char nan[4] = {0x00, 0x00, 0xC0, 0x7F};
            std::memcpy(bytes.data() + value, nan, sizeof(nan));
        });
    rows.push_back({nan_alpha, KGGML_STATUS_INVALID_ARGUMENT, "adapter.lora.alpha is not finite"});
    for (const auto & row : rows) {
        const auto [status, error] = load_failure(model_.get(), row.path.c_str());
        EXPECT_EQ(status, row.status) << row.path << ": " << error;
        EXPECT_NE(error.find(row.fragment), std::string::npos) << row.path << ": " << error;
    }
    static_cast<void>(std::remove(nan_alpha.c_str()));
}

TEST_F(LlamaLoraTest, SetLorasValidatesItsArguments) {
    ContextPtr ctx = make_context(model_.get(), small_context_params());
    LoraPtr lora = load_lora(model_.get(), tiny_lora_path(TinyLora::VALID));
    ASSERT_TRUE(ctx && lora);

    EXPECT_EQ(kggml_llama_context_set_loras(ctx.get(), nullptr, nullptr, 0), KGGML_STATUS_OK); // clears, no assert
    EXPECT_EQ(kggml_llama_context_set_loras(ctx.get(), nullptr, nullptr, 1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_context_set_loras(ctx.get(), nullptr, nullptr, -1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_context_set_loras(nullptr, nullptr, nullptr, 0), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(set_one(ctx.get(), nullptr, 1.0f), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(set_one(ctx.get(), lora.get(), std::numeric_limits<float>::quiet_NaN()), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(set_one(ctx.get(), lora.get(), std::numeric_limits<float>::infinity()), KGGML_STATUS_INVALID_ARGUMENT);

    // An adapter of another model (same file, other model instance).
    ModelPtr other = load_tiny_model();
    ASSERT_TRUE(other);
    LoraPtr foreign = load_lora(other.get(), tiny_lora_path(TinyLora::VALID));
    ASSERT_TRUE(foreign);
    EXPECT_EQ(set_one(ctx.get(), foreign.get(), 1.0f), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_last_error()).find("another model"), std::string::npos);
    foreign.reset();
    other.reset();

    EXPECT_EQ(set_one(ctx.get(), lora.get(), 1.0f), KGGML_STATUS_OK);
    EXPECT_EQ(set_one(ctx.get(), lora.get(), -0.5f), KGGML_STATUS_OK);
    // Clear before freeing: the context must not keep a freed adapter.
    EXPECT_EQ(kggml_llama_context_set_loras(ctx.get(), nullptr, nullptr, 0), KGGML_STATUS_OK);
}

TEST_F(LlamaLoraTest, AdapterChangesLogitsAndScaleZeroMatchesNoAdapter) {
    ContextPtr ctx = make_context(model_.get(), small_context_params());
    LoraPtr lora = load_lora(model_.get(), tiny_lora_path(TinyLora::VALID));
    ASSERT_TRUE(ctx && lora);

    const std::vector<float> base = logits_after_prompt(ctx.get());
    ASSERT_EQ(set_one(ctx.get(), lora.get(), 1.0f), KGGML_STATUS_OK);
    const std::vector<float> adapted = logits_after_prompt(ctx.get());
    ASSERT_EQ(set_one(ctx.get(), lora.get(), 0.0f), KGGML_STATUS_OK);
    const std::vector<float> zero = logits_after_prompt(ctx.get());
    ASSERT_EQ(base.size(), static_cast<size_t>(kTinyVocab));
    ASSERT_EQ(adapted.size(), base.size());

    float max_diff = 0.0f;
    for (size_t i = 0; i < base.size(); ++i) max_diff = std::max(max_diff, std::fabs(adapted[i] - base[i]));
    EXPECT_GT(max_diff, 1e-3f) << "the adapter changes the logits";
    EXPECT_EQ(zero, base) << "scale 0 is bit-identical to no adapter";

    ASSERT_EQ(kggml_llama_context_set_loras(ctx.get(), nullptr, nullptr, 0), KGGML_STATUS_OK);
    EXPECT_EQ(logits_after_prompt(ctx.get()), base);
}

TEST_F(LlamaLoraTest, AdapterChangesEmbeddings) {
    kggml_llama_context_params p = small_context_params();
    p.embeddings = 1;
    p.n_batch = 32;
    LoraPtr lora = load_lora(model_.get(), tiny_lora_path(TinyLora::VALID)); // outlives the context it is set on
    ContextPtr ctx = make_context(model_.get(), p);
    ASSERT_TRUE(ctx && lora);
    const std::vector<float> base = embedding_of(ctx.get());
    ASSERT_EQ(set_one(ctx.get(), lora.get(), 1.0f), KGGML_STATUS_OK);
    const std::vector<float> adapted = embedding_of(ctx.get());
    ASSERT_FALSE(base.empty());
    EXPECT_NE(base, adapted);
}

TEST_F(LlamaLoraTest, ContextsAndAdaptersFreeInAnyValidOrder) {
    LoraPtr lora = load_lora(model_.get(), tiny_lora_path(TinyLora::VALID));
    {
        ContextPtr ctx = make_context(model_.get(), small_context_params());
        ASSERT_EQ(set_one(ctx.get(), lora.get(), 1.0f), KGGML_STATUS_OK);
        static_cast<void>(logits_after_prompt(ctx.get()));
    } // the context goes first, with the adapter still set on it
    lora.reset(); // then the adapter, before the model (TearDown)
}

} // namespace
