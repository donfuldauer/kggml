// vocab_registry.cpp - stable-diffusion.cpp's tokenizers/vocab/vocab.h, implemented by Kggml (#450). Replaces
// upstream's vocab.cpp, which embeds all six vocabularies (~20 MB): only CLIP (every SD 1.x / 2.x / XL model) is
// compiled in here; T5, UMT5, Qwen2 and Mistral are registered at run time from the tokenizer add-ons
// (libkggml_diffusion_vocab_<name>, kggml_diffusion_vocab.h). A model that needs an unregistered vocabulary throws
// VocabularyMissing while new_sd_ctx() builds its tokenizers.
#include "vocab_registry.hpp"

#include "guard.hpp"
#include "kggml_diffusion.h"

#if defined(KGGML_DIFFUSION_TEST_HOOKS)
#    include "kggml_diffusion_testing.h"
#endif

// Upstream's generated header holds the CLIP merges and the T5 tokenizer.json as `static const` arrays; only the
// CLIP array is referenced here, so the T5 one (internal linkage, unused) is not emitted.
#include "tokenizers/vocab/clip_t5.hpp"
#include "tokenizers/vocab/vocab.h"

#include <array>
#include <atomic>
#include <string>

namespace kggml::diffusion {

namespace {

std::array<std::atomic<const kggml_diffusion_vocab_data *>, KGGML_DIFFUSION_VOCAB_COUNT> g_vocab{};

struct VocabInfo {
    const char * name;
    const char * coordinate;
    const char * install;
    const char * models;
};

constexpr std::array<VocabInfo, KGGML_DIFFUSION_VOCAB_COUNT> kVocabInfo{{
    {"T5", "com.donfuldauer:kggml-diffusion-tokenizer-t5", "T5Tokenizer.install()", "SD3 / 3.5, FLUX.1, Chroma, Anima"},
    {"UMT5", "com.donfuldauer:kggml-diffusion-tokenizer-umt5", "Umt5Tokenizer.install()", "Wan 2.1 / 2.2"},
    {"Qwen2", "com.donfuldauer:kggml-diffusion-tokenizer-qwen", "QwenTokenizer.install()",
     "Qwen-Image, Z-Image, Ovis-Image, FLUX.2 klein, HiDream-O1, Anima"},
    {"Mistral", "com.donfuldauer:kggml-diffusion-tokenizer-mistral", "MistralTokenizer.install()",
     "FLUX.2, ERNIE-Image"},
}};

bool known_kind(int32_t kind) noexcept {
    return kind >= 0 && kind < KGGML_DIFFUSION_VOCAB_COUNT;
}

std::string missing_message(int32_t kind) {
    const VocabInfo & info = kVocabInfo.at(static_cast<size_t>(kind));
    return std::string("this model needs the ") + info.name + " tokenizer vocabulary (" + info.models +
           "), which is not installed: add " + info.coordinate + " and call " + info.install +
           " before creating the engine";
}

/// The registered data of `kind`, or throws VocabularyMissing.
const kggml_diffusion_vocab_data & require(int32_t kind) {
    const kggml_diffusion_vocab_data * data = g_vocab.at(static_cast<size_t>(kind)).load(std::memory_order_acquire);
    if (data == nullptr) {
        throw VocabularyMissing(kind);
    }
    return *data;
}

std::string as_string(const unsigned char * bytes, size_t size) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): unsigned char data viewed as chars for std::string
    return {reinterpret_cast<const char *>(bytes), size};
}

} // namespace

VocabularyMissing::VocabularyMissing(int32_t kind) : std::runtime_error(missing_message(kind)), kind_(kind) {}

const char * vocab_coordinate(int32_t kind) noexcept {
    return known_kind(kind) ? kVocabInfo.at(static_cast<size_t>(kind)).coordinate : "";
}

} // namespace kggml::diffusion

namespace d = kggml::diffusion;

// ---- stable-diffusion.cpp's vocab.h ------------------------------------------------------------------------------

std::string load_clip_merges() {
    return d::as_string(clip_merges_utf8_c_str, sizeof(clip_merges_utf8_c_str));
}

std::string load_t5_tokenizer_json() {
    const kggml_diffusion_vocab_data & data = d::require(KGGML_DIFFUSION_VOCAB_T5);
    return d::as_string(data.primary, data.primary_size);
}

std::string load_umt5_tokenizer_json() {
    const kggml_diffusion_vocab_data & data = d::require(KGGML_DIFFUSION_VOCAB_UMT5);
    return d::as_string(data.primary, data.primary_size);
}

std::string load_qwen2_merges() {
    const kggml_diffusion_vocab_data & data = d::require(KGGML_DIFFUSION_VOCAB_QWEN2);
    return d::as_string(data.primary, data.primary_size);
}

std::string load_mistral_merges() {
    const kggml_diffusion_vocab_data & data = d::require(KGGML_DIFFUSION_VOCAB_MISTRAL);
    return d::as_string(data.primary, data.primary_size);
}

std::string load_mistral_vocab_json() {
    const kggml_diffusion_vocab_data & data = d::require(KGGML_DIFFUSION_VOCAB_MISTRAL);
    return d::as_string(data.secondary, data.secondary_size);
}

// ---- C ABI -------------------------------------------------------------------------------------------------------

extern "C" {

KGGML_DIFFUSION_API kggml_status kggml_diffusion_register_vocab(const kggml_diffusion_vocab_data * data) {
    return d::guarded("kggml_diffusion_register_vocab", [&]() -> kggml_status {
        if (data == nullptr) {
            return d::fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_diffusion_register_vocab: data is NULL");
        }
        if (data->abi_version != KGGML_DIFFUSION_VOCAB_ABI_VERSION) {
            return d::fail(KGGML_STATUS_INVALID_ARGUMENT,
                           ("kggml_diffusion_register_vocab: vocabulary data version " +
                            std::to_string(data->abi_version) + ", this engine reads version " +
                            std::to_string(KGGML_DIFFUSION_VOCAB_ABI_VERSION) +
                            " (align the tokenizer add-on and kggml-diffusion with kggml-bom)")
                               .c_str());
        }
        if (!d::known_kind(data->kind)) {
            return d::fail(
                KGGML_STATUS_INVALID_ARGUMENT,
                ("kggml_diffusion_register_vocab: unknown vocabulary kind " + std::to_string(data->kind)).c_str());
        }
        if (data->primary == nullptr || data->primary_size == 0) {
            return d::fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_diffusion_register_vocab: empty vocabulary data");
        }
        const bool needs_secondary = data->kind == KGGML_DIFFUSION_VOCAB_MISTRAL;
        if (needs_secondary && (data->secondary == nullptr || data->secondary_size == 0)) {
            return d::fail(KGGML_STATUS_INVALID_ARGUMENT,
                           "kggml_diffusion_register_vocab: the Mistral vocabulary needs its vocab.json");
        }
        d::g_vocab.at(static_cast<size_t>(data->kind)).store(data, std::memory_order_release);
        return KGGML_STATUS_OK;
    });
}

KGGML_DIFFUSION_API int32_t kggml_diffusion_vocab_registered(int32_t kind) {
    if (!d::known_kind(kind)) {
        return 0;
    }
    return d::g_vocab.at(static_cast<size_t>(kind)).load(std::memory_order_acquire) != nullptr ? 1 : 0;
}

#if defined(KGGML_DIFFUSION_TEST_HOOKS)

KGGML_DIFFUSION_API void kggml_diffusion_test_unregister_vocabs(void) {
    for (auto & slot : d::g_vocab) {
        slot.store(nullptr, std::memory_order_release);
    }
}

KGGML_DIFFUSION_API kggml_status kggml_diffusion_test_read_vocab(int32_t kind, int32_t secondary, size_t * out_size) {
    return d::guarded("kggml_diffusion_test_read_vocab", [&]() -> kggml_status {
        if (out_size == nullptr) {
            return d::fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_diffusion_test_read_vocab: out_size is NULL");
        }
        *out_size = 0;
        try {
            std::string text;
            switch (kind) {
                case KGGML_DIFFUSION_VOCAB_T5: text = load_t5_tokenizer_json(); break;
                case KGGML_DIFFUSION_VOCAB_UMT5: text = load_umt5_tokenizer_json(); break;
                case KGGML_DIFFUSION_VOCAB_QWEN2: text = load_qwen2_merges(); break;
                case KGGML_DIFFUSION_VOCAB_MISTRAL:
                    text = secondary != 0 ? load_mistral_vocab_json() : load_mistral_merges();
                    break;
                case KGGML_DIFFUSION_VOCAB_COUNT: text = load_clip_merges(); break;
                default: return d::fail(KGGML_STATUS_INVALID_ARGUMENT, "kggml_diffusion_test_read_vocab: bad kind");
            }
            *out_size = text.size();
            return KGGML_STATUS_OK;
        } catch (const d::VocabularyMissing & e) {
            return d::fail(KGGML_STATUS_MODEL_LOAD_FAILED, e.what());
        }
    });
}

#endif // KGGML_DIFFUSION_TEST_HOOKS

} // extern "C"
