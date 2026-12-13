// vocab_registry.hpp - INTERNAL: the tokenizer vocabularies stable-diffusion.cpp reads through its
// tokenizers/vocab/vocab.h functions (#450). vocab_registry.cpp implements those functions in place of upstream's
// vocab.cpp: CLIP is embedded, T5 / UMT5 / Qwen2 / Mistral come from the tokenizer add-ons
// (kggml_diffusion_register_vocab()).
#pragma once

#include "kggml_diffusion_vocab.h"

#include <stdexcept>
#include <string>

namespace kggml::diffusion {

/// Thrown by a vocab.h function whose vocabulary no add-on registered. stable-diffusion.cpp builds its tokenizers in
/// new_sd_ctx(), so kggml_diffusion_context_create() catches it there and returns KGGML_STATUS_MODEL_LOAD_FAILED
/// with what(), which names the add-on to add.
class VocabularyMissing : public std::runtime_error {
public:
    explicit VocabularyMissing(int32_t kind);

    [[nodiscard]] int32_t kind() const noexcept { return kind_; }

private:
    int32_t kind_;
};

/// The Maven coordinate of the add-on providing `kind` ("" for an unknown kind).
const char * vocab_coordinate(int32_t kind) noexcept;

} // namespace kggml::diffusion
