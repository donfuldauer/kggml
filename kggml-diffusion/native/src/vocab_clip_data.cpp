// vocab_clip_data.cpp - the CLIP BPE merges libkggml_diffusion embeds (#450), as data: stable-diffusion.cpp's own
// generated tokenizers/vocab/clip_t5.hpp at the pinned commit. A data-only translation unit, apart from
// vocab_registry.cpp (#484): scripts/ci/clang-tidy.sh leaves it out (parsing the ~29 MB header took minutes and
// analysed nothing), while the registry's logic is still analysed. Keep logic out of this file.
#include "vocab_registry.hpp"

// clip_t5.hpp also holds the T5 tokenizer.json, which the T5 add-on embeds; unreferenced here, that static array is
// not emitted.
#include "tokenizers/vocab/clip_t5.hpp"

namespace kggml::diffusion {

VocabBytes clip_merges() noexcept {
    return {clip_merges_utf8_c_str, sizeof(clip_merges_utf8_c_str)};
}

} // namespace kggml::diffusion
