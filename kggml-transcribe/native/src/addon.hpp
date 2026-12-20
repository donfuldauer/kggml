// addon.hpp - INTERNAL: the model families add-on modules registered with this engine (addon.cpp, #403).
#pragma once

#include <string>

namespace kggml::transcribe {

/// The families this library compiled plus those add-ons registered, comma-separated (kggml_transcribe_families()).
/// The pointer stays valid for the life of the process.
const char * families_csv() noexcept;

/// For a model of GGUF architecture `architecture` that no compiled or registered family serves: a sentence naming the
/// add-on module that provides it ("" when no Kggml add-on does).
std::string missing_addon_hint(const std::string & architecture);

} // namespace kggml::transcribe
