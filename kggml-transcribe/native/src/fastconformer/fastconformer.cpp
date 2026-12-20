// fastconformer.cpp - the C ABI of libkggml_transcribe_fastconformer (kggml_transcribe_fastconformer.h, #403): registers
// transcribe.cpp's parakeet family, compiled into this library, with libkggml_transcribe (kggml_transcribe_addon.h).
#include "kggml_transcribe_addon.h"
#include "kggml_transcribe_fastconformer.h"

#include "transcribe-arch.h" // transcribe::Arch (transcribe.cpp src/)

namespace transcribe {
namespace parakeet {
extern const Arch arch; // src/arch/parakeet/model.cpp
} // namespace parakeet
} // namespace transcribe

extern "C" {

KGGML_TRANSCRIBE_FASTCONFORMER_API const char * kggml_transcribe_fastconformer_version(void) {
    return KGGML_TRANSCRIBE_FASTCONFORMER_VERSION_STRING;
}

KGGML_TRANSCRIBE_FASTCONFORMER_API const char * kggml_transcribe_fastconformer_family(void) {
    return "parakeet";
}

KGGML_TRANSCRIBE_FASTCONFORMER_API kggml_status kggml_transcribe_fastconformer_install(void) {
    // kggml_transcribe_addon_register_family() runs behind libkggml_transcribe's exception firewall and records the
    // reason of a failure in kggml_transcribe_last_error(); nothing here can throw.
    return kggml_transcribe_addon_register_family(KGGML_TRANSCRIBE_ADDON_INTERFACE,
                                                  KGGML_TRANSCRIBE_FASTCONFORMER_VERSION_STRING,
                                                  kggml_transcribe_fastconformer_family(), &transcribe::parakeet::arch);
}

} // extern "C"
