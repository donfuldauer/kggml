// Spike #401: link stubs for the transcribe.cpp families the spike does not compile.
//
// src/transcribe.cpp's legacy .bin loader (whisper.cpp ggml-*.bin and the Silero VAD .bin) calls into the whisper and
// silero_vad families directly instead of through the arch registry. kggml keeps Whisper in :kggml-whisper and Silero
// in #302, so a .bin path is rejected here; GGUF models go through the registry. A kggml integration would carry this
// as a configure-time patch (or upstream a TRANSCRIBE_FAMILY_* guard), not as stubs.
#include "transcribe.h"

namespace transcribe {
namespace whisper {
transcribe_status load_from_bin_header(const char *, transcribe_model ** out_model) {
    if (out_model != nullptr) {
        *out_model = nullptr;
    }
    return TRANSCRIBE_ERR_NOT_IMPLEMENTED;
}

transcribe_status load_from_bin_weights(const transcribe_model_load_params *, transcribe_model *) {
    return TRANSCRIBE_ERR_NOT_IMPLEMENTED;
}
}  // namespace whisper

namespace silero_vad {
transcribe_status load_from_bin_header(const char *, transcribe_model ** out_model) {
    if (out_model != nullptr) {
        *out_model = nullptr;
    }
    return TRANSCRIBE_ERR_NOT_IMPLEMENTED;
}

transcribe_status load_from_bin_weights(const transcribe_model_load_params *, transcribe_model *) {
    return TRANSCRIBE_ERR_NOT_IMPLEMENTED;
}
}  // namespace silero_vad
}  // namespace transcribe
