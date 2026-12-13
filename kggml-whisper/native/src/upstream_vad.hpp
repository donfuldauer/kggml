// upstream_vad.hpp - INTERNAL: hidden helpers appended to the patched whisper.cpp by cmake/kggml-whisper-patch.cmake
// (#302). Never exported.
#pragma once

#include "whisper.h"

#include <vector>

/// whisper_vad_segments_from_probs() over `probs` (one probability per VAD window), swapped into the context for the
/// call. Returns NULL on failure; free the result with whisper_vad_free_segments().
whisper_vad_segments * kggml_upstream_vad_segments_from_probs(whisper_vad_context * vctx, whisper_vad_params params,
                                                              std::vector<float> & probs);

/// Samples per VAD probability (n_window: 512 for the 16 kHz Silero models).
int kggml_upstream_vad_n_window(const whisper_vad_context * vctx);
