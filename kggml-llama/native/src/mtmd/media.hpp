// media.hpp - INTERNAL: what mtmd_bridge.cpp shares with tts.cpp (#414): loading a projector and turning PCM into a
// libmtmd bitmap.
#pragma once

#include "kggml_llama_mtmd.h"

#include "ggml-backend.h"
#include "mtmd.h"

#include <cstdint>
#include <memory>
#include <string>

namespace kggml::llama_mtmd {

struct BitmapDeleter {
    void operator()(mtmd_bitmap * b) const noexcept { mtmd_bitmap_free(b); }
};
using BitmapPtr = std::unique_ptr<mtmd_bitmap, BitmapDeleter>;

/// PCM (F32 / S16, interleaved, any supported rate and channel count) -> mono F32 at `target_rate`. Errors start with
/// `where`.
kggml_status make_pcm_bitmap(int32_t target_rate, const kggml_llama_media & m, const std::string & where,
                             BitmapPtr & out);

/// kggml_llama_mtmd_init() without the capability checks: loads the projector `mmproj_path` for `model`. `cb_eval`
/// (may be NULL) becomes the eval callback of every graph the projector runs. The caller frees `*out_ctx`.
kggml_status init_projector(const kggml_llama_model * model, const char * mmproj_path,
                            const kggml_llama_mtmd_params * params, ggml_backend_sched_eval_callback cb_eval,
                            void * cb_eval_user_data, mtmd_context ** out_ctx);

} // namespace kggml::llama_mtmd
