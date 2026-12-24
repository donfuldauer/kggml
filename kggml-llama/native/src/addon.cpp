// addon.cpp - the INTERNAL add-on interface of libkggml_llama (kggml_llama_addon.h, #450).
#include "kggml_llama_addon.h"

#include "guard.hpp"
#include "internal.hpp"

#include <atomic>

extern "C" {

KGGML_LLAMA_API int32_t kggml_llama_addon_interface(void) {
    return KGGML_LLAMA_ADDON_INTERFACE;
}

KGGML_LLAMA_API llama_model * kggml_llama_addon_model(const kggml_llama_model * model) {
    return model != nullptr ? model->model : nullptr;
}

KGGML_LLAMA_API int32_t kggml_llama_addon_model_backend(const kggml_llama_model * model) {
    return model != nullptr ? model->backend : KGGML_BACKEND_CPU;
}

KGGML_LLAMA_API kggml_status kggml_llama_addon_check_context(const kggml_llama_context * context, int32_t seq_id) {
    return kggml::llama::guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (seq_id >= 0) return kggml::llama::check_seq(context, seq_id);
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API llama_context * kggml_llama_addon_context(const kggml_llama_context * context) {
    return context != nullptr ? context->ctx : nullptr;
}

KGGML_LLAMA_API const kggml_llama_model * kggml_llama_addon_context_model(const kggml_llama_context * context) {
    return context != nullptr ? context->owner : nullptr;
}

KGGML_LLAMA_API void kggml_llama_addon_context_begin_decode(kggml_llama_context * context) {
    if (context == nullptr) return;
    context->logits_valid = false;
    context->seq_outputs.clear();
}

KGGML_LLAMA_API void kggml_llama_addon_context_end_decode(kggml_llama_context * context, int32_t logits_valid,
                                                          int32_t decoded) {
    if (context == nullptr) return;
    context->logits_valid = logits_valid != 0;
    context->outputs_count = 0; // the add-on's outputs are addressable only as the last one (idx = -1)
    // Every llama_decode() applies pending K rotations (kggml_llama_memory_seq_shift).
    if (decoded != 0) context->shift_pending = false;
}

KGGML_LLAMA_API int32_t kggml_llama_addon_resolve_threads(int32_t requested) {
    return kggml::llama::resolve_threads(requested);
}

} // extern "C"
