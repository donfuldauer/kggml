// mtmd_bridge.cpp - extern "C" libmtmd wrapper of the multimodal add-on (kggml_llama_mtmd.h, #450): projector
// lifecycle and in-memory image evaluation. Images are wrapped (raw RGB) or decoded from memory (PNG / JPEG / ...);
// nothing is ever written to disk. The engine's model and context objects are reached through libkggml_llama's add-on
// interface (kggml_llama_addon.h), never through their layout.
#include "kggml_llama_mtmd.h"

#include "guard.hpp"
#include "kggml_llama_addon.h"
#include "llama.h"

#include "mtmd-helper.h"
#include "mtmd.h"
#include "projector_alloc.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct kggml_llama_mtmd {
    kggml::llama_mtmd::LiveCounter live;
    const kggml_llama_model * owner = nullptr; // identity check only
    mtmd_context * ctx = nullptr;

    kggml_llama_mtmd() = default;
    kggml_llama_mtmd(const kggml_llama_mtmd &) = delete;
    kggml_llama_mtmd & operator=(const kggml_llama_mtmd &) = delete;
    kggml_llama_mtmd(kggml_llama_mtmd &&) = delete;
    kggml_llama_mtmd & operator=(kggml_llama_mtmd &&) = delete;
    ~kggml_llama_mtmd() {
        if (ctx != nullptr) {
            mtmd_free(ctx);
        }
    }
};

struct kggml_llama_mtmd_chunks {
    struct Deleter {
        void operator()(mtmd_input_chunks * c) const noexcept { mtmd_input_chunks_free(c); }
    };
    kggml::llama_mtmd::LiveCounter live;
    const kggml_llama_mtmd * owner = nullptr; // identity check only
    std::unique_ptr<mtmd_input_chunks, Deleter> chunks;
    int32_t n_images = 0;
};

namespace kggml::llama_mtmd {
namespace {

kggml_llama_mtmd_params default_mtmd_params() {
    kggml_llama_mtmd_params p{};
    p.backend = KGGML_BACKEND_CPU;
    p.n_threads = 0;
    p.flash_attn = -1;
    p.image_min_tokens = 0;
    p.image_max_tokens = 0;
    p.warmup = 0;
    return p;
}

struct BitmapDeleter {
    void operator()(mtmd_bitmap * b) const noexcept { mtmd_bitmap_free(b); }
};
using BitmapPtr = std::unique_ptr<mtmd_bitmap, BitmapDeleter>;

kggml_status check_mtmd(const kggml_llama_mtmd * mtmd) noexcept {
    if (mtmd == nullptr || mtmd->ctx == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "mtmd is NULL");
    }
    return KGGML_STATUS_OK;
}

/// Wraps / decodes one caller image into an mtmd_bitmap (in memory only).
kggml_status make_bitmap(mtmd_context * ctx, const kggml_llama_image & image, int32_t index, BitmapPtr & out) {
    const std::string where = "image " + std::to_string(index) + ": ";
    if (image.data == nullptr || image.size == 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, (where + "data is NULL or empty").c_str());
    }
    switch (image.format) {
        case KGGML_LLAMA_IMAGE_RGB: {
            if (image.width == 0 || image.height == 0) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT, (where + "width and height must be > 0").c_str());
            }
            const uint64_t expected = static_cast<uint64_t>(image.width) * image.height * 3u;
            if (expected != image.size) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT, (where + "RGB size " + std::to_string(image.size) +
                                                            " != width * height * 3 = " + std::to_string(expected))
                                                               .c_str());
            }
            out.reset(mtmd_bitmap_init(image.width, image.height, image.data));
            break;
        }
        case KGGML_LLAMA_IMAGE_ENCODED: {
            // A few header bytes can declare a huge image: check the declared size before anything is decoded, so a
            // decompression bomb cannot allocate gigabytes (#387). Formats without a readable header are left to the
            // decoder, which rejects them.
            mtmd_helper_media_meta meta{};
            if (mtmd_helper_get_media_meta(image.data, image.size, mtmd_helper_init_opt_default(), &meta) == 0 &&
                meta.type != MTMD_HELPER_MEDIA_TYPE_AUDIO) {
                // A BMP stored top-down declares a negative height, which the header reader passes through as a
                // wrapped uint32: compare the magnitude.
                const auto magnitude = [](uint32_t v) -> uint64_t {
                    return v > static_cast<uint32_t>(INT32_MAX) ? (uint64_t{1} << 32U) - v : v;
                };
                const uint64_t width = magnitude(meta.width);
                const uint64_t height = magnitude(meta.height);
                const uint64_t pixels = width * height;
                if (width > KGGML_LLAMA_MAX_IMAGE_SIDE || height > KGGML_LLAMA_MAX_IMAGE_SIDE ||
                    pixels > KGGML_LLAMA_MAX_IMAGE_PIXELS) {
                    return fail(KGGML_STATUS_INVALID_ARGUMENT,
                                (where + "encoded image declares " + std::to_string(width) + "x" +
                                 std::to_string(height) + " pixels; at most " +
                                 std::to_string(KGGML_LLAMA_MAX_IMAGE_SIDE) + " per side and " +
                                 std::to_string(KGGML_LLAMA_MAX_IMAGE_PIXELS) + " in all are decoded")
                                    .c_str());
                }
            }
            const mtmd_helper_bitmap_wrapper wrapped =
                mtmd_helper_bitmap_init_from_buf(ctx, image.data, image.size, false, mtmd_helper_init_opt_default());
            if (wrapped.video_ctx != nullptr) {
                mtmd_helper_video_free(wrapped.video_ctx);
            }
            out.reset(wrapped.bitmap);
            if (!out) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT,
                            (where + "could not decode the encoded image / audio bytes").c_str());
            }
            // A header can declare a zero width or height that the decoder accepts (fuzz_llama_image, #204);
            // libmtmd's preprocessing has nothing to resize then.
            if (!mtmd_bitmap_is_audio(out.get()) &&
                (mtmd_bitmap_get_nx(out.get()) == 0 || mtmd_bitmap_get_ny(out.get()) == 0)) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT,
                            (where + "decoded image has a zero width or height").c_str());
            }
            break;
        }
        default:
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        (where + "unknown format " + std::to_string(image.format)).c_str());
    }
    if (!out) return fail(KGGML_STATUS_OUT_OF_MEMORY, (where + "bitmap allocation failed").c_str());
    return KGGML_STATUS_OK;
}

/// Checks `context` (and `seq_id` unless < 0) through the engine; its message becomes this library's last error.
kggml_status check_context(const kggml_llama_context * context, int32_t seq_id) {
    const kggml_status s = kggml_llama_addon_check_context(context, seq_id);
    if (s != KGGML_STATUS_OK) {
        const char * reason = kggml_llama_last_error();
        return fail(s, reason != nullptr && reason[0] != '\0' ? reason : "invalid context");
    }
    return KGGML_STATUS_OK;
}

} // namespace
} // namespace kggml::llama_mtmd

using kggml::llama_mtmd::fail;
using kggml::llama_mtmd::guarded;

extern "C" {

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_default_params(kggml_llama_mtmd_params * params) {
    return guarded(__func__, [&] {
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        *params = kggml::llama_mtmd::default_mtmd_params();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_init(kggml_llama_model * model, const char * mmproj_path,
                                                        const kggml_llama_mtmd_params * params,
                                                        kggml_llama_mtmd ** out_mtmd) {
    return guarded(__func__, [&] {
        if (out_mtmd == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_mtmd is NULL");
        *out_mtmd = nullptr;
        llama_model * llama = kggml_llama_addon_model(model);
        if (llama == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "model is NULL");
        if (mmproj_path == nullptr || mmproj_path[0] == '\0') {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "mmproj_path is NULL or empty");
        }
        kggml_llama_mtmd_params p = kggml::llama_mtmd::default_mtmd_params();
        if (params != nullptr) {
            p = *params;
        } else {
            p.backend = kggml_llama_addon_model_backend(model);
        }
        if (p.backend < KGGML_BACKEND_CPU || p.backend > KGGML_BACKEND_COREML) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("unknown backend kind " + std::to_string(p.backend)).c_str());
        }
        if (p.backend == KGGML_BACKEND_COREML) {
            return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, "libmtmd has no CoreML backend (use Metal or CPU)");
        }
        if (p.backend != KGGML_BACKEND_CPU) {
            int32_t available = 0;
            if (kggml_runtime_backend_available(p.backend, &available) != KGGML_STATUS_OK || available != 1) {
                return fail(KGGML_STATUS_BACKEND_UNAVAILABLE,
                            "requested GPU backend is not available in this kggml runtime / on this device");
            }
        }
        if (p.n_threads < 0 || p.image_min_tokens < 0 || p.image_max_tokens < 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_threads / image_min_tokens / image_max_tokens must be >= 0");
        }
        if (p.flash_attn < -1 || p.flash_attn > 1)
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "flash_attn must be -1, 0 or 1");
        {
            std::FILE * f = std::fopen(mmproj_path, "rb");
            if (f == nullptr) {
                return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                            (std::string("cannot open mmproj file '") + mmproj_path + "'").c_str());
            }
            // Read-only existence probe: a failing fclose() cannot lose data.
            static_cast<void>(std::fclose(f));
        }

        mtmd_context_params mparams = mtmd_context_params_default();
        mparams.use_gpu = p.backend != KGGML_BACKEND_CPU; // decided before any clip backend exists
        mparams.print_timings = false;
        mparams.n_threads = kggml_llama_addon_resolve_threads(p.n_threads);
        mparams.flash_attn_type = static_cast<llama_flash_attn_type>(p.flash_attn);
        mparams.warmup = p.warmup != 0;
        mparams.image_min_tokens = p.image_min_tokens;
        mparams.image_max_tokens = p.image_max_tokens;

        auto mtmd = std::make_unique<kggml_llama_mtmd>();
        mtmd->owner = model;
        const kggml::llama_mtmd::projector_alloc::Scope alloc_scope;
        mtmd->ctx = mtmd_init_from_file(mmproj_path, llama, mparams);
        if (mtmd->ctx == nullptr && alloc_scope.failed()) {
            // #276: a refused projector weight buffer. On a GPU the engine may retry on the CPU.
            const bool gpu = alloc_scope.failed_on_gpu();
            return fail(gpu ? KGGML_STATUS_BACKEND_UNAVAILABLE : KGGML_STATUS_OUT_OF_MEMORY,
                        (std::string("libmtmd could not allocate the ") + alloc_scope.buffer_type() +
                         " projector weight buffer for '" + mmproj_path + "'" +
                         (gpu ? " (the GPU refused it)" : " (out of memory)"))
                            .c_str());
        }
        if (mtmd->ctx == nullptr) {
            return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                        (std::string("libmtmd could not load projector '") + mmproj_path +
                         "' (invalid file or not compatible with the text model)")
                            .c_str());
        }
        *out_mtmd = mtmd.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_free(kggml_llama_mtmd * mtmd) {
    try {
        delete mtmd;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
    }
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_get_caps(kggml_llama_mtmd * mtmd, int32_t * out_vision,
                                                            int32_t * out_audio, int32_t * out_audio_sample_rate) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama_mtmd::check_mtmd(mtmd); s != KGGML_STATUS_OK) return s;
        if (out_vision != nullptr) *out_vision = mtmd_support_vision(mtmd->ctx) ? 1 : 0;
        if (out_audio != nullptr) *out_audio = mtmd_support_audio(mtmd->ctx) ? 1 : 0;
        if (out_audio_sample_rate != nullptr) *out_audio_sample_rate = mtmd_get_audio_sample_rate(mtmd->ctx);
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_MTMD_API const char * kggml_llama_mtmd_default_marker(void) {
    try {
        return mtmd_default_marker();
    } catch (...) {
        return "<__media__>";
    }
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tokenize(kggml_llama_mtmd * mtmd, const char * prompt,
                                                            const kggml_llama_image * images, int32_t n_images,
                                                            int32_t add_special, int32_t parse_special,
                                                            kggml_llama_mtmd_chunks ** out_chunks) {
    return guarded(__func__, [&]() -> kggml_status {
        if (out_chunks == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_chunks is NULL");
        *out_chunks = nullptr;
        if (const auto s = kggml::llama_mtmd::check_mtmd(mtmd); s != KGGML_STATUS_OK) return s;
        if (prompt == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "prompt is NULL");
        if (n_images < 0 || (n_images > 0 && images == nullptr)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "images is NULL or n_images < 0");
        }

        // The bitmaps only live for this call: mtmd_tokenize() preprocesses them into the chunks.
        std::vector<kggml::llama_mtmd::BitmapPtr> owned(static_cast<size_t>(n_images));
        std::vector<const mtmd_bitmap *> bitmaps(static_cast<size_t>(n_images));
        for (int32_t i = 0; i < n_images; ++i) {
            if (const auto s = kggml::llama_mtmd::make_bitmap(mtmd->ctx, images[i], i, owned[static_cast<size_t>(i)]);
                s != KGGML_STATUS_OK) {
                return s;
            }
            bitmaps[static_cast<size_t>(i)] = owned[static_cast<size_t>(i)].get();
        }

        auto result = std::make_unique<kggml_llama_mtmd_chunks>();
        result->owner = mtmd;
        result->n_images = n_images;
        result->chunks.reset(mtmd_input_chunks_init());
        if (!result->chunks) return fail(KGGML_STATUS_OUT_OF_MEMORY, "mtmd_input_chunks_init failed");
        mtmd_input_text text{prompt, std::strlen(prompt), add_special != 0, parse_special != 0};
        const int32_t tok = mtmd_tokenize(mtmd->ctx, result->chunks.get(), &text, bitmaps.data(), bitmaps.size());
        if (tok != 0) {
            const std::string marker = mtmd_default_marker();
            const std::string prompt_str(prompt, text.text_len);
            size_t marker_count = 0;
            if (!marker.empty()) {
                for (size_t pos = 0; (pos = prompt_str.find(marker, pos)) != std::string::npos; pos += marker.size()) {
                    ++marker_count;
                }
            }
            if (tok == 1 || marker_count != static_cast<size_t>(n_images)) {
                return fail(
                    KGGML_STATUS_INVALID_ARGUMENT,
                    ("the number of media markers in the prompt does not match n_images = " + std::to_string(n_images))
                        .c_str());
            }
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("image preprocessing failed (mtmd_tokenize = " + std::to_string(tok) + ")").c_str());
        }
        *out_chunks = result.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_chunks_free(kggml_llama_mtmd_chunks * chunks) {
    try {
        delete chunks;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
    }
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_chunks_info(const kggml_llama_mtmd_chunks * chunks,
                                                               int32_t * out_n_tokens, int32_t * out_n_pos,
                                                               int32_t * out_n_images) {
    return guarded(__func__, [&]() -> kggml_status {
        if (chunks == nullptr || !chunks->chunks) return fail(KGGML_STATUS_INVALID_ARGUMENT, "chunks is NULL");
        const size_t n_tokens = mtmd_helper_get_n_tokens(chunks->chunks.get());
        const llama_pos n_pos = mtmd_helper_get_n_pos(chunks->chunks.get());
        if (out_n_tokens != nullptr) *out_n_tokens = n_tokens > INT32_MAX ? INT32_MAX : static_cast<int32_t>(n_tokens);
        if (out_n_pos != nullptr) *out_n_pos = n_pos;
        if (out_n_images != nullptr) *out_n_images = chunks->n_images;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_eval_chunks(kggml_llama_mtmd * mtmd, kggml_llama_context * context,
                                                               const kggml_llama_mtmd_chunks * chunks, int32_t n_past,
                                                               int32_t seq_id, int32_t logits_last,
                                                               int32_t * out_n_past) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama_mtmd::check_mtmd(mtmd); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::llama_mtmd::check_context(context, -1); s != KGGML_STATUS_OK) return s;
        if (chunks == nullptr || !chunks->chunks) return fail(KGGML_STATUS_INVALID_ARGUMENT, "chunks is NULL");
        if (chunks->owner != mtmd) return fail(KGGML_STATUS_INVALID_ARGUMENT, "chunks were tokenized by another mtmd");
        if (mtmd->owner != kggml_llama_addon_context_model(context)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "mtmd and context belong to different models");
        }
        if (n_past < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_past must be >= 0");
        if (const auto s = kggml::llama_mtmd::check_context(context, seq_id); s != KGGML_STATUS_OK) return s;
        if (out_n_past == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_n_past is NULL");
        *out_n_past = n_past;

        llama_context * lctx = kggml_llama_addon_context(context);
        const auto n_ctx = static_cast<int64_t>(llama_n_ctx(lctx));
        const int64_t n_pos = mtmd_helper_get_n_pos(chunks->chunks.get());
        if (static_cast<int64_t>(n_past) + n_pos > n_ctx) {
            return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                        ("prompt needs " + std::to_string(n_pos) + " positions from " + std::to_string(n_past) +
                         "; the context holds " + std::to_string(n_ctx))
                            .c_str());
        }

        kggml_llama_addon_context_begin_decode(context);
        const size_t n_chunks = mtmd_input_chunks_size(chunks->chunks.get());
        const auto n_batch = static_cast<int32_t>(llama_n_batch(lctx));
        llama_pos pos = n_past;
        for (size_t i = 0; i < n_chunks; ++i) {
            // Checked between chunks too: an image encode (clip) is not interruptible by the llama abort callback.
            if (kggml_llama_abort_requested(context) != 0) {
                *out_n_past = pos;
                return fail(KGGML_STATUS_CANCELLED, "multimodal evaluation cancelled");
            }
            const bool last = i + 1 == n_chunks;
            llama_pos next = pos;
            const int32_t ret =
                mtmd_helper_eval_chunk_single(mtmd->ctx, lctx, mtmd_input_chunks_get(chunks->chunks.get(), i), pos,
                                              seq_id, n_batch, last && logits_last != 0, &next);
            if (ret != 0) {
                *out_n_past = pos;
                if (kggml_llama_abort_requested(context) != 0) {
                    return fail(KGGML_STATUS_CANCELLED, "multimodal evaluation cancelled");
                }
                return fail(KGGML_STATUS_NATIVE_FAILURE, ("mtmd_helper_eval_chunk_single failed on chunk " +
                                                          std::to_string(i) + " (" + std::to_string(ret) + ")")
                                                             .c_str());
            }
            pos = next;
        }
        // Only a text chunk computes logits: a prompt ending in an image has none to sample from (#387). Every chunk
        // went through llama_decode(), which applies pending K rotations.
        const bool logits_valid =
            logits_last != 0 && n_chunks > 0 &&
            mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks->chunks.get(), n_chunks - 1)) ==
                MTMD_INPUT_CHUNK_TYPE_TEXT;
        kggml_llama_addon_context_end_decode(context, logits_valid ? 1 : 0, n_chunks > 0 ? 1 : 0);
        *out_n_past = pos;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_eval(kggml_llama_mtmd * mtmd, kggml_llama_context * context,
                                                        const char * prompt, const kggml_llama_image * images,
                                                        int32_t n_images, int32_t n_past, int32_t seq_id,
                                                        int32_t add_special, int32_t logits_last,
                                                        int32_t * out_n_past) {
    return guarded(__func__, [&]() -> kggml_status {
        if (out_n_past == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_n_past is NULL");
        *out_n_past = n_past;
        if (const auto s = kggml::llama_mtmd::check_mtmd(mtmd); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::llama_mtmd::check_context(context, -1); s != KGGML_STATUS_OK) return s;
        if (mtmd->owner != kggml_llama_addon_context_model(context)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "mtmd and context belong to different models");
        }
        kggml_llama_mtmd_chunks * raw = nullptr;
        if (const auto s = kggml_llama_mtmd_tokenize(mtmd, prompt, images, n_images, add_special, 1, &raw);
            s != KGGML_STATUS_OK) {
            return s;
        }
        const std::unique_ptr<kggml_llama_mtmd_chunks> chunks(raw);
        return kggml_llama_mtmd_eval_chunks(mtmd, context, chunks.get(), n_past, seq_id, logits_last, out_n_past);
    });
}

} // extern "C"
