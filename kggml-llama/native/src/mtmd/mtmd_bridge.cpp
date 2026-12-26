// mtmd_bridge.cpp - extern "C" libmtmd wrapper of the multimodal add-on (kggml_llama_mtmd.h, #450): projector
// lifecycle and in-memory image, audio (#297) and video (#420, video.cpp) evaluation. Images are wrapped (raw RGB) or
// decoded from memory (PNG / JPEG / ...); audio clips are converted from PCM (any rate, channel count, F32 or S16) or
// decoded from WAV / MP3 / FLAC bytes in memory. Nothing is ever written to disk. The engine's model and context
// objects are reached through libkggml_llama's add-on interface (kggml_llama_addon.h), never through their layout.
#include "kggml_llama_mtmd.h"

#include "guard.hpp"
#include "kggml_llama_addon.h"
#include "llama.h"

#include "media.hpp"
#include "mtmd-helper.h"
#include "mtmd.h"
#include "projector_alloc.hpp"
#include "turn_lock.hpp"

#if defined(KGGML_LLAMA_MTMD_TEST_HOOKS)
#    include "kggml_llama_mtmd_testing.h"
#endif

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace kggml::llama_mtmd {
namespace {

/// The engine's compute lock (kggml_llama_addon.h) for the scope: waits for the lock of `model`, or gives up with
/// ok() = false once an abort is requested on `context`. `opencl`: also when the model is not on OpenCL, for a projector
/// that may be.
class EngineComputeLock {
public:
    explicit EngineComputeLock(const kggml_llama_model * model, bool opencl) noexcept
        : ok_(kggml_llama_addon_compute_lock_acquire(model, nullptr, opencl ? 1 : 0, &lock_) == KGGML_STATUS_OK) {}
    explicit EngineComputeLock(const kggml_llama_context * context, bool opencl) noexcept
        : ok_(kggml_llama_addon_compute_lock_acquire(nullptr, context, opencl ? 1 : 0, &lock_) == KGGML_STATUS_OK) {}
    ~EngineComputeLock() { kggml_llama_addon_compute_lock_release(lock_); }

    EngineComputeLock(const EngineComputeLock &) = delete;
    EngineComputeLock & operator=(const EngineComputeLock &) = delete;
    EngineComputeLock(EngineComputeLock &&) = delete;
    EngineComputeLock & operator=(EngineComputeLock &&) = delete;

    [[nodiscard]] bool ok() const noexcept { return ok_; }

private:
    kggml_llama_addon_compute_lock * lock_ = nullptr; // before ok_, whose initializer sets it
    bool ok_;
};

} // namespace
} // namespace kggml::llama_mtmd

struct kggml_llama_mtmd {
    kggml::llama_mtmd::LiveCounter live;
    const kggml_llama_model * owner = nullptr; // identity check only
    mtmd_context * ctx = nullptr;
    bool opencl = false;     // the encoder may run on OpenCL, whatever the model runs on (may_encode_on_opencl())
    bool vision = false;     // mtmd_support_vision()
    bool audio_ok = false;   // audio usable in regular prompts (kggml_llama_mtmd_get_caps(), #297)
    int32_t audio_rate = -1; // mtmd_get_audio_sample_rate(): the rate clips are converted to
    /// Held from a media chunk's encode until its embeddings are decoded: libmtmd returns them in one buffer per
    /// projector, which engines sharing a model share too (#415).
    kggml::llama::TurnLock encoding;

    kggml_llama_mtmd() = default;
    kggml_llama_mtmd(const kggml_llama_mtmd &) = delete;
    kggml_llama_mtmd & operator=(const kggml_llama_mtmd &) = delete;
    kggml_llama_mtmd(kggml_llama_mtmd &&) = delete;
    kggml_llama_mtmd & operator=(kggml_llama_mtmd &&) = delete;
    ~kggml_llama_mtmd() {
        if (ctx != nullptr) {
            const kggml::llama_mtmd::EngineComputeLock lock(owner, opencl);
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
    int32_t n_media = 0;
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

/// Whether libmtmd may put the encoder on OpenCL: a GPU encoder goes to the first GPU device, whichever GPU `params` name,
/// and that can be an OpenCL one wherever the backend is loaded.
bool may_encode_on_opencl(const kggml_llama_model * model, const kggml_llama_mtmd_params * params) {
    const int32_t backend = params != nullptr ? params->backend : kggml_llama_addon_model_backend(model);
    int32_t available = 0;
    return backend != KGGML_BACKEND_CPU &&
           kggml_runtime_backend_available(KGGML_BACKEND_OPENCL, &available) == KGGML_STATUS_OK && available == 1;
}

kggml_status check_mtmd(const kggml_llama_mtmd * mtmd) noexcept {
    if (mtmd == nullptr || mtmd->ctx == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "mtmd is NULL");
    }
    return KGGML_STATUS_OK;
}

// Counters read by the test hooks (kggml_llama_mtmd_testing.h); a relaxed increment per call costs nothing.
std::atomic<int64_t> g_tokenize_calls{0};  // mtmd_tokenize() calls
std::atomic<int64_t> g_audio_direct{0};    // clips handed to libmtmd straight from the caller's buffer
std::atomic<int64_t> g_audio_converted{0}; // clips converted into an intermediate buffer first

#if defined(KGGML_LLAMA_MTMD_TEST_HOOKS)
thread_local int32_t g_abort_after_chunks = 0; // kggml_llama_mtmd_test_abort_after_chunks()
#endif

void count(std::atomic<int64_t> & counter) noexcept {
    counter.fetch_add(1, std::memory_order_relaxed);
}

kggml_status reject(const std::string & where, const std::string & what) {
    return fail(KGGML_STATUS_INVALID_ARGUMENT, (where + what).c_str());
}

bool is_audio_kind(int32_t kind) noexcept {
    return kind == KGGML_LLAMA_MEDIA_AUDIO_PCM_F32 || kind == KGGML_LLAMA_MEDIA_AUDIO_PCM_S16 ||
           kind == KGGML_LLAMA_MEDIA_AUDIO_ENCODED;
}

kggml_status make_rgb_bitmap(const kggml_llama_media & m, const std::string & where, BitmapPtr & out) {
    if (m.width == 0 || m.height == 0) return reject(where, "width and height must be > 0");
    const uint64_t expected = static_cast<uint64_t>(m.width) * m.height * 3u;
    if (expected != m.size) {
        return reject(where,
                      "RGB size " + std::to_string(m.size) + " != width * height * 3 = " + std::to_string(expected));
    }
    out.reset(mtmd_bitmap_init(m.width, m.height, static_cast<const unsigned char *>(m.data)));
    return KGGML_STATUS_OK;
}

constexpr const char * kAudioAsImage =
    "audio bytes passed as an image; use LlamaAudio.Encoded (KGGML_LLAMA_MEDIA_AUDIO_ENCODED)";

kggml_status make_encoded_image_bitmap(mtmd_context * ctx, const kggml_llama_media & m, const std::string & where,
                                       BitmapPtr & out) {
    const auto * bytes = static_cast<const unsigned char *>(m.data);
    // A few header bytes can declare a huge image: check the declared size before anything is decoded, so a
    // decompression bomb cannot allocate gigabytes (#387). Formats without a readable header are left to the decoder,
    // which rejects them. Audio is recognized here too and never decoded as an "image" (#297).
    mtmd_helper_media_meta meta{};
    if (mtmd_helper_get_media_meta(bytes, m.size, mtmd_helper_init_opt_default(), &meta) == 0) {
        if (meta.type == MTMD_HELPER_MEDIA_TYPE_AUDIO) return reject(where, kAudioAsImage);
        // A BMP stored top-down declares a negative height, which the header reader passes through as a wrapped
        // uint32: compare the magnitude.
        const auto magnitude = [](uint32_t v) -> uint64_t {
            return v > static_cast<uint32_t>(INT32_MAX) ? (uint64_t{1} << 32U) - v : v;
        };
        const uint64_t width = magnitude(meta.width);
        const uint64_t height = magnitude(meta.height);
        const uint64_t pixels = width * height;
        if (width > KGGML_LLAMA_MAX_IMAGE_SIDE || height > KGGML_LLAMA_MAX_IMAGE_SIDE ||
            pixels > KGGML_LLAMA_MAX_IMAGE_PIXELS) {
            return reject(where, "encoded image declares " + std::to_string(width) + "x" + std::to_string(height) +
                                     " pixels; at most " + std::to_string(KGGML_LLAMA_MAX_IMAGE_SIDE) +
                                     " per side and " + std::to_string(KGGML_LLAMA_MAX_IMAGE_PIXELS) +
                                     " in all are decoded");
        }
    }
    const mtmd_helper_bitmap_wrapper wrapped =
        mtmd_helper_bitmap_init_from_buf(ctx, bytes, m.size, false, mtmd_helper_init_opt_default());
    if (wrapped.video_ctx != nullptr) {
        mtmd_helper_video_free(wrapped.video_ctx);
    }
    out.reset(wrapped.bitmap);
    if (!out) return reject(where, "could not decode the encoded image bytes");
    if (mtmd_bitmap_is_audio(out.get())) return reject(where, kAudioAsImage);
    // A header can declare a zero width or height that the decoder accepts (fuzz_llama_image, #204); libmtmd's
    // preprocessing has nothing to resize then.
    if (mtmd_bitmap_get_nx(out.get()) == 0 || mtmd_bitmap_get_ny(out.get()) == 0) {
        return reject(where, "decoded image has a zero width or height");
    }
    return KGGML_STATUS_OK;
}

std::string too_short(size_t n_samples) {
    return "the clip has " + std::to_string(n_samples) + " sample(s) at the projector's rate; at least 2 are needed";
}

struct ResamplerDeleter {
    void operator()(mtmd_helper_resampler * r) const noexcept { mtmd_helper_resampler_free(r); }
};

} // namespace

kggml_status make_pcm_bitmap(int32_t target_rate, const kggml_llama_media & m, const std::string & where,
                             BitmapPtr & out) {
    if (m.sample_rate < KGGML_LLAMA_MIN_AUDIO_RATE || m.sample_rate > KGGML_LLAMA_MAX_AUDIO_RATE) {
        return reject(where, "sample_rate " + std::to_string(m.sample_rate) + " is outside " +
                                 std::to_string(KGGML_LLAMA_MIN_AUDIO_RATE) + ".." +
                                 std::to_string(KGGML_LLAMA_MAX_AUDIO_RATE) + " Hz");
    }
    if (m.channels < 1 || m.channels > KGGML_LLAMA_MAX_AUDIO_CHANNELS) {
        return reject(where, "channels " + std::to_string(m.channels) + " is outside 1.." +
                                 std::to_string(KGGML_LLAMA_MAX_AUDIO_CHANNELS));
    }
    const bool f32 = m.kind == KGGML_LLAMA_MEDIA_AUDIO_PCM_F32;
    const size_t sample_size = f32 ? sizeof(float) : sizeof(int16_t);
    const auto channels = static_cast<size_t>(m.channels);
    if (m.size % (sample_size * channels) != 0) {
        return reject(where, "size " + std::to_string(m.size) + " is not a multiple of the sample size " +
                                 std::to_string(sample_size) + " * channels " + std::to_string(channels));
    }
    const size_t n_frames = m.size / (sample_size * channels);
    const auto * bytes = static_cast<const unsigned char *>(m.data);

    if (f32 && channels == 1 && m.sample_rate == target_rate) {
        // Already what the encoder takes: libmtmd copies the caller's buffer once, the minimum.
        if (n_frames < 2) return reject(where, too_short(n_frames));
        out.reset(mtmd_bitmap_init_from_audio(n_frames, static_cast<const float *>(m.data)));
        count(g_audio_direct);
        return KGGML_STATUS_OK;
    }

    // S16 -> F32 and the channel average, into one buffer (memcpy per sample: no alignment assumption).
    std::vector<float> mono(n_frames);
    const float inv_channels = 1.0f / static_cast<float>(channels);
    for (size_t f = 0; f < n_frames; ++f) {
        float sum = 0.0f;
        for (size_t c = 0; c < channels; ++c) {
            const size_t at = (f * channels + c) * sample_size;
            if (f32) {
                float v = 0.0f;
                std::memcpy(&v, bytes + at, sizeof v);
                sum += v;
            } else {
                int16_t v = 0;
                std::memcpy(&v, bytes + at, sizeof v);
                sum += static_cast<float>(v) / 32768.0f;
            }
        }
        mono[f] = channels == 1 ? sum : sum * inv_channels;
    }
    const float * samples = mono.data();
    size_t n_samples = mono.size();
    std::unique_ptr<mtmd_helper_resampler, ResamplerDeleter> resampler;
    if (m.sample_rate != target_rate) {
        // The whole clip in one pass of one resampler (the helper has no flush; the linear filter's few samples of
        // delay are negligible).
        resampler.reset(mtmd_helper_resampler_init(m.sample_rate, target_rate));
        if (!resampler) {
            return fail(KGGML_STATUS_NATIVE_FAILURE, (where + "could not create a " + std::to_string(m.sample_rate) +
                                                      " -> " + std::to_string(target_rate) + " Hz resampler")
                                                         .c_str());
        }
        const float * resampled = nullptr;
        const int64_t n = mtmd_helper_resampler_process(resampler.get(), mono.data(), mono.size(), &resampled);
        if (n < 0 || (n > 0 && resampled == nullptr)) {
            return fail(KGGML_STATUS_NATIVE_FAILURE, (where + "resampling failed").c_str());
        }
        samples = resampled;
        n_samples = static_cast<size_t>(n);
    }
    if (n_samples < 2) return reject(where, too_short(n_samples));
    out.reset(mtmd_bitmap_init_from_audio(n_samples, samples));
    count(g_audio_converted);
    return KGGML_STATUS_OK;
}

namespace {

/// WAV / MP3 / FLAC bytes -> mono F32 at the projector's rate (miniaudio, in memory).
kggml_status make_encoded_audio_bitmap(const kggml_llama_mtmd & mtmd, const kggml_llama_media & m,
                                       const std::string & where, BitmapPtr & out) {
    const auto * bytes = static_cast<const unsigned char *>(m.data);
    constexpr const char * kNotAudio = "the bytes are not WAV / MP3 / FLAC audio";
    // Only the header is read here: anything that is not audio (an image, say) is never decoded, and a header
    // declaring hours of audio in a few bytes is rejected before the decoder allocates its output.
    mtmd_helper_media_meta meta{};
    if (mtmd_helper_get_media_meta(bytes, m.size, mtmd_helper_init_opt_default(), &meta) != 0 ||
        meta.type != MTMD_HELPER_MEDIA_TYPE_AUDIO) {
        return reject(where, kNotAudio);
    }
    const double seconds = meta.duration;
    if (!(seconds >= 0.0) || seconds > KGGML_LLAMA_MAX_AUDIO_SECONDS) {
        return reject(where, "the encoded clip declares " +
                                 (seconds >= 0.0 ? std::to_string(seconds) + " s" : std::string("no length")) +
                                 "; at most " + std::to_string(KGGML_LLAMA_MAX_AUDIO_SECONDS) + " s are decoded");
    }
    const double samples = seconds * static_cast<double>(mtmd.audio_rate);
    if (samples > static_cast<double>(m.size) * KGGML_LLAMA_MAX_AUDIO_SAMPLES_PER_BYTE) {
        return reject(where, "the encoded clip declares " + std::to_string(seconds) + " s in " +
                                 std::to_string(m.size) + " bytes; at most " +
                                 std::to_string(KGGML_LLAMA_MAX_AUDIO_SAMPLES_PER_BYTE) +
                                 " samples per byte are decoded");
    }
    const mtmd_helper_bitmap_wrapper wrapped =
        mtmd_helper_bitmap_init_from_buf(mtmd.ctx, bytes, m.size, false, mtmd_helper_init_opt_default());
    if (wrapped.video_ctx != nullptr) {
        mtmd_helper_video_free(wrapped.video_ctx);
    }
    out.reset(wrapped.bitmap);
    if (!out) return reject(where, "could not decode the WAV / MP3 / FLAC bytes");
    if (!mtmd_bitmap_is_audio(out.get())) return reject(where, kNotAudio);
    if (mtmd_bitmap_get_nx(out.get()) < 2) return reject(where, too_short(mtmd_bitmap_get_nx(out.get())));
    return KGGML_STATUS_OK;
}

/// Wraps / converts / decodes one caller media item into an mtmd_bitmap (in memory only). Every capability check
/// happens here, before mtmd_tokenize() sees the bitmap: libmtmd GGML_ASSERTs (aborts) on audio for a projector
/// without an audio preprocessor and on a 1-sample clip.
kggml_status make_media_bitmap(const kggml_llama_mtmd & mtmd, const kggml_llama_media & m, const std::string & where,
                               MediaBitmap & item) {
    if (m.kind < KGGML_LLAMA_MEDIA_IMAGE_RGB || m.kind > KGGML_LLAMA_MEDIA_VIDEO_RGB) {
        return reject(where, "unknown kind " + std::to_string(m.kind));
    }
    if (m.data == nullptr || m.size == 0) return reject(where, "data is NULL or empty");
    const bool audio = is_audio_kind(m.kind);
    if (audio && !mtmd.audio_ok) {
        return reject(where, "the projector takes no audio in prompts (no audio encoder, or a realtime-only / speech "
                             "generation one)");
    }
    if (!audio && !mtmd.vision)
        return reject(where, "the projector has no vision encoder; it takes no images or videos");
    BitmapPtr & out = item.bitmap;
    kggml_status s = KGGML_STATUS_OK;
    switch (m.kind) {
        case KGGML_LLAMA_MEDIA_IMAGE_RGB: s = make_rgb_bitmap(m, where, out); break;
        case KGGML_LLAMA_MEDIA_IMAGE_ENCODED: s = make_encoded_image_bitmap(mtmd.ctx, m, where, out); break;
        case KGGML_LLAMA_MEDIA_AUDIO_ENCODED: s = make_encoded_audio_bitmap(mtmd, m, where, out); break;
        case KGGML_LLAMA_MEDIA_VIDEO_RGB: s = make_video_bitmap(mtmd.ctx, m, where, item); break;
        default: s = make_pcm_bitmap(mtmd.audio_rate, m, where, out); break;
    }
    if (s != KGGML_STATUS_OK) return s;
    if (!out) return fail(KGGML_STATUS_OUT_OF_MEMORY, (where + "bitmap allocation failed").c_str());
    return KGGML_STATUS_OK;
}

/// How a tokenize entry point names an item ("image" / "media"), its array and its count in errors.
struct ItemNames {
    const char * item;
    const char * array;
    const char * count;
};

/// What evaluating one chunk returned: 0, or the failing call's code, with `decoding` telling llama_process() (1 = no KV
/// cache slot) from the image / audio encoder, whose codes mean something else.
struct ChunkResult {
    int32_t code = 0;
    bool decoding = true;
};

/// What llama_process() returns for an abort; eval_chunk() also returns it when one ends the wait for a lock.
constexpr int32_t kAborted = 2;

/// mtmd_helper_eval_chunk_single() with its two steps of a media chunk apart, so their failures are. Engines sharing the
/// projector take turns with their media chunks; text chunks do not touch it.
ChunkResult eval_chunk(kggml_llama_mtmd & projector, kggml_llama_context * context, const mtmd_input_chunk * chunk,
                       llama_pos pos, int32_t seq_id, int32_t n_batch, bool logits_last, llama_pos * out_next) {
    mtmd_context * mtmd = projector.ctx;
    llama_context * lctx = kggml_llama_addon_context(context);
    const bool text = mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT;
    kggml::llama::TurnGuard encoding;
    if (!text) {
        if (!projector.encoding.lock([context] { return kggml_llama_abort_requested(context) != 0; })) {
            return {kAborted, true};
        }
        encoding.adopt(projector.encoding);
    }
    const EngineComputeLock compute(context, !text && projector.opencl);
    if (!compute.ok()) return {kAborted, true};
    if (text) {
        return {mtmd_helper_eval_chunk_single(mtmd, lctx, chunk, pos, seq_id, n_batch, logits_last, out_next), true};
    }
    if (const int32_t ret = mtmd_encode_chunk(mtmd, chunk); ret != 0) return {ret, false};
    return {mtmd_helper_decode_image_chunk(mtmd, lctx, chunk, mtmd_get_output_embd(mtmd), pos, seq_id, n_batch,
                                           out_next, nullptr, nullptr),
            true};
}

/// Refuses chunks llama.cpp would abort the process on: tokens decoded with non-causal attention must fit in one
/// micro-batch per llama_decode() call (mtmd_helper_decode_image_chunk() slices a chunk by n_batch only).
kggml_status check_micro_batch(const mtmd_context * mtmd, const llama_context * lctx,
                               const mtmd_input_chunks * chunks) {
    const size_t n_batch = llama_n_batch(lctx);
    const size_t n_ubatch = llama_n_ubatch(lctx);
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) continue;
        const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
        const size_t needed = std::min(n_batch, n_tokens);
        if (needed > n_ubatch && mtmd_decode_use_non_causal(mtmd, chunk)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("the micro-batch size (n_ubatch / microBatchSize) is " + std::to_string(n_ubatch) +
                         ", but this projector needs at least " + std::to_string(needed) + " for a media item of " +
                         std::to_string(n_tokens) +
                         " tokens (non-causal attention): raise it, or leave it at 0 (= the batch size)")
                            .c_str());
        }
    }
    return KGGML_STATUS_OK;
}

/// kggml_llama_mtmd_tokenize_media() behind either entry point (the caller holds the FFI guard).
kggml_status tokenize(kggml_llama_mtmd * mtmd, const char * prompt, const kggml_llama_media * media, int32_t n_media,
                      int32_t add_special, int32_t parse_special, kggml_llama_mtmd_chunks ** out_chunks,
                      const ItemNames & names) {
    if (out_chunks == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_chunks is NULL");
    *out_chunks = nullptr;
    if (const auto s = check_mtmd(mtmd); s != KGGML_STATUS_OK) return s;
    if (prompt == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "prompt is NULL");
    if (n_media < 0 || (n_media > 0 && media == nullptr)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    (std::string(names.array) + " is NULL or " + names.count + " < 0").c_str());
    }

    // The bitmaps only live for this call: mtmd_tokenize() preprocesses them into the chunks.
    const auto n = static_cast<size_t>(n_media);
    std::vector<MediaBitmap> owned(n);
    std::vector<const mtmd_bitmap *> bitmaps(n);
    for (size_t i = 0; i < n; ++i) {
        const std::string where = std::string(names.item) + " " + std::to_string(i) + ": ";
        if (const auto s = make_media_bitmap(*mtmd, media[i], where, owned[i]); s != KGGML_STATUS_OK) return s;
        bitmaps[i] = owned[i].bitmap.get();
    }

    auto result = std::make_unique<kggml_llama_mtmd_chunks>();
    result->owner = mtmd;
    result->n_media = n_media;
    result->chunks.reset(mtmd_input_chunks_init());
    if (!result->chunks) return fail(KGGML_STATUS_OUT_OF_MEMORY, "mtmd_input_chunks_init failed");
    mtmd_input_text text{prompt, std::strlen(prompt), add_special != 0, parse_special != 0};
    count(g_tokenize_calls);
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
        if (tok == 1 || marker_count != n) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("the number of media markers in the prompt (" + std::to_string(marker_count) +
                         ") does not match " + names.count + " = " + std::to_string(n_media))
                            .c_str());
        }
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("media preprocessing failed (mtmd_tokenize = " + std::to_string(tok) + ")").c_str());
    }
    *out_chunks = result.release();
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

kggml_status init_projector(const kggml_llama_model * model, const char * mmproj_path,
                            const kggml_llama_mtmd_params * params, ggml_backend_sched_eval_callback cb_eval,
                            void * cb_eval_user_data, mtmd_context ** out_ctx) {
    llama_model * llama = kggml_llama_addon_model(model);
    if (llama == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "model is NULL");
    if (mmproj_path == nullptr || mmproj_path[0] == '\0') {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "mmproj_path is NULL or empty");
    }
    kggml_llama_mtmd_params p = default_mtmd_params();
    if (params != nullptr) {
        p = *params;
    } else {
        p.backend = kggml_llama_addon_model_backend(model);
    }
    if (p.backend < KGGML_BACKEND_CPU || p.backend >= KGGML_BACKEND_KIND_COUNT) {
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
    mparams.cb_eval = cb_eval;
    mparams.cb_eval_user_data = cb_eval_user_data;

    const projector_alloc::Scope alloc_scope;
    mtmd_context * ctx = mtmd_init_from_file(mmproj_path, llama, mparams);
    if (ctx == nullptr && alloc_scope.failed()) {
        // #276: a refused projector weight buffer. On a GPU the engine may retry on the CPU.
        const bool gpu = alloc_scope.failed_on_gpu();
        return fail(gpu ? KGGML_STATUS_BACKEND_UNAVAILABLE : KGGML_STATUS_OUT_OF_MEMORY,
                    (std::string("libmtmd could not allocate the ") + alloc_scope.buffer_type() +
                     " projector weight buffer for '" + mmproj_path + "'" +
                     (gpu ? " (the GPU refused it)" : " (out of memory)"))
                        .c_str());
    }
    if (ctx == nullptr) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED, (std::string("libmtmd could not load projector '") + mmproj_path +
                                                     "' (invalid file or not compatible with the text model)")
                                                        .c_str());
    }
    *out_ctx = ctx;
    return KGGML_STATUS_OK;
}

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
        auto mtmd = std::make_unique<kggml_llama_mtmd>();
        mtmd->owner = model;
        mtmd->opencl = kggml::llama_mtmd::may_encode_on_opencl(model, params);
        {
            const kggml::llama_mtmd::EngineComputeLock lock(model, mtmd->opencl);
            if (const auto s =
                    kggml::llama_mtmd::init_projector(model, mmproj_path, params, nullptr, nullptr, &mtmd->ctx);
                s != KGGML_STATUS_OK) {
                return s;
            }
        }
        // #297: audio is usable in a prompt only with an audio encoder that has a preprocessor for regular input (not
        // realtime-only: Voxtral Realtime's token delay makes `chat` false) and no speech generation (Moshi, TTS
        // speaker encoders). Anything else would reach a GGML_ASSERT in mtmd_tokenize().
        const mtmd_helper_cap cap = mtmd_helper_get_capabilities(llama, mtmd->ctx);
        mtmd->vision = mtmd_support_vision(mtmd->ctx);
        mtmd->audio_rate = mtmd_get_audio_sample_rate(mtmd->ctx);
        mtmd->audio_ok = cap.audio && cap.chat && !cap.audio_gen && mtmd->audio_rate > 0;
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
        if (out_vision != nullptr) *out_vision = mtmd->vision ? 1 : 0;
        if (out_audio != nullptr) *out_audio = mtmd->audio_ok ? 1 : 0;
        if (out_audio_sample_rate != nullptr) *out_audio_sample_rate = mtmd->audio_rate;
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
        constexpr kggml::llama_mtmd::ItemNames kNames{"image", "images", "n_images"};
        std::vector<kggml_llama_media> media;
        if (n_images > 0 && images != nullptr) {
            media.resize(static_cast<size_t>(n_images));
            for (size_t i = 0; i < media.size(); ++i) {
                const kggml_llama_image & image = images[i];
                if (image.format != KGGML_LLAMA_IMAGE_RGB && image.format != KGGML_LLAMA_IMAGE_ENCODED) {
                    if (out_chunks != nullptr) *out_chunks = nullptr;
                    return fail(
                        KGGML_STATUS_INVALID_ARGUMENT,
                        ("image " + std::to_string(i) + ": unknown format " + std::to_string(image.format)).c_str());
                }
                media[i] = kggml_llama_media{image.data, image.size, image.format, image.width, image.height, 0, 0};
            }
        }
        return kggml::llama_mtmd::tokenize(mtmd, prompt, media.empty() ? nullptr : media.data(), n_images, add_special,
                                           parse_special, out_chunks, kNames);
    });
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tokenize_media(kggml_llama_mtmd * mtmd, const char * prompt,
                                                                  const kggml_llama_media * media, int32_t n_media,
                                                                  int32_t add_special, int32_t parse_special,
                                                                  kggml_llama_mtmd_chunks ** out_chunks) {
    return guarded(__func__, [&]() -> kggml_status {
        constexpr kggml::llama_mtmd::ItemNames kNames{"media", "media", "n_media"};
        return kggml::llama_mtmd::tokenize(mtmd, prompt, media, n_media, add_special, parse_special, out_chunks,
                                           kNames);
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
                                                               int32_t * out_n_media) {
    return guarded(__func__, [&]() -> kggml_status {
        if (chunks == nullptr || !chunks->chunks) return fail(KGGML_STATUS_INVALID_ARGUMENT, "chunks is NULL");
        const size_t n_tokens = mtmd_helper_get_n_tokens(chunks->chunks.get());
        const llama_pos n_pos = mtmd_helper_get_n_pos(chunks->chunks.get());
        if (out_n_tokens != nullptr) *out_n_tokens = n_tokens > INT32_MAX ? INT32_MAX : static_cast<int32_t>(n_tokens);
        if (out_n_pos != nullptr) *out_n_pos = n_pos;
        if (out_n_media != nullptr) *out_n_media = chunks->n_media;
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
        // check_context() skips a negative seq_id (context-only check); libmtmd would abort on one (GGML_ASSERT).
        if (seq_id < 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("seq_id " + std::to_string(seq_id) + " must be >= 0").c_str());
        }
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
        // Beyond a table of absolute position embeddings (GPT-2 and the like) ggml aborts the process (#559).
        kggml_llama_model_info info{};
        if (const auto s = kggml_llama_model_get_info(mtmd->owner, &info); s != KGGML_STATUS_OK) {
            return fail(s, kggml_llama_last_error());
        }
        if (info.n_pos_max > 0 && static_cast<int64_t>(n_past) + n_pos > info.n_pos_max) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("prompt needs " + std::to_string(n_pos) + " positions from " + std::to_string(n_past) +
                         "; the model has embeddings for " + std::to_string(info.n_pos_max) + " only")
                            .c_str());
        }
        if (const auto s = kggml::llama_mtmd::check_micro_batch(mtmd->ctx, lctx, chunks->chunks.get());
            s != KGGML_STATUS_OK) {
            return s;
        }

#if defined(KGGML_LLAMA_MTMD_TEST_HOOKS)
        const int32_t abort_after = kggml::llama_mtmd::g_abort_after_chunks;
        kggml::llama_mtmd::g_abort_after_chunks = 0;
#endif
        kggml_llama_addon_context_begin_decode(context);
        const size_t n_chunks = mtmd_input_chunks_size(chunks->chunks.get());
        const auto n_batch = static_cast<int32_t>(llama_n_batch(lctx));
        llama_memory_t memory = llama_get_memory(lctx);
        const llama_pos stored_before = llama_memory_seq_pos_max(memory, seq_id);
        llama_pos pos = n_past;
        for (size_t i = 0; i < n_chunks; ++i) {
            // Checked between chunks too: an image or audio window encode (clip) is not interruptible by the llama abort
            // callback, so a long clip stops at the next window boundary.
            if (kggml_llama_abort_requested(context) != 0) {
                *out_n_past = pos;
                kggml_llama_addon_context_end_decode(context, 0, i > 0 ? 1 : 0);
                return fail(KGGML_STATUS_CANCELLED, "multimodal evaluation cancelled");
            }
            const bool last = i + 1 == n_chunks;
            // Drops the part of a failed chunk that was stored before the failure (some of its n_batch slices), so
            // *out_n_past describes the cache: earlier chunks and what the sequence held before this call stay.
            // Memories without partial removal (recurrent models) keep it. An earlier chunk, or a stored part of this
            // one, means that a llama_decode() ran and applied a pending context shift.
            const auto drop_partial_chunk = [&]() noexcept {
                *out_n_past = pos;
                try {
                    const bool decoded = i > 0 || llama_memory_seq_pos_max(memory, seq_id) > stored_before;
                    kggml_llama_addon_context_end_decode(context, 0, decoded ? 1 : 0);
                    // The engine's function: it takes the compute lock where the removal uses the backend.
                    static_cast<void>(kggml_llama_memory_seq_rm(context, seq_id, std::max(pos, stored_before + 1), -1));
                } catch (...) { // NOLINT(bugprone-empty-catch): best effort, the original failure is reported
                }
            };
            llama_pos next = pos;
            kggml::llama_mtmd::ChunkResult result;
            try {
                result = kggml::llama_mtmd::eval_chunk(*mtmd, context, mtmd_input_chunks_get(chunks->chunks.get(), i),
                                                       pos, seq_id, n_batch, last && logits_last != 0, &next);
            } catch (...) {
                drop_partial_chunk();
                throw;
            }
            if (result.code != 0) {
                drop_partial_chunk();
                if (kggml_llama_abort_requested(context) != 0) {
                    return fail(KGGML_STATUS_CANCELLED, "multimodal evaluation cancelled");
                }
                if (result.decoding &&
                    result.code == 1) { // llama_process(): no KV slot, as kggml_llama_decode() maps it
                    return fail(KGGML_STATUS_BUFFER_TOO_SMALL, ("no KV cache slot for chunk " + std::to_string(i) +
                                                                " (context full: remove tokens or increase n_ctx)")
                                                                   .c_str());
                }
                if (result.decoding && result.code == -1) { // llama_process(): batch refused, as kggml_llama_decode()
                    return fail(KGGML_STATUS_INVALID_ARGUMENT,
                                ("llama_process rejected chunk " + std::to_string(i) + " at position " +
                                 std::to_string(pos) + " (invalid positions / sequence, see llama.cpp log)")
                                    .c_str());
                }
                return fail(KGGML_STATUS_NATIVE_FAILURE,
                            (std::string(result.decoding ? "decoding" : "encoding") + " chunk " + std::to_string(i) +
                             " failed (" + std::to_string(result.code) + ")")
                                .c_str());
            }
            pos = next;
#if defined(KGGML_LLAMA_MTMD_TEST_HOOKS)
            if (abort_after > 0 && i + 1 == static_cast<size_t>(abort_after)) kggml_llama_request_abort(context);
#endif
        }
        // Only a text chunk computes logits: a prompt ending in an image / audio chunk has none to sample from (#387). Every chunk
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

#if defined(KGGML_LLAMA_MTMD_TEST_HOOKS)
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_test_set_audio_ok(kggml_llama_mtmd * mtmd, int32_t audio_ok) {
    if (mtmd != nullptr) mtmd->audio_ok = audio_ok != 0;
}

KGGML_LLAMA_MTMD_API int32_t kggml_llama_mtmd_test_encoding_waiters(kggml_llama_mtmd * mtmd) {
    return mtmd->encoding.waiters();
}

KGGML_LLAMA_MTMD_API int64_t kggml_llama_mtmd_test_tokenize_calls(void) {
    return kggml::llama_mtmd::g_tokenize_calls.load(std::memory_order_relaxed);
}

KGGML_LLAMA_MTMD_API int64_t kggml_llama_mtmd_test_audio_direct(void) {
    return kggml::llama_mtmd::g_audio_direct.load(std::memory_order_relaxed);
}

KGGML_LLAMA_MTMD_API int64_t kggml_llama_mtmd_test_audio_converted(void) {
    return kggml::llama_mtmd::g_audio_converted.load(std::memory_order_relaxed);
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_test_audio_samples(kggml_llama_mtmd * mtmd,
                                                                      const kggml_llama_media * media, float * out,
                                                                      size_t capacity, size_t * out_n) {
    return guarded(__func__, [&]() -> kggml_status {
        if (out_n == nullptr || media == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "media / out_n is NULL");
        *out_n = 0;
        if (const auto s = kggml::llama_mtmd::check_mtmd(mtmd); s != KGGML_STATUS_OK) return s;
        if (!kggml::llama_mtmd::is_audio_kind(media->kind)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "media 0: not an audio kind");
        }
        kggml::llama_mtmd::MediaBitmap item;
        if (const auto s = kggml::llama_mtmd::make_media_bitmap(*mtmd, *media, "media 0: ", item);
            s != KGGML_STATUS_OK) {
            return s;
        }
        const kggml::llama_mtmd::BitmapPtr & bitmap = item.bitmap;
        const size_t n = mtmd_bitmap_get_n_bytes(bitmap.get()) / sizeof(float);
        *out_n = n;
        if (out != nullptr && capacity > 0) {
            std::memcpy(out, mtmd_bitmap_get_data(bitmap.get()), (n < capacity ? n : capacity) * sizeof(float));
        }
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_test_chunks(const kggml_llama_mtmd_chunks * chunks,
                                                               int32_t * out_types, int32_t * out_tokens,
                                                               int32_t capacity, int32_t * out_n) {
    return guarded(__func__, [&]() -> kggml_status {
        if (chunks == nullptr || !chunks->chunks || out_n == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "chunks / out_n is NULL");
        }
        const size_t n = mtmd_input_chunks_size(chunks->chunks.get());
        *out_n = static_cast<int32_t>(n);
        for (size_t i = 0; i < n && static_cast<int64_t>(i) < capacity; ++i) {
            const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks->chunks.get(), i);
            if (out_types != nullptr) out_types[i] = static_cast<int32_t>(mtmd_input_chunk_get_type(chunk));
            if (out_tokens != nullptr) out_tokens[i] = static_cast<int32_t>(mtmd_input_chunk_get_n_tokens(chunk));
        }
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_test_abort_after_chunks(int32_t n) {
    kggml::llama_mtmd::g_abort_after_chunks = n;
}
#endif

} // extern "C"
