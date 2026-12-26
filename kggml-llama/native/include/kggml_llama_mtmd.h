/*
 * kggml_llama_mtmd.h - C ABI of the Kggml multimodal add-on (:kggml-llama-multimodal native layer, #450).
 *
 * libkggml_llama_mtmd contains libmtmd (llama.cpp's tools/mtmd: vision / audio projectors, image and audio decoders)
 * and this wrapper. It links libkggml_llama (kggml_llama.h) for llama.cpp and the model / context objects, and the
 * shared ggml from :kggml-runtime; it contains no copy of either. An app that only generates text does not ship it.
 *
 * Conventions are those of kggml_llama.h, with this library's own thread-local error: on failure read
 * kggml_llama_mtmd_last_error() (not kggml_llama_last_error()). Every function returning kggml_status is wrapped in a
 * C++ try/catch, and status codes 0..6 equal com.donfuldauer.kggml.core.NativeErrorCode.
 *
 * Object graph: kggml_llama_model -> kggml_llama_mtmd -> kggml_llama_mtmd_chunks. Free chunks before their projector
 * and every projector before its model. Threading as in kggml_llama.h. One projector may serve several contexts of its model on
 * different threads (#415): kggml_llama_mtmd_tokenize*() run concurrently, and kggml_llama_mtmd_eval_chunks() calls
 * take turns with their media chunks. kggml_llama_request_abort() on a context stops its
 * kggml_llama_mtmd_eval_chunks(), also while it waits for its turn.
 */
#ifndef KGGML_LLAMA_MTMD_H
#define KGGML_LLAMA_MTMD_H

#include "kggml_llama.h" /* kggml_llama_model, kggml_llama_context, kggml_status */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(KGGML_LLAMA_MTMD_BUILD)
#        define KGGML_LLAMA_MTMD_API __declspec(dllexport)
#    elif defined(KGGML_LLAMA_MTMD_SHARED)
#        define KGGML_LLAMA_MTMD_API __declspec(dllimport)
#    else
#        define KGGML_LLAMA_MTMD_API
#    endif
#else
#    define KGGML_LLAMA_MTMD_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------------------------------------ */
/* Versions & errors                                                                                       */
/* ------------------------------------------------------------------------------------------------------ */

/** The add-on's version (KGGML_VERSION); it must equal kggml_llama_version() of the engine it is loaded with. Static. */
KGGML_LLAMA_MTMD_API const char * kggml_llama_mtmd_version(void);

/**
 * Message describing the most recent failing kggml_llama_mtmd_* call on the calling thread ("" after a success).
 * Valid until the next kggml_llama_mtmd_* call on the same thread.
 */
KGGML_LLAMA_MTMD_API const char * kggml_llama_mtmd_last_error(void);

/** Clears the calling thread's kggml_llama_mtmd_last_error(). */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_clear_last_error(void);

/**
 * Checks that the loaded libkggml_llama is the one this add-on was built against (same Kggml version and add-on
 * interface). INVALID_ARGUMENT with a message naming both versions otherwise; the bindings call it once when the
 * add-on is installed.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_check_engine(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Multimodal (libmtmd): in-memory images, audio and video frames                                          */
/* ------------------------------------------------------------------------------------------------------ */

typedef struct kggml_llama_mtmd kggml_llama_mtmd;

typedef struct kggml_llama_mtmd_params {
    /**
     * kggml_backend_kind of the vision / audio encoder. KGGML_BACKEND_CPU sets mtmd_context_params.use_gpu =
     * false (no GPU backend is created); METAL / VULKAN / OPENCL let libmtmd use the first GPU device
     * (KGGML_STATUS_BACKEND_UNAVAILABLE when that backend is not available, and always for COREML). Default: the
     * backend of the model.
     */
    int32_t backend;
    int32_t n_threads;        /* 0 = kggml_runtime_performance_thread_count()          */
    int32_t flash_attn;       /* -1 = auto (default), 0 = off, 1 = on                  */
    int32_t image_min_tokens; /* 0 = from the projector metadata                       */
    int32_t image_max_tokens; /* 0 = from the projector metadata                       */
    int32_t warmup;           /* 1 = run a warmup encode at init, default 0            */
} kggml_llama_mtmd_params;

/** Fills `params` with defaults; `backend` is KGGML_BACKEND_CPU here and resolved to the model's in init. */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_default_params(kggml_llama_mtmd_params * params);

/**
 * Loads a multimodal projector GGUF (mmproj) for `model` (mtmd_init_from_file). MODEL_LOAD_FAILED when the file
 * is missing or not a projector compatible with the model. `params` may be NULL (defaults, model backend). Load GPU
 * backend modules first (kggml_runtime_load_backend): whether this call waits for its turn on OpenCL (#415) is decided
 * from the backends registered when it starts.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_init(kggml_llama_model * model, const char * mmproj_path,
                                                        const kggml_llama_mtmd_params * params,
                                                        kggml_llama_mtmd ** out_mtmd);

/** Frees a projector. NULL is a no-op. */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_free(kggml_llama_mtmd * mtmd);

/**
 * Capabilities of a loaded projector: vision input (1/0), audio input usable in regular prompts (1/0) and the sample
 * rate of its audio encoder (-1 without one). `out_audio` is 1 only for a projector with an audio encoder whose model
 * can chat and generates no audio (mtmd_helper_get_capabilities(): `audio && chat && !audio_gen`, computed once at
 * load): realtime-only projectors (Voxtral Realtime: audio through mtmd_audio_stream only) and TTS / speaker-reference
 * projectors report 0, and kggml_llama_mtmd_tokenize_media() rejects audio for them. `out_audio_sample_rate` is the
 * encoder's raw rate even then (bindings report no rate when `out_audio` is 0). Every out pointer may be NULL.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_get_caps(kggml_llama_mtmd * mtmd, int32_t * out_vision,
                                                            int32_t * out_audio, int32_t * out_audio_sample_rate);

/** The media marker ("<__media__>") that tokenizing replaces by each media item (image, clip, video), in order. Static. */
KGGML_LLAMA_MTMD_API const char * kggml_llama_mtmd_default_marker(void);

#define KGGML_LLAMA_IMAGE_RGB     0 /* raw packed RGB888, width * height * 3 bytes            */
#define KGGML_LLAMA_IMAGE_ENCODED 1 /* PNG / JPEG / BMP / GIF / ... bytes, decoded in memory  */

/* An encoded image whose header declares more than KGGML_LLAMA_MAX_IMAGE_SIDE pixels per side or
 * KGGML_LLAMA_MAX_IMAGE_PIXELS pixels in all is rejected with KGGML_STATUS_INVALID_ARGUMENT before it is decoded
 * (a few bytes can declare an image of gigabytes). Larger images: downscale them first, or pass them as RGB. */
#define KGGML_LLAMA_MAX_IMAGE_SIDE   16384u
#define KGGML_LLAMA_MAX_IMAGE_PIXELS (8192ull * 8192ull)

typedef struct kggml_llama_image {
    const uint8_t * data;
    size_t size;     /* bytes                                        */
    int32_t format;  /* KGGML_LLAMA_IMAGE_*                          */
    uint32_t width;  /* RGB only                                     */
    uint32_t height; /* RGB only                                     */
} kggml_llama_image;

/**
 * Tokenizes `prompt` (which contains one media marker per image) with libmtmd, encodes the images in memory
 * (no temporary files: RGB buffers are wrapped directly, encoded images are decoded from memory) and evaluates
 * all chunks into sequence `seq_id` of `context`, starting at position `n_past`. On success `out_n_past`
 * receives the next position; with `logits_last` = 1 the logits of the final prompt token are readable with
 * kggml_llama_get_logits(). Returns KGGML_STATUS_INVALID_ARGUMENT for undecodable images or a marker / image
 * count mismatch and KGGML_STATUS_CANCELLED when kggml_llama_request_abort() fired.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_eval(kggml_llama_mtmd * mtmd, kggml_llama_context * context,
                                                        const char * prompt, const kggml_llama_image * images,
                                                        int32_t n_images, int32_t n_past, int32_t seq_id,
                                                        int32_t add_special, int32_t logits_last, int32_t * out_n_past);

/**
 * Tokenized multimodal prompt: text tokens plus the *preprocessed* media (the caller's image / audio buffers are no
 * longer referenced once kggml_llama_mtmd_tokenize*() returns, so bindings only need to pin them for that call). Owned
 * by the caller; free with kggml_llama_mtmd_chunks_free() before the projector it was created with.
 */
typedef struct kggml_llama_mtmd_chunks kggml_llama_mtmd_chunks;

/**
 * First half of kggml_llama_mtmd_eval() for images only: kggml_llama_mtmd_tokenize_media() with each image passed as a
 * KGGML_LLAMA_MEDIA_IMAGE_RGB / _ENCODED item (error messages name the "image <i>"). A format other than RGB / ENCODED
 * is rejected, and so are audio bytes passed as KGGML_LLAMA_IMAGE_ENCODED.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tokenize(kggml_llama_mtmd * mtmd, const char * prompt,
                                                            const kggml_llama_image * images, int32_t n_images,
                                                            int32_t add_special, int32_t parse_special,
                                                            kggml_llama_mtmd_chunks ** out_chunks);

/* Media kinds of kggml_llama_media.kind. */
#define KGGML_LLAMA_MEDIA_IMAGE_RGB     0 /* == KGGML_LLAMA_IMAGE_RGB: packed RGB888, width * height * 3 bytes      */
#define KGGML_LLAMA_MEDIA_IMAGE_ENCODED 1 /* == KGGML_LLAMA_IMAGE_ENCODED; WAV / MP3 / FLAC bytes are rejected       */
#define KGGML_LLAMA_MEDIA_AUDIO_PCM_F32 2 /* interleaved float PCM in [-1, 1], data = float[size / 4]               */
#define KGGML_LLAMA_MEDIA_AUDIO_PCM_S16 3 /* interleaved signed 16-bit PCM (scaled by 1 / 32768), int16_t[size / 2] */
#define KGGML_LLAMA_MEDIA_AUDIO_ENCODED 4 /* a complete WAV / MP3 / FLAC file, decoded in memory (miniaudio)        */
#define KGGML_LLAMA_MEDIA_VIDEO_RGB     5 /* data = one kggml_llama_video: the RGB888 frames of one video (#420)    */

/* PCM clips: sample_rate in [KGGML_LLAMA_MIN_AUDIO_RATE, KGGML_LLAMA_MAX_AUDIO_RATE] Hz, 1 to
 * KGGML_LLAMA_MAX_AUDIO_CHANNELS interleaved channels. */
#define KGGML_LLAMA_MIN_AUDIO_RATE     1000
#define KGGML_LLAMA_MAX_AUDIO_RATE     384000
#define KGGML_LLAMA_MAX_AUDIO_CHANNELS 8

/* An encoded clip whose header declares more than KGGML_LLAMA_MAX_AUDIO_SECONDS, or that would decode to more than
 * KGGML_LLAMA_MAX_AUDIO_SAMPLES_PER_BYTE samples (at the projector's rate) per byte of input, is rejected with
 * KGGML_STATUS_INVALID_ARGUMENT before it is decoded (a few bytes can declare hours of audio). Longer clips: pass PCM. */
#define KGGML_LLAMA_MAX_AUDIO_SECONDS          3600
#define KGGML_LLAMA_MAX_AUDIO_SAMPLES_PER_BYTE 256

/* A video has at most KGGML_LLAMA_MAX_VIDEO_FRAMES frames, or fewer when the loaded model samples fewer from any video
 * (its own maximum), and between KGGML_LLAMA_MIN_VIDEO_FPS and KGGML_LLAMA_MAX_VIDEO_FPS frames per second. */
#define KGGML_LLAMA_MAX_VIDEO_FRAMES 768
#define KGGML_LLAMA_MIN_VIDEO_FPS    0.001f
#define KGGML_LLAMA_MAX_VIDEO_FPS    1000.0f

/**
 * The frames of one video (KGGML_LLAMA_MEDIA_VIDEO_RGB): `n_frames` packed RGB888 buffers of `frame_size` bytes each,
 * all of the media item's width * height, in presentation order and evenly spaced at `fps` frames per second.
 */
typedef struct kggml_llama_video {
    const uint8_t * const * frames; /* n_frames buffers, read only during the call           */
    size_t frame_size;              /* bytes per frame: width * height * 3                   */
    int32_t n_frames;               /* 1..KGGML_LLAMA_MAX_VIDEO_FRAMES (or the model's cap)  */
    float fps;                      /* KGGML_LLAMA_MIN_VIDEO_FPS..KGGML_LLAMA_MAX_VIDEO_FPS  */
} kggml_llama_video;

/** One media item of a multimodal prompt: an image, an audio clip or a video. */
typedef struct kggml_llama_media {
    const void * data;   /* the buffer, read only during the call; PCM must be aligned for its sample type */
    size_t size;         /* bytes; VIDEO_RGB: sizeof(kggml_llama_video)                                    */
    int32_t kind;        /* KGGML_LLAMA_MEDIA_*                                                            */
    uint32_t width;      /* IMAGE_RGB and VIDEO_RGB (of every frame) only                                  */
    uint32_t height;     /* IMAGE_RGB and VIDEO_RGB (of every frame) only                                  */
    int32_t sample_rate; /* AUDIO_PCM_* only, KGGML_LLAMA_MIN_AUDIO_RATE..KGGML_LLAMA_MAX_AUDIO_RATE        */
    int32_t channels;    /* AUDIO_PCM_* only, 1..KGGML_LLAMA_MAX_AUDIO_CHANNELS                            */
} kggml_llama_media;

/**
 * First half of kggml_llama_mtmd_eval() for mixed images, audio clips and videos: splits `prompt` at its media markers
 * (one per item, in order) and preprocesses `media` in memory, never writing a temporary file. `parse_special` = 1
 * parses control tokens written as text.
 *
 * Images are wrapped (RGB) or decoded (PNG / JPEG / BMP / GIF / ...). Audio becomes mono float PCM at the projector's
 * rate (kggml_llama_mtmd_get_caps()): a mono F32 clip already at that rate is copied once; any other PCM is converted
 * into one buffer (S16 -> F32 / 32768, channels averaged, resampled with libmtmd's miniaudio resampler, the whole clip
 * in one pass); WAV / MP3 / FLAC bytes are decoded by miniaudio. libmtmd adds the model's audio begin / end text and
 * splits a clip into chunks of the encoder's window (30 s for Whisper-style encoders): every started window is one
 * full encoder pass and adds the projector's per-window tokens, so even a short clip costs a whole window.
 *
 * A video (VIDEO_RGB, a projector with vision) goes through libmtmd's video input with the caller's frames in place of
 * a decoder: a model with a sampling rate of its own (Qwen3-VL, LFM3-VL: 2 frames per second) picks its frames from the
 * given ones and scales them to its video frame size, any other model gets every frame; the frames get the model's
 * timestamp text, and models with a temporal merge (Qwen-VL) encode two consecutive frames as one chunk with the tokens
 * of one image. A video counts as one media item and has no soundtrack (pass that as an audio item).
 *
 * Every capability and size check runs before libmtmd sees the input. KGGML_STATUS_INVALID_ARGUMENT, with a last error
 * naming "media <i>", for: NULL or empty data; an unknown kind; an image on a projector without vision or a clip on
 * one without usable audio input (kggml_llama_mtmd_get_caps() `out_audio` = 0); a malformed RGB size; an undecodable
 * image or clip; audio bytes as IMAGE_ENCODED; bytes that are not WAV / MP3 / FLAC as AUDIO_ENCODED; a rate or channel
 * count out of range; a PCM size that is not a multiple of sample size * channels; fewer than 2 samples after
 * conversion; a video without frames, with more than the model's or KGGML_LLAMA_MAX_VIDEO_FRAMES frames (the message
 * names the cap), with a NULL frame, a malformed frame size or an fps out of range; and a marker / media count
 * mismatch.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tokenize_media(kggml_llama_mtmd * mtmd, const char * prompt,
                                                                  const kggml_llama_media * media, int32_t n_media,
                                                                  int32_t add_special, int32_t parse_special,
                                                                  kggml_llama_mtmd_chunks ** out_chunks);

/** Frees tokenized chunks. NULL is a no-op. */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_chunks_free(kggml_llama_mtmd_chunks * chunks);

/**
 * Sizes of tokenized chunks: total tokens (text + image / audio embeddings), KV positions they occupy (smaller than the
 * token count for M-RoPE models) and the number of media items (images, clips, videos) they were tokenized with. Every
 * out pointer may be NULL.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_chunks_info(const kggml_llama_mtmd_chunks * chunks,
                                                               int32_t * out_n_tokens, int32_t * out_n_pos,
                                                               int32_t * out_n_media);

/**
 * Second half of kggml_llama_mtmd_eval(): encodes the images and audio windows of `chunks` and evaluates every chunk
 * into `seq_id` of `context` from position `n_past`. KGGML_STATUS_BUFFER_TOO_SMALL when the chunks do not fit the
 * context window (nothing evaluated) or the KV cache has no free cells left for one of them;
 * KGGML_STATUS_INVALID_ARGUMENT when `n_past` does not continue the positions `seq_id` holds, or when the chunks reach
 * beyond the model's kggml_llama_model_info.n_pos_max (nothing evaluated); KGGML_STATUS_CANCELLED
 * after kggml_llama_request_abort() (checked inside every text decode and between chunks: one image or one audio window
 * is encoded without interruption, so a long clip stops at the next window boundary). On a failure or cancellation
 * `out_n_past` is the position after the last completely evaluated chunk, and what was stored of the next one is
 * removed (recurrent models, whose memory cannot drop the end of a sequence, keep it). `chunks` stays valid and can be
 * evaluated again.
 *
 * Projectors decoded with non-causal attention (Gemma 3, most Gemma 4 sizes, ...) need the tokens of an image, or its
 * n_batch-sized slices, in one micro-batch: KGGML_STATUS_INVALID_ARGUMENT, with nothing evaluated, when the context's
 * n_ubatch is below min(n_batch, tokens of the image).
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_eval_chunks(kggml_llama_mtmd * mtmd, kggml_llama_context * context,
                                                               const kggml_llama_mtmd_chunks * chunks, int32_t n_past,
                                                               int32_t seq_id, int32_t logits_last,
                                                               int32_t * out_n_past);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_LLAMA_MTMD_H */
