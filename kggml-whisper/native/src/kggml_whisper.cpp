// kggml_whisper.cpp - extern "C" whisper.cpp wrapper: context lifecycle, backend toggle, abort plumbing and
// transcription. Every entry point that can fail runs behind kggml::whisper::guarded().
#include "kggml_whisper.h"

#include "coreml_gate.hpp"
#include "guard.hpp"
#include "pad.hpp"
#include "upstream_vad.hpp"
#include "vad_splice.hpp"
#include "weight_alloc.hpp"

#if defined(KGGML_WHISPER_TEST_HOOKS)
#    include "kggml_whisper_testing.h"
#endif

#include <kggml/model_source.hpp>

#include "whisper.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// Appended to the patched copy of whisper.cpp by cmake/kggml-whisper-patch.cmake (#301): upstream's
// whisper_lang_auto_detect_internal() at offset 0 with an abort callback. Hidden, never exported.
// kggml #399 (cmake/kggml-whisper-patch.cmake, hidden): the encoder window the last whisper_full_with_state() on a
// state ran with (0 = full), and whether a state encodes with Core ML (fixed 30 s input).
extern "C" int kggml_upstream_state_audio_ctx(const whisper_state * state);
extern "C" int kggml_upstream_state_uses_coreml(const whisper_state * state);
// kggml #413 (cmake/kggml-whisper-patch.cmake, hidden): a state's time counters (mel, encode, decode, sample in us;
// encoder passes, sampled tokens) and their reset.
extern "C" void kggml_upstream_state_timings(const whisper_state * state, int64_t * out_us, int32_t * out_n);
extern "C" void kggml_upstream_state_reset_timings(whisper_state * state);
extern "C" int kggml_upstream_lang_auto_detect(whisper_context * ctx, whisper_state * state, int n_threads,
                                               float * lang_probs, ggml_abort_callback abort_callback,
                                               void * abort_callback_data);

#ifndef KGGML_WHISPER_VERSION_STRING
#    define KGGML_WHISPER_VERSION_STRING "0.0.0"
#endif
#ifndef KGGML_WHISPER_UPSTREAM_VERSION
#    define KGGML_WHISPER_UPSTREAM_VERSION "unknown"
#endif
#ifndef KGGML_WHISPER_UPSTREAM_COMMIT
#    define KGGML_WHISPER_UPSTREAM_COMMIT "unknown"
#endif

struct kggml_whisper_context {
    whisper_context * ctx = nullptr;
    whisper_state * state = nullptr;
    kggml_whisper_timings timings{}; // of the last transcription, snapshot when it ends (#413)
    bool holds_runtime_ref = false;

    int32_t backend = KGGML_BACKEND_CPU; // effective backend
    bool use_gpu = false;
    int32_t alignment_heads = KGGML_WHISPER_AHEADS_NONE; // resolved DTW alignment heads (#303)
    bool flash_attn = false;                             // whisper_context_params.flash_attn the model loaded with

    int32_t n_languages = 1; // languages the model supports (ids 0 ..< n), 1 for English-only models

    // Language of the last successful kggml_whisper_transcribe(): id (-1 = none) and detection probability (-1 = given).
    int32_t last_lang_id = -1;
    float last_lang_prob = -1.0f;

    std::atomic<bool> abort{false};
    std::atomic<int64_t> abort_polls{0};
#if defined(KGGML_WHISPER_TEST_HOOKS)
    std::atomic<int64_t> abort_after_polls{-1};
    int32_t forced_full_rc = 0; // != 0: the next transcription skips whisper.cpp and returns this code
#endif

    std::vector<float> pad_scratch;
    int32_t n_segments = 0;
    int64_t audio_ms = INT64_MAX; // length of the caller's audio of the last call; times past it are padding

    // #302: the speech regions and the spliced -> original time map of the last transcription with a VAD.
    std::vector<kggml_whisper_speech_region> speech_regions;
    kggml::whisper::vad::Mapping vad_mapping;
    std::vector<float> vad_scratch; // the spliced speech of the last transcription with a VAD

    ~kggml_whisper_context() {
        if (state != nullptr) {
            whisper_free_state(state);
        }
        if (ctx != nullptr) {
            whisper_free(ctx);
        }
        if (holds_runtime_ref) {
            kggml_runtime_shutdown();
        }
    }
    kggml_whisper_context() = default;
    kggml_whisper_context(const kggml_whisper_context &) = delete;
    kggml_whisper_context & operator=(const kggml_whisper_context &) = delete;
    kggml_whisper_context(kggml_whisper_context &&) = delete;
    kggml_whisper_context & operator=(kggml_whisper_context &&) = delete;
};

#if defined(KGGML_WHISPER_TEST_HOOKS)
namespace {
std::atomic<int64_t> g_live_states{0};
} // namespace
#endif

struct kggml_whisper_state {
    const kggml_whisper_context * owner = nullptr; // identity check only, never dereferenced
    whisper_context * ctx = nullptr; // the owner's model, borrowed (states are freed before their context)
    whisper_state * state = nullptr;
    kggml_whisper_timings timings{}; // of the last transcription, snapshot when it ends (#413)
    whisper_token eot = 0;           // first non-text token id of the owner's vocabulary
    int32_t n_vocab = 0;
    int32_t n_segments = 0;       // segments visible through the accessors
    int64_t audio_ms = INT64_MAX; // length of the caller's audio of the last call; times past it are padding
    int32_t last_lang_id = -1;
    float last_lang_prob = -1.0f;
    std::vector<float> pad_scratch;
    std::vector<kggml_whisper_speech_region> speech_regions; // #302, as in kggml_whisper_context
    kggml::whisper::vad::Mapping vad_mapping;
    std::vector<float> vad_scratch;
#if defined(KGGML_WHISPER_TEST_HOOKS)
    std::vector<int32_t> last_prompt;
#endif

    kggml_whisper_state() {
#if defined(KGGML_WHISPER_TEST_HOOKS)
        g_live_states.fetch_add(1, std::memory_order_relaxed);
#endif
    }
    kggml_whisper_state(const kggml_whisper_state &) = delete;
    kggml_whisper_state & operator=(const kggml_whisper_state &) = delete;
    kggml_whisper_state(kggml_whisper_state &&) = delete;
    kggml_whisper_state & operator=(kggml_whisper_state &&) = delete;

    ~kggml_whisper_state() {
        if (state != nullptr) {
            whisper_free_state(state);
        }
#if defined(KGGML_WHISPER_TEST_HOOKS)
        g_live_states.fetch_sub(1, std::memory_order_relaxed);
#endif
    }
};

#if defined(KGGML_WHISPER_TEST_HOOKS)
namespace {
std::atomic<int64_t> g_live_vads{0};
std::atomic<int64_t> g_full_calls{0};
} // namespace
#endif

/// A Silero VAD model and its LSTM state (#302). Runs on the CPU only.
struct kggml_whisper_vad {
    whisper_vad_context * vctx = nullptr;
    int32_t n_window = 0;
    bool holds_runtime_ref = false;
    std::atomic<bool> abort{false};

    std::vector<float> probs; // scratch of kggml_whisper_vad_detect_speech()

    // kggml_whisper_vad_detect_speech(): the regions of the last call, kept for its BUFFER_TOO_SMALL retry.
    bool cache_valid = false;
    const float * cache_samples = nullptr;
    int32_t cache_n_samples = 0;
    kggml_whisper_vad_params cache_params{};
    std::vector<kggml_whisper_speech_region> cache_regions;

#if defined(KGGML_WHISPER_TEST_HOOKS)
    std::atomic<int64_t> blocks{0};              // detection blocks run by the last call
    std::atomic<int64_t> abort_after_blocks{-1}; // test countdown: abort once this many blocks ran
#endif

    kggml_whisper_vad() {
#if defined(KGGML_WHISPER_TEST_HOOKS)
        g_live_vads.fetch_add(1, std::memory_order_relaxed);
#endif
    }
    kggml_whisper_vad(const kggml_whisper_vad &) = delete;
    kggml_whisper_vad & operator=(const kggml_whisper_vad &) = delete;
    kggml_whisper_vad(kggml_whisper_vad &&) = delete;
    kggml_whisper_vad & operator=(kggml_whisper_vad &&) = delete;

    ~kggml_whisper_vad() {
        if (vctx != nullptr) {
            whisper_vad_free(vctx);
        }
        if (holds_runtime_ref) {
            kggml_runtime_shutdown();
        }
#if defined(KGGML_WHISPER_TEST_HOOKS)
        g_live_vads.fetch_sub(1, std::memory_order_relaxed);
#endif
    }
};

namespace kggml::whisper {
namespace {

/// whisper_full_params.abort_callback (ggml_abort_callback). Polled from inside ggml graph compute, possibly
/// on ggml worker threads, so it only touches atomics.
bool abort_callback(void * user_data) {
    auto * c = static_cast<kggml_whisper_context *>(user_data);
    const int64_t polls = c->abort_polls.fetch_add(1, std::memory_order_relaxed) + 1;
#if defined(KGGML_WHISPER_TEST_HOOKS)
    const int64_t after = c->abort_after_polls.load(std::memory_order_relaxed);
    if (after >= 0 && polls >= after) {
        c->abort.store(true, std::memory_order_release);
    }
#else
    (void) polls;
#endif
    return c->abort.load(std::memory_order_acquire);
}

bool valid_backend(int32_t backend) {
    return backend >= KGGML_BACKEND_CPU && backend < KGGML_BACKEND_KIND_COUNT;
}

struct ResolvedBackend {
    bool use_gpu;
    bool coreml_allowed;
};

/// The single place that maps kggml_backend_kind to whisper_context_params.use_gpu. CPU_ONLY never creates a
/// GPU backend and never loads the CoreML encoder.
ResolvedBackend resolve_backend(int32_t backend) {
    switch (backend) {
        case KGGML_BACKEND_METAL:
        case KGGML_BACKEND_VULKAN:
        case KGGML_BACKEND_OPENCL: return {true, false};
        case KGGML_BACKEND_COREML: return {true, true};
        case KGGML_BACKEND_CPU:
        default: return {false, false};
    }
}

const char * backend_name(int32_t backend) {
    switch (backend) {
        case KGGML_BACKEND_CPU: return "CPU";
        case KGGML_BACKEND_METAL: return "Metal";
        case KGGML_BACKEND_VULKAN: return "Vulkan";
        case KGGML_BACKEND_COREML: return "CoreML";
        case KGGML_BACKEND_OPENCL: return "OpenCL";
        default: return "unknown";
    }
}

bool iequals_prefix(const char * s, const char * prefix) {
    if (s == nullptr) return false;
    for (; *prefix != '\0'; ++s, ++prefix) {
        if (*s == '\0' ||
            std::tolower(static_cast<unsigned char>(*s)) != std::tolower(static_cast<unsigned char>(*prefix))) {
            return false;
        }
    }
    return true;
}

/// True if ggml GPU device `dev` belongs to backend `kind` (Metal registers as "MTL", Vulkan as "Vulkan", OpenCL as
/// "OpenCL").
bool gpu_device_matches(ggml_backend_dev_t dev, int32_t kind) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * reg_name = reg != nullptr ? ggml_backend_reg_name(reg) : ggml_backend_dev_name(dev);
    switch (kind) {
        case KGGML_BACKEND_METAL:
        case KGGML_BACKEND_COREML: return iequals_prefix(reg_name, "MTL") || iequals_prefix(reg_name, "Metal");
        case KGGML_BACKEND_VULKAN: return iequals_prefix(reg_name, "Vulkan");
        case KGGML_BACKEND_OPENCL: return iequals_prefix(reg_name, "OpenCL");
        default: return false;
    }
}

/// whisper.cpp picks its GPU as the `gpu_device`-th GPU / iGPU device over ALL registered backends. With several GPU
/// backends registered (e.g. both Android add-ons) that index would not say which backend; this maps "device
/// `index_in_backend` of backend `kind`" to whisper's global GPU index. -1 when the backend has no such device.
int whisper_gpu_index(int32_t kind, int32_t index_in_backend) {
    int gpu = 0;
    int in_backend = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        if (gpu_device_matches(dev, kind)) {
            if (in_backend == index_in_backend) {
                return gpu;
            }
            ++in_backend;
        }
        ++gpu;
    }
    return -1;
}

bool runtime_backend_available(int32_t kind) {
    int32_t available = 0;
    return kggml_runtime_backend_available(kind, &available) == KGGML_STATUS_OK && available == 1;
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
/// kggml_whisper_test_warmup_mode(): 0 = warm up GPU contexts only, 1 = every context, 2 = every context and fail.
std::atomic<int32_t> g_warmup_mode{0};
#endif

/// Logs `message` at warning level through ggml's logger (logcat on Android, #220; stderr elsewhere).
void log_warn(const std::string & message) {
    ggml_log_callback callback = nullptr;
    void * user_data = nullptr;
    ggml_log_get(&callback, &user_data);
    if (callback != nullptr) {
        callback(GGML_LOG_LEVEL_WARN, message.c_str(), user_data);
    }
}

/// Decoder batch widths the load-time warm-up runs (see warm_up()).
constexpr std::array<int, 9> kWarmupDecodeWidths = {1, 2, 3, 4, 5, 6, 7, 8, 32};
constexpr int kWarmupMaxTokens = 32;

/// Load-time warm-up of a GPU context (#219): converts 1 s of silence, encodes it and decodes start-of-transcript
/// tokens at several batch widths, so the backend builds the encoder's and decoder's compute pipelines now. ggml's GPU
/// backends create pipelines lazily on first use, and one the driver cannot build (Vulkan createComputePipeline on
/// Adreno) otherwise fails the first transcription instead of the load. Returns an empty string on success, else why it failed. The
/// state is reusable afterwards: whisper_full_with_state() recomputes the mel and clears the KV cache.
std::string warm_up(kggml_whisper_context * context) {
#if defined(KGGML_WHISPER_TEST_HOOKS)
    if (g_warmup_mode.load(std::memory_order_relaxed) == 2) {
        return "injected warm-up failure (test hook)";
    }
#endif
    int32_t n_threads = 0;
    if (kggml_runtime_performance_thread_count(&n_threads) != KGGML_STATUS_OK || n_threads <= 0) {
        n_threads = 4;
    }
    try {
        const std::vector<float> silence(WHISPER_SAMPLE_RATE, 0.0f);
        if (whisper_pcm_to_mel_with_state(context->ctx, context->state, silence.data(),
                                          static_cast<int>(silence.size()), n_threads) != 0) {
            return "mel spectrogram failed";
        }
        if (whisper_encode_with_state(context->ctx, context->state, 0, n_threads) != 0) {
            return "encoder failed";
        }
        // ggml's GPU backends pick different kernels by batch width: matrix-vector variants per column count up to
        // 8 (prompt prefill of 3-4 tokens, best-of / beam decoders decoding together) and matrix-matrix beyond that
        // (initial prompts). Decode each width once; positions start at 0, so every pass replaces the previous one.
        const std::vector<whisper_token> tokens(kWarmupMaxTokens, whisper_token_sot(context->ctx));
        for (const int n : kWarmupDecodeWidths) {
            if (n > whisper_n_text_ctx(context->ctx)) continue;
            if (whisper_decode_with_state(context->ctx, context->state, tokens.data(), n, 0, n_threads) != 0) {
                return "decoder failed (" + std::to_string(n) + " tokens)";
            }
        }
    } catch (const std::exception & e) {
        return e.what();
    } catch (...) {
        return "unknown exception";
    }
    return {};
}

bool should_warm_up(bool use_gpu) {
#if defined(KGGML_WHISPER_TEST_HOOKS)
    if (g_warmup_mode.load(std::memory_order_relaxed) != 0) return true;
#endif
    return use_gpu;
}

/// Reported once a whisper_state could not be rebuilt after a failed KV cache allocation (rebuild_state()).
constexpr const char * kStateLost =
    "the whisper state could not be rebuilt after a failed allocation (out of memory): reload the model";

/**
 * #300: whisper_full_with_state() returns -7 when growing the decoder KV cache for more decoders fails. Upstream frees
 * the old cache first and re-creates a one-decoder cache, but leaves the state's decoder count as it was, and when
 * that re-creation fails too, a NULL cache buffer that the next decode clears (GGML_ASSERT: process abort). Either
 * way the state is not safe to reuse, so it is replaced by a fresh one (same backend / CoreML choice). If that fails
 * as well, `slot` is NULL and every later call on it reports OUT_OF_MEMORY instead of touching it.
 */
void rebuild_state(const kggml_whisper_context * context, whisper_state *& slot) {
    if (slot != nullptr) {
        whisper_free_state(slot);
        slot = nullptr;
    }
    coreml::Scope gate(context->backend == KGGML_BACKEND_COREML);
    slot = whisper_init_state(context->ctx);
}

kggml_status check_context(const kggml_whisper_context * context) {
    if (context == nullptr || context->ctx == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "context is NULL");
    }
    if (context->state == nullptr) {
        return fail(KGGML_STATUS_OUT_OF_MEMORY, kStateLost);
    }
    return KGGML_STATUS_OK;
}

kggml_whisper_context_params default_context_params() {
    kggml_whisper_context_params p{};
    p.backend = KGGML_BACKEND_CPU;
    p.gpu_device = 0;
    p.flash_attn = 1;
    p.alignment_heads = KGGML_WHISPER_AHEADS_NONE;
    return p;
}

kggml_whisper_vad_params default_vad_params();

kggml_whisper_transcribe_params default_transcribe_params() {
    kggml_whisper_transcribe_params p{};
    p.language = nullptr;
    p.initial_prompt = nullptr;
    p.n_threads = 0;
    p.translate = 0;
    p.no_context = 0;
    p.single_segment = 0;
    p.no_timestamps = 0;
    p.max_tokens = 0;
    p.temperature = 0.0f;
    p.temperature_inc = 0.2f;
    p.decoding = KGGML_WHISPER_DECODING_GREEDY;
    p.best_of = 5;
    p.beam_size = 5;
    p.no_speech_thold = 0.6f;
    p.entropy_thold = 2.4f;
    p.logprob_thold = -1.0f;
    p.suppress_blank = 1;
    p.suppress_nst = 0;
    p.token_timestamps = 0;
    p.thold_pt = 0.01f;
    p.thold_ptsum = 0.01f;
    p.max_len = 0;
    p.split_on_word = 1;
    p.audio_ctx = 0;
    p.vad = nullptr;
    p.vad_params = default_vad_params();
    return p;
}

/// Checks the decoding strategy and thresholds of `p` (#300); KGGML_STATUS_OK or INVALID_ARGUMENT naming the field.
kggml_status check_decoding(const kggml_whisper_transcribe_params & p) {
    if (p.decoding != KGGML_WHISPER_DECODING_GREEDY && p.decoding != KGGML_WHISPER_DECODING_BEAM_SEARCH) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("unknown decoding " + std::to_string(p.decoding)).c_str());
    }
    if (p.best_of < 1 || p.best_of > KGGML_WHISPER_MAX_DECODERS) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("best_of must be in 1..8, was " + std::to_string(p.best_of)).c_str());
    }
    if (p.beam_size < 1 || p.beam_size > KGGML_WHISPER_MAX_DECODERS) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("beam_size must be in 1..8, was " + std::to_string(p.beam_size)).c_str());
    }
    if (std::isnan(p.no_speech_thold) || p.no_speech_thold < 0.0f || p.no_speech_thold > 1.0f) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "no_speech_thold must be in 0..1");
    }
    if (!std::isfinite(p.entropy_thold) || p.entropy_thold < 0.0f) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "entropy_thold must be finite and >= 0");
    }
    if (std::isnan(p.logprob_thold) || p.logprob_thold > 0.0f) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "logprob_thold must be <= 0 (or -INFINITY)");
    }
    return KGGML_STATUS_OK;
}

bool unit_interval(float v) {
    return std::isfinite(v) && v >= 0.0f && v <= 1.0f;
}

/// Checks the token-timestamp fields of `p` (#303); KGGML_STATUS_OK or INVALID_ARGUMENT naming the field.
kggml_status check_timestamps(const kggml_whisper_transcribe_params & p) {
    if (p.max_len < 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("max_len must be >= 0, was " + std::to_string(p.max_len)).c_str());
    }
    if (!unit_interval(p.thold_pt) || !unit_interval(p.thold_ptsum)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "thold_pt and thold_ptsum must be finite and in 0..1");
    }
    return KGGML_STATUS_OK;
}

kggml_status check_samples(const float * samples, size_t n_samples) {
    if (samples == nullptr && n_samples > 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "samples is NULL");
    }
    if (n_samples > static_cast<size_t>(INT_MAX)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "too many samples (max INT_MAX)");
    }
    return KGGML_STATUS_OK;
}

/// whisper.cpp's language table size (whisper_lang_max_id() + 1).
int32_t lang_table_size() {
    return static_cast<int32_t>(whisper_lang_max_id()) + 1;
}

/// Languages `ctx` supports: whisper.cpp's num_languages() (n_vocab - 51765 - 1 for multilingual models), clamped to
/// the language table; 1 ("en") for English-only models, which never condition on a language token.
int32_t model_lang_count(whisper_context * ctx) {
    if (whisper_is_multilingual(ctx) == 0) return 1;
    constexpr int32_t kVocabWithoutLanguages = 51765 + 1; // text + special tokens of a multilingual vocabulary
    const int32_t n = whisper_model_n_vocab(ctx) - kVocabWithoutLanguages;
    return std::clamp(n, 1, lang_table_size());
}

bool iequals(const char * a, const char * b) {
    for (; *a != '\0' && *b != '\0'; ++a, ++b) {
        if (std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b))) return false;
    }
    return *a == *b;
}

/// Resolves a code or whisper name (case-insensitive) to an id the model supports, without whisper_lang_id()'s error
/// log for unknown input.
kggml_status resolve_language(const kggml_whisper_context * context, const char * language, int32_t & out_id) {
    out_id = -1;
    if (language == nullptr || language[0] == '\0') return fail(KGGML_STATUS_INVALID_ARGUMENT, "language is empty");
    int32_t id = -1;
    const int32_t table = lang_table_size();
    for (int32_t i = 0; i < table && id < 0; ++i) {
        const char * code = whisper_lang_str(i);
        const char * name = whisper_lang_str_full(i);
        if ((code != nullptr && iequals(language, code)) || (name != nullptr && iequals(language, name))) id = i;
    }
    if (id < 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, (std::string("unknown language '") + language + "'").c_str());
    }
    if (context->n_languages == 1 && id != 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    (std::string("language '") + language + "' is not supported: the model is English-only").c_str());
    }
    if (id >= context->n_languages) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    (std::string("language '") + language + "' is not supported by this model (" +
                     std::to_string(context->n_languages) + " languages)")
                        .c_str());
    }
    out_id = id;
    return KGGML_STATUS_OK;
}

/// Language handling of one transcription: an explicit id, or detection (multilingual models, "auto" / NULL).
struct LanguageChoice {
    bool detect = false;
    int32_t id = 0;
};

kggml_status choose_language(const kggml_whisper_context * context, const char * language, LanguageChoice & out) {
    const bool automatic = language == nullptr || language[0] == '\0' || iequals(language, "auto");
    if (automatic) {
        out.detect = context->n_languages > 1; // English-only: "auto" means "en", nothing to detect
        out.id = 0;
        return KGGML_STATUS_OK;
    }
    out.detect = false;
    return resolve_language(context, language, out.id);
}

/// Encoder window of whisper.cpp: detection never looks past the first 30 s.
constexpr size_t kDetectMaxSamples = static_cast<size_t>(WHISPER_SAMPLE_RATE) * 30;

struct Detection {
    int32_t top = -1;
    float top_prob = 0.0f;
};

/// Detects the language of `feed` (already padded to >= KGGML_WHISPER_MIN_SAMPLES) on `state`: the mel of its first
/// 30 s, then upstream's detection with `abort_cb`. Writes context->n_languages probabilities, renormalized over the
/// model's languages, into `probs`. CANCELLED when `aborted()` reports an abort.
template <typename Aborted>
kggml_status detect_language(const kggml_whisper_context * context, whisper_state * state, const float * feed,
                             size_t n_feed, int32_t n_threads, ggml_abort_callback abort_cb, void * abort_data,
                             Aborted aborted, std::vector<float> & probs, Detection & out) {
    const size_t n_mel = std::min(n_feed, kDetectMaxSamples);
    if (whisper_pcm_to_mel_with_state(context->ctx, state, feed, static_cast<int>(n_mel), n_threads) != 0) {
        return fail(KGGML_STATUS_NATIVE_FAILURE, "whisper_pcm_to_mel_with_state failed");
    }
    if (aborted()) return fail(KGGML_STATUS_CANCELLED, "language detection cancelled");
    std::vector<float> all(static_cast<size_t>(lang_table_size()), 0.0f);
    const int rc = kggml_upstream_lang_auto_detect(context->ctx, state, n_threads, all.data(), abort_cb, abort_data);
    if (aborted()) return fail(KGGML_STATUS_CANCELLED, "language detection cancelled");
    if (rc < 0) {
        return fail(KGGML_STATUS_NATIVE_FAILURE,
                    ("whisper language detection failed with code " + std::to_string(rc)).c_str());
    }
    // Upstream's softmax spans every language token id, including ids beyond the model's languages (which are other
    // special tokens there); keep the model's languages only.
    const auto n = static_cast<size_t>(context->n_languages);
    probs.assign(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(n));
    double sum = 0.0;
    for (const float p : probs) sum += static_cast<double>(p);
    if (!(sum > 0.0)) return fail(KGGML_STATUS_NATIVE_FAILURE, "language detection produced no probabilities");
    out.top = 0;
    for (size_t i = 0; i < n; ++i) {
        probs[i] = static_cast<float>(static_cast<double>(probs[i]) / sum);
        if (probs[i] > probs[static_cast<size_t>(out.top)]) out.top = static_cast<int32_t>(i);
    }
    out.top_prob = probs[static_cast<size_t>(out.top)];
    return KGGML_STATUS_OK;
}

int32_t resolve_threads(int32_t requested) {
    int32_t n_threads = requested;
    if (n_threads == 0 && (kggml_runtime_performance_thread_count(&n_threads) != KGGML_STATUS_OK || n_threads <= 0)) {
        n_threads = 4;
    }
    return n_threads;
}

/// Smallest non-zero fallback increment passed to whisper.cpp, i.e. at most about 100 fallback steps. It lists every
/// temperature t, t + inc, ... <= 1 before decoding: an increment too small to change `t` as a float grows that list
/// until memory runs out, before any abort callback is polled.
constexpr float kMinTemperatureInc = 0.01f;

/// Validates `params` (NULL = defaults) and fills `wparams` with everything except the callbacks and `language` with
/// the call's language choice. wparams.language is a static string (whisper's table), set here for explicit languages
/// and by the caller after a detection.
kggml_status make_full_params(const kggml_whisper_context * context, const kggml_whisper_transcribe_params * params,
                              whisper_full_params & wparams, LanguageChoice & language) {
    const kggml_whisper_transcribe_params p = params != nullptr ? *params : default_transcribe_params();
    // NaN fails every comparison, so test for the valid range, never for the invalid one (#387).
    const auto finite_non_negative = [](float v) { return std::isfinite(v) && v >= 0.0f; };
    if (p.n_threads < 0 || p.max_tokens < 0 || !finite_non_negative(p.temperature) ||
        !finite_non_negative(p.temperature_inc)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    "n_threads, max_tokens, temperature and temperature_inc must be >= 0 (and finite)");
    }
    if (const auto s = check_decoding(p); s != KGGML_STATUS_OK) return s;
    if (const auto s = check_timestamps(p); s != KGGML_STATUS_OK) return s;
    // Only the lower bound: a window above the model's is whisper_full_with_state()'s -5 (INVALID_ARGUMENT).
    if (p.audio_ctx < 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("audio_ctx must be >= 0, was " + std::to_string(p.audio_ctx)).c_str());
    }

    if (const auto s = choose_language(context, p.language, language); s != KGGML_STATUS_OK) return s;

    const bool beam = p.decoding == KGGML_WHISPER_DECODING_BEAM_SEARCH;
    wparams = whisper_full_default_params(beam ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    // best_of drives the sampled decoders of temperature > 0 steps in both strategies. The greedy path leaves
    // beam_search as whisper.cpp initialized it (never read), so the default params equal the pre-#300 ones.
    wparams.greedy.best_of = p.best_of;
    if (beam) {
        wparams.beam_search.beam_size = p.beam_size;
    }
    wparams.no_speech_thold = p.no_speech_thold;
    wparams.entropy_thold = p.entropy_thold;
    wparams.logprob_thold = p.logprob_thold;
    wparams.suppress_blank = p.suppress_blank != 0;
    wparams.suppress_nst = p.suppress_nst != 0;
    wparams.n_threads = resolve_threads(p.n_threads);
    wparams.language = whisper_lang_str(language.id); // replaced by the detected language when language.detect
    wparams.detect_language = false;
    wparams.translate = p.translate != 0;
    wparams.no_context = p.no_context != 0;
    wparams.single_segment = p.single_segment != 0;
    wparams.no_timestamps = p.no_timestamps != 0;
    wparams.max_tokens = p.max_tokens;
    wparams.temperature = p.temperature;
    // whisper.cpp tries temperatures t, t + inc, ... up to 1 when inc > 0: from above 1 that list is empty and
    // whisper_full never advances (#387). Above 1 there is nothing to fall back to: decode once at that temperature.
    // A smaller increment than kMinTemperatureInc is raised to it; 0 (no fallback) stays 0.
    const bool fallback = p.temperature <= 1.0f && p.temperature_inc > 0.0f;
    wparams.temperature_inc = fallback ? std::max(p.temperature_inc, kMinTemperatureInc) : 0.0f;
    wparams.initial_prompt = p.initial_prompt;
    wparams.audio_ctx = p.audio_ctx; // fitted to the input by fit_audio_ctx() once the input length is known (#399)
    if (p.token_timestamps != 0 || p.max_len > 0) {
        // #303: otherwise whisper.cpp's own defaults stay untouched, so a call without timestamps runs as before.
        wparams.token_timestamps = true;
        wparams.thold_pt = p.thold_pt;
        wparams.thold_ptsum = p.thold_ptsum;
        wparams.max_len = p.max_len;
        wparams.split_on_word = p.split_on_word != 0;
    }
    wparams.print_progress = false;
    wparams.print_realtime = false;
    wparams.print_special = false;
    wparams.print_timestamps = false;
    return KGGML_STATUS_OK;
}

/// Samples of one encoder frame: 2 mel frames of 160 samples (10 ms each) at 16 kHz, i.e. 20 ms.
constexpr size_t kSamplesPerEncoderFrame = 320;

/**
 * The encoder window (#399) a decode of `n_feed` samples (already padded to the 1000 ms floor) runs with, for the
 * requested `requested` frames on a model whose window is `model_ctx` frames. 0 (full window) stays 0, and so does a
 * Core ML state (its encoder input is fixed at 30 s). A request above the model's window is passed on unchanged, so
 * whisper_full_with_state() rejects it (-5). Otherwise the window is widened to cover every mel frame of the input
 * (whisper.cpp computes 1 + (n - 200) / 160 of them: the bound below covers that with a frame to spare), which keeps
 * the whole audio encoded and DTW's n_frames <= 2 * audio_ctx assertion true; input that needs the model's whole
 * window or more runs the full window (0).
 */
int32_t fit_audio_ctx(int32_t requested, int32_t model_ctx, size_t n_feed, bool coreml) {
    if (requested <= 0 || requested > model_ctx) return requested;
    if (coreml) return 0;
    const size_t needed = n_feed / kSamplesPerEncoderFrame + 1;
    if (needed >= static_cast<size_t>(model_ctx)) return 0;
    return std::max(requested, static_cast<int32_t>(needed));
}

/// fit_audio_ctx() for a decode of `n_feed` samples on `state` of `context`.
int32_t fit_audio_ctx(const kggml_whisper_context * context, const whisper_state * state, int32_t requested,
                      size_t n_feed) {
    return fit_audio_ctx(requested, whisper_n_audio_ctx(context->ctx), n_feed,
                         kggml_upstream_state_uses_coreml(state) != 0);
}

/// whisper_full_with_state()'s return code when the decoder KV cache could not be grown for more decoders.
constexpr int kKvCacheAllocationFailed = -7;

/// whisper_full_with_state()'s return code for an audio_ctx above the model's encoder window (#399).
constexpr int kAudioCtxTooLarge = -5;

/// Maps a non-zero whisper_full_with_state() return code to a kggml_status (#300): -7 (decoder KV cache allocation)
/// is OUT_OF_MEMORY, -4 (too many decoders, unreachable through validated params) and -5 (audio_ctx above the model's
/// window, #399) INVALID_ARGUMENT, every other failure NATIVE_FAILURE. 0 is OK.
kggml_status status_from_full_rc(int rc) noexcept {
    switch (rc) {
        case 0: return KGGML_STATUS_OK;
        case -4:
        case kAudioCtxTooLarge: return KGGML_STATUS_INVALID_ARGUMENT;
        case kKvCacheAllocationFailed: return KGGML_STATUS_OUT_OF_MEMORY;
        default: return KGGML_STATUS_NATIVE_FAILURE;
    }
}

/// whisper_full_with_state() on `state`; test builds may replace it with a forced return code
/// (kggml_whisper_test_force_full_rc()).
int run_full(kggml_whisper_context * context, whisper_state * state, const whisper_full_params & wparams,
             const float * feed, size_t n_feed) {
#if defined(KGGML_WHISPER_TEST_HOOKS)
    g_full_calls.fetch_add(1, std::memory_order_relaxed);
    if (const int32_t forced = std::exchange(context->forced_full_rc, 0); forced != 0) {
        return forced;
    }
#endif
    return whisper_full_with_state(context->ctx, state, wparams, feed, static_cast<int>(n_feed));
}

/// Per-call bookkeeping of kggml_whisper_transcribe_with_state(): routes whisper.cpp's callbacks to the
/// context's abort flag and to the caller's new-segment callback.
struct StreamCall {
    kggml_whisper_context * context;
    kggml_whisper_state * state;
    kggml_whisper_new_segment_callback callback;
    void * user_data;
    // Written on the calling thread, read by abort polls that may run on ggml worker threads.
    std::atomic<int32_t> callback_status{KGGML_STATUS_OK};
    int reported = 0; // segments already announced to `callback` (calling thread only)
};

bool stream_abort_callback(void * user_data) {
    auto * call = static_cast<StreamCall *>(user_data);
    const bool aborted = abort_callback(call->context); // counts the poll, honours test countdowns
    return aborted || call->callback_status.load(std::memory_order_acquire) != KGGML_STATUS_OK;
}

bool stream_encoder_begin_callback(whisper_context *, whisper_state *, void * user_data) {
    return !stream_abort_callback(user_data);
}

/// whisper_full_params.new_segment_callback: runs on the thread inside whisper_full_with_state(). Upstream's `n_new`
/// is not a count with DTW alignment heads (a loop index there), so the new range is everything not yet announced.
void stream_new_segment_callback(whisper_context *, whisper_state * st, int /*n_new*/, void * user_data) {
    auto * call = static_cast<StreamCall *>(user_data);
    if (call->callback == nullptr || call->callback_status.load(std::memory_order_acquire) != KGGML_STATUS_OK) {
        return;
    }
    const int total = whisper_full_n_segments_from_state(st);
    const int first = call->reported;
    if (total <= first) return;
    call->reported = total;
    call->state->n_segments = total; // make the new segments readable from inside the callback
    int32_t status = KGGML_STATUS_UNKNOWN;
    try {
        status = call->callback(call->state, first, total - first, call->user_data);
    } catch (...) {
        status = KGGML_STATUS_UNKNOWN; // a C callback must not throw; never let it unwind through whisper.cpp
    }
    if (status != KGGML_STATUS_OK) {
        call->callback_status.store(status, std::memory_order_release);
    }
}

/// Per-call bookkeeping of kggml_whisper_transcribe_with_callbacks() (#409): routes whisper.cpp's callbacks to the
/// context's abort flag and to the caller's segment / progress callbacks. Without callbacks it only polls the abort.
struct ContextCall {
    kggml_whisper_context * context;
    kggml_whisper_segment_callback on_segments;
    kggml_whisper_progress_callback on_progress;
    void * user_data;
    // Written on the calling thread, read by abort polls that may run on ggml worker threads.
    std::atomic<int32_t> callback_status{KGGML_STATUS_OK};
    int reported = 0;           // segments already announced to `on_segments` (calling thread only)
    int32_t last_progress = -1; // last value reported to `on_progress` (calling thread only)
};

bool context_abort_callback(void * user_data) {
    auto * call = static_cast<ContextCall *>(user_data);
    const bool aborted = abort_callback(call->context); // counts the poll, honours test countdowns
    return aborted || call->callback_status.load(std::memory_order_acquire) != KGGML_STATUS_OK;
}

bool context_encoder_begin_callback(whisper_context *, whisper_state *, void * user_data) {
    return !context_abort_callback(user_data);
}

/// Runs a caller's callback, recording a non-OK status (or a throw) so the next abort poll stops the decode.
template <typename Invoke>
void run_context_callback(ContextCall & call, Invoke invoke) {
    int32_t status = KGGML_STATUS_UNKNOWN;
    try {
        status = invoke();
    } catch (...) {
        status = KGGML_STATUS_UNKNOWN; // a C callback must not throw; never let it unwind through whisper.cpp
    }
    if (status != KGGML_STATUS_OK) {
        call.callback_status.store(status, std::memory_order_release);
    }
}

/// whisper_full_params.new_segment_callback of a context transcription: like stream_new_segment_callback, the new
/// range is everything not yet announced, made readable through the context accessors for the callback.
void context_new_segment_callback(whisper_context *, whisper_state * st, int /*n_new*/, void * user_data) {
    auto * call = static_cast<ContextCall *>(user_data);
    if (call->on_segments == nullptr || call->callback_status.load(std::memory_order_acquire) != KGGML_STATUS_OK) {
        return;
    }
    const int total = whisper_full_n_segments_from_state(st);
    const int first = call->reported;
    if (total <= first) return;
    call->reported = total;
    call->context->n_segments = total; // reset by the caller once whisper_full_with_state() returns
    run_context_callback(*call,
                         [&] { return call->on_segments(call->context, first, total - first, call->user_data); });
}

/// whisper_full_params.progress_callback: forwards strictly increasing percentages clamped to 0..100.
void context_progress_callback(whisper_context *, whisper_state *, int progress, void * user_data) {
    auto * call = static_cast<ContextCall *>(user_data);
    if (call->on_progress == nullptr || call->callback_status.load(std::memory_order_acquire) != KGGML_STATUS_OK) {
        return;
    }
    const int32_t value = std::clamp(progress, 0, 100);
    if (value <= call->last_progress) return;
    call->last_progress = value;
    run_context_callback(*call, [&] { return call->on_progress(value, call->user_data); });
}

kggml_status check_state(const kggml_whisper_state * state) {
    if (state == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "state is NULL");
    }
    if (state->state == nullptr) {
        return fail(KGGML_STATUS_OUT_OF_MEMORY, kStateLost);
    }
    return KGGML_STATUS_OK;
}

kggml_status check_segment_index(int32_t index, int32_t count) {
    if (index < 0 || index >= count) {
        return fail(
            KGGML_STATUS_INVALID_ARGUMENT,
            ("segment index " + std::to_string(index) + " out of range [0, " + std::to_string(count) + ")").c_str());
    }
    return KGGML_STATUS_OK;
}

/// Duration of `n_samples` 16 kHz samples in ms, rounded up.
int64_t audio_duration_ms(size_t n_samples) {
    const auto rate = static_cast<uint64_t>(KGGML_WHISPER_SAMPLE_RATE);
    return static_cast<int64_t>((static_cast<uint64_t>(n_samples) * 1000U + rate - 1) / rate);
}

/// A time of the decoded buffer clamped to the caller's audio: short input is zero-padded to KGGML_WHISPER_MIN_SAMPLES
/// before decoding, and nothing can be said past its real end (#387). Negative times (not computed) are kept.
int64_t clamp_to_audio(int64_t ms, int64_t audio_ms) {
    return ms > audio_ms ? audio_ms : ms;
}

void read_segment(whisper_state * st, int32_t index, int64_t audio_ms, const vad::Mapping & mapping,
                  kggml_whisper_segment * out_segment) {
    // Spliced times (#302) mapped back to the input, then centiseconds -> ms.
    const int64_t t0 = vad::map_segment_t0(whisper_full_get_segment_t0_from_state(st, index), mapping);
    const int64_t t1 = vad::map_segment_t1(whisper_full_get_segment_t1_from_state(st, index), t0, mapping);
    out_segment->t0_ms = clamp_to_audio(t0 * 10, audio_ms);
    out_segment->t1_ms = clamp_to_audio(t1 * 10, audio_ms);
    out_segment->no_speech_prob = whisper_full_get_segment_no_speech_prob_from_state(st, index);
    const char * text = whisper_full_get_segment_text_from_state(st, index);
    out_segment->text = text != nullptr ? text : "";
}

/// Copies `tokens` into the caller's buffer with the BUFFER_TOO_SMALL size-query protocol.
kggml_status copy_tokens(const std::vector<int32_t> & tokens, int32_t * out_tokens, int32_t capacity,
                         int32_t * out_count) {
    if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
    if (capacity < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "capacity must be >= 0");
    if (tokens.size() > static_cast<size_t>(INT32_MAX)) return fail(KGGML_STATUS_NATIVE_FAILURE, "too many tokens");
    const auto n = static_cast<int32_t>(tokens.size());
    *out_count = n;
    if (n > capacity || (n > 0 && out_tokens == nullptr)) {
        return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                    ("token buffer too small, need " + std::to_string(n) + " entries").c_str());
    }
    std::copy(tokens.begin(), tokens.end(), out_tokens);
    return KGGML_STATUS_OK;
}

/// whisper_token_data times are centiseconds from the start of the buffer, -1 when not computed.
int64_t centis_to_ms(int64_t centis) {
    return centis < 0 ? -1 : centis * 10;
}

/// Token data of segment `index` of `st` with the BUFFER_TOO_SMALL size-query protocol (#303).
kggml_status copy_token_data(whisper_context * ctx, whisper_state * st, int32_t index, int64_t audio_ms,
                             const vad::Mapping & mapping, kggml_whisper_token * out, int32_t capacity,
                             int32_t * out_count) {
    if (capacity < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "capacity must be >= 0");
    const int n = std::max(0, whisper_full_n_tokens_from_state(st, index));
    *out_count = n;
    if (n > capacity || (n > 0 && out == nullptr)) {
        return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                    ("token buffer too small, need " + std::to_string(n) + " entries").c_str());
    }
    const whisper_token eot = whisper_token_eot(ctx);
    for (int j = 0; j < n; ++j) {
        const whisper_token_data d = whisper_full_get_token_data_from_state(st, index, j);
        kggml_whisper_token & t = out[j];
        t.id = d.id;
        t.flags = d.id >= eot ? KGGML_WHISPER_TOKEN_SPECIAL : 0;
        // Spliced times (#302) mapped segment-aware like upstream's whisper_full_get_token_*_from_state(); a mapped
        // heuristic end keeps a strictly positive duration.
        const int64_t t0 = vad::map_token_time(d.t0, mapping);
        int64_t t1 = vad::map_token_time(d.t1, mapping);
        if (mapping.active() && t0 >= 0 && t1 >= 0 && t1 < t0 + 1) t1 = t0 + 1;
        t.t0_ms = clamp_to_audio(centis_to_ms(t0), audio_ms);
        t.t1_ms = clamp_to_audio(centis_to_ms(t1), audio_ms);
        t.dtw_t0_ms = clamp_to_audio(centis_to_ms(vad::map_token_time(d.t_dtw_start, mapping)), audio_ms);
        t.dtw_t1_ms = clamp_to_audio(centis_to_ms(vad::map_token_time(d.t_dtw, mapping)), audio_ms);
        t.p = d.p;
        t.plog = d.plog;
        const char * text = whisper_token_to_str(ctx, d.id);
        t.text = text != nullptr ? text : "";
    }
    return KGGML_STATUS_OK;
}

// ---- DTW alignment heads (#303) ---------------------------------------------------------------------------

/// The hyper-parameters at the start of a whisper ggml model file (whisper_model_load's read order).
struct ModelHeader {
    int32_t n_vocab = 0;
    int32_t n_audio_ctx = 0;
    int32_t n_audio_state = 0;
    int32_t n_audio_head = 0;
    int32_t n_audio_layer = 0;
    int32_t n_text_ctx = 0;
    int32_t n_text_state = 0;
    int32_t n_text_head = 0;
    int32_t n_text_layer = 0;
    int32_t n_mels = 0;
    int32_t ftype = 0;

    [[nodiscard]] bool multilingual() const { return n_vocab >= 51865; }
};

constexpr uint32_t kGgmlMagic = 0x67676d6c; // "ggml", whisper.cpp's GGML_FILE_MAGIC

/// The magic and the 11 hyper-parameters a model file starts with.
using RawHeader = std::array<int32_t, 12>;

/// Decodes `raw`; false for a wrong magic.
bool parse_header(const RawHeader & raw, ModelHeader & out) {
    if (static_cast<uint32_t>(raw[0]) != kGgmlMagic) return false;
    out.n_vocab = raw[1];
    out.n_audio_ctx = raw[2];
    out.n_audio_state = raw[3];
    out.n_audio_head = raw[4];
    out.n_audio_layer = raw[5];
    out.n_text_ctx = raw[6];
    out.n_text_state = raw[7];
    out.n_text_head = raw[8];
    out.n_text_layer = raw[9];
    out.n_mels = raw[10];
    out.ftype = raw[11];
    return true;
}

/// Reads the header of the model at `path`; false for a short file or a wrong magic.
bool read_header(const char * path, ModelHeader & out) {
    std::FILE * f = ggml_fopen(path, "rb");
    if (f == nullptr) return false;
    RawHeader raw{};
    const size_t got = std::fread(raw.data(), sizeof(int32_t), raw.size(), f);
    static_cast<void>(std::fclose(f)); // read-only: a failing fclose() cannot lose data
    return got == raw.size() && parse_header(raw, out);
}

/// A released Whisper family and the alignment-head preset trained for it.
struct AheadsFamily {
    int32_t heads; // kggml_whisper_alignment_heads
    whisper_alignment_heads_preset preset;
    const char * name;
    int32_t n_audio_layer;
    int32_t n_text_layer;
    int32_t n_text_state;
    int32_t n_text_head;
    int32_t n_mels;
    bool multilingual;

    [[nodiscard]] bool fits(const ModelHeader & h) const {
        return h.n_audio_layer == n_audio_layer && h.n_text_layer == n_text_layer && h.n_text_state == n_text_state &&
               h.n_text_head == n_text_head && h.n_mels == n_mels && h.multilingual() == multilingual;
    }
};

// LARGE_V1 comes after LARGE_V2: both have the same shape, and AUTO takes the first match (v2, the one in use).
constexpr std::array<AheadsFamily, 12> kAheadsFamilies = {{
    {KGGML_WHISPER_AHEADS_TINY_EN, WHISPER_AHEADS_TINY_EN, "tiny.en", 4, 4, 384, 6, 80, false},
    {KGGML_WHISPER_AHEADS_TINY, WHISPER_AHEADS_TINY, "tiny", 4, 4, 384, 6, 80, true},
    {KGGML_WHISPER_AHEADS_BASE_EN, WHISPER_AHEADS_BASE_EN, "base.en", 6, 6, 512, 8, 80, false},
    {KGGML_WHISPER_AHEADS_BASE, WHISPER_AHEADS_BASE, "base", 6, 6, 512, 8, 80, true},
    {KGGML_WHISPER_AHEADS_SMALL_EN, WHISPER_AHEADS_SMALL_EN, "small.en", 12, 12, 768, 12, 80, false},
    {KGGML_WHISPER_AHEADS_SMALL, WHISPER_AHEADS_SMALL, "small", 12, 12, 768, 12, 80, true},
    {KGGML_WHISPER_AHEADS_MEDIUM_EN, WHISPER_AHEADS_MEDIUM_EN, "medium.en", 24, 24, 1024, 16, 80, false},
    {KGGML_WHISPER_AHEADS_MEDIUM, WHISPER_AHEADS_MEDIUM, "medium", 24, 24, 1024, 16, 80, true},
    {KGGML_WHISPER_AHEADS_LARGE_V2, WHISPER_AHEADS_LARGE_V2, "large-v2", 32, 32, 1280, 20, 80, true},
    {KGGML_WHISPER_AHEADS_LARGE_V1, WHISPER_AHEADS_LARGE_V1, "large-v1", 32, 32, 1280, 20, 80, true},
    {KGGML_WHISPER_AHEADS_LARGE_V3, WHISPER_AHEADS_LARGE_V3, "large-v3", 32, 32, 1280, 20, 128, true},
    {KGGML_WHISPER_AHEADS_LARGE_V3_TURBO, WHISPER_AHEADS_LARGE_V3_TURBO, "large-v3-turbo", 32, 4, 1280, 20, 128, true},
}};

bool valid_alignment_heads(int32_t heads) {
    return heads >= KGGML_WHISPER_AHEADS_NONE && heads <= KGGML_WHISPER_AHEADS_LARGE_V3_TURBO;
}

/// The whisper.cpp DTW configuration for requested alignment heads on a model with header `h`.
struct AheadsChoice {
    whisper_alignment_heads_preset preset = WHISPER_AHEADS_NONE;
    int dtw_n_top = 0;
    int32_t resolved = KGGML_WHISPER_AHEADS_NONE; // what kggml_whisper_get_alignment_heads() reports
};

/// Resolves `requested` (not NONE) against `h`: AUTO picks the model's family or the top half of its decoder layers;
/// an explicit preset must fit the model (INVALID_ARGUMENT otherwise, so it never surfaces as a backend failure).
kggml_status resolve_alignment_heads(int32_t requested, const ModelHeader & h, AheadsChoice & out) {
    if (requested == KGGML_WHISPER_AHEADS_AUTO) {
        for (const auto & family : kAheadsFamilies) {
            if (family.fits(h)) {
                out = {family.preset, 0, family.heads};
                return KGGML_STATUS_OK;
            }
        }
        if (h.n_text_layer <= 0) {
            return fail(KGGML_STATUS_MODEL_LOAD_FAILED, "the model header has no decoder layers");
        }
        out = {WHISPER_AHEADS_N_TOP_MOST, h.n_text_layer - h.n_text_layer / 2, KGGML_WHISPER_AHEADS_AUTO};
        return KGGML_STATUS_OK;
    }
    for (const auto & family : kAheadsFamilies) {
        if (family.heads != requested) continue;
        if (!family.fits(h)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        (std::string("alignment heads ") + family.name + " do not fit this model (" +
                         std::to_string(h.n_audio_layer) + " encoder / " + std::to_string(h.n_text_layer) +
                         " decoder layers, state " + std::to_string(h.n_text_state) + ", " +
                         std::to_string(h.n_text_head) + " decoder heads, " + std::to_string(h.n_mels) + " mels, " +
                         (h.multilingual() ? "multilingual" : "English-only") + ")")
                            .c_str());
        }
        out = {family.preset, 0, family.heads};
        return KGGML_STATUS_OK;
    }
    return fail(KGGML_STATUS_INVALID_ARGUMENT, ("unknown alignment heads " + std::to_string(requested)).c_str());
}

/// Reads the header of `model_path` and resolves `requested` (not NONE) against it into `out`.
kggml_status alignment_heads_for(const char * model_path, int32_t requested, AheadsChoice & out) {
    ModelHeader header;
    if (!read_header(model_path, header)) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                    (std::string("'") + model_path + "' is not a whisper ggml model (bad or short header)").c_str());
    }
    return resolve_alignment_heads(requested, header, out);
}

// ---- Model sources (#418) ----------------------------------------------------------------------------------

/// Where kggml_whisper_init_*() reads the model from. Used only during the load.
class ModelInput {
public:
    ModelInput() = default;
    virtual ~ModelInput() = default;
    ModelInput(const ModelInput &) = delete;
    ModelInput & operator=(const ModelInput &) = delete;
    ModelInput(ModelInput &&) = delete;
    ModelInput & operator=(ModelInput &&) = delete;

    /// Names the model in error messages.
    [[nodiscard]] virtual const std::string & name() const = 0;
    /// Tells a missing model from a corrupt one, which whisper.cpp both reports as NULL.
    [[nodiscard]] virtual kggml_status probe() const { return KGGML_STATUS_OK; }
    /// Resolves `requested` alignment heads (not NONE) against the model's header.
    virtual kggml_status alignment_heads(int32_t requested, AheadsChoice & out) = 0;
    /// Loads the model without a state; NULL when whisper.cpp rejects it.
    virtual whisper_context * load(const whisper_context_params & params) = 0;
    /// Why the load failed although whisper.cpp may have accepted the data ("" = nothing to add).
    [[nodiscard]] virtual std::string load_problem() const { return {}; }
};

/// A model file opened by whisper.cpp.
class PathInput final : public ModelInput {
public:
    explicit PathInput(const char * path) : path_(path), name_(std::string("'") + path + "'") {}

    [[nodiscard]] const std::string & name() const override { return name_; }
    [[nodiscard]] kggml_status probe() const override {
        std::FILE * f = ggml_fopen(path_, "rb");
        if (f == nullptr) {
            return fail(KGGML_STATUS_MODEL_LOAD_FAILED, ("cannot open model file " + name_).c_str());
        }
        // Read-only existence probe: a failing fclose() cannot lose data.
        static_cast<void>(std::fclose(f));
        return KGGML_STATUS_OK;
    }
    kggml_status alignment_heads(int32_t requested, AheadsChoice & out) override {
        return alignment_heads_for(path_, requested, out);
    }
    whisper_context * load(const whisper_context_params & params) override {
        return whisper_init_from_file_with_params_no_state(path_, params);
    }

private:
    const char * path_;
    std::string name_;
};

/// A descriptor range or a buffer, read through a whisper_model_loader.
class ReaderInput final : public ModelInput {
public:
    ReaderInput(source::ModelReader & reader, std::string name) : reader_(reader), name_(std::move(name)) {}

    [[nodiscard]] const std::string & name() const override { return name_; }

    kggml_status alignment_heads(int32_t requested, AheadsChoice & out) override {
        RawHeader raw{};
        ModelHeader header;
        if (reader_.read_at(0, raw.data(), sizeof(raw)) != sizeof(raw) || !parse_header(raw, header)) {
            return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                        (name_ + " is not a whisper ggml model (bad or short header)").c_str());
        }
        return resolve_alignment_heads(requested, header, out);
    }

    whisper_context * load(const whisper_context_params & params) override {
        position_ = 0;
        missing_ = 0;
        tensors_ = 0;
        whisper_model_loader loader{};
        loader.context = this;
        loader.read = [](void * self, void * output, size_t n) -> size_t {
            return static_cast<ReaderInput *>(self)->read(output, n);
        };
        loader.eof = [](void * self) -> bool { return static_cast<ReaderInput *>(self)->at_end(); };
        loader.close = [](void * /*self*/) {};
        return whisper_init_with_params_no_state(&loader, params);
    }

    /// whisper.cpp does not check how much a loader read: a model cut inside a tensor would load with the rest of that
    /// tensor missing, and one cut before the first tensor as an "empty model for testing". A complete model is
    /// over-read by exactly one tensor header (three int32).
    [[nodiscard]] std::string load_problem() const override {
        if (reader_.source().error() != 0) {
            return "reading " + name_ + " failed: " + kggml::source::error_text(reader_.source().error());
        }
        constexpr uint64_t kTensorHeader = 3 * sizeof(int32_t);
        if (missing_ != 0 && (missing_ != kTensorHeader || tensors_ == 0)) return name_ + " is truncated";
        return {};
    }

private:
    /// whisper.cpp asks once per tensor, after reading its header, and nowhere else.
    bool at_end() {
        if (missing_ > 0) return true;
        ++tensors_;
        return false;
    }

    /// Never lets whisper.cpp see uninitialised memory: bytes past the end are zero.
    size_t read(void * output, size_t n) {
        const size_t got = reader_.read_at(position_, output, n);
        position_ += got;
        if (got < n) {
            std::memset(static_cast<char *>(output) + got, 0, n - got);
            missing_ += n - got;
        }
        return got;
    }

    source::BufferedReader reader_;
    std::string name_;
    uint64_t position_ = 0;
    uint64_t missing_ = 0; // bytes requested past the end
    uint64_t tensors_ = 0; // tensor headers read
};

// ---- Logging (#302) ----------------------------------------------------------------------------------------

/// Where filtered whisper / ggml messages go: ggml's logger at the first context or VAD init.
std::atomic<ggml_log_callback> g_log_sink{nullptr};
std::atomic<void *> g_log_sink_data{nullptr};
#if defined(KGGML_WHISPER_TEST_HOOKS)
/// kggml_whisper_test_capture_log(): receives the filtered messages instead of the sink while set.
std::atomic<kggml_whisper_test_log_fn> g_test_log{nullptr};
std::atomic<void *> g_test_log_data{nullptr};
#endif
/// Whether the last message on this thread was a dropped VAD line, so its GGML_LOG_LEVEL_CONT lines are dropped too.
thread_local bool t_dropping_vad_line = false;
/// Whether this thread is inside the sink call of filtered_log(), to break a logger cycle.
thread_local bool t_forwarding_log = false;

/// whisper_log_set() callback: drops whisper.cpp's INFO / DEBUG lines of the VAD (several per detection, i.e. per
/// stream drain) and forwards everything else unchanged.
void filtered_log(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_CONT) {
        if (t_dropping_vad_line) return;
    } else {
        t_dropping_vad_line = (level == GGML_LOG_LEVEL_INFO || level == GGML_LOG_LEVEL_DEBUG) && text != nullptr &&
                              std::strncmp(text, "whisper_vad", 11) == 0;
        if (t_dropping_vad_line) return;
    }
#if defined(KGGML_WHISPER_TEST_HOOKS)
    if (const kggml_whisper_test_log_fn capture = g_test_log.load(std::memory_order_acquire); capture != nullptr) {
        capture(static_cast<int32_t>(level), text, g_test_log_data.load(std::memory_order_acquire));
        return;
    }
#endif
    const ggml_log_callback sink = g_log_sink.load(std::memory_order_acquire);
    if (sink == nullptr) return;
    if (t_forwarding_log) {
        // Re-entered from the sink: another module's logger that forwards to ggml's current logger (this filter) was
        // captured as the sink. Write the line once through the runtime instead of looping.
        if (level != GGML_LOG_LEVEL_CONT && text != nullptr) {
            kggml_runtime_log(level >= GGML_LOG_LEVEL_WARN ? KGGML_LOG_WARN : KGGML_LOG_INFO, text);
        }
        return;
    }
    t_forwarding_log = true;
    sink(level, text, g_log_sink_data.load(std::memory_order_acquire));
    t_forwarding_log = false;
}

void install_log_filter() {
    static std::once_flag once;
    std::call_once(once, [] {
        ggml_log_callback callback = nullptr;
        void * user_data = nullptr;
        ggml_log_get(&callback, &user_data);
        if (callback != filtered_log) {
            g_log_sink_data.store(user_data, std::memory_order_release);
            g_log_sink.store(callback, std::memory_order_release);
        }
        whisper_log_set(filtered_log, nullptr);
    });
}

// ---- Silero VAD (#302) --------------------------------------------------------------------------------------

/// Windows per abortable detection block: 960 x 512 samples = 30.72 s.
constexpr int kVadBlockWindows = 960;

kggml_whisper_vad_params default_vad_params() {
    kggml_whisper_vad_params p{};
    p.threshold = 0.5f;
    p.min_speech_ms = 250;
    p.min_silence_ms = 100;
    p.max_speech_s = 0;
    p.speech_pad_ms = 30;
    p.overlap_ms = 100;
    return p;
}

kggml_status check_vad_params(const kggml_whisper_vad_params & p) {
    if (!std::isfinite(p.threshold) || p.threshold <= 0.0f || p.threshold >= 1.0f) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "vad threshold must be in (0, 1)");
    }
    if (p.min_speech_ms < 0 || p.min_silence_ms < 0 || p.max_speech_s < 0 || p.speech_pad_ms < 0 || p.overlap_ms < 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    "vad min_speech_ms, min_silence_ms, max_speech_s, speech_pad_ms and overlap_ms must be >= 0");
    }
    // Upstream converts the ms values to samples in int: keep every product with the sample rate in range.
    constexpr int32_t kMaxMs = INT32_MAX / vad::kSampleRate;
    if (p.min_speech_ms > kMaxMs || p.min_silence_ms > kMaxMs || p.speech_pad_ms > kMaxMs || p.overlap_ms > kMaxMs) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "vad durations must be at most 134217 ms");
    }
    return KGGML_STATUS_OK;
}

bool same_vad_params(const kggml_whisper_vad_params & a, const kggml_whisper_vad_params & b) {
    // Validated params: the threshold is finite, so == compares it exactly.
    return a.threshold == b.threshold && a.min_speech_ms == b.min_speech_ms && a.min_silence_ms == b.min_silence_ms &&
           a.max_speech_s == b.max_speech_s && a.speech_pad_ms == b.speech_pad_ms && a.overlap_ms == b.overlap_ms;
}

whisper_vad_params to_upstream(const kggml_whisper_vad_params & p) {
    whisper_vad_params w = whisper_vad_default_params();
    w.threshold = p.threshold;
    w.min_speech_duration_ms = p.min_speech_ms;
    w.min_silence_duration_ms = p.min_silence_ms;
    w.max_speech_duration_s = p.max_speech_s == 0 ? FLT_MAX : static_cast<float>(p.max_speech_s);
    w.speech_pad_ms = p.speech_pad_ms;
    w.samples_overlap = static_cast<float>(p.overlap_ms) / 1000.0f;
    return w;
}

kggml_status check_vad(const kggml_whisper_vad * vad) {
    if (vad == nullptr || vad->vctx == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "vad is NULL");
    return KGGML_STATUS_OK;
}

kggml_status check_vad_samples(const float * samples, int32_t n_samples) {
    if (n_samples < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_samples must be >= 0");
    if (samples == nullptr && n_samples > 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "samples is NULL");
    return KGGML_STATUS_OK;
}

/// Upstream's segmentation computes the audio length as `n_probs * n_window` in int: a detection over more samples than
/// the largest whole number of windows below INT32_MAX would overflow it (and drop a region open at the end).
kggml_status check_segmentable(const kggml_whisper_vad * vad, size_t n_samples) {
    const int64_t limit = (int64_t{INT32_MAX} / vad->n_window) * vad->n_window;
    if (static_cast<int64_t>(n_samples) > limit) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("speech detection supports at most " + std::to_string(limit) + " samples").c_str());
    }
    return KGGML_STATUS_OK;
}

/// Probabilities a detection over `n` samples produces: one per window, the last one zero-padded.
int32_t vad_prob_count(const kggml_whisper_vad * vad, int32_t n) {
    return static_cast<int32_t>((static_cast<int64_t>(n) + vad->n_window - 1) / vad->n_window);
}

/**
 * One probability per window of `samples` into `out`, continuing the LSTM state (reset first with `reset`), in blocks
 * of kVadBlockWindows windows with `aborted()` checked before each: the probabilities equal one upstream detection call
 * over the whole input, because every block but the last is a whole number of windows. `trip()` is the test hook's
 * simulated cancellation (KGGML_WHISPER_TEST_HOOKS builds).
 */
template <typename Aborted, typename Trip>
kggml_status vad_probabilities(kggml_whisper_vad * vad, const float * samples, int32_t n_samples, bool reset,
                               Aborted aborted, [[maybe_unused]] Trip trip, std::vector<float> & out) {
    out.clear();
    out.reserve(static_cast<size_t>(vad_prob_count(vad, n_samples)));
#if defined(KGGML_WHISPER_TEST_HOOKS)
    vad->blocks.store(0, std::memory_order_relaxed);
#endif
    if (reset) whisper_vad_reset_state(vad->vctx);
    const int64_t block = static_cast<int64_t>(kVadBlockWindows) * vad->n_window;
    for (int64_t offset = 0; offset < n_samples; offset += block) {
        if (aborted()) return fail(KGGML_STATUS_CANCELLED, "speech detection cancelled");
        const auto length = static_cast<int>(std::min<int64_t>(block, n_samples - offset));
        if (!whisper_vad_detect_speech_no_reset(vad->vctx, samples + offset, length)) {
            return fail(KGGML_STATUS_NATIVE_FAILURE, "whisper_vad_detect_speech_no_reset failed");
        }
        const int n = whisper_vad_n_probs(vad->vctx);
        const float * probs = whisper_vad_probs(vad->vctx);
        if (n > 0 && probs != nullptr) out.insert(out.end(), probs, probs + n);
#if defined(KGGML_WHISPER_TEST_HOOKS)
        const int64_t blocks = vad->blocks.fetch_add(1, std::memory_order_relaxed) + 1;
        const int64_t after = vad->abort_after_blocks.load(std::memory_order_relaxed);
        if (after >= 0 && blocks >= after) trip();
#endif
    }
    if (aborted()) return fail(KGGML_STATUS_CANCELLED, "speech detection cancelled");
    return KGGML_STATUS_OK;
}

/// Upstream's segmentation of `probs` with `params`, as centisecond regions.
kggml_status vad_regions(kggml_whisper_vad * vad, std::vector<float> & probs, const kggml_whisper_vad_params & params,
                         std::vector<vad::Region> & out) {
    out.clear();
    const std::unique_ptr<whisper_vad_segments, void (*)(whisper_vad_segments *)> segments(
        kggml_upstream_vad_segments_from_probs(vad->vctx, to_upstream(params), probs), whisper_vad_free_segments);
    if (segments == nullptr) return fail(KGGML_STATUS_NATIVE_FAILURE, "whisper_vad_segments_from_probs failed");
    const int n = whisper_vad_segments_n_segments(segments.get());
    out.reserve(static_cast<size_t>(std::max(n, 0)));
    for (int i = 0; i < n; ++i) {
        // Centiseconds stored as float by upstream: exact below 2^24 cs (46 h).
        out.push_back({static_cast<int64_t>(std::llround(whisper_vad_segments_get_segment_t0(segments.get(), i))),
                       static_cast<int64_t>(std::llround(whisper_vad_segments_get_segment_t1(segments.get(), i)))});
    }
    return KGGML_STATUS_OK;
}

/// Regions in ms, clamped to the `n_samples` of the analysed audio (detection zero-pads its last window).
void to_ms(const std::vector<vad::Region> & regions, size_t n_samples, std::vector<kggml_whisper_speech_region> & out) {
    const int64_t end = audio_duration_ms(n_samples);
    out.clear();
    out.reserve(regions.size());
    for (const auto & r : regions) {
        const int64_t start_ms = std::clamp<int64_t>(r.start * 10, 0, end);
        out.push_back({start_ms, std::clamp<int64_t>(r.end * 10, start_ms, end)});
    }
}

/// The VAD of one transcription (kggml_whisper_transcribe_params.vad / vad_params), validated.
struct VadRequest {
    kggml_whisper_vad * vad = nullptr;
    kggml_whisper_vad_params params{};
};

kggml_status vad_request(const kggml_whisper_transcribe_params * params, VadRequest & out) {
    out = {};
    if (params == nullptr || params->vad == nullptr) return KGGML_STATUS_OK;
    if (const auto s = check_vad(params->vad); s != KGGML_STATUS_OK) return s;
    if (const auto s = check_vad_params(params->vad_params); s != KGGML_STATUS_OK) return s;
    out.vad = params->vad;
    out.params = params->vad_params;
    return KGGML_STATUS_OK;
}

/// Detects the speech of `samples` and splices it into `spliced` with its time map (`mapping`) and regions (ms).
template <typename Aborted, typename Trip>
kggml_status run_vad(const VadRequest & request, const float * samples, size_t n_samples, Aborted aborted, Trip trip,
                     std::vector<float> & spliced, vad::Mapping & mapping,
                     std::vector<kggml_whisper_speech_region> & regions) {
    const auto n = static_cast<int32_t>(n_samples); // check_samples() bounds n_samples by INT_MAX
    request.vad->cache_valid = false; // a kept detect_speech result is for the immediate retry only (#467)
    if (const auto s = check_segmentable(request.vad, n_samples); s != KGGML_STATUS_OK) return s;
    std::vector<float> probs;
    if (const auto s = vad_probabilities(request.vad, samples, n, true, aborted, trip, probs); s != KGGML_STATUS_OK) {
        return s;
    }
    std::vector<vad::Region> cs;
    if (const auto s = vad_regions(request.vad, probs, request.params, cs); s != KGGML_STATUS_OK) return s;
    // An abort during segmentation must not commit a result (e.g. "no speech" success).
    if (aborted()) return fail(KGGML_STATUS_CANCELLED, "speech detection cancelled");
    to_ms(cs, n_samples, regions);
    if (!vad::splice(samples, n, cs, request.params.overlap_ms * (vad::kSampleRate / 1000), spliced, mapping)) {
        regions.clear();
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "the spliced speech would exceed INT32_MAX samples");
    }
    return KGGML_STATUS_OK;
}

/// Clears the VAD results of a context / state when a transcription does not complete (kept with `ok = true`).
struct VadResultGuard {
    std::vector<kggml_whisper_speech_region> & regions;
    vad::Mapping & mapping;
    bool ok = false;
    VadResultGuard(std::vector<kggml_whisper_speech_region> & r, vad::Mapping & m) : regions(r), mapping(m) {
        regions.clear();
        mapping.clear();
    }
    VadResultGuard(const VadResultGuard &) = delete;
    VadResultGuard & operator=(const VadResultGuard &) = delete;
    VadResultGuard(VadResultGuard &&) = delete;
    VadResultGuard & operator=(VadResultGuard &&) = delete;
    ~VadResultGuard() {
        if (!ok) {
            regions.clear();
            mapping.clear();
        }
    }
};

kggml_status copy_region(const std::vector<kggml_whisper_speech_region> & regions, int32_t index,
                         kggml_whisper_speech_region * out) {
    if (out == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out is NULL");
    if (index < 0 || static_cast<size_t>(index) >= regions.size()) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("speech region index " + std::to_string(index) +
                                                    " out of range [0, " + std::to_string(regions.size()) + ")")
                                                       .c_str());
    }
    *out = regions[static_cast<size_t>(index)];
    return KGGML_STATUS_OK;
}

int32_t region_count(const std::vector<kggml_whisper_speech_region> & regions) {
    return static_cast<int32_t>(std::min(regions.size(), static_cast<size_t>(INT32_MAX)));
}

/// Copies the time counters of `state` (#413) into `out`; all zero when `state` is NULL (a lost state).
kggml_status read_timings(const whisper_state * state, kggml_whisper_timings * out) {
    if (out == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out is NULL");
    std::array<int64_t, 4> us{};
    std::array<int32_t, 2> counts{};
    if (state != nullptr) {
        kggml_upstream_state_timings(state, us.data(), counts.data());
    }
    constexpr double kUsPerMs = 1000.0;
    out->mel_ms = static_cast<double>(us[0]) / kUsPerMs;
    out->encode_ms = static_cast<double>(us[1]) / kUsPerMs;
    out->decode_ms = static_cast<double>(us[2]) / kUsPerMs;
    out->sample_ms = static_cast<double>(us[3]) / kUsPerMs;
    out->n_encode = counts[0];
    out->n_decode = counts[1];
    return KGGML_STATUS_OK;
}

/// Resets the counters of the state in `slot` (#413) and, when it goes out of scope, copies them into `target`: the
/// timings of one transcription, unaffected by any later work on the state (a language detection, a warm-up). It holds
/// the slot, not the state: a failed KV cache growth replaces (or loses) the state mid-call (rebuild_state()), and the
/// snapshot then reads the fresh state's zeros (or zeros for a lost one), never the freed state.
class TimingsSnapshot {
public:
    TimingsSnapshot(whisper_state * const & slot, kggml_whisper_timings & target) : slot_(slot), target_(target) {
        if (slot_ != nullptr) kggml_upstream_state_reset_timings(slot_);
    }
    ~TimingsSnapshot() { static_cast<void>(read_timings(slot_, &target_)); } // never fails: target is not NULL
    TimingsSnapshot(const TimingsSnapshot &) = delete;
    TimingsSnapshot & operator=(const TimingsSnapshot &) = delete;
    TimingsSnapshot(TimingsSnapshot &&) = delete;
    TimingsSnapshot & operator=(TimingsSnapshot &&) = delete;

private:
    whisper_state * const & slot_;
    kggml_whisper_timings & target_;
};

/// The checks of kggml_whisper_init_*() that need no model: `params` (NULL = defaults) into `out`.
kggml_status check_context_params(const kggml_whisper_context_params * params, kggml_whisper_context_params & out) {
    out = params != nullptr ? *params : default_context_params();
    if (!valid_backend(out.backend)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("unknown backend kind " + std::to_string(out.backend)).c_str());
    }
    if (out.gpu_device < 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "gpu_device must be >= 0");
    }
    if (!valid_alignment_heads(out.alignment_heads)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("unknown alignment heads " + std::to_string(out.alignment_heads)).c_str());
    }
    return KGGML_STATUS_OK;
}

/// Loads `input` with checked parameters `p`: kggml_whisper_init_from_file() / _fd() / _buffer().
kggml_status init_context(ModelInput & input, const kggml_whisper_context_params & p,
                          kggml_whisper_context ** out_context) {
    auto context = std::make_unique<kggml_whisper_context>();
    const kggml_status rt = kggml_runtime_init();
    if (rt != KGGML_STATUS_OK) {
        return fail(rt, (std::string("kggml_runtime_init failed: ") + kggml_runtime_last_error()).c_str());
    }
    context->holds_runtime_ref = true;
    // Once per process: puts the filter of whisper's per-call VAD lines (#302) in front of ggml's current logger (the
    // runtime's logcat logger on Android, #220). Loading a model writes no logger after that (#578).
    install_log_filter();

    if (p.backend == KGGML_BACKEND_COREML) {
        if (kggml_whisper_has_coreml() == 0) {
            return fail(KGGML_STATUS_BACKEND_UNAVAILABLE,
                        "CoreML backend requested but this kggml_whisper build has no CoreML encoder");
        }
        // The CoreML encoder runs with use_gpu = true (whisper.cpp's decoder on Metal), so it needs a usable Metal
        // device; the runtime offers none on the iOS simulator (#242).
        if (!runtime_backend_available(KGGML_BACKEND_METAL)) {
            return fail(KGGML_STATUS_BACKEND_UNAVAILABLE,
                        "CoreML backend requested but Metal is not available in this kggml runtime / on this device");
        }
    } else if (p.backend != KGGML_BACKEND_CPU && !runtime_backend_available(p.backend)) {
        return fail(
            KGGML_STATUS_BACKEND_UNAVAILABLE,
            (std::string(backend_name(p.backend)) + " backend is not available in this kggml runtime / on this device")
                .c_str());
    }

    if (const auto s = input.probe(); s != KGGML_STATUS_OK) return s;
    AheadsChoice aheads;
    if (p.alignment_heads != KGGML_WHISPER_AHEADS_NONE) {
        // #303: the preset must be known before whisper.cpp loads the model, which only validates it while
        // creating the state (and then fails like a backend would).
        if (const auto s = input.alignment_heads(p.alignment_heads, aheads); s != KGGML_STATUS_OK) {
            return s;
        }
    }

    const auto resolved = resolve_backend(p.backend);
    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = resolved.use_gpu; // must be decided before the context (and any backend) exists
    cparams.flash_attn = p.flash_attn != 0;
    cparams.gpu_device = p.gpu_device;
    if (aheads.preset != WHISPER_AHEADS_NONE) {
        cparams.dtw_token_timestamps = true;
        cparams.dtw_aheads_preset = aheads.preset;
        cparams.dtw_n_top = aheads.dtw_n_top;
        cparams.flash_attn = false; // upstream silently drops DTW with flash attention
    }
    if (resolved.use_gpu) {
        // gpu_device counts the devices of the requested backend; whisper.cpp counts every GPU device.
        const int index = whisper_gpu_index(p.backend, p.gpu_device);
        if (index < 0) {
            return fail(
                KGGML_STATUS_BACKEND_UNAVAILABLE,
                (std::string(backend_name(p.backend)) + " has no GPU device " + std::to_string(p.gpu_device)).c_str());
        }
        cparams.gpu_device = index;
    }

    bool weights_unallocated = false;
    {
        const weight_alloc::Scope alloc_scope;
        context->ctx = input.load(cparams);
        weights_unallocated = alloc_scope.failed();
    }
    if (context->ctx == nullptr && weights_unallocated) {
        // #274: a weight buffer the backend refused (device memory exhausted, a model too large for the GPU).
        // On a GPU context that makes the backend unavailable, so WhisperEngine falls back along
        // ComputeBackend.fallback (Metal / Vulkan -> CPU); on the CPU it is out of memory.
        const std::string message = std::string(backend_name(p.backend)) +
                                    " backend could not allocate the weight buffers of model " + input.name();
        log_warn("kggml_whisper: " + message + "\n");
        return fail(resolved.use_gpu ? KGGML_STATUS_BACKEND_UNAVAILABLE : KGGML_STATUS_OUT_OF_MEMORY, message.c_str());
    }
    if (const std::string problem = input.load_problem(); !problem.empty()) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED, problem.c_str());
    }
    if (context->ctx == nullptr) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                    ("whisper.cpp could not load model " + input.name() + " (invalid or unsupported)").c_str());
    }

    bool coreml_loaded = false;
    {
        coreml::Scope gate(resolved.coreml_allowed);
        context->state = whisper_init_state(context->ctx);
        coreml_loaded = gate.loaded();
    }
    if (context->state == nullptr) {
        if (resolved.use_gpu) {
            // #274: the GPU could not create its backend or allocate the KV cache / compute buffers; let
            // WhisperEngine fall back to the next backend rather than fail the load outright.
            const std::string message = std::string(backend_name(p.backend)) +
                                        " backend could not create the whisper state (compute backend, KV cache "
                                        "or compute buffer allocation)";
            log_warn("kggml_whisper: " + message + "\n");
            return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, message.c_str());
        }
        return fail(KGGML_STATUS_NATIVE_FAILURE, "whisper_init_state failed (compute backend or KV cache allocation)");
    }

    if (should_warm_up(resolved.use_gpu)) {
        // Fail the load (and let the caller fall back along ComputeBackend.fallback) rather than the first
        // transcription when the backend cannot run this model (#219).
        const std::string why = warm_up(context.get());
        if (!why.empty()) {
            const std::string message =
                std::string(backend_name(p.backend)) + " backend failed the load-time warm-up: " + why;
            log_warn("kggml_whisper: " + message + "\n");
            return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, message.c_str());
        }
    }

    context->use_gpu = resolved.use_gpu;
    context->alignment_heads = aheads.resolved;
    context->flash_attn = cparams.flash_attn;
    context->n_languages = model_lang_count(context->ctx);
    if (p.backend == KGGML_BACKEND_COREML) {
        if (coreml_loaded) {
            context->backend = KGGML_BACKEND_COREML;
        } else if (runtime_backend_available(KGGML_BACKEND_METAL)) {
            context->backend = KGGML_BACKEND_METAL; // .mlmodelc missing: whisper.cpp fell back to the GPU encoder
        } else {
            context->backend = KGGML_BACKEND_CPU;
        }
    } else {
        context->backend = p.backend;
    }

    *out_context = context.release();
    return KGGML_STATUS_OK;
}

} // namespace
} // namespace kggml::whisper

using kggml::whisper::fail;
using kggml::whisper::guarded;

extern "C" {

// ---------------------------------------------------------------------------------------------------------
// Versions & capabilities
// ---------------------------------------------------------------------------------------------------------

KGGML_WHISPER_API const char * kggml_whisper_version(void) {
    return KGGML_WHISPER_VERSION_STRING;
}

KGGML_WHISPER_API const char * kggml_whisper_upstream_version(void) {
    return KGGML_WHISPER_UPSTREAM_VERSION;
}

KGGML_WHISPER_API const char * kggml_whisper_upstream_commit(void) {
    return KGGML_WHISPER_UPSTREAM_COMMIT;
}

KGGML_WHISPER_API const char * kggml_whisper_system_info(void) {
    try {
        // Needs no init, but on Android the CPU backend is a module the runtime registers first (issue #159);
        // without it the CPU features are missing. No-op where the CPU backend is linked; idempotent.
        (void) kggml_runtime_load_cpu_backend();
        return whisper_print_system_info();
    } catch (...) {
        return "";
    }
}

KGGML_WHISPER_API int32_t kggml_whisper_has_coreml(void) {
#if defined(KGGML_WHISPER_COREML)
    return 1;
#else
    return 0;
#endif
}

// ---------------------------------------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------------------------------------

KGGML_WHISPER_API kggml_status kggml_whisper_context_default_params(kggml_whisper_context_params * params) {
    return guarded(__func__, [&] {
        if (params == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        }
        *params = kggml::whisper::default_context_params();
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_init_from_file(const char * model_path,
                                                            const kggml_whisper_context_params * params,
                                                            kggml_whisper_context ** out_context) {
    return guarded(__func__, [&] {
        if (out_context == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_context is NULL");
        }
        *out_context = nullptr;
        if (model_path == nullptr || model_path[0] == '\0') {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "model_path is NULL or empty");
        }
        kggml_whisper_context_params p{};
        if (const auto s = kggml::whisper::check_context_params(params, p); s != KGGML_STATUS_OK) return s;
        kggml::whisper::PathInput input(model_path);
        return kggml::whisper::init_context(input, p, out_context);
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_init_from_fd(int32_t fd, int64_t offset, int64_t length,
                                                          const kggml_whisper_context_params * params,
                                                          kggml_whisper_context ** out_context) {
    return guarded(__func__, [&] {
        if (out_context == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_context is NULL");
        *out_context = nullptr;
        kggml_whisper_context_params p{};
        if (const auto s = kggml::whisper::check_context_params(params, p); s != KGGML_STATUS_OK) return s;
        kggml::source::ModelReader reader;
        if (const auto r = kggml::source::ModelReader::open_fd(fd, offset, length, reader); !r.ok()) {
            return fail(r.status, r.message.c_str());
        }
        kggml::whisper::ReaderInput input(reader, "file descriptor " + std::to_string(fd) + " at offset " +
                                                      std::to_string(offset));
        return kggml::whisper::init_context(input, p, out_context);
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_init_from_buffer(const void * data, size_t size,
                                                              const kggml_whisper_context_params * params,
                                                              kggml_whisper_context ** out_context) {
    return guarded(__func__, [&] {
        if (out_context == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_context is NULL");
        *out_context = nullptr;
        kggml_whisper_context_params p{};
        if (const auto s = kggml::whisper::check_context_params(params, p); s != KGGML_STATUS_OK) return s;
        kggml::source::ModelReader reader;
        if (const auto r = kggml::source::ModelReader::open_memory(data, size, reader); !r.ok()) {
            return fail(r.status, r.message.c_str());
        }
        kggml::whisper::ReaderInput input(reader, "in memory (" + std::to_string(size) + " bytes)");
        return kggml::whisper::init_context(input, p, out_context);
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_dup_fd(int32_t fd, int32_t * out_fd) {
    return guarded(__func__, [&] {
        if (out_fd == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_fd is NULL");
        *out_fd = -1;
        kggml::source::UniqueFd copy;
        if (const auto r = kggml::source::duplicate_fd(fd, copy); !r.ok()) return fail(r.status, r.message.c_str());
        *out_fd = copy.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API void kggml_whisper_close_fd(int32_t fd) {
    const kggml::source::UniqueFd owned(fd); // closes it
}

KGGML_WHISPER_API void kggml_whisper_free(kggml_whisper_context * context) {
    try {
        delete context;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
        // whisper_free never throws in practice; never let anything escape.
    }
}

KGGML_WHISPER_API kggml_status kggml_whisper_get_backend(const kggml_whisper_context * context, int32_t * out_backend) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_backend == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_backend is NULL");
        *out_backend = context->backend;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_uses_gpu(const kggml_whisper_context * context, int32_t * out_uses_gpu) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_uses_gpu == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_uses_gpu is NULL");
        *out_uses_gpu = context->use_gpu ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_is_multilingual(const kggml_whisper_context * context, int32_t * out) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out is NULL");
        *out = whisper_is_multilingual(context->ctx) != 0 ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_get_alignment_heads(const kggml_whisper_context * context,
                                                                 int32_t * out_heads) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_heads == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_heads is NULL");
        *out_heads = context->alignment_heads;
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------
// Languages (#301)
// ---------------------------------------------------------------------------------------------------------

KGGML_WHISPER_API int32_t kggml_whisper_lang_table_size(void) {
    return kggml::whisper::lang_table_size();
}

KGGML_WHISPER_API kggml_status kggml_whisper_lang_count(const kggml_whisper_context * context, int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        *out_count = context->n_languages;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_lang_code(int32_t id, const char ** out_code) {
    return guarded(__func__, [&] {
        if (out_code == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_code is NULL");
        *out_code = nullptr;
        if (id < 0 || id >= kggml::whisper::lang_table_size()) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("language id " + std::to_string(id) + " out of range").c_str());
        }
        *out_code = whisper_lang_str(id);
        return *out_code != nullptr ? KGGML_STATUS_OK : fail(KGGML_STATUS_NATIVE_FAILURE, "language id has no code");
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_lang_name(int32_t id, const char ** out_name) {
    return guarded(__func__, [&] {
        if (out_name == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_name is NULL");
        *out_name = nullptr;
        if (id < 0 || id >= kggml::whisper::lang_table_size()) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("language id " + std::to_string(id) + " out of range").c_str());
        }
        *out_name = whisper_lang_str_full(id);
        return *out_name != nullptr ? KGGML_STATUS_OK : fail(KGGML_STATUS_NATIVE_FAILURE, "language id has no name");
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_lang_id(const kggml_whisper_context * context, const char * language,
                                                     int32_t * out_id) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_id == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_id is NULL");
        int32_t id = -1;
        const auto s = kggml::whisper::resolve_language(context, language, id);
        *out_id = id;
        return s;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_detect_language(kggml_whisper_context * context, const float * samples,
                                                             size_t n_samples, int32_t n_threads, float * out_probs,
                                                             int32_t capacity, int32_t * out_count, int32_t * out_top) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_count == nullptr || out_top == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count or out_top is NULL");
        }
        *out_count = 0;
        *out_top = -1;
        context->n_segments = 0; // the built-in state's decoder results are replaced below
        context->last_lang_id = -1;
        context->last_lang_prob = -1.0f;
        context->speech_regions.clear();
        context->vad_mapping.clear();
        if (context->n_languages <= 1) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "cannot detect a language: the model is English-only");
        }
        if (const auto s = kggml::whisper::check_samples(samples, n_samples); s != KGGML_STATUS_OK) return s;
        if (n_samples == 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "no samples to detect a language from");
        if (n_threads < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_threads must be >= 0");
        *out_count = context->n_languages;
        if (capacity < context->n_languages || out_probs == nullptr) {
            return fail(
                KGGML_STATUS_BUFFER_TOO_SMALL,
                ("probability buffer too small, need " + std::to_string(context->n_languages) + " entries").c_str());
        }

        context->abort_polls.store(0, std::memory_order_relaxed);
        if (context->abort.load(std::memory_order_acquire)) {
            return fail(KGGML_STATUS_CANCELLED, "language detection cancelled before it started");
        }
        size_t n_feed = 0;
        const float * feed = kggml::whisper::pad_to_min_length(samples, n_samples, KGGML_WHISPER_MIN_SAMPLES,
                                                               context->pad_scratch, n_feed);
        std::vector<float> probs;
        kggml::whisper::Detection detection{};
        const auto s = kggml::whisper::detect_language(
            context, context->state, feed, n_feed, kggml::whisper::resolve_threads(n_threads),
            kggml::whisper::abort_callback, context,
            [context] { return context->abort.load(std::memory_order_acquire); }, probs, detection);
        if (s != KGGML_STATUS_OK) return s;
        std::copy(probs.begin(), probs.end(), out_probs);
        *out_top = detection.top;
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------
// Abort
// ---------------------------------------------------------------------------------------------------------

KGGML_WHISPER_API void kggml_whisper_request_abort(kggml_whisper_context * context) {
    if (context != nullptr) {
        context->abort.store(true, std::memory_order_release);
    }
}

KGGML_WHISPER_API void kggml_whisper_clear_abort(kggml_whisper_context * context) {
    if (context != nullptr) {
        context->abort.store(false, std::memory_order_release);
    }
}

KGGML_WHISPER_API int32_t kggml_whisper_abort_requested(const kggml_whisper_context * context) {
    return context != nullptr && context->abort.load(std::memory_order_acquire) ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------
// Voice activity detection (#302)
// ---------------------------------------------------------------------------------------------------------

KGGML_WHISPER_API kggml_status kggml_whisper_vad_default_params(kggml_whisper_vad_params * params) {
    return guarded(__func__, [&] {
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        *params = kggml::whisper::default_vad_params();
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_vad_init_from_file(const char * path, int32_t n_threads,
                                                                kggml_whisper_vad ** out_vad) {
    return guarded(__func__, [&] {
        if (out_vad == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_vad is NULL");
        *out_vad = nullptr;
        if (path == nullptr || path[0] == '\0') return fail(KGGML_STATUS_INVALID_ARGUMENT, "path is NULL or empty");
        if (n_threads < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_threads must be >= 0");

        auto vad = std::make_unique<kggml_whisper_vad>();
        const kggml_status rt = kggml_runtime_init();
        if (rt != KGGML_STATUS_OK) {
            return fail(rt, (std::string("kggml_runtime_init failed: ") + kggml_runtime_last_error()).c_str());
        }
        vad->holds_runtime_ref = true;
        kggml::whisper::install_log_filter();
        {
            // ggml_fopen: UTF-8 paths on Windows too, like upstream's loader (which opens a wide path there).
            std::FILE * f = ggml_fopen(path, "rb");
            if (f == nullptr) {
                return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                            (std::string("cannot open VAD model file '") + path + "'").c_str());
            }
            static_cast<void>(std::fclose(f)); // read-only existence probe
        }
        whisper_vad_context_params cparams = whisper_vad_default_context_params();
        cparams.n_threads = kggml::whisper::resolve_threads(n_threads);
        cparams.use_gpu = false; // upstream forces the CPU anyway
        bool weights_unallocated = false;
        try {
            const kggml::whisper::weight_alloc::Scope alloc_scope;
            vad->vctx = whisper_vad_init_from_file_with_params(path, cparams);
            weights_unallocated = alloc_scope.failed();
        } catch (const std::bad_alloc &) {
            throw;
        } catch (const std::exception & e) {
            // The loader throws for some malformed files (e.g. no buffer type for a tensor): a load failure.
            return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                        (std::string("invalid VAD model '") + path + "': " + e.what()).c_str());
        }
        if (vad->vctx == nullptr) {
            if (weights_unallocated) {
                return fail(KGGML_STATUS_OUT_OF_MEMORY,
                            (std::string("could not allocate the weights of VAD model '") + path + "'").c_str());
            }
            return fail(
                KGGML_STATUS_MODEL_LOAD_FAILED,
                (std::string("'") + path + "' is not a valid Silero VAD model (whisper.cpp ggml format)").c_str());
        }
        vad->n_window = kggml_upstream_vad_n_window(vad->vctx);
        if (vad->n_window <= 0) {
            return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                        (std::string("VAD model '") + path + "' has an invalid window size").c_str());
        }
        *out_vad = vad.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API void kggml_whisper_vad_free(kggml_whisper_vad * vad) {
    try {
        delete vad;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
    }
}

KGGML_WHISPER_API kggml_status kggml_whisper_vad_window_samples(const kggml_whisper_vad * vad, int32_t * out) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_vad(vad); s != KGGML_STATUS_OK) return s;
        if (out == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out is NULL");
        *out = vad->n_window;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_vad_reset(kggml_whisper_vad * vad) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_vad(vad); s != KGGML_STATUS_OK) return s;
        whisper_vad_reset_state(vad->vctx);
        vad->cache_valid = false; // a kept detect_speech result is for the immediate retry only
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API void kggml_whisper_vad_request_abort(kggml_whisper_vad * vad) {
    if (vad != nullptr) {
        vad->abort.store(true, std::memory_order_release);
    }
}

KGGML_WHISPER_API void kggml_whisper_vad_clear_abort(kggml_whisper_vad * vad) {
    if (vad != nullptr) {
        vad->abort.store(false, std::memory_order_release);
    }
}

KGGML_WHISPER_API kggml_status kggml_whisper_vad_probabilities(kggml_whisper_vad * vad, const float * samples,
                                                               int32_t n_samples, float * out_probs, int32_t capacity,
                                                               int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_vad(vad); s != KGGML_STATUS_OK) return s;
        if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        *out_count = 0;
        vad->cache_valid = false;
        if (const auto s = kggml::whisper::check_vad_samples(samples, n_samples); s != KGGML_STATUS_OK) return s;
        if (capacity < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "capacity must be >= 0");
        const int32_t needed = kggml::whisper::vad_prob_count(vad, n_samples);
        *out_count = needed;
        if (needed > capacity || (needed > 0 && out_probs == nullptr)) {
            return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                        ("probability buffer too small, need " + std::to_string(needed) + " entries").c_str());
        }
        std::vector<float> probs;
        const auto s = kggml::whisper::vad_probabilities(
            vad, samples, n_samples, false, [vad] { return vad->abort.load(std::memory_order_acquire); },
            [vad] { vad->abort.store(true, std::memory_order_release); }, probs);
        if (s != KGGML_STATUS_OK) {
            *out_count = 0;
            return s;
        }
        if (probs.size() != static_cast<size_t>(needed)) {
            *out_count = 0;
            return fail(KGGML_STATUS_NATIVE_FAILURE, "VAD produced an unexpected number of probabilities");
        }
        std::copy(probs.begin(), probs.end(), out_probs);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_vad_detect_speech(kggml_whisper_vad * vad, const float * samples,
                                                               int32_t n_samples,
                                                               const kggml_whisper_vad_params * params,
                                                               kggml_whisper_speech_region * out_regions,
                                                               int32_t capacity, int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_vad(vad); s != KGGML_STATUS_OK) return s;
        if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        *out_count = 0;
        if (const auto s = kggml::whisper::check_vad_samples(samples, n_samples); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::whisper::check_segmentable(vad, static_cast<size_t>(n_samples));
            s != KGGML_STATUS_OK) {
            return s;
        }
        if (capacity < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "capacity must be >= 0");
        const kggml_whisper_vad_params p = params != nullptr ? *params : kggml::whisper::default_vad_params();
        if (const auto s = kggml::whisper::check_vad_params(p); s != KGGML_STATUS_OK) return s;

        const bool cached = vad->cache_valid && vad->cache_samples == samples && vad->cache_n_samples == n_samples &&
                            kggml::whisper::same_vad_params(vad->cache_params, p);
        vad->cache_valid = false;
        if (!cached) {
            const auto s = kggml::whisper::vad_probabilities(
                vad, samples, n_samples, true, [vad] { return vad->abort.load(std::memory_order_acquire); },
                [vad] { vad->abort.store(true, std::memory_order_release); }, vad->probs);
            if (s != KGGML_STATUS_OK) return s;
            std::vector<kggml::whisper::vad::Region> cs;
            if (const auto r = kggml::whisper::vad_regions(vad, vad->probs, p, cs); r != KGGML_STATUS_OK) return r;
            kggml::whisper::to_ms(cs, static_cast<size_t>(n_samples), vad->cache_regions);
        }
        // Also for a kept result: an abort requested between the size query and its retry cancels the retry (#467).
        if (vad->abort.load(std::memory_order_acquire)) {
            return fail(KGGML_STATUS_CANCELLED, "speech detection cancelled");
        }
        const int32_t n = kggml::whisper::region_count(vad->cache_regions);
        *out_count = n;
        if (n > capacity || (n > 0 && out_regions == nullptr)) {
            vad->cache_valid = true;
            vad->cache_samples = samples;
            vad->cache_n_samples = n_samples;
            vad->cache_params = p;
            return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                        ("region buffer too small, need " + std::to_string(n) + " entries").c_str());
        }
        std::copy(vad->cache_regions.begin(), vad->cache_regions.end(), out_regions);
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------
// Transcription
// ---------------------------------------------------------------------------------------------------------

KGGML_WHISPER_API kggml_status kggml_whisper_transcribe_default_params(kggml_whisper_transcribe_params * params) {
    return guarded(__func__, [&] {
        if (params == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        }
        *params = kggml::whisper::default_transcribe_params();
        return KGGML_STATUS_OK;
    });
}

namespace kggml::whisper {
namespace {

/// kggml_whisper_transcribe() with the optional callbacks of kggml_whisper_transcribe_with_callbacks() (#409).
/// Inside extern "C", so its symbol is the bare name: never transcribe_*, which the whisper-only binary audit
/// reserves for transcribe.cpp (kggml-transcribe, #402).
kggml_status run_transcription(kggml_whisper_context * context, const float * samples, size_t n_samples,
                               const kggml_whisper_transcribe_params * params, ContextCall & call) {
    if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
    context->timings = {}; // before any early return: a rejected or cancelled call reports zeros (#413)
    context->n_segments = 0;
    context->last_lang_id = -1;
    context->last_lang_prob = -1.0f;
    kggml::whisper::VadResultGuard vad_result(context->speech_regions, context->vad_mapping);
    context->vad_scratch.clear();
    if (const auto s = kggml::whisper::check_samples(samples, n_samples); s != KGGML_STATUS_OK) return s;
    context->audio_ms = kggml::whisper::audio_duration_ms(n_samples);
    whisper_full_params wparams{};
    kggml::whisper::LanguageChoice language{};
    if (const auto s = kggml::whisper::make_full_params(context, params, wparams, language); s != KGGML_STATUS_OK) {
        return s;
    }
    kggml::whisper::VadRequest vad{};
    if (const auto s = kggml::whisper::vad_request(params, vad); s != KGGML_STATUS_OK) return s;
    // Before any measured work (a language detection, VAD): a rejected call reports zero timings (#413).
    if (wparams.audio_ctx > whisper_n_audio_ctx(context->ctx)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "audio_ctx is above the model's encoder window");
    }

    context->abort_polls.store(0, std::memory_order_relaxed);
    if (context->abort.load(std::memory_order_acquire)) {
        return fail(KGGML_STATUS_CANCELLED, "transcription cancelled before it started");
    }
    const kggml::whisper::TimingsSnapshot timings(context->state, context->timings);

    wparams.abort_callback = kggml::whisper::context_abort_callback;
    wparams.abort_callback_user_data = &call;
    wparams.encoder_begin_callback = kggml::whisper::context_encoder_begin_callback;
    wparams.encoder_begin_callback_user_data = &call;
    wparams.new_segment_callback = kggml::whisper::context_new_segment_callback;
    wparams.new_segment_callback_user_data = &call;
    wparams.progress_callback = kggml::whisper::context_progress_callback;
    wparams.progress_callback_user_data = &call;

    const float * input = samples;
    size_t n_input = n_samples;
    if (vad.vad != nullptr) {
        // #302: decode only the detected speech; the times are mapped back by the accessors.
        const auto s = kggml::whisper::run_vad(
            vad, samples, n_samples, [&call] { return kggml::whisper::context_abort_callback(&call); },
            [context] { context->abort.store(true, std::memory_order_release); }, context->vad_scratch,
            context->vad_mapping, context->speech_regions);
        if (s != KGGML_STATUS_OK) return s;
        if (context->vad_scratch.empty()) {
            // No speech: no decode, zero segments (upstream's whisper_full does the same).
            context->last_lang_id = language.detect ? -1 : language.id;
            vad_result.ok = true;
            return KGGML_STATUS_OK;
        }
        input = context->vad_scratch.data();
        n_input = context->vad_scratch.size();
    }

    // >= 1000 ms floor: whisper.cpp silently returns no output for < 100 ms and degrades badly below 1 s.
    size_t n_feed = 0;
    const float * feed =
        kggml::whisper::pad_to_min_length(input, n_input, KGGML_WHISPER_MIN_SAMPLES, context->pad_scratch, n_feed);

    float lang_prob = -1.0f;
    if (language.detect) {
        // kggml's abortable detection instead of whisper_full's own (#301); the code is then passed explicitly.
        std::vector<float> probs;
        kggml::whisper::Detection detection{};
        const auto s = kggml::whisper::detect_language(
            context, context->state, feed, n_feed, wparams.n_threads, kggml::whisper::context_abort_callback, &call,
            [&call] { return kggml::whisper::context_abort_callback(&call); }, probs, detection);
        if (s != KGGML_STATUS_OK) return s;
        language.id = detection.top;
        lang_prob = detection.top_prob;
        wparams.language = whisper_lang_str(language.id);
    }

    wparams.audio_ctx = kggml::whisper::fit_audio_ctx(context, context->state, wparams.audio_ctx, n_feed);
    const int rc = kggml::whisper::run_full(context, context->state, wparams, feed, n_feed);
    context->n_segments = 0; // the segment callback exposed the run's segments while it ran
    // Before anything else, even a cancellation: a state left by a failed KV cache growth is never reused.
    if (rc == kggml::whisper::kKvCacheAllocationFailed) {
        kggml::whisper::rebuild_state(context, context->state);
    }

    if (context->abort.load(std::memory_order_acquire)) {
        return fail(KGGML_STATUS_CANCELLED, "transcription cancelled");
    }
    const int32_t callback_status = call.callback_status.load(std::memory_order_acquire);
    if (callback_status != KGGML_STATUS_OK) {
        return fail(
            static_cast<kggml_status>(callback_status),
            ("a transcription callback stopped the transcription with status " + std::to_string(callback_status))
                .c_str());
    }
    if (rc != 0) {
        return fail(kggml::whisper::status_from_full_rc(rc),
                    ("whisper_full_with_state failed with code " + std::to_string(rc)).c_str());
    }
    context->n_segments = whisper_full_n_segments_from_state(context->state);
    context->last_lang_id = language.id;
    context->last_lang_prob = lang_prob;
    vad_result.ok = true;
    return KGGML_STATUS_OK;
}

} // namespace
} // namespace kggml::whisper

KGGML_WHISPER_API kggml_status kggml_whisper_transcribe(kggml_whisper_context * context, const float * samples,
                                                        size_t n_samples,
                                                        const kggml_whisper_transcribe_params * params) {
    return guarded(__func__, [&] {
        kggml::whisper::ContextCall call{context, nullptr, nullptr, nullptr};
        return kggml::whisper::run_transcription(context, samples, n_samples, params, call);
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_transcribe_with_callbacks(kggml_whisper_context * context,
                                                                       const float * samples, size_t n_samples,
                                                                       const kggml_whisper_transcribe_params * params,
                                                                       kggml_whisper_segment_callback on_segments,
                                                                       kggml_whisper_progress_callback on_progress,
                                                                       void * user_data) {
    return guarded(__func__, [&] {
        kggml::whisper::ContextCall call{context, on_segments, on_progress, user_data};
        return kggml::whisper::run_transcription(context, samples, n_samples, params, call);
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_speech_region_count(const kggml_whisper_context * context, int32_t * out) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out is NULL");
        *out = kggml::whisper::region_count(context->speech_regions);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_get_speech_region(const kggml_whisper_context * context, int32_t index,
                                                               kggml_whisper_speech_region * out) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        return kggml::whisper::copy_region(context->speech_regions, index, out);
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_segment_count(const kggml_whisper_context * context, int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        *out_count = context->n_segments;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_get_segment(const kggml_whisper_context * context, int32_t index,
                                                         kggml_whisper_segment * out_segment) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_segment == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_segment is NULL");
        if (const auto s = kggml::whisper::check_segment_index(index, context->n_segments); s != KGGML_STATUS_OK) {
            return s;
        }
        kggml::whisper::read_segment(context->state, index, context->audio_ms, context->vad_mapping, out_segment);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_get_segment_token_data(const kggml_whisper_context * context,
                                                                    int32_t index, kggml_whisper_token * out,
                                                                    int32_t capacity, int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        *out_count = 0;
        if (const auto s = kggml::whisper::check_segment_index(index, context->n_segments); s != KGGML_STATUS_OK) {
            return s;
        }
        return kggml::whisper::copy_token_data(context->ctx, context->state, index, context->audio_ms,
                                               context->vad_mapping, out, capacity, out_count);
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_result_language(const kggml_whisper_context * context, int32_t * out_id,
                                                             float * out_probability) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_id == nullptr || out_probability == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_id or out_probability is NULL");
        }
        *out_id = context->last_lang_id;
        *out_probability = context->last_lang_prob;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_get_timings(const kggml_whisper_context * context,
                                                         kggml_whisper_timings * out) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out is NULL");
        *out = context->timings;
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------
// Streaming states
// ---------------------------------------------------------------------------------------------------------

KGGML_WHISPER_API kggml_status kggml_whisper_state_create(kggml_whisper_context * context,
                                                          kggml_whisper_state ** out_state) {
    return guarded(__func__, [&] {
        if (out_state == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_state is NULL");
        *out_state = nullptr;
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;

        auto state = std::make_unique<kggml_whisper_state>();
        state->owner = context;
        state->ctx = context->ctx;
        state->eot = whisper_token_eot(context->ctx);
        state->n_vocab = whisper_n_vocab(context->ctx);
        {
            // Same encoder choice as the context: CoreML only when the context actually loaded it.
            kggml::whisper::coreml::Scope gate(context->backend == KGGML_BACKEND_COREML);
            state->state = whisper_init_state(context->ctx);
        }
        if (state->state == nullptr) {
            return fail(KGGML_STATUS_OUT_OF_MEMORY,
                        "whisper_init_state failed (compute backend or KV cache allocation)");
        }
        *out_state = state.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API void kggml_whisper_state_free(kggml_whisper_state * state) {
    try {
        delete state;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
        // whisper_free_state never throws in practice; never let anything escape.
    }
}

KGGML_WHISPER_API kggml_status kggml_whisper_max_prompt_tokens(const kggml_whisper_context * context,
                                                               int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        // whisper_full_with_state: max_prompt_ctx = n_text_ctx / 2, one slot of which is the <|prev|> marker.
        *out_count = std::max(0, whisper_n_text_ctx(context->ctx) / 2 - 1);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_n_audio_ctx(const kggml_whisper_context * context, int32_t * out_frames) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_frames == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_frames is NULL");
        *out_frames = whisper_n_audio_ctx(context->ctx);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_transcribe_with_state(
    kggml_whisper_context * context, kggml_whisper_state * state, const float * samples, size_t n_samples,
    const kggml_whisper_transcribe_params * params, const int32_t * prompt_tokens, int32_t n_prompt_tokens,
    kggml_whisper_new_segment_callback callback, void * user_data) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::whisper::check_state(state); s != KGGML_STATUS_OK) return s;
        if (state->owner != context) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "state was created on a different context");
        }
        state->timings = {}; // before any early return: a rejected or cancelled call reports zeros (#413)
        state->n_segments = 0;
        state->last_lang_id = -1;
        state->last_lang_prob = -1.0f;
        kggml::whisper::VadResultGuard vad_result(state->speech_regions, state->vad_mapping);
        state->vad_scratch.clear();
        if (const auto s = kggml::whisper::check_samples(samples, n_samples); s != KGGML_STATUS_OK) return s;
        state->audio_ms = kggml::whisper::audio_duration_ms(n_samples);
        if (n_prompt_tokens < 0 || (n_prompt_tokens > 0 && prompt_tokens == nullptr)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "prompt_tokens is NULL or n_prompt_tokens < 0");
        }
        for (int32_t i = 0; i < n_prompt_tokens; ++i) {
            if (prompt_tokens[i] < 0 || prompt_tokens[i] >= state->n_vocab) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT,
                            ("prompt token " + std::to_string(prompt_tokens[i]) + " at " + std::to_string(i) +
                             " is not a vocabulary id [0, " + std::to_string(state->n_vocab) + ")")
                                .c_str());
            }
        }
        whisper_full_params wparams{};
        kggml::whisper::LanguageChoice language{};
        if (const auto s = kggml::whisper::make_full_params(context, params, wparams, language); s != KGGML_STATUS_OK) {
            return s;
        }
        kggml::whisper::VadRequest vad{};
        if (const auto s = kggml::whisper::vad_request(params, vad); s != KGGML_STATUS_OK) return s;
        // Before any measured work (a language detection, VAD): a rejected call reports zero timings (#413).
        if (wparams.audio_ctx > whisper_n_audio_ctx(context->ctx)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "audio_ctx is above the model's encoder window");
        }

#if defined(KGGML_WHISPER_TEST_HOOKS)
        state->last_prompt.assign(prompt_tokens, prompt_tokens + n_prompt_tokens);
#endif
        context->abort_polls.store(0, std::memory_order_relaxed);
        if (context->abort.load(std::memory_order_acquire)) {
            return fail(KGGML_STATUS_CANCELLED, "transcription cancelled before it started");
        }
        const kggml::whisper::TimingsSnapshot timings(state->state, state->timings);

        kggml::whisper::StreamCall call{context, state, callback, user_data};
        wparams.prompt_tokens = n_prompt_tokens > 0 ? prompt_tokens : nullptr;
        wparams.prompt_n_tokens = n_prompt_tokens;
        wparams.abort_callback = kggml::whisper::stream_abort_callback;
        wparams.abort_callback_user_data = &call;
        wparams.encoder_begin_callback = kggml::whisper::stream_encoder_begin_callback;
        wparams.encoder_begin_callback_user_data = &call;
        wparams.new_segment_callback = kggml::whisper::stream_new_segment_callback;
        wparams.new_segment_callback_user_data = &call;

        const float * input = samples;
        size_t n_input = n_samples;
        if (vad.vad != nullptr) {
            const auto s = kggml::whisper::run_vad(
                vad, samples, n_samples, [&call] { return kggml::whisper::stream_abort_callback(&call); },
                [context] { context->abort.store(true, std::memory_order_release); }, state->vad_scratch,
                state->vad_mapping, state->speech_regions);
            if (s != KGGML_STATUS_OK) return s;
            if (state->vad_scratch.empty()) {
                state->last_lang_id = language.detect ? -1 : language.id;
                vad_result.ok = true;
                return KGGML_STATUS_OK;
            }
            input = state->vad_scratch.data();
            n_input = state->vad_scratch.size();
        }

        size_t n_feed = 0;
        const float * feed =
            kggml::whisper::pad_to_min_length(input, n_input, KGGML_WHISPER_MIN_SAMPLES, state->pad_scratch, n_feed);

        float lang_prob = -1.0f;
        if (language.detect) {
            std::vector<float> probs;
            kggml::whisper::Detection detection{};
            const auto s = kggml::whisper::detect_language(
                context, state->state, feed, n_feed, wparams.n_threads, kggml::whisper::stream_abort_callback, &call,
                [&call] { return kggml::whisper::stream_abort_callback(&call); }, probs, detection);
            if (s != KGGML_STATUS_OK) return s;
            language.id = detection.top;
            lang_prob = detection.top_prob;
            wparams.language = whisper_lang_str(language.id);
        }

        wparams.audio_ctx = kggml::whisper::fit_audio_ctx(context, state->state, wparams.audio_ctx, n_feed);
        const int rc = kggml::whisper::run_full(context, state->state, wparams, feed, n_feed);
        state->n_segments = 0;
        if (rc == kggml::whisper::kKvCacheAllocationFailed) {
            kggml::whisper::rebuild_state(context, state->state);
        }

        if (context->abort.load(std::memory_order_acquire)) {
            return fail(KGGML_STATUS_CANCELLED, "transcription cancelled");
        }
        const int32_t callback_status = call.callback_status.load(std::memory_order_acquire);
        if (callback_status != KGGML_STATUS_OK) {
            return fail(
                static_cast<kggml_status>(callback_status),
                ("new_segment_callback stopped the transcription with status " + std::to_string(callback_status))
                    .c_str());
        }
        if (rc != 0) {
            return fail(kggml::whisper::status_from_full_rc(rc),
                        ("whisper_full_with_state failed with code " + std::to_string(rc)).c_str());
        }
        state->n_segments = whisper_full_n_segments_from_state(state->state);
        state->last_lang_id = language.id;
        state->last_lang_prob = lang_prob;
        vad_result.ok = true;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_state_result_language(const kggml_whisper_state * state, int32_t * out_id,
                                                                   float * out_probability) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_state(state); s != KGGML_STATUS_OK) return s;
        if (out_id == nullptr || out_probability == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_id or out_probability is NULL");
        }
        *out_id = state->last_lang_id;
        *out_probability = state->last_lang_prob;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_state_get_timings(const kggml_whisper_state * state,
                                                               kggml_whisper_timings * out) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_state(state); s != KGGML_STATUS_OK) return s;
        if (out == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out is NULL");
        *out = state->timings;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_state_speech_region_count(const kggml_whisper_state * state,
                                                                       int32_t * out) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_state(state); s != KGGML_STATUS_OK) return s;
        if (out == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out is NULL");
        *out = kggml::whisper::region_count(state->speech_regions);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_state_get_speech_region(const kggml_whisper_state * state, int32_t index,
                                                                     kggml_whisper_speech_region * out) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_state(state); s != KGGML_STATUS_OK) return s;
        return kggml::whisper::copy_region(state->speech_regions, index, out);
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_state_segment_count(const kggml_whisper_state * state,
                                                                 int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_state(state); s != KGGML_STATUS_OK) return s;
        if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        *out_count = state->n_segments;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_state_get_segment(const kggml_whisper_state * state, int32_t index,
                                                               kggml_whisper_segment * out_segment) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_state(state); s != KGGML_STATUS_OK) return s;
        if (out_segment == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_segment is NULL");
        if (const auto s = kggml::whisper::check_segment_index(index, state->n_segments); s != KGGML_STATUS_OK) {
            return s;
        }
        kggml::whisper::read_segment(state->state, index, state->audio_ms, state->vad_mapping, out_segment);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_state_get_segment_tokens(const kggml_whisper_state * state, int32_t index,
                                                                      int32_t * out_tokens, int32_t capacity,
                                                                      int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_state(state); s != KGGML_STATUS_OK) return s;
        if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        *out_count = 0;
        if (const auto s = kggml::whisper::check_segment_index(index, state->n_segments); s != KGGML_STATUS_OK) {
            return s;
        }
        const int n = whisper_full_n_tokens_from_state(state->state, index);
        std::vector<int32_t> text_tokens;
        text_tokens.reserve(static_cast<size_t>(n > 0 ? n : 0));
        for (int j = 0; j < n; ++j) {
            const whisper_token id = whisper_full_get_token_id_from_state(state->state, index, j);
            if (id >= 0 && id < state->eot) {
                text_tokens.push_back(id); // drop <|endoftext|>, task/language markers and timestamps
            }
        }
        return kggml::whisper::copy_tokens(text_tokens, out_tokens, capacity, out_count);
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_state_get_segment_token_data(const kggml_whisper_state * state,
                                                                          int32_t index, kggml_whisper_token * out,
                                                                          int32_t capacity, int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_state(state); s != KGGML_STATUS_OK) return s;
        if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        *out_count = 0;
        if (const auto s = kggml::whisper::check_segment_index(index, state->n_segments); s != KGGML_STATUS_OK) {
            return s;
        }
        return kggml::whisper::copy_token_data(state->ctx, state->state, index, state->audio_ms, state->vad_mapping,
                                               out, capacity, out_count);
    });
}

// ---------------------------------------------------------------------------------------------------------
// Test hooks (KGGML_WHISPER_TEST_HOOKS builds only)
// ---------------------------------------------------------------------------------------------------------

#if defined(KGGML_WHISPER_TEST_HOOKS)
KGGML_WHISPER_API kggml_status kggml_whisper_test_poll_callbacks(kggml_whisper_context * context, int32_t * out_abort,
                                                                 int32_t * out_encoder_continue) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_abort == nullptr || out_encoder_continue == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "output pointer is NULL");
        }
        *out_abort = kggml::whisper::abort_callback(context) ? 1 : 0;
        // What the encoder-begin callbacks return: continue unless an abort is requested.
        *out_encoder_continue = kggml::whisper::abort_callback(context) ? 0 : 1;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_abort_after_polls(kggml_whisper_context * context, int32_t n) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        context->abort_after_polls.store(n, std::memory_order_relaxed);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_abort_poll_count(const kggml_whisper_context * context,
                                                                   int64_t * out_polls) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_polls == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_polls is NULL");
        *out_polls = context->abort_polls.load(std::memory_order_relaxed);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_resolve_use_gpu(const kggml_whisper_context_params * params,
                                                                  int32_t * out_use_gpu, int32_t * out_coreml_allowed) {
    return guarded(__func__, [&] {
        if (params == nullptr || out_use_gpu == nullptr || out_coreml_allowed == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "NULL argument");
        }
        if (!kggml::whisper::valid_backend(params->backend)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "unknown backend kind");
        }
        const auto r = kggml::whisper::resolve_backend(params->backend);
        *out_use_gpu = r.use_gpu ? 1 : 0;
        *out_coreml_allowed = r.coreml_allowed ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API void kggml_whisper_test_fail_weight_allocs(int32_t n) {
    kggml::whisper::weight_alloc::fail_next(n);
}

KGGML_WHISPER_API void kggml_whisper_test_warmup_mode(int32_t mode) {
    kggml::whisper::g_warmup_mode.store(mode, std::memory_order_relaxed);
}

KGGML_WHISPER_API int64_t kggml_whisper_test_live_state_count(void) {
    return g_live_states.load(std::memory_order_relaxed);
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_state_last_prompt(const kggml_whisper_state * state,
                                                                    int32_t * out_tokens, int32_t capacity,
                                                                    int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_state(state); s != KGGML_STATUS_OK) return s;
        return kggml::whisper::copy_tokens(state->last_prompt, out_tokens, capacity, out_count);
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_effective_full_params(const kggml_whisper_context * context,
                                                                        const kggml_whisper_transcribe_params * params,
                                                                        kggml_whisper_test_full_params * out) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out is NULL");
        whisper_full_params w{};
        kggml::whisper::LanguageChoice language{};
        if (const auto s = kggml::whisper::make_full_params(context, params, w, language); s != KGGML_STATUS_OK) {
            return s;
        }
        out->strategy = static_cast<int32_t>(w.strategy);
        out->greedy_best_of = w.greedy.best_of;
        out->beam_size = w.beam_search.beam_size;
        out->beam_patience = w.beam_search.patience;
        out->length_penalty = w.length_penalty;
        out->temperature = w.temperature;
        out->temperature_inc = w.temperature_inc;
        out->no_speech_thold = w.no_speech_thold;
        out->entropy_thold = w.entropy_thold;
        out->logprob_thold = w.logprob_thold;
        out->suppress_blank = w.suppress_blank ? 1 : 0;
        out->suppress_nst = w.suppress_nst ? 1 : 0;
        out->token_timestamps = w.token_timestamps ? 1 : 0;
        out->thold_pt = w.thold_pt;
        out->thold_ptsum = w.thold_ptsum;
        out->max_len = w.max_len;
        out->split_on_word = w.split_on_word ? 1 : 0;
        // Decoders whisper_full_with_state() runs at the first temperature (src/whisper.cpp: greedy at t == 0 uses
        // one, beam search beam_size; any t > 0 best_of), and the KV-cache decoder slots it allocates in total.
        const bool beam = w.strategy == WHISPER_SAMPLING_BEAM_SEARCH;
        out->n_decoders_first = w.temperature > 0.0f ? w.greedy.best_of : (beam ? w.beam_search.beam_size : 1);
        out->n_decoders_max =
            std::max(1, beam ? std::max(w.greedy.best_of, w.beam_search.beam_size) : w.greedy.best_of);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_force_full_rc(kggml_whisper_context * context, int32_t rc) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        context->forced_full_rc = rc;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_resolve_alignment_heads(const char * model_path,
                                                                          int32_t alignment_heads, int32_t * out_preset,
                                                                          int32_t * out_n_top, int32_t * out_resolved) {
    return guarded(__func__, [&] {
        if (model_path == nullptr || out_preset == nullptr || out_n_top == nullptr || out_resolved == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "NULL argument");
        }
        if (!kggml::whisper::valid_alignment_heads(alignment_heads) || alignment_heads == KGGML_WHISPER_AHEADS_NONE) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "alignment_heads must be a preset or AUTO");
        }
        kggml::whisper::AheadsChoice aheads;
        if (const auto s = kggml::whisper::alignment_heads_for(model_path, alignment_heads, aheads);
            s != KGGML_STATUS_OK) {
            return s;
        }
        *out_preset = static_cast<int32_t>(aheads.preset);
        *out_n_top = aheads.dtw_n_top;
        *out_resolved = aheads.resolved;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_flash_attn(const kggml_whisper_context * context,
                                                             int32_t * out_flash_attn) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_flash_attn == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_flash_attn is NULL");
        *out_flash_attn = context->flash_attn ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API void kggml_whisper_test_fail_kv_allocs(int32_t n) {
    kggml::whisper::weight_alloc::fail_next_kv(n);
}

KGGML_WHISPER_API void kggml_whisper_test_on_forced_kv_failure(void (*callback)(void *), void * user_data) {
    kggml::whisper::weight_alloc::on_forced_kv_failure(callback, user_data);
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_status_from_full_rc(int32_t rc) {
    return kggml::whisper::status_from_full_rc(rc);
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_audio_ctx(const kggml_whisper_context * context,
                                                            const kggml_whisper_state * state,
                                                            int32_t * out_audio_ctx) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_audio_ctx == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_audio_ctx is NULL");
        if (state != nullptr && (state->owner != context || state->state == nullptr)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "state is not a live state of this context");
        }
        *out_audio_ctx = kggml_upstream_state_audio_ctx(state != nullptr ? state->state : context->state);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API int64_t kggml_whisper_test_full_call_count(void) {
    return g_full_calls.load(std::memory_order_relaxed);
}

KGGML_WHISPER_API int64_t kggml_whisper_test_live_vad_count(void) {
    return g_live_vads.load(std::memory_order_relaxed);
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_vad_abort_after_blocks(kggml_whisper_vad * vad, int32_t n) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_vad(vad); s != KGGML_STATUS_OK) return s;
        vad->abort_after_blocks.store(n, std::memory_order_relaxed);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_vad_block_count(const kggml_whisper_vad * vad, int64_t * out) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_vad(vad); s != KGGML_STATUS_OK) return s;
        if (out == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out is NULL");
        *out = vad->blocks.load(std::memory_order_relaxed);
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_test_spliced_samples(const kggml_whisper_context * context,
                                                                  const kggml_whisper_state * state, int64_t * out) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::whisper::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out is NULL");
        *out = static_cast<int64_t>(state != nullptr ? state->vad_scratch.size() : context->vad_scratch.size());
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API void kggml_whisper_test_capture_log(kggml_whisper_test_log_fn callback, void * user_data) {
    kggml::whisper::install_log_filter();
    kggml::whisper::g_test_log_data.store(user_data, std::memory_order_release);
    kggml::whisper::g_test_log.store(callback, std::memory_order_release);
}

KGGML_WHISPER_API int32_t kggml_whisper_test_fit_audio_ctx(int32_t requested, int32_t model_ctx, size_t n_samples,
                                                           int32_t coreml) {
    return kggml::whisper::fit_audio_ctx(requested, model_ctx, n_samples, coreml != 0);
}
#endif

} // extern "C"
