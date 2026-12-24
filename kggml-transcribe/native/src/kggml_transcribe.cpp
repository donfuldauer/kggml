// kggml_transcribe.cpp - the Kggml C ABI over transcribe.cpp (kggml_transcribe.h, #402).
//
// One kggml_transcribe_context = one transcribe.cpp model + one session on it. Every entry point runs behind the FFI
// firewall (guard.hpp); transcribe.cpp's statuses map to kggml_status in map_status(). transcribe.cpp's log goes to
// :kggml-runtime's log (warnings and errors only), and its first error line of a failing call is appended to the last
// error message.
#include "addon.hpp"
#include "guard.hpp"
#include "kggml_transcribe.h"
#include "stream_align.hpp"

#include "gguf.h"
#include "transcribe.h"
#include "transcribe/moonshine_streaming.h"
#include "transcribe/parakeet.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
#    include "kggml_transcribe_testing.h"
#endif

namespace {

using kggml::transcribe::fail;
using kggml::transcribe::fail_with_upstream_log;
using kggml::transcribe::guarded;

std::atomic<int64_t> g_live_contexts{0};

/// What a transcribe.cpp status means depends on the call: while loading, every input problem is a bad model file.
enum class Phase { Load, Run };

} // namespace

struct kggml_transcribe_context {
    struct Segment {
        std::string text;
        int64_t start_ms = 0;
        int64_t end_ms = 0;
    };

    transcribe_model * model = nullptr;
    transcribe_session * session = nullptr;
    bool holds_runtime_ref = false;
    std::atomic<bool> abort_requested{false};
#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
    /// >= 0: the abort callback requests an abort itself once it has been polled this many more times.
    std::atomic<int64_t> test_abort_after_polls{-1};
    std::atomic<int64_t> test_abort_polls{0};
#endif

    // Model information, copied at load.
    std::string family;
    std::string variant;
    std::string backend_name;
    std::vector<std::string> languages;
    bool detects_language = false;
    bool streams = false;
    /// The stream chunk sizes (ms) the model offers, its default first; empty without a choice (#403).
    std::vector<int32_t> chunk_ms;
    /// Encoder frame of the chunk choices in ms (FastConformer: 80).
    int32_t chunk_frame_ms = 0;

    // The last run's result.
    std::string text;
    std::string language;
    std::vector<Segment> segments;
    bool truncated = false;

    // Streaming.
    bool stream_active = false;
    std::string committed;    // Kggml's own append-only committed text (advance_commit(), #501)
    int committed_tokens = 0; // the family's committed token count advance_commit() last used
    mutable std::string tentative;

    kggml_transcribe_context() noexcept { g_live_contexts.fetch_add(1, std::memory_order_relaxed); }
    kggml_transcribe_context(const kggml_transcribe_context &) = delete;
    kggml_transcribe_context & operator=(const kggml_transcribe_context &) = delete;
    kggml_transcribe_context(kggml_transcribe_context &&) = delete;
    kggml_transcribe_context & operator=(kggml_transcribe_context &&) = delete;

    ~kggml_transcribe_context() {
        transcribe_session_free(session); // NULL-safe; before the model, which the session borrows
        transcribe_model_free(model);
        if (holds_runtime_ref) {
            static_cast<void>(kggml_runtime_shutdown()); // nothing to report from a destructor; the ref is released
        }
        g_live_contexts.fetch_sub(1, std::memory_order_relaxed);
    }

    void clear_result() {
        text.clear();
        language.clear();
        segments.clear();
        truncated = false;
    }
};

namespace {

/// True when `status` is one of `candidates`.
bool status_in(transcribe_status status, std::initializer_list<transcribe_status> candidates) noexcept {
    for (const transcribe_status candidate : candidates) {
        if (status == candidate) return true;
    }
    return false;
}

/// Maps a transcribe.cpp status onto kggml_status. Load-phase failures are all MODEL_LOAD_FAILED except running out of
/// memory or a missing backend; run-phase argument errors are INVALID_ARGUMENT, anything unexpected NATIVE_FAILURE.
kggml_status map_status(transcribe_status status, Phase phase) noexcept {
    if (status == TRANSCRIBE_OK) return KGGML_STATUS_OK;
    if (status == TRANSCRIBE_ERR_OOM) return KGGML_STATUS_OUT_OF_MEMORY;
    if (status == TRANSCRIBE_ERR_BACKEND) return KGGML_STATUS_BACKEND_UNAVAILABLE;
    if (status == TRANSCRIBE_ERR_ABORTED) return KGGML_STATUS_CANCELLED;
    if (phase == Phase::Load) return KGGML_STATUS_MODEL_LOAD_FAILED;
    if (status_in(status, {TRANSCRIBE_ERR_FILE_NOT_FOUND, TRANSCRIBE_ERR_GGUF, TRANSCRIBE_ERR_UNSUPPORTED_ARCH,
                           TRANSCRIBE_ERR_UNSUPPORTED_VARIANT, TRANSCRIBE_ERR_UNSUPPORTED_ROLE})) {
        return KGGML_STATUS_MODEL_LOAD_FAILED;
    }
    if (status_in(status,
                  {TRANSCRIBE_ERR_INVALID_ARG, TRANSCRIBE_ERR_NOT_IMPLEMENTED, TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE,
                   TRANSCRIBE_ERR_UNSUPPORTED_TASK, TRANSCRIBE_ERR_UNSUPPORTED_TIMESTAMPS,
                   TRANSCRIBE_ERR_BAD_STRUCT_SIZE, TRANSCRIBE_ERR_INPUT_TOO_LONG, TRANSCRIBE_ERR_INPUT_TOO_SHORT})) {
        return KGGML_STATUS_INVALID_ARGUMENT;
    }
    return KGGML_STATUS_NATIVE_FAILURE;
}

/// Records "<what> failed: transcribe.cpp status <n> (<description>)" plus upstream's first error line.
kggml_status fail_upstream(transcribe_status status, Phase phase, const char * what) {
    std::string message = std::string(what) + " failed: transcribe.cpp status " +
                          std::to_string(static_cast<int>(status)) + " (" +
                          transcribe_status_string(static_cast<int>(status)) + ")";
    if (status == TRANSCRIBE_ERR_UNSUPPORTED_ARCH) {
        message += std::string("; the model families available: ") + kggml::transcribe::families_csv() +
                   " (legacy ggml .bin files are not supported)";
    }
    return fail_with_upstream_log(map_status(status, phase), message.c_str());
}

/// A GGUF file's metadata (no tensor data), or nothing when it cannot be read.
class GgufMetadata {
public:
    explicit GgufMetadata(const char * path) {
        gguf_init_params params{};
        params.no_alloc = true;
        params.ctx = nullptr;
        gguf_ = gguf_init_from_file(path, params);
    }
    GgufMetadata(const GgufMetadata &) = delete;
    GgufMetadata & operator=(const GgufMetadata &) = delete;
    GgufMetadata(GgufMetadata &&) = delete;
    GgufMetadata & operator=(GgufMetadata &&) = delete;
    ~GgufMetadata() {
        if (gguf_ != nullptr) gguf_free(gguf_);
    }

    /// A string value, "" when absent or of another type.
    std::string string(const char * key) const {
        const int64_t id = find(key, GGUF_TYPE_STRING);
        return id < 0 ? std::string() : std::string(gguf_get_val_str(gguf_, id));
    }

    /// An integer value (any 32-bit integer type), `fallback` when absent or of another type.
    int64_t integer(const char * key, int64_t fallback) const {
        if (const int64_t id = find(key, GGUF_TYPE_UINT32); id >= 0) return gguf_get_val_u32(gguf_, id);
        if (const int64_t id = find(key, GGUF_TYPE_INT32); id >= 0) return gguf_get_val_i32(gguf_, id);
        return fallback;
    }

    /// An int32 array, empty when absent or of another type.
    std::vector<int32_t> int32_array(const char * key) const {
        const int64_t id = find(key, GGUF_TYPE_ARRAY);
        if (id < 0 || gguf_get_arr_type(gguf_, id) != GGUF_TYPE_INT32) return {};
        const auto * data = static_cast<const int32_t *>(gguf_get_arr_data(gguf_, id));
        const size_t n = gguf_get_arr_n(gguf_, id);
        return data != nullptr ? std::vector<int32_t>(data, data + n) : std::vector<int32_t>();
    }

private:
    int64_t find(const char * key, gguf_type type) const {
        if (gguf_ == nullptr) return -1;
        const int64_t id = gguf_find_key(gguf_, key);
        return id >= 0 && gguf_get_kv_type(gguf_, id) == type ? id : -1;
    }

    gguf_context * gguf_ = nullptr;
};

/// The stream chunk sizes a FastConformer (parakeet family) model offers (#403), its default first. Cache-aware
/// streaming models (Nemotron ASR streaming) train a menu of (left, right) attention contexts: a chunk is right + 1
/// encoder frames. Chunked-attention models (parakeet-unified) list their chunk menu in frames, in any
/// order.
void read_chunk_choices(const char * path, kggml_transcribe_context & ctx) {
    const GgufMetadata gguf(path);
    const int64_t subsampling = gguf.integer("stt.parakeet.encoder.subsampling_factor", 0);
    const int64_t hop = gguf.integer("stt.frontend.hop_length", 0);
    const int64_t rate = gguf.integer("stt.frontend.sample_rate", KGGML_TRANSCRIBE_SAMPLE_RATE);
    if (subsampling <= 0 || hop <= 0 || rate <= 0 || (subsampling * hop * 1000) % rate != 0) return;
    const auto frame_ms = static_cast<int32_t>(subsampling * hop * 1000 / rate);
    std::vector<int32_t> frames;
    if (transcribe_model_accepts_ext_kind(ctx.model, TRANSCRIBE_EXT_SLOT_STREAM, TRANSCRIBE_EXT_KIND_PARAKEET_STREAM)) {
        const std::vector<int32_t> pairs = gguf.int32_array("stt.parakeet.encoder.att_context_size_choices");
        for (size_t i = 1; i < pairs.size(); i += 2) {
            frames.push_back(pairs[i] + 1);
        }
        if (frames.empty()) {
            frames.push_back(static_cast<int32_t>(gguf.integer("stt.parakeet.encoder.att_context_right", -1)) + 1);
        }
    } else if (transcribe_model_accepts_ext_kind(ctx.model, TRANSCRIBE_EXT_SLOT_STREAM,
                                                 TRANSCRIBE_EXT_KIND_PARAKEET_BUFFERED_STREAM)) {
        frames = gguf.int32_array("stt.parakeet.encoder.att_chunk_chunk_choices");
        // transcribe.cpp's default is the largest chunk wherever the menu lists it (resolve_buffered_stream_geom).
        if (const auto largest = std::max_element(frames.begin(), frames.end()); largest != frames.end()) {
            std::rotate(frames.begin(), largest, largest + 1);
        }
    }
    std::set<int32_t> seen;
    for (const int32_t n : frames) {
        if (n > 0 && n <= INT32_MAX / frame_ms && seen.insert(n).second) {
            ctx.chunk_ms.push_back(n * frame_ms);
        }
    }
    ctx.chunk_frame_ms = ctx.chunk_ms.empty() ? 0 : frame_ms;
}

std::string strip_newlines(const char * text) {
    std::string s = text != nullptr ? text : "";
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) {
        s.pop_back();
    }
    return s;
}

/// transcribe.cpp's log sink: warnings and errors go to :kggml-runtime's log, the first error of a call is kept for
/// the last-error message. Information and debug messages are dropped (transcribe.cpp logs one per model load).
void log_sink(transcribe_log_level level, const char * msg, void * /*userdata*/) {
    if (level != TRANSCRIBE_LOG_LEVEL_WARN && level != TRANSCRIBE_LOG_LEVEL_ERROR) {
        return;
    }
    try {
        const std::string line = strip_newlines(msg);
        if (level == TRANSCRIBE_LOG_LEVEL_ERROR) {
            kggml::transcribe::record_upstream_error_line(line.c_str());
        }
        kggml_runtime_log(KGGML_LOG_WARN, ("transcribe.cpp: " + line).c_str());
    } catch (...) { // NOLINT(bugprone-empty-catch): a log callback must never unwind into transcribe.cpp
    }
}

void install_log_sink() {
    static std::once_flag once;
    std::call_once(once, [] { transcribe_log_set(&log_sink, nullptr); });
}

bool abort_callback(void * user_data) {
    auto * ctx = static_cast<kggml_transcribe_context *>(user_data);
#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
    ctx->test_abort_polls.fetch_add(1, std::memory_order_relaxed);
    if (const int64_t left = ctx->test_abort_after_polls.load(std::memory_order_relaxed); left >= 0) {
        if (left == 0) {
            ctx->abort_requested.store(true, std::memory_order_release);
        }
        ctx->test_abort_after_polls.store(left - 1, std::memory_order_relaxed);
    }
#endif
    return ctx->abort_requested.load(std::memory_order_acquire);
}

kggml_status resolve_backend(int32_t backend, transcribe_backend_request & out) {
    const char * name = nullptr;
    switch (backend) {
        case KGGML_BACKEND_CPU: out = TRANSCRIBE_BACKEND_CPU; return KGGML_STATUS_OK;
        case KGGML_BACKEND_METAL:
            out = TRANSCRIBE_BACKEND_METAL;
            name = "Metal";
            break;
        case KGGML_BACKEND_VULKAN:
            out = TRANSCRIBE_BACKEND_VULKAN;
            name = "Vulkan";
            break;
        case KGGML_BACKEND_COREML:
            return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, "transcribe.cpp has no CoreML backend (use Metal or CPU)");
        case KGGML_BACKEND_OPENCL:
            return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, "transcribe.cpp has no OpenCL backend (use Vulkan or CPU)");
        default:
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("unknown backend kind " + std::to_string(backend)).c_str());
    }
    int32_t available = 0;
    if (kggml_runtime_backend_available(backend, &available) != KGGML_STATUS_OK || available != 1) {
        return fail(KGGML_STATUS_BACKEND_UNAVAILABLE,
                    (std::string(name) + " backend is not available in this kggml runtime / on this device").c_str());
    }
    return KGGML_STATUS_OK;
}

int resolve_threads(int32_t requested) noexcept {
    if (requested > 0) {
        return requested;
    }
    int32_t n = 0;
    if (kggml_runtime_performance_thread_count(&n) != KGGML_STATUS_OK || n <= 0) {
        n = 4;
    }
    return n;
}

/// A language hint: NULL and "" both mean "the model's default".
const char * language_hint(const char * language) noexcept {
    return language != nullptr && language[0] != '\0' ? language : nullptr;
}

/// Ends an active stream (abandoned) and clears both results.
void reset_stream(kggml_transcribe_context & ctx) {
    transcribe_stream_reset(ctx.session);
    ctx.stream_active = false;
    ctx.committed.clear();
    ctx.committed_tokens = 0;
    ctx.tentative.clear();
    ctx.clear_result();
}

/// The stream's raw hypothesis (transcribe_full_text of the latest decode) and transcribe.cpp's committed text.
struct UpstreamStreamText {
    std::string_view raw;
    std::string_view committed;
};

transcribe_status upstream_stream_text(const kggml_transcribe_context & ctx, UpstreamStreamText & out) {
    transcribe_stream_text text{};
    transcribe_stream_text_init(&text);
    if (const auto s = transcribe_stream_get_text(ctx.session, &text); s != TRANSCRIBE_OK) return s;
    out.raw = text.full_text != nullptr ? std::string_view(text.full_text, static_cast<size_t>(text.full_text_bytes))
                                        : std::string_view();
    out.committed = text.committed_text != nullptr
                        ? std::string_view(text.committed_text, static_cast<size_t>(text.committed_text_bytes))
                        : std::string_view();
    return TRANSCRIBE_OK;
}

/// Advances the stream's committed text after a feed or the finalize (#501). transcribe.cpp commits append-only bytes
/// of the hypothesis and stops committing for good once the model revises committed text (a comma, a capital), so
/// Kggml keeps its own committed text and appends, aligned by words (stream_align.hpp):
/// - what transcribe.cpp's committed text adds (while it still agrees with Kggml's);
/// - when the family's committed token count grew in this feed (moonshine_streaming: the token-id prefix identical
///   across its last decodes), what those tokens of the latest hypothesis add. Only a count that grew is used: the
///   count is a high-water mark, so after a revision the same count can cover tokens the decodes do not agree on;
/// - once the stream is finished, the whole hypothesis.
transcribe_status advance_commit(kggml_transcribe_context & ctx) {
    UpstreamStreamText text;
    if (const auto s = upstream_stream_text(ctx, text); s != TRANSCRIBE_OK) return s;
    // Whether each step grew the committed text is informational: the next step may extend it further.
    static_cast<void>(kggml::transcribe::commit_stable_prefix(ctx.committed, text.committed));
    if (transcribe_stream_get_state(ctx.session) == TRANSCRIBE_STREAM_FINISHED) {
        static_cast<void>(kggml::transcribe::commit_stable_prefix(ctx.committed, text.raw));
        return TRANSCRIBE_OK;
    }
    const int agreed = transcribe_stream_n_committed_tokens(ctx.session);
    if (agreed <= ctx.committed_tokens) return TRANSCRIBE_OK;
    ctx.committed_tokens = agreed;
    const int n_tokens = std::min(agreed, transcribe_n_tokens(ctx.session));
    std::string token_prefix;
    for (int i = 0; i < n_tokens; ++i) {
        transcribe_token token{};
        transcribe_token_init(&token);
        if (const auto s = transcribe_get_token(ctx.session, i, &token); s != TRANSCRIBE_OK) return s;
        if (token.text != nullptr) token_prefix += token.text;
    }
    const size_t stable = kggml::transcribe::token_prefix_bytes(text.raw, token_prefix);
    static_cast<void>(kggml::transcribe::commit_stable_prefix(ctx.committed, text.raw.substr(0, stable)));
    return TRANSCRIBE_OK;
}

kggml_status check_samples(const float * samples, size_t n_samples, bool allow_empty) {
    if (n_samples == 0) {
        return allow_empty ? KGGML_STATUS_OK : fail(KGGML_STATUS_INVALID_ARGUMENT, "n_samples is 0");
    }
    if (samples == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "samples is NULL");
    }
    if (n_samples > static_cast<size_t>(INT_MAX)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_samples exceeds INT32_MAX");
    }
    return KGGML_STATUS_OK;
}

/// Copies the session's run result into `ctx` (segments without timestamps span [0, duration]).
void copy_result(kggml_transcribe_context & ctx, size_t n_samples) {
    const char * text = transcribe_full_text(ctx.session);
    ctx.text = text != nullptr ? text : "";
    const char * language = transcribe_detected_language(ctx.session);
    ctx.language = language != nullptr ? language : "";
    const auto duration_ms = static_cast<int64_t>(n_samples * 1000 / KGGML_TRANSCRIBE_SAMPLE_RATE);
    const int n = transcribe_n_segments(ctx.session);
    for (int i = 0; i < n; ++i) {
        transcribe_segment seg{};
        transcribe_segment_init(&seg);
        if (transcribe_get_segment(ctx.session, i, &seg) != TRANSCRIBE_OK) {
            continue;
        }
        kggml_transcribe_context::Segment out;
        out.text = seg.text != nullptr ? seg.text : "";
        const bool timed = seg.t0_ms >= 0 && seg.t1_ms > seg.t0_ms;
        out.start_ms = timed ? seg.t0_ms : 0;
        out.end_ms = timed ? seg.t1_ms : duration_ms;
        ctx.segments.push_back(std::move(out));
    }
    if (ctx.segments.empty() && !ctx.text.empty()) {
        ctx.segments.push_back({ctx.text, 0, duration_ms});
    }
}

kggml_status check_context(const kggml_transcribe_context * context) {
    return context == nullptr ? fail(KGGML_STATUS_INVALID_ARGUMENT, "context is NULL") : KGGML_STATUS_OK;
}

template <typename T>
kggml_status check_out(T * out, const char * name) {
    return out == nullptr ? fail(KGGML_STATUS_INVALID_ARGUMENT, (std::string(name) + " is NULL").c_str())
                          : KGGML_STATUS_OK;
}

} // namespace

extern "C" {

KGGML_TRANSCRIBE_API const char * kggml_transcribe_version(void) {
    return KGGML_TRANSCRIBE_VERSION_STRING;
}

KGGML_TRANSCRIBE_API const char * kggml_transcribe_upstream_version(void) {
    return KGGML_TRANSCRIBE_UPSTREAM_VERSION;
}

KGGML_TRANSCRIBE_API const char * kggml_transcribe_upstream_commit(void) {
    return KGGML_TRANSCRIBE_UPSTREAM_COMMIT;
}

KGGML_TRANSCRIBE_API const char * kggml_transcribe_families(void) {
    return kggml::transcribe::families_csv();
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_context_default_params(kggml_transcribe_context_params * params) {
    return guarded(__func__, [&] {
        if (const auto s = check_out(params, "params"); s != KGGML_STATUS_OK) return s;
        params->backend = KGGML_BACKEND_CPU;
        params->n_threads = 0;
        params->use_mmap = 1;
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_init_from_file(const char * model_path,
                                                                  const kggml_transcribe_context_params * params,
                                                                  kggml_transcribe_context ** out_context) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = check_out(out_context, "out_context"); s != KGGML_STATUS_OK) return s;
        *out_context = nullptr;
        if (model_path == nullptr || model_path[0] == '\0') {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "model_path is NULL or empty");
        }
        kggml_transcribe_context_params p{KGGML_BACKEND_CPU, 0, 1};
        if (params != nullptr) {
            p = *params;
        }
        if (p.n_threads < 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_threads must be >= 0");
        }
        transcribe_backend_request backend = TRANSCRIBE_BACKEND_CPU;
        if (const auto s = resolve_backend(p.backend, backend); s != KGGML_STATUS_OK) return s;

        auto ctx = std::make_unique<kggml_transcribe_context>();
        if (const kggml_status rt = kggml_runtime_init(); rt != KGGML_STATUS_OK) {
            return fail(rt, (std::string("kggml_runtime_init failed: ") + kggml_runtime_last_error()).c_str());
        }
        ctx->holds_runtime_ref = true;
        install_log_sink();

        transcribe_model_load_params load{};
        transcribe_model_load_params_init(&load);
        load.backend = backend;
        load.no_mmap = p.use_mmap == 0;
        if (const auto s = transcribe_model_load_file(model_path, &load, &ctx->model); s != TRANSCRIBE_OK) {
            ctx->model = nullptr;
            if (s == TRANSCRIBE_ERR_UNSUPPORTED_ARCH) {
                // A family an add-on module provides: name the module to add (#403).
                const std::string hint =
                    kggml::transcribe::missing_addon_hint(GgufMetadata(model_path).string("general.architecture"));
                if (!hint.empty()) {
                    return fail(KGGML_STATUS_MODEL_LOAD_FAILED, ("loading the model failed: " + hint).c_str());
                }
            }
            return fail_upstream(s, Phase::Load, "loading the model");
        }

        transcribe_session_params session{};
        transcribe_session_params_init(&session);
        session.n_threads = resolve_threads(p.n_threads);
        if (const auto s = transcribe_session_init(ctx->model, &session, &ctx->session); s != TRANSCRIBE_OK) {
            ctx->session = nullptr;
            return fail_upstream(s, Phase::Load, "creating the session");
        }
        transcribe_set_abort_callback(ctx->session, &abort_callback, ctx.get());

        transcribe_capabilities caps{};
        transcribe_capabilities_init(&caps);
        if (const auto s = transcribe_model_get_capabilities(ctx->model, &caps); s != TRANSCRIBE_OK) {
            return fail_upstream(s, Phase::Load, "reading the model's capabilities");
        }
        for (int i = 0; i < caps.n_languages && caps.languages != nullptr; ++i) {
            ctx->languages.emplace_back(caps.languages[i] != nullptr ? caps.languages[i] : "");
        }
        ctx->detects_language = caps.supports_language_detect;
        ctx->streams = caps.supports_streaming;
        const char * family = transcribe_model_arch_string(ctx->model);
        ctx->family = family != nullptr ? family : "";
        const char * variant = transcribe_model_variant_string(ctx->model);
        ctx->variant = variant != nullptr ? variant : "";
        const char * backend_name = transcribe_model_backend(ctx->model);
        ctx->backend_name = backend_name != nullptr ? backend_name : "";
        if (ctx->streams) {
            read_chunk_choices(model_path, *ctx);
        }

        *out_context = ctx.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API void kggml_transcribe_free(kggml_transcribe_context * context) {
    try {
        delete context;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
    }
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_model_family(const kggml_transcribe_context * context,
                                                                const char ** out_family) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_family, "out_family"); s != KGGML_STATUS_OK) return s;
        *out_family = context->family.c_str();
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_model_variant(const kggml_transcribe_context * context,
                                                                 const char ** out_variant) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_variant, "out_variant"); s != KGGML_STATUS_OK) return s;
        *out_variant = context->variant.c_str();
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_language_count(const kggml_transcribe_context * context,
                                                                  int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_count, "out_count"); s != KGGML_STATUS_OK) return s;
        *out_count = static_cast<int32_t>(context->languages.size());
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_language(const kggml_transcribe_context * context, int32_t index,
                                                            const char ** out_language) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_language, "out_language"); s != KGGML_STATUS_OK) return s;
        if (index < 0 || static_cast<size_t>(index) >= context->languages.size()) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "language index out of range");
        }
        *out_language = context->languages[static_cast<size_t>(index)].c_str();
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_detects_language(const kggml_transcribe_context * context,
                                                                    int32_t * out_detects) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_detects, "out_detects"); s != KGGML_STATUS_OK) return s;
        *out_detects = context->detects_language ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_supports_streaming(const kggml_transcribe_context * context,
                                                                      int32_t * out_streams) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_streams, "out_streams"); s != KGGML_STATUS_OK) return s;
        *out_streams = context->streams ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_backend_name(const kggml_transcribe_context * context,
                                                                const char ** out_name) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_name, "out_name"); s != KGGML_STATUS_OK) return s;
        *out_name = context->backend_name.c_str();
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_run(kggml_transcribe_context * context, const float * samples,
                                                       size_t n_samples, const char * language) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_samples(samples, n_samples, /*allow_empty=*/true); s != KGGML_STATUS_OK) return s;
        reset_stream(*context);
        if (context->abort_requested.load(std::memory_order_acquire)) {
            return fail(KGGML_STATUS_CANCELLED, "kggml_transcribe_run: aborted");
        }
        if (n_samples == 0) {
            return KGGML_STATUS_OK;
        }
        transcribe_run_params run{};
        transcribe_run_params_init(&run);
        run.language = language_hint(language);
        const transcribe_status s = transcribe_run(context->session, samples, static_cast<int>(n_samples), &run);
        if (s == TRANSCRIBE_ERR_OUTPUT_TRUNCATED || s == TRANSCRIBE_ERR_OUTPUT_REPETITION) {
            copy_result(*context, n_samples);
            context->truncated = true;
            // transcribe.cpp has logged why (a warning, forwarded to the runtime log).
            return KGGML_STATUS_OK;
        }
        if (s != TRANSCRIBE_OK) {
            const kggml_status mapped = fail_upstream(s, Phase::Run, "transcribe_run");
            context->clear_result();
            return mapped;
        }
        copy_result(*context, n_samples);
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_text(const kggml_transcribe_context * context,
                                                        const char ** out_text) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_text, "out_text"); s != KGGML_STATUS_OK) return s;
        *out_text = context->text.c_str();
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_detected_language(const kggml_transcribe_context * context,
                                                                     const char ** out_language) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_language, "out_language"); s != KGGML_STATUS_OK) return s;
        *out_language = context->language.c_str();
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_truncated(const kggml_transcribe_context * context,
                                                             int32_t * out_truncated) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_truncated, "out_truncated"); s != KGGML_STATUS_OK) return s;
        *out_truncated = context->truncated ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_segment_count(const kggml_transcribe_context * context,
                                                                 int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_count, "out_count"); s != KGGML_STATUS_OK) return s;
        *out_count = static_cast<int32_t>(context->segments.size());
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_segment(const kggml_transcribe_context * context, int32_t index,
                                                           const char ** out_text, int64_t * out_start_ms,
                                                           int64_t * out_end_ms) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_text, "out_text"); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_start_ms, "out_start_ms"); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_end_ms, "out_end_ms"); s != KGGML_STATUS_OK) return s;
        if (index < 0 || static_cast<size_t>(index) >= context->segments.size()) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "segment index out of range");
        }
        const auto & seg = context->segments[static_cast<size_t>(index)];
        *out_text = seg.text.c_str();
        *out_start_ms = seg.start_ms;
        *out_end_ms = seg.end_ms;
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_chunk_count(const kggml_transcribe_context * context,
                                                                      int32_t * out_count) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_count, "out_count"); s != KGGML_STATUS_OK) return s;
        *out_count = static_cast<int32_t>(context->chunk_ms.size());
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_chunk_ms(const kggml_transcribe_context * context,
                                                                   int32_t index, int32_t * out_chunk_ms) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_chunk_ms, "out_chunk_ms"); s != KGGML_STATUS_OK) return s;
        if (index < 0 || static_cast<size_t>(index) >= context->chunk_ms.size()) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "chunk index out of range");
        }
        *out_chunk_ms = context->chunk_ms[static_cast<size_t>(index)];
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_begin(kggml_transcribe_context * context,
                                                                const char * language, int32_t min_decode_interval_ms,
                                                                int32_t chunk_ms) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (min_decode_interval_ms < -1) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "min_decode_interval_ms must be >= -1");
        }
        if (chunk_ms < -1 || chunk_ms == 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "chunk_ms must be -1 or > 0");
        }
        reset_stream(*context);
        if (!context->streams) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("the " + context->family + " model does not support streaming").c_str());
        }
        if (context->abort_requested.load(std::memory_order_acquire)) {
            return fail(KGGML_STATUS_CANCELLED, "kggml_transcribe_stream_begin: aborted");
        }
        transcribe_run_params run{};
        transcribe_run_params_init(&run);
        run.language = language_hint(language);
        transcribe_stream_params stream{};
        transcribe_stream_params_init(&stream);
        transcribe_moonshine_streaming_stream_ext moonshine{};
        transcribe_moonshine_streaming_stream_ext_init(&moonshine);
        if (transcribe_model_accepts_ext_kind(context->model, TRANSCRIBE_EXT_SLOT_STREAM,
                                              TRANSCRIBE_EXT_KIND_MOONSHINE_STREAMING_STREAM)) {
            moonshine.min_decode_interval_ms = min_decode_interval_ms;
            stream.family = &moonshine.ext;
        }
        // FastConformer (#403). The structs are filled here rather than by transcribe_parakeet_*_ext_init(), which
        // live in the add-on library (libkggml_transcribe_fastconformer) this one does not link.
        transcribe_parakeet_stream_ext cache_aware{};
        cache_aware.ext.size = sizeof(cache_aware);
        cache_aware.ext.kind = TRANSCRIBE_EXT_KIND_PARAKEET_STREAM;
        cache_aware.att_context_right = -1;
        transcribe_parakeet_buffered_stream_ext buffered{};
        buffered.ext.size = sizeof(buffered);
        buffered.ext.kind = TRANSCRIBE_EXT_KIND_PARAKEET_BUFFERED_STREAM;
        buffered.left_ms = -1;
        buffered.chunk_ms = -1;
        buffered.right_ms = -1;
        if (chunk_ms != -1) {
            bool offered = false;
            for (const int32_t c : context->chunk_ms) {
                offered = offered || c == chunk_ms;
            }
            if (!offered) {
                std::string choices;
                for (const int32_t c : context->chunk_ms) {
                    choices += (choices.empty() ? "" : ", ") + std::to_string(c);
                }
                const std::string message =
                    choices.empty()
                        ? "the " + context->family + " model has no stream chunk size choice"
                        : "chunk_ms " + std::to_string(chunk_ms) + " is not offered by the model (" + choices + " ms)";
                return fail(KGGML_STATUS_INVALID_ARGUMENT, message.c_str());
            }
            if (transcribe_model_accepts_ext_kind(context->model, TRANSCRIBE_EXT_SLOT_STREAM,
                                                  TRANSCRIBE_EXT_KIND_PARAKEET_STREAM)) {
                cache_aware.att_context_right = chunk_ms / context->chunk_frame_ms - 1;
                stream.family = &cache_aware.ext;
            } else {
                buffered.chunk_ms = chunk_ms;
                stream.family = &buffered.ext;
            }
        }
        if (const auto s = transcribe_stream_begin(context->session, &run, &stream); s != TRANSCRIBE_OK) {
            const kggml_status mapped = fail_upstream(s, Phase::Run, "transcribe_stream_begin");
            transcribe_stream_reset(context->session);
            return mapped;
        }
        context->stream_active = true;
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_feed(kggml_transcribe_context * context,
                                                               const float * samples, size_t n_samples,
                                                               int32_t * out_changed) {
    return guarded(__func__, [&]() -> kggml_status {
        if (out_changed != nullptr) *out_changed = 0;
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_samples(samples, n_samples, /*allow_empty=*/false); s != KGGML_STATUS_OK) return s;
        if (!context->stream_active) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "no active stream (call kggml_transcribe_stream_begin)");
        }
        if (context->abort_requested.load(std::memory_order_acquire)) {
            context->stream_active = false;
            return fail(KGGML_STATUS_CANCELLED, "kggml_transcribe_stream_feed: aborted");
        }
        transcribe_stream_update update{};
        transcribe_stream_update_init(&update);
        const transcribe_status s =
            transcribe_stream_feed(context->session, samples, static_cast<int>(n_samples), &update);
        if (s != TRANSCRIBE_OK) {
            // INVALID_ARG on malformed input (non-finite samples) leaves the stream ACTIVE and unchanged.
            context->stream_active = transcribe_stream_get_state(context->session) == TRANSCRIBE_STREAM_ACTIVE;
            return fail_upstream(s, Phase::Run, "transcribe_stream_feed");
        }
        const size_t committed_before = context->committed.size();
        if (const auto c = advance_commit(*context); c != TRANSCRIBE_OK) {
            return fail_upstream(c, Phase::Run, "reading the stream's text");
        }
        if (out_changed != nullptr) {
            // Kggml's committed text can grow when transcribe.cpp's does not (#501).
            const bool committed_grew = context->committed.size() != committed_before;
            *out_changed =
                update.result_changed || update.committed_changed || update.tentative_changed || committed_grew ? 1 : 0;
        }
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_finalize(kggml_transcribe_context * context) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (!context->stream_active) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "no active stream (call kggml_transcribe_stream_begin)");
        }
        context->stream_active = false;
        if (context->abort_requested.load(std::memory_order_acquire)) {
            return fail(KGGML_STATUS_CANCELLED, "kggml_transcribe_stream_finalize: aborted");
        }
        if (const auto s = transcribe_stream_finalize(context->session, nullptr); s != TRANSCRIBE_OK) {
            return fail_upstream(s, Phase::Run, "transcribe_stream_finalize");
        }
        if (const auto c = advance_commit(*context); c != TRANSCRIBE_OK) {
            return fail_upstream(c, Phase::Run, "reading the stream's text");
        }
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_reset(kggml_transcribe_context * context) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        reset_stream(*context);
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_active(const kggml_transcribe_context * context,
                                                                 int32_t * out_active) {
    return guarded(__func__, [&] {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_active, "out_active"); s != KGGML_STATUS_OK) return s;
        *out_active = context->stream_active ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_text(const kggml_transcribe_context * context,
                                                               const char ** out_committed,
                                                               size_t * out_committed_bytes,
                                                               const char ** out_tentative,
                                                               size_t * out_tentative_bytes) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_committed, "out_committed"); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_committed_bytes, "out_committed_bytes"); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_tentative, "out_tentative"); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_out(out_tentative_bytes, "out_tentative_bytes"); s != KGGML_STATUS_OK) return s;
        UpstreamStreamText text;
        if (const auto s = upstream_stream_text(*context, text); s != TRANSCRIBE_OK) {
            return fail_upstream(s, Phase::Run, "transcribe_stream_get_text");
        }
        // The committed text is Kggml's (advance_commit()); the tentative text is the rest of the hypothesis after it,
        // aligned by words because the model may have revised committed text (stream_align.hpp).
        if (transcribe_stream_get_state(context->session) == TRANSCRIBE_STREAM_FINISHED) {
            context->tentative.clear();
        } else {
            context->tentative = kggml::transcribe::remainder_after(context->committed, text.raw);
        }
        *out_committed = context->committed.c_str();
        *out_committed_bytes = context->committed.size();
        *out_tentative = context->tentative.c_str();
        *out_tentative_bytes = context->tentative.size();
        return KGGML_STATUS_OK;
    });
}

KGGML_TRANSCRIBE_API void kggml_transcribe_request_abort(kggml_transcribe_context * context) {
    if (context != nullptr) {
        context->abort_requested.store(true, std::memory_order_release);
    }
}

KGGML_TRANSCRIBE_API void kggml_transcribe_clear_abort(kggml_transcribe_context * context) {
    if (context != nullptr) {
        context->abort_requested.store(false, std::memory_order_release);
    }
}

KGGML_TRANSCRIBE_API int32_t kggml_transcribe_abort_requested(const kggml_transcribe_context * context) {
    return context != nullptr && context->abort_requested.load(std::memory_order_acquire) ? 1 : 0;
}

#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
KGGML_TRANSCRIBE_API int64_t kggml_transcribe_test_live_contexts(void) {
    return g_live_contexts.load(std::memory_order_relaxed);
}

KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_test_map_status(int32_t transcribe_status_value) {
    return map_status(static_cast<transcribe_status>(transcribe_status_value), Phase::Run);
}

KGGML_TRANSCRIBE_API void kggml_transcribe_test_abort_after_polls(kggml_transcribe_context * context, int64_t polls) {
    if (context != nullptr) {
        context->test_abort_polls.store(0, std::memory_order_relaxed);
        context->test_abort_after_polls.store(polls, std::memory_order_relaxed);
    }
}

KGGML_TRANSCRIBE_API int64_t kggml_transcribe_test_abort_polls(const kggml_transcribe_context * context) {
    return context != nullptr ? context->test_abort_polls.load(std::memory_order_relaxed) : 0;
}

KGGML_TRANSCRIBE_API void kggml_transcribe_test_emit_log(int32_t level, const char * text) {
    log_sink(static_cast<transcribe_log_level>(level), text, nullptr);
}
#endif

} // extern "C"
