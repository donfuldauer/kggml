// kggml_llama.cpp - extern "C" llama.cpp wrapper: model / context lifecycle, backend selection, abort plumbing,
// decoding, embeddings, KV-cache state serialization and GBNF-constrained sampling. Every entry point that can
// fail runs behind kggml::llama::guarded().
#include "kggml_llama.h"

#include "compute_lock.hpp"
#include "guard.hpp"
#include "internal.hpp"
#include "model_source.hpp"

#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_testing.h"
#endif

#include "ggml-backend.h"
#include "llama-grammar.h"
#include "llama-model.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifndef KGGML_LLAMA_VERSION_STRING
#    define KGGML_LLAMA_VERSION_STRING "0.0.0"
#endif
#ifndef KGGML_LLAMA_UPSTREAM_VERSION
#    define KGGML_LLAMA_UPSTREAM_VERSION "unknown"
#endif
#ifndef KGGML_LLAMA_UPSTREAM_COMMIT
#    define KGGML_LLAMA_UPSTREAM_COMMIT "unknown"
#endif

namespace kggml::llama {
#if defined(KGGML_LLAMA_TEST_HOOKS)
std::atomic<int64_t> g_live_objects{0};
#endif
} // namespace kggml::llama

kggml_llama_model::~kggml_llama_model() {
    if (model != nullptr) {
        const kggml::llama::ComputeLock lock(this);
        llama_model_free(model);
    }
    if (holds_runtime_ref) {
        kggml_runtime_shutdown();
    }
}

kggml_llama_context::~kggml_llama_context() {
    if (batch != nullptr) {
        llama_batch_ext_free(batch);
    }
    if (ctx != nullptr) {
        const kggml::llama::ComputeLock lock(owner);
        llama_free(ctx);
    }
}

namespace kggml::llama {
/// Log-probabilities of one sample (#298): the chosen token's and the top alternatives', from the raw logits.
struct LogprobRecord {
    float logprob = 0.0f;
    std::vector<llama_token> top_tokens;
    std::vector<float> top_logprobs;
};
} // namespace kggml::llama

struct kggml_llama_sampler {
    kggml::llama::LiveCounter live;
    const llama_vocab * vocab = nullptr;
    llama_sampler * grammar = nullptr; // applied first, separately, so an empty admissible set is detectable
    llama_sampler * chain = nullptr;
    std::vector<llama_token_data> candidates;
    int32_t n_top_logprobs = 0;
    /// One record per sample taken by the most recent sampling call (#298); empty before the first one.
    std::vector<kggml::llama::LogprobRecord> records;
    std::vector<int32_t> order; // scratch space of the top-N selection
    /// Tokens accepted into a non-lazy grammar at create and reset (#408: the chat template's generation prompt).
    std::vector<llama_token> grammar_prefill;

    kggml_llama_sampler() = default;
    kggml_llama_sampler(const kggml_llama_sampler &) = delete;
    kggml_llama_sampler & operator=(const kggml_llama_sampler &) = delete;
    kggml_llama_sampler(kggml_llama_sampler &&) = delete;
    kggml_llama_sampler & operator=(kggml_llama_sampler &&) = delete;
    ~kggml_llama_sampler() {
        if (grammar != nullptr) {
            llama_sampler_free(grammar);
        }
        if (chain != nullptr) {
            llama_sampler_free(chain);
        }
    }
};

namespace kggml::llama {

int32_t resolve_threads(int32_t requested) noexcept {
    if (requested > 0) {
        return requested;
    }
    int32_t n = 0;
    if (kggml_runtime_performance_thread_count(&n) != KGGML_STATUS_OK || n <= 0) {
        n = 4;
    }
    return n;
}

bool abort_callback(void * user_data) {
    auto * c = static_cast<kggml_llama_context *>(user_data);
    const int64_t polls = c->abort_polls.fetch_add(1, std::memory_order_relaxed) + 1;
#if defined(KGGML_LLAMA_TEST_HOOKS)
    const int64_t after = c->abort_after_polls.load(std::memory_order_relaxed);
    if (after >= 0 && polls >= after) {
        c->abort.store(true, std::memory_order_release);
    }
#else
    (void) polls;
#endif
    return abort_requested(c);
}

kggml_status check_context(const kggml_llama_context * context) noexcept {
    if (context == nullptr || context->ctx == nullptr || context->owner == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "context is NULL");
    }
    return KGGML_STATUS_OK;
}

kggml_status check_seq(const kggml_llama_context * context, int32_t seq_id) {
    if (seq_id < 0 || static_cast<uint32_t>(seq_id) >= context->n_seq_max) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("seq_id " + std::to_string(seq_id) + " out of range [0, " +
                                                    std::to_string(context->n_seq_max) + ")")
                                                       .c_str());
    }
    return KGGML_STATUS_OK;
}

kggml_status check_model(const kggml_llama_model * model) noexcept {
    if (model == nullptr || model->model == nullptr || model->vocab == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "model is NULL");
    }
    return KGGML_STATUS_OK;
}

int32_t position_limit(const kggml_llama_model * model) noexcept {
    const ggml_tensor * table = model->model->pos_embd;
    return table != nullptr ? static_cast<int32_t>(table->ne[1]) : 0;
}

int32_t usable_positions(const kggml_llama_context * context) {
    const auto n_ctx = static_cast<int32_t>(llama_n_ctx(context->ctx));
    const int32_t limit = position_limit(context->owner);
    return limit > 0 ? std::min(n_ctx, limit) : n_ctx;
}

kggml_status check_positions(const kggml_llama_model * model, int64_t first, int64_t count, const std::string & what) {
    const int32_t limit = position_limit(model);
    if (limit == 0 || first + count <= limit) return KGGML_STATUS_OK;
    return fail(KGGML_STATUS_INVALID_ARGUMENT,
                (what + " would reach position " + std::to_string(first + count - 1) +
                 ", but the model has embeddings for " + std::to_string(limit) + " positions only (n_pos_max)")
                    .c_str());
}

namespace {

kggml_status check_sampler(const kggml_llama_sampler * sampler) noexcept {
    if (sampler == nullptr || sampler->chain == nullptr) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "sampler is NULL");
    }
    return KGGML_STATUS_OK;
}

kggml_status check_token(const kggml_llama_model * model, kggml_llama_token token) {
    const int32_t n_vocab = llama_vocab_n_tokens(model->vocab);
    if (token < 0 || token >= n_vocab) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("token " + std::to_string(token) + " out of range [0, " + std::to_string(n_vocab) + ")").c_str());
    }
    return KGGML_STATUS_OK;
}

kggml_llama_model_params default_model_params() {
    kggml_llama_model_params p{};
    p.backend = KGGML_BACKEND_CPU;
    p.gpu_layers = -1;
    p.gpu_device = 0;
    p.use_mmap = 1;
    p.use_mlock = 0;
    p.vocab_only = 0;
    p.progress_callback = nullptr;
    p.progress_user_data = nullptr;
    return p;
}

kggml_llama_context_params default_context_params() {
    kggml_llama_context_params p{};
    p.n_ctx = 0;
    p.n_batch = 512;
    p.n_ubatch = 0;
    p.n_seq_max = 1;
    p.n_threads = 0;
    p.n_threads_batch = 0;
    p.flash_attn = -1;
    p.embeddings = 0;
    p.pooling = KGGML_LLAMA_POOLING_UNSPECIFIED;
    p.type_k = KGGML_LLAMA_KV_CACHE_F16;
    p.type_v = KGGML_LLAMA_KV_CACHE_F16;
    p.n_outputs_max = 0;
    return p;
}

/// ggml_type_name() of a KGGML_LLAMA_KV_CACHE_* value, nullptr for anything else.
const char * kv_cache_type_name(int32_t type) {
    switch (type) {
        case KGGML_LLAMA_KV_CACHE_F16: return "f16";
        case KGGML_LLAMA_KV_CACHE_Q8_0: return "q8_0";
        case KGGML_LLAMA_KV_CACHE_Q4_0: return "q4_0";
        default: return nullptr;
    }
}

bool kv_cache_type_is_quantized(int32_t type) {
    return type != KGGML_LLAMA_KV_CACHE_F16;
}

/// Block size of a quantized KV cache type (both Q8_0 and Q4_0 store 32 values per block).
constexpr uint32_t kKvCacheBlockSize = 32;

/// Unsigned integer GGUF metadata value of `key`, or `fallback` when the model has no such (scalar) key.
uint32_t meta_u32(const llama_model * model, const std::string & key, uint32_t fallback) {
    std::array<char, 32> buf{};
    if (llama_model_meta_val_str(model, key.c_str(), buf.data(), buf.size()) < 0) return fallback;
    char * end = nullptr;
    const unsigned long long v = std::strtoull(buf.data(), &end, 10);
    if (end == buf.data() || *end != '\0' || v > std::numeric_limits<uint32_t>::max()) return fallback;
    return static_cast<uint32_t>(v);
}

bool has_meta(const llama_model * model, const std::string & key) {
    std::array<char, 8> buf{};
    return llama_model_meta_val_str(model, key.c_str(), buf.data(), buf.size()) >= 0;
}

std::string check_kv_cache_types(const llama_model * model, const kggml_llama_context_params & p) {
    const char * name_k = kv_cache_type_name(p.type_k);
    const char * name_v = kv_cache_type_name(p.type_v);
    if (name_k == nullptr || name_v == nullptr) {
        return "unknown KV cache type " + std::to_string(name_k == nullptr ? p.type_k : p.type_v) +
               " (supported: 1 = f16, 8 = q8_0, 2 = q4_0)";
    }
    if (kv_cache_type_is_quantized(p.type_v) && p.flash_attn == 0) {
        return std::string("a quantized value cache (") + name_v + ") needs flash attention (flash_attn -1 or 1)";
    }
    if (!kv_cache_type_is_quantized(p.type_k) && !kv_cache_type_is_quantized(p.type_v)) return {};

    std::array<char, 64> arch_buf{};
    const std::string arch =
        llama_model_meta_val_str(model, "general.architecture", arch_buf.data(), arch_buf.size()) >= 0
            ? std::string(arch_buf.data())
            : std::string();
    const bool mla = has_meta(model, arch + ".attention.key_length_mla") || arch == "deepseek4" || arch == "deepseek41";
    if (mla && p.type_k != p.type_v) return "this model (MLA attention) needs equal K and V cache types";
    // llama.cpp turns flash attention off for Grok (src/llama-context.cpp), which a quantized value cache needs.
    if (arch == "grok" && kv_cache_type_is_quantized(p.type_v)) {
        return std::string("this model (grok) cannot use flash attention, which a quantized value cache (") + name_v +
               ") needs; use an f16 value cache";
    }

    // Head sizes as llama.cpp derives them (src/llama-model.cpp): the GGUF key, else n_embd / n_head. Models without
    // attention heads (pure recurrent) do not store K / V in a cache of these types.
    const int32_t n_head = llama_model_n_head(model);
    if (n_head <= 0) return {};
    const auto head_default = static_cast<uint32_t>(llama_model_n_embd(model) / n_head);
    const uint32_t head_k = meta_u32(model, arch + ".attention.key_length", head_default);
    const uint32_t head_v = meta_u32(model, arch + ".attention.value_length", head_default);
    const std::array<std::tuple<const char *, int32_t, uint32_t>, 4> checks{{
        {"K", p.type_k, head_k},
        {"V", p.type_v, head_v},
        {"K", p.type_k, meta_u32(model, arch + ".attention.key_length_swa", head_k)},
        {"V", p.type_v, meta_u32(model, arch + ".attention.value_length_swa", head_v)},
    }};
    for (const auto & [which, type, head] : checks) {
        if (kv_cache_type_is_quantized(type) && head % kKvCacheBlockSize != 0) {
            return std::string(which) + " cache type " + kv_cache_type_name(type) + " (block size " +
                   std::to_string(kKvCacheBlockSize) + ") does not divide the model's " +
                   (which[0] == 'K' ? "key" : "value") + " head size " + std::to_string(head);
        }
    }
    return {};
}

std::string kv_cache_types_note(const kggml_llama_context_params & p) {
    if (!kv_cache_type_is_quantized(p.type_k) && !kv_cache_type_is_quantized(p.type_v)) return {};
    return std::string(" (K cache ") + kv_cache_type_name(p.type_k) + ", V cache " + kv_cache_type_name(p.type_v) +
           "; see the llama.cpp log)";
}

kggml_llama_sampler_params default_sampler_params() {
    kggml_llama_sampler_params p{};
    p.temperature = 0.8f;
    p.top_k = 40;
    p.top_p = 0.95f;
    p.min_p = 0.05f;
    p.repeat_penalty = 1.0f;
    p.repeat_last_n = 64;
    p.seed = LLAMA_DEFAULT_SEED;
    p.grammar = nullptr;
    p.grammar_root = nullptr;
    p.frequency_penalty = 0.0f;
    p.presence_penalty = 0.0f;
    p.logit_bias = nullptr;
    p.n_logit_bias = 0;
    p.dry_multiplier = 0.0f;
    p.dry_base = 1.75f;
    p.dry_allowed_length = 2;
    p.dry_penalty_last_n = 64;
    p.dry_sequence_breakers = nullptr;
    p.n_dry_sequence_breakers = 0;
    p.xtc_probability = 0.0f;
    p.xtc_threshold = 0.1f;
    p.typical_p = 1.0f;
    p.top_n_sigma = 0.0f;
    p.dynatemp_range = 0.0f;
    p.dynatemp_exponent = 1.0f;
    p.mirostat = KGGML_LLAMA_MIROSTAT_OFF;
    p.mirostat_tau = 5.0f;
    p.mirostat_eta = 0.1f;
    p.n_top_logprobs = 0;
    p.grammar_lazy = 0;
    p.grammar_trigger_patterns = nullptr;
    p.n_grammar_trigger_patterns = 0;
    p.grammar_trigger_tokens = nullptr;
    p.n_grammar_trigger_tokens = 0;
    p.grammar_prefill = nullptr;
    p.n_grammar_prefill = 0;
    return p;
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

/// True if ggml device `dev` belongs to the GPU backend `kind` (Metal registers as "MTL", Vulkan as "Vulkan",
/// OpenCL as "OpenCL").
bool device_matches(ggml_backend_dev_t dev, int32_t kind) {
    const auto type = ggml_backend_dev_type(dev);
    if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * reg_name = reg != nullptr ? ggml_backend_reg_name(reg) : ggml_backend_dev_name(dev);
    switch (kind) {
        case KGGML_BACKEND_METAL: return iequals_prefix(reg_name, "MTL") || iequals_prefix(reg_name, "Metal");
        case KGGML_BACKEND_VULKAN: return iequals_prefix(reg_name, "Vulkan");
        case KGGML_BACKEND_OPENCL: return iequals_prefix(reg_name, "OpenCL");
        default: return false;
    }
}

struct ResolvedDevices {
    std::vector<ggml_backend_dev_t> devices; // NULL-terminated list handed to llama_model_params.devices
    int32_t n_gpu_layers = 0;
};

/// The single place that maps kggml_backend_kind to llama_model_params.devices / n_gpu_layers. CPU hands
/// llama.cpp an EMPTY device list, so neither the model nor its contexts ever create a GPU backend. Requires the
/// runtime to be initialized (backends registered).
kggml_status resolve_devices(const kggml_llama_model_params & p, ResolvedDevices & out) {
    out.devices.clear();
    out.n_gpu_layers = 0;
    if (p.backend == KGGML_BACKEND_CPU) {
        out.devices.push_back(nullptr);
        return KGGML_STATUS_OK;
    }
    if (p.backend == KGGML_BACKEND_COREML) {
        return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, "llama.cpp has no CoreML backend (use Metal or CPU)");
    }
    int32_t available = 0;
    if (kggml_runtime_backend_available(p.backend, &available) != KGGML_STATUS_OK || available != 1) {
        return fail(
            KGGML_STATUS_BACKEND_UNAVAILABLE,
            (std::string(backend_name(p.backend)) + " backend is not available in this kggml runtime / on this device")
                .c_str());
    }
    int32_t seen = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!device_matches(dev, p.backend)) continue;
        if (seen++ == p.gpu_device) {
            out.devices.push_back(dev);
            break;
        }
    }
    if (out.devices.empty()) {
        return fail(KGGML_STATUS_BACKEND_UNAVAILABLE,
                    (std::string(backend_name(p.backend)) + " device " + std::to_string(p.gpu_device) + " not found (" +
                     std::to_string(seen) + " device(s) of that kind)")
                        .c_str());
    }
    out.devices.push_back(nullptr);
    out.n_gpu_layers = p.gpu_layers < 0 ? -1 : p.gpu_layers;
    return KGGML_STATUS_OK;
}

kggml_status validate_model_params(const kggml_llama_model_params & p) {
    if (p.backend < KGGML_BACKEND_CPU || p.backend >= KGGML_BACKEND_KIND_COUNT) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("unknown backend kind " + std::to_string(p.backend)).c_str());
    }
    if (p.gpu_device < 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "gpu_device must be >= 0");
    }
    if (p.gpu_layers < -1) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "gpu_layers must be >= -1");
    }
    return KGGML_STATUS_OK;
}

struct ProgressBridge {
    kggml_llama_progress_callback callback = nullptr;
    void * user_data = nullptr;
    bool cancelled = false;
};

bool progress_trampoline(float progress, void * user_data) {
    auto * bridge = static_cast<ProgressBridge *>(user_data);
    int32_t keep_going = 0;
    try {
        keep_going = bridge->callback(progress, bridge->user_data);
    } catch (...) {
        keep_going = 0; // a C callback must not throw; never let it unwind through llama.cpp
    }
    if (keep_going == 0) {
        bridge->cancelled = true;
        return false;
    }
    return true;
}

/// Copies `data` into a caller buffer with the BUFFER_TOO_SMALL size-query protocol.
template <typename T>
kggml_status copy_out(const T * data, size_t n, T * out, int32_t capacity, int32_t * out_count, const char * what) {
    if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
    if (capacity < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "capacity must be >= 0");
    if (n > static_cast<size_t>(INT32_MAX)) return fail(KGGML_STATUS_NATIVE_FAILURE, "output too large");
    *out_count = static_cast<int32_t>(n);
    if (static_cast<int32_t>(n) > capacity || (n > 0 && out == nullptr)) {
        return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                    (std::string(what) + " buffer too small, need " + std::to_string(n) + " entries").c_str());
    }
    if (n > 0) {
        std::copy(data, data + n, out);
    }
    return KGGML_STATUS_OK;
}

/// False if every candidate logit is -inf (the grammar admits nothing).
bool any_admissible(const llama_token_data_array & arr) {
    for (size_t i = 0; i < arr.size; ++i) {
        if (std::isfinite(arr.data[i].logit)) return true;
    }
    return false;
}

/// llama.cpp pools each micro-batch on its own, so a pooled vector would cover the last one only: the `n_tokens` of a
/// pooled embedding must fit one. LAST reads just the final token, whichever micro-batch holds it.
kggml_status check_pooled_micro_batch(const kggml_llama_context * context, int32_t n_tokens) {
    const auto n_ubatch = static_cast<int32_t>(llama_n_ubatch(context->ctx));
    const enum llama_pooling_type pooling = llama_pooling_type(context->ctx);
    if (!context->embeddings || pooling == LLAMA_POOLING_TYPE_NONE || pooling == LLAMA_POOLING_TYPE_LAST ||
        n_tokens <= n_ubatch) {
        return KGGML_STATUS_OK;
    }
    return fail(KGGML_STATUS_INVALID_ARGUMENT,
                ("a pooled embedding needs all " + std::to_string(n_tokens) + " tokens in one micro-batch (n_ubatch " +
                 std::to_string(n_ubatch) + ")")
                    .c_str());
}

/// The position check of kggml_llama_decode_batch() (#559): every sequence's tokens at the positions from ends[sequence].
kggml_status check_batch_positions(const kggml_llama_context * context, const int32_t * seq_ids, int32_t n_tokens,
                                   const std::vector<llama_pos> & ends) {
    std::vector<int32_t> counts(ends.size());
    for (int32_t i = 0; i < n_tokens; ++i) ++counts[static_cast<size_t>(seq_ids[i])];
    for (size_t s = 0; s < counts.size(); ++s) {
        if (counts[s] == 0) continue;
        if (const auto status = check_positions(context->owner, ends[s], counts[s], "sequence " + std::to_string(s));
            status != KGGML_STATUS_OK) {
            return status;
        }
    }
    return KGGML_STATUS_OK;
}

/// Runs llama_process() (decode) on `batch` and maps its result to a status (#cancel / context full / invalid).
kggml_status process_batch(kggml_llama_context * context, llama_batch_ext * batch) {
    const int32_t ret = [&] {
        const ComputeLock lock(context);
        return lock.aborted() ? 2 : llama_process(context->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    }();
    if (ret == 0) return KGGML_STATUS_OK;
    if (ret == 2 || abort_requested(context)) {
        return fail(KGGML_STATUS_CANCELLED, "decode cancelled");
    }
    if (ret == 1) {
        return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                    "no KV cache slot for the batch (context full: remove tokens or increase n_ctx)");
    }
    if (ret == -1) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    "llama_process rejected the batch (invalid positions / sequence, see llama.cpp log)");
    }
    return fail(KGGML_STATUS_NATIVE_FAILURE, ("llama_process (decode) failed with " + std::to_string(ret)).c_str());
}

} // namespace

/// Feeds `tokens` to llama_process() in llama_n_batch() slices at positions pos0.. of `seq_id` and records which
/// outputs were computed (see DecodeOutputs). The arguments are validated by the caller (kggml_llama_decode(), the
/// load-time warm-up, the speculative step).
kggml_status decode_tokens(kggml_llama_context * context, const kggml_llama_token * tokens, int32_t n_tokens,
                           int32_t pos0, int32_t seq_id, DecodeOutputs outputs) {
    context->logits_valid = false;
    context->seq_outputs.clear();
    context->batch_outputs.clear();
    context->outputs_first = 0;
    context->outputs_count = 0;
    const auto n_batch = static_cast<int32_t>(llama_n_batch(context->ctx));
    if (outputs == DecodeOutputs::ALL &&
        (n_tokens > n_batch || static_cast<uint32_t>(n_tokens) > context->n_outputs_max)) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    "every token's logits need one batch within n_batch / n_outputs_max");
    }
    llama_batch_ext * batch = context->batch;
    int32_t last_slice = 0;
    for (int32_t start = 0; start < n_tokens; start += n_batch) {
        if (abort_requested(context)) {
            return fail(KGGML_STATUS_CANCELLED, "decode cancelled");
        }
        const int32_t n = std::min(n_batch, n_tokens - start);
        last_slice = n;
        llama_batch_ext_clear(batch);
        for (int32_t i = 0; i < n; ++i) {
            const llama_pos pos = pos0 + start + i;
            const int32_t idx = llama_batch_ext_add_token(batch, seq_id, tokens[start + i]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) {
                return fail(KGGML_STATUS_NATIVE_FAILURE, ("llama_batch_ext rejected token " +
                                                          std::to_string(start + i) + " (" + std::to_string(idx) + ")")
                                                             .c_str());
            }
            const bool output =
                outputs == DecodeOutputs::ALL || (outputs == DecodeOutputs::LAST && start + i == n_tokens - 1);
            if (output && !llama_batch_ext_set_output_logits(batch, idx, true)) {
                return fail(KGGML_STATUS_NATIVE_FAILURE, "llama_batch_ext_set_output_logits failed");
            }
        }
        if (const auto s = process_batch(context, batch); s != KGGML_STATUS_OK) return s;
    }
    context->logits_valid = outputs != DecodeOutputs::NONE;
    if (outputs == DecodeOutputs::ALL) {
        context->outputs_count = n_tokens;
    } else if (outputs == DecodeOutputs::LAST) {
        context->outputs_first = last_slice - 1;
        context->outputs_count = 1;
    }
    return KGGML_STATUS_OK;
}

namespace {

/// A logit as an ordering key: NaN (a degenerate model output) ranks below every number, so the comparators below
/// stay a strict weak ordering (#387).
float rank_of(float logit) {
    return std::isnan(logit) ? -std::numeric_limits<float>::infinity() : logit;
}

/// Most likely first; equal logits (NaN counts as -inf): lower id first. One lexicographic comparison of
/// (logit desc, id asc).
struct ByLogit {
    const float * logits;
    bool operator()(int32_t lhs, int32_t rhs) const {
        return std::make_tuple(rank_of(logits[rhs]), lhs) < std::make_tuple(rank_of(logits[lhs]), rhs);
    }
};

/// Log-softmax statistics of one row of logits: log(sum(exp(logit))) computed in double around the maximum. NaN
/// logits are left out (they have no probability).
double log_sum_exp(const float * logits, int32_t n_vocab) {
    float max_logit = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) max_logit = std::max(max_logit, rank_of(logits[i]));
    if (!std::isfinite(max_logit)) return static_cast<double>(max_logit);
    double sum = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (!std::isnan(logits[i])) sum += std::exp(static_cast<double>(logits[i]) - max_logit);
    }
    return static_cast<double>(max_logit) + std::log(sum);
}

/// log(softmax) of `logit` given the row's log_sum_exp(): -inf for a NaN logit, and for every token of a row that
/// has no finite logit (all -inf, or NaN), whose distribution is undefined; never NaN (#387).
float log_probability(float logit, double lse) {
    if (std::isnan(logit) || !std::isfinite(lse)) return -std::numeric_limits<float>::infinity();
    return static_cast<float>(static_cast<double>(logit) - lse);
}

/// Where kggml_llama_score() writes its rows; see kggml_llama.h.
struct ScoreOutputs {
    const kggml_llama_token * tokens;
    int32_t n_tokens;
    int32_t first_scored;
    int32_t top_k;
    const kggml_llama_token * queries;
    int32_t n_queries;
    float * token_logprobs;
    kggml_llama_token * top_tokens;
    float * top_logprobs;
    float * query_logprobs;
};

/// Writes the row of the distribution at position `position` (logits of the token before it) into `out`.
/// `order` is scratch space for the top-k selection.
void write_score_row(const float * logits, int32_t n_vocab, int32_t position, const ScoreOutputs & out,
                     std::vector<int32_t> & order) {
    const auto row = static_cast<size_t>(position - out.first_scored);
    const double lse = log_sum_exp(logits, n_vocab);
    const auto logprob = [&](kggml_llama_token token) { return log_probability(logits[token], lse); };
    if (out.token_logprobs != nullptr) {
        out.token_logprobs[row] =
            position < out.n_tokens ? logprob(out.tokens[position]) : std::numeric_limits<float>::quiet_NaN();
    }
    if (out.top_k > 0) {
        const auto k = static_cast<size_t>(out.top_k);
        order.resize(static_cast<size_t>(n_vocab));
        for (int32_t i = 0; i < n_vocab; ++i) order[static_cast<size_t>(i)] = i;
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(), ByLogit{logits});
        for (size_t j = 0; j < k; ++j) {
            out.top_tokens[row * k + j] = order[j];
            out.top_logprobs[row * k + j] = logprob(order[j]);
        }
    }
    const auto nq = static_cast<size_t>(out.n_queries);
    for (size_t q = 0; q < nq; ++q) {
        out.query_logprobs[row * nq + q] = logprob(out.queries[row * nq + q]);
    }
}

/// Starts the log-probability record of a sample from the raw `logits` (#298): the top `n` tokens (logit
/// descending, then id ascending) and their log-probabilities. Returns the log-sum-exp the chosen token's
/// log-probability is completed with once it is known.
double begin_logprob_record(const float * logits, int32_t n_vocab, int32_t n, LogprobRecord & record,
                            std::vector<int32_t> & order) {
    const double lse = log_sum_exp(logits, n_vocab);
    const auto k = static_cast<size_t>(std::min(n, n_vocab));
    order.resize(static_cast<size_t>(n_vocab));
    for (int32_t i = 0; i < n_vocab; ++i) order[static_cast<size_t>(i)] = i;
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(), ByLogit{logits});
    record.top_tokens.assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k));
    record.top_logprobs.resize(k);
    for (size_t j = 0; j < k; ++j) {
        record.top_logprobs[j] = log_probability(logits[order[j]], lse);
    }
    return lse;
}

/// llama.cpp's default DRY sequence breakers (common_params_sampling::dry_sequence_breakers).
constexpr std::array<const char *, 4> kDefaultDryBreakers = {"\n", ":", "\"", "*"};

/// Validates the #298 fields of `p` against `vocab` (see kggml_llama_sampler_create() in kggml_llama.h).
/// The #408 fields of `p` (lazy grammar triggers, grammar prefill); see kggml_llama_sampler_create().
kggml_status validate_lazy_grammar(const kggml_llama_sampler_params & p, const llama_vocab * vocab, bool has_grammar) {
    const auto invalid = [](const std::string & message) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, message.c_str());
    };
    if (p.grammar_lazy < 0 || p.grammar_lazy > 1) return invalid("grammar_lazy must be 0 or 1");
    const auto count_ok = [](int32_t n, bool has_array, int32_t max) {
        return n >= 0 && n <= max && (n == 0 || has_array);
    };
    if (!count_ok(p.n_grammar_trigger_patterns, p.grammar_trigger_patterns != nullptr,
                  KGGML_LLAMA_MAX_GRAMMAR_TRIGGERS) ||
        !count_ok(p.n_grammar_trigger_tokens, p.grammar_trigger_tokens != nullptr, KGGML_LLAMA_MAX_GRAMMAR_TRIGGERS)) {
        return invalid("n_grammar_trigger_patterns / n_grammar_trigger_tokens must be in 0..256, with a non-NULL array "
                       "when > 0");
    }
    if (!count_ok(p.n_grammar_prefill, p.grammar_prefill != nullptr, KGGML_LLAMA_MAX_GRAMMAR_PREFILL)) {
        return invalid("n_grammar_prefill must be in 0..4096, with a non-NULL array when > 0");
    }
    for (int32_t i = 0; i < p.n_grammar_trigger_patterns; ++i) {
        if (p.grammar_trigger_patterns[i] == nullptr)
            return invalid("grammar trigger pattern " + std::to_string(i) + " is NULL");
    }
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const auto in_vocab = [n_vocab](const kggml_llama_token * tokens, int32_t n) {
        return std::all_of(tokens, tokens + n, [n_vocab](kggml_llama_token t) { return t >= 0 && t < n_vocab; });
    };
    if (!in_vocab(p.grammar_trigger_tokens, p.n_grammar_trigger_tokens) ||
        !in_vocab(p.grammar_prefill, p.n_grammar_prefill)) {
        return invalid("a grammar trigger or prefill token is outside [0, " + std::to_string(n_vocab) + ")");
    }
    if (p.grammar_lazy == 1 && (!has_grammar || p.n_grammar_trigger_patterns + p.n_grammar_trigger_tokens == 0)) {
        return invalid("a lazy grammar (grammar_lazy = 1) needs a grammar and at least one trigger");
    }
    if (p.n_grammar_prefill > 0 && (!has_grammar || p.grammar_lazy == 1)) {
        return invalid("a grammar prefill needs a grammar that is not lazy");
    }
    return KGGML_STATUS_OK;
}

kggml_status validate_sampler_params(const kggml_llama_sampler_params & p, const llama_vocab * vocab,
                                     bool has_grammar) {
    const auto invalid = [](const std::string & message) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, message.c_str());
    };
    if (!std::isfinite(p.temperature) || !std::isfinite(p.top_p) || !std::isfinite(p.min_p) ||
        !std::isfinite(p.repeat_penalty) || p.repeat_penalty <= 0.0f || p.repeat_last_n < 0) {
        // repeat_last_n -1 ("the context size" in llama.cpp's CLI) is not supported: llama_sampler_init_penalties
        // clamps it to 0, an empty window that silently disables every penalty (#387).
        return invalid("temperature / top_p / min_p must be finite, repeat_penalty > 0, repeat_last_n >= 0");
    }
    if (!std::isfinite(p.frequency_penalty) || !std::isfinite(p.presence_penalty) ||
        std::fabs(p.frequency_penalty) > KGGML_LLAMA_MAX_PENALTY ||
        std::fabs(p.presence_penalty) > KGGML_LLAMA_MAX_PENALTY) {
        return invalid("frequency_penalty / presence_penalty must be in [-100, 100]");
    }
    if (p.n_logit_bias < 0 || (p.n_logit_bias > 0 && p.logit_bias == nullptr)) {
        return invalid("n_logit_bias must be >= 0, and logit_bias non-NULL when it is > 0");
    }
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    for (int32_t i = 0; i < p.n_logit_bias; ++i) {
        const kggml_llama_logit_bias & b = p.logit_bias[i];
        if (b.token < 0 || b.token >= n_vocab) {
            return invalid("logit_bias token " + std::to_string(b.token) + " out of range [0, " +
                           std::to_string(n_vocab) + ")");
        }
        if (std::isnan(b.bias) || b.bias == std::numeric_limits<float>::infinity()) {
            return invalid("logit_bias of token " + std::to_string(b.token) + " must not be NaN or +infinity");
        }
        if (has_grammar && std::isinf(b.bias) && llama_vocab_is_eog(vocab, b.token)) {
            return invalid("logit_bias bans end-of-generation token " + std::to_string(b.token) +
                           " while a grammar is set: the grammar could never complete");
        }
    }
    if (p.n_logit_bias > 1) {
        // llama.cpp adds repeated entries together, which would bypass the per-entry clamp (KGGML_LLAMA_MAX_LOGIT_BIAS).
        std::vector<kggml_llama_token> ids(static_cast<size_t>(p.n_logit_bias));
        for (int32_t i = 0; i < p.n_logit_bias; ++i) ids[static_cast<size_t>(i)] = p.logit_bias[i].token;
        std::sort(ids.begin(), ids.end());
        if (const auto dup = std::adjacent_find(ids.begin(), ids.end()); dup != ids.end()) {
            return invalid("logit_bias lists token " + std::to_string(*dup) + " more than once");
        }
    }
    if (!std::isfinite(p.dry_multiplier) || p.dry_multiplier < 0.0f || !std::isfinite(p.dry_base)) {
        return invalid("dry_multiplier must be finite and >= 0, dry_base finite");
    }
    if (p.dry_multiplier != 0.0f && p.dry_base < 1.0f) return invalid("dry_base must be >= 1 when DRY is on");
    if (p.dry_allowed_length < 0 || p.dry_penalty_last_n < 0) {
        return invalid("dry_allowed_length and dry_penalty_last_n must be >= 0");
    }
    if (p.n_dry_sequence_breakers < 0 || p.n_dry_sequence_breakers > KGGML_LLAMA_MAX_DRY_SEQUENCE_BREAKERS ||
        (p.n_dry_sequence_breakers > 0 && p.dry_sequence_breakers == nullptr)) {
        return invalid("n_dry_sequence_breakers must be in 0..64, and dry_sequence_breakers non-NULL when it is > 0");
    }
    for (int32_t i = 0; i < p.n_dry_sequence_breakers; ++i) {
        const char * breaker = p.dry_sequence_breakers[i];
        if (breaker == nullptr || breaker[0] == '\0') {
            return invalid("DRY sequence breaker " + std::to_string(i) + " is NULL or empty");
        }
    }
    if (!std::isfinite(p.xtc_probability) || p.xtc_probability < 0.0f || p.xtc_probability > 1.0f ||
        !std::isfinite(p.xtc_threshold)) {
        return invalid("xtc_probability must be in [0, 1], xtc_threshold finite");
    }
    if (p.xtc_probability > 0.0f && (p.xtc_threshold <= 0.0f || p.xtc_threshold > 0.5f)) {
        return invalid("xtc_threshold must be in (0, 0.5] when XTC is on");
    }
    if (!std::isfinite(p.typical_p) || p.typical_p <= 0.0f || p.typical_p > 1.0f) {
        return invalid("typical_p must be in (0, 1]");
    }
    if (!std::isfinite(p.top_n_sigma)) return invalid("top_n_sigma must be finite");
    if (!std::isfinite(p.dynatemp_range) || p.dynatemp_range < 0.0f || !std::isfinite(p.dynatemp_exponent) ||
        p.dynatemp_exponent <= 0.0f) {
        return invalid("dynatemp_range must be finite and >= 0, dynatemp_exponent finite and > 0");
    }
    if (p.mirostat < KGGML_LLAMA_MIROSTAT_OFF || p.mirostat > KGGML_LLAMA_MIROSTAT_V2) {
        return invalid("mirostat must be 0 (off), 1 or 2, was " + std::to_string(p.mirostat));
    }
    if (p.mirostat != KGGML_LLAMA_MIROSTAT_OFF) {
        if (!std::isfinite(p.mirostat_tau) || p.mirostat_tau <= 0.0f || !std::isfinite(p.mirostat_eta) ||
            p.mirostat_eta <= 0.0f) {
            return invalid("mirostat_tau and mirostat_eta must be finite and > 0 when mirostat is on");
        }
        if (p.temperature <= 0.0f) return invalid("mirostat needs temperature > 0 (greedy decoding was requested)");
    }
    if (p.n_top_logprobs < 0 || p.n_top_logprobs > KGGML_LLAMA_MAX_TOP_LOGPROBS) {
        return invalid("n_top_logprobs must be in 0..20, was " + std::to_string(p.n_top_logprobs));
    }
    return validate_lazy_grammar(p, vocab, has_grammar);
}

/// Largest finite logit-bias magnitude (kggml_llama.h, KGGML_LLAMA_MAX_LOGIT_BIAS).
constexpr float kMaxLogitBias = KGGML_LLAMA_MAX_LOGIT_BIAS;
/// Smallest effective repeat penalty (kggml_llama.h, KGGML_LLAMA_MIN_REPEAT_PENALTY).
constexpr float kMinRepeatPenalty = KGGML_LLAMA_MIN_REPEAT_PENALTY;

/// Longest repetition / DRY window (kggml_llama.h): llama.cpp allocates the whole window up front.
constexpr int32_t kMaxPenaltyWindow = KGGML_LLAMA_MAX_PENALTY_LAST_N;

/// Locally typical sampling over the candidates that have a probability: llama.cpp's sampler computes the entropy as a
/// sum of p * log(p), which is NaN once a candidate has p = 0 (a grammar, a -INFINITY logit bias, top-n-sigma, or a
/// logit so low that its softmax underflows), and then keeps an arbitrary set.
struct TypicalSampler {
    llama_sampler * typical;
};

const TypicalSampler * typical_of(const llama_sampler * sampler) {
    return static_cast<const TypicalSampler *>(sampler->ctx);
}

/// Removes the candidates whose softmax probability is 0; keeps `arr` as it is when none has a probability.
void drop_impossible(llama_token_data_array & arr) {
    float max_logit = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < arr.size; ++i) max_logit = std::max(max_logit, rank_of(arr.data[i].logit));
    if (!std::isfinite(max_logit)) return;
    float sum = 0.0f;
    for (size_t i = 0; i < arr.size; ++i) sum += std::exp(rank_of(arr.data[i].logit) - max_logit);
    llama_token_data * const end = std::remove_if(arr.data, arr.data + arr.size, [&](const llama_token_data & c) {
        return !(std::exp(rank_of(c.logit) - max_logit) / sum > 0.0f);
    });
    arr.size = static_cast<size_t>(end - arr.data);
}

llama_sampler_i typical_interface() {
    llama_sampler_i iface{};
    iface.name = [](const llama_sampler * s) { return llama_sampler_name(typical_of(s)->typical); };
    iface.apply = [](llama_sampler * s, llama_token_data_array * arr) {
        drop_impossible(*arr);
        llama_sampler_apply(typical_of(s)->typical, arr);
    };
    iface.clone = [](const llama_sampler * s) -> llama_sampler * {
        auto owned = std::make_unique<TypicalSampler>(TypicalSampler{llama_sampler_clone(typical_of(s)->typical)});
        return llama_sampler_init(s->iface, owned.release());
    };
    iface.free = [](llama_sampler * s) {
        const std::unique_ptr<TypicalSampler> owned(static_cast<TypicalSampler *>(s->ctx));
        llama_sampler_free(owned->typical);
    };
    return iface;
}

/// llama_sampler_init_typical(p, 1) behind drop_impossible().
llama_sampler * init_typical(float p) {
    static llama_sampler_i iface = typical_interface(); // llama.cpp takes a non-const pointer
    auto owned = std::make_unique<TypicalSampler>(TypicalSampler{llama_sampler_init_typical(p, 1)});
    return llama_sampler_init(&iface, owned.release());
}

/// Adds the enabled samplers of `p` to `chain` in the order of kggml_llama_sampler_create() (kggml_llama.h).
void build_sampler_chain(llama_sampler * chain, const kggml_llama_sampler_params & p, const llama_vocab * vocab) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t repeat_last_n = std::min(p.repeat_last_n, kMaxPenaltyWindow);
    const int32_t dry_last_n = std::min(p.dry_penalty_last_n, kMaxPenaltyWindow);
    if (p.n_logit_bias > 0) {
        // Sorted by token id (ids are distinct: validated), so the chain does not depend on the caller's order.
        std::vector<llama_logit_bias> biases(static_cast<size_t>(p.n_logit_bias));
        for (int32_t i = 0; i < p.n_logit_bias; ++i) {
            // Finite biases are clamped (a -INFINITY ban stays): llama.cpp's bucket sort converts each logit to an
            // int before clamping it, so a huge positive logit would land in the lowest bucket (#298).
            const float bias = std::isinf(p.logit_bias[i].bias)
                                   ? p.logit_bias[i].bias
                                   : std::clamp(p.logit_bias[i].bias, -kMaxLogitBias, kMaxLogitBias);
            biases[static_cast<size_t>(i)] = llama_logit_bias{p.logit_bias[i].token, bias};
        }
        std::sort(biases.begin(), biases.end(),
                  [](const llama_logit_bias & a, const llama_logit_bias & b) { return a.token < b.token; });
        llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(n_vocab, p.n_logit_bias, biases.data()));
    }
    const bool penalties = p.repeat_penalty != 1.0f || p.frequency_penalty != 0.0f || p.presence_penalty != 0.0f;
    if (penalties && repeat_last_n != 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(n_vocab, repeat_last_n,
                                                                    std::max(p.repeat_penalty, kMinRepeatPenalty),
                                                                    p.frequency_penalty, p.presence_penalty));
    }
    if (p.dry_multiplier != 0.0f && dry_last_n != 0) {
        std::vector<std::string> copies;
        if (p.dry_sequence_breakers == nullptr) {
            copies.assign(kDefaultDryBreakers.begin(), kDefaultDryBreakers.end());
        } else {
            copies.assign(p.dry_sequence_breakers, p.dry_sequence_breakers + p.n_dry_sequence_breakers);
        }
        std::vector<const char *> breakers;
        breakers.reserve(copies.size());
        for (const auto & b : copies) breakers.push_back(b.c_str());
        llama_sampler_chain_add(chain, llama_sampler_init_dry(vocab, p.dry_multiplier, p.dry_base, p.dry_allowed_length,
                                                              dry_last_n, breakers.data(), breakers.size()));
    }
    if (p.temperature <= 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        return;
    }
    if (p.mirostat != KGGML_LLAMA_MIROSTAT_OFF) {
        llama_sampler_chain_add(chain, llama_sampler_init_temp(p.temperature));
        if (p.mirostat == KGGML_LLAMA_MIROSTAT_V1) {
            constexpr int32_t kMirostatM = 100; // llama.cpp's common_sampler_init()
            llama_sampler_chain_add(
                chain, llama_sampler_init_mirostat(n_vocab, p.seed, p.mirostat_tau, p.mirostat_eta, kMirostatM));
        } else {
            llama_sampler_chain_add(chain, llama_sampler_init_mirostat_v2(p.seed, p.mirostat_tau, p.mirostat_eta));
        }
        return;
    }
    if (p.top_n_sigma > 0.0f) llama_sampler_chain_add(chain, llama_sampler_init_top_n_sigma(p.top_n_sigma));
    if (p.top_k > 0) llama_sampler_chain_add(chain, llama_sampler_init_top_k(p.top_k));
    if (p.typical_p < 1.0f) llama_sampler_chain_add(chain, init_typical(p.typical_p));
    if (p.top_p < 1.0f) llama_sampler_chain_add(chain, llama_sampler_init_top_p(p.top_p, 1));
    if (p.min_p > 0.0f) llama_sampler_chain_add(chain, llama_sampler_init_min_p(p.min_p, 1));
    if (p.xtc_probability > 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_xtc(p.xtc_probability, p.xtc_threshold, 1, p.seed));
    }
    if (p.dynatemp_range != 0.0f) {
        llama_sampler_chain_add(chain,
                                llama_sampler_init_temp_ext(p.temperature, p.dynatemp_range, p.dynatemp_exponent));
    } else {
        llama_sampler_chain_add(chain, llama_sampler_init_temp(p.temperature));
    }
    llama_sampler_chain_add(chain, llama_sampler_init_dist(p.seed));
}

/// kggml_llama_sampler_accept() for one token (validated); see kggml_llama.h.
kggml_status accept_token(kggml_llama_sampler * sampler, kggml_llama_token token, int32_t apply_grammar) {
    const int32_t n_vocab = llama_vocab_n_tokens(sampler->vocab);
    if (token < 0 || token >= n_vocab) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    ("token " + std::to_string(token) + " out of range [0, " + std::to_string(n_vocab) + ")").c_str());
    }
    if (apply_grammar != 0 && sampler->grammar != nullptr) {
        // Probe first: accepting a token the grammar rejects would throw (or abort for EOG) inside llama.cpp.
        llama_token_data probe{token, 0.0f, 0.0f};
        llama_token_data_array arr{&probe, 1, -1, false};
        llama_sampler_apply(sampler->grammar, &arr);
        if (!std::isfinite(probe.logit)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("token " + std::to_string(token) + " is not admitted by the grammar").c_str());
        }
        llama_sampler_accept(sampler->grammar, token);
    }
    llama_sampler_accept(sampler->chain, token);
    return KGGML_STATUS_OK;
}

/// Whether `grammar` parses and defines `root`. llama.cpp only checks that the grammar mentions its root: a symbol that
/// only a later redefined rule referred to has no rule, and llama_grammar_init_impl() would read past the rule list.
bool defines_root(const llama_vocab * vocab, const char * grammar, const char * root) {
    llama_grammar_parser parser(vocab);
    if (!parser.parse(grammar)) return false;
    const auto symbol = parser.symbol_ids.find(root);
    return symbol != parser.symbol_ids.end() && symbol->second < parser.rules.size();
}

/// Accepts the sampler's grammar prefill (#408) into its grammar: INVALID_ARGUMENT when the grammar does not admit it.
kggml_status prefill_grammar(kggml_llama_sampler & sampler) {
    if (sampler.grammar == nullptr) return KGGML_STATUS_OK;
    for (const llama_token token : sampler.grammar_prefill) {
        llama_token_data probe{token, 0.0f, 0.0f};
        llama_token_data_array arr{&probe, 1, -1, false};
        llama_sampler_apply(sampler.grammar, &arr);
        if (!std::isfinite(probe.logit)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("the grammar does not admit its prefill token " + std::to_string(token)).c_str());
        }
        llama_sampler_accept(sampler.grammar, token);
    }
    return KGGML_STATUS_OK;
}

/// The scoring loop of kggml_llama_score() (arguments validated there): decodes `tokens` from position 0 in slices of
/// at most llama_n_batch() tokens and at most context->n_outputs_max output rows (#395: llama.cpp aborts on a call over
/// its n_outputs_max), with logits for every token from first_scored - 1 on, and writes each row as soon as its batch
/// is processed (the next batch overwrites the logits).
kggml_status score_tokens(kggml_llama_context * context, int32_t seq_id, const ScoreOutputs & out) {
    context->logits_valid = false;
    // The whole sequence (p0 = p1 = -1): supported by every memory type, unlike a partial removal.
    const bool emptied = [&] {
        const ComputeLock lock = memory_lock(context);
        return llama_memory_seq_rm(llama_get_memory(context->ctx), seq_id, -1, -1);
    }();
    if (!emptied) return fail(KGGML_STATUS_NATIVE_FAILURE, "llama_memory_seq_rm could not clear the sequence");
    const int32_t n_vocab = llama_vocab_n_tokens(context->owner->vocab);
    const auto n_batch = static_cast<int32_t>(llama_n_batch(context->ctx));
    const int32_t first_output = out.first_scored - 1;
    llama_batch_ext * batch = context->batch;
    std::vector<int32_t> order;
    std::vector<int32_t> output_index; // batch index of each output token of the current slice
    const auto max_outputs = static_cast<int32_t>(context->n_outputs_max);
    for (int32_t start = 0, n = 0; start < out.n_tokens; start += n) {
        if (abort_requested(context)) {
            return fail(KGGML_STATUS_CANCELLED, "score cancelled");
        }
        // Tokens before first_output produce no row: the slice may reach max_outputs tokens past them.
        const int32_t output_limit = std::max(start, first_output) - start + max_outputs;
        n = std::min({n_batch, output_limit, out.n_tokens - start});
        llama_batch_ext_clear(batch);
        output_index.clear();
        for (int32_t i = 0; i < n; ++i) {
            const llama_pos pos = start + i;
            const int32_t idx = llama_batch_ext_add_token(batch, seq_id, out.tokens[pos]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) {
                return fail(KGGML_STATUS_NATIVE_FAILURE,
                            ("llama_batch_ext rejected token " + std::to_string(pos) + " (" + std::to_string(idx) + ")")
                                .c_str());
            }
            if (pos >= first_output) {
                if (!llama_batch_ext_set_output_logits(batch, idx, true)) {
                    return fail(KGGML_STATUS_NATIVE_FAILURE, "llama_batch_ext_set_output_logits failed");
                }
                output_index.push_back(idx);
            }
        }
        if (const auto s = process_batch(context, batch); s != KGGML_STATUS_OK) return s;
        int32_t position = std::max(start, first_output) + 1; // the token the first output's logits predict
        for (const int32_t idx : output_index) {
            const float * logits = llama_get_logits_ith(context->ctx, idx);
            if (logits == nullptr) return fail(KGGML_STATUS_NATIVE_FAILURE, "llama_get_logits_ith returned NULL");
            write_score_row(logits, n_vocab, position++, out, order);
        }
    }
    context->logits_valid = true;
    context->outputs_count = 0; // the rows were written out; only idx = -1 samples the last one
    // llama_decode() applied any pending K rotation (#387).
    context->shift_pending = false;
    return KGGML_STATUS_OK;
}

/// Rounds the batch sizes of an embeddings context up to a multiple of its sequence count, and n_ctx to at least one
/// batch. llama.cpp reserves its worst-case graph with min(n_ctx, n_ubatch) tokens rounded up to such a multiple but
/// with the output count not rounded, and aborts the process on the mismatch with mean pooling (graph_reserve()).
void align_batch_to_sequences(llama_context_params & params) {
    const uint32_t n_seqs = params.n_seq_max;
    const auto align = [n_seqs](uint32_t n) { return (n + n_seqs - 1) / n_seqs * n_seqs; };
    params.n_ubatch = align(params.n_ubatch);
    params.n_batch = std::max(align(params.n_batch), params.n_ubatch);
    params.n_ctx = std::max(params.n_ctx, params.n_batch);
    if (params.n_outputs_max != 0) params.n_outputs_max = std::max(params.n_outputs_max, params.n_batch);
}

/// The arguments of kggml_llama_embed_batch() after its NULL checks: sequence lengths that add up to `n_tokens`, one
/// batch (and, pooled, one micro-batch) of known tokens.
kggml_status check_embed_batch(const kggml_llama_context * context, const kggml_llama_token * tokens, int32_t n_tokens,
                               const int32_t * seq_lengths, int32_t n_seqs) {
    if (static_cast<uint32_t>(n_seqs) > context->n_seq_max) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, (std::to_string(n_seqs) + " sequences exceed n_seq_max (" +
                                                    std::to_string(context->n_seq_max) + ")")
                                                       .c_str());
    }
    int64_t total = 0;
    for (int32_t s = 0; s < n_seqs; ++s) {
        if (seq_lengths[s] <= 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("sequence " + std::to_string(s) + " has no tokens").c_str());
        }
        if (const auto status = check_positions(context->owner, 0, seq_lengths[s], "sequence " + std::to_string(s));
            status != KGGML_STATUS_OK) {
            return status;
        }
        total += seq_lengths[s];
    }
    if (total != n_tokens) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("seq_lengths add up to " + std::to_string(total) +
                                                    ", not n_tokens (" + std::to_string(n_tokens) + ")")
                                                       .c_str());
    }
    const auto n_batch = static_cast<int32_t>(llama_n_batch(context->ctx));
    if (n_tokens > n_batch) {
        return fail(
            KGGML_STATUS_INVALID_ARGUMENT,
            (std::to_string(n_tokens) + " tokens do not fit one batch (n_batch " + std::to_string(n_batch) + ")")
                .c_str());
    }
    if (const auto s = check_pooled_micro_batch(context, n_tokens); s != KGGML_STATUS_OK) return s;
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (const auto s = check_token(context->owner, tokens[i]); s != KGGML_STATUS_OK) return s;
    }
    return KGGML_STATUS_OK;
}

/// The decode of kggml_llama_embed_batch() (arguments validated there): one batch, sequence s at positions 0 .. of its
/// own sequence id, in a memory cleared first.
kggml_status embed_sequences(kggml_llama_context * context, const kggml_llama_token * tokens,
                             const int32_t * seq_lengths, int32_t n_seqs) {
    context->logits_valid = false;
    context->outputs_first = 0;
    context->outputs_count = 0;
    context->seq_outputs.clear();
    if (abort_requested(context)) return fail(KGGML_STATUS_CANCELLED, "decode cancelled");
    {
        const ComputeLock lock = memory_lock(context);
        llama_memory_clear(llama_get_memory(context->ctx), /*data=*/false);
    }
    context->shift_pending = false;
    llama_batch_ext * batch = context->batch;
    llama_batch_ext_clear(batch);
    std::vector<int32_t> last(static_cast<size_t>(n_seqs));
    int32_t next = 0;
    for (int32_t s = 0; s < n_seqs; ++s) {
        for (llama_pos pos = 0; pos < seq_lengths[s]; ++pos, ++next) {
            const int32_t idx = llama_batch_ext_add_token(batch, s, tokens[next]);
            // Every token is an output: llama.cpp overrides a partial selection in an embeddings context (and warns).
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
                !llama_batch_ext_set_output_embd(batch, idx, true)) {
                return fail(KGGML_STATUS_NATIVE_FAILURE, ("llama_batch_ext rejected token " + std::to_string(next) +
                                                          " (" + std::to_string(idx) + ")")
                                                             .c_str());
            }
            last[static_cast<size_t>(s)] = idx;
        }
    }
    if (const auto s = process_batch(context, batch); s != KGGML_STATUS_OK) return s;
    context->seq_outputs = std::move(last);
    context->logits_valid = true;
    return KGGML_STATUS_OK;
}

/// The arguments of kggml_llama_decode_batch() after its NULL checks: known tokens and sequences, one batch, no more
/// outputs than the context reserved rows for (llama.cpp aborts the process above that).
kggml_status check_decode_batch(const kggml_llama_context * context, const kggml_llama_token * tokens,
                                const int32_t * seq_ids, const int32_t * outputs, int32_t n_tokens) {
    const auto n_batch = static_cast<int32_t>(llama_n_batch(context->ctx));
    if (n_tokens > n_batch) {
        return fail(
            KGGML_STATUS_INVALID_ARGUMENT,
            (std::to_string(n_tokens) + " tokens do not fit one batch (n_batch " + std::to_string(n_batch) + ")")
                .c_str());
    }
    uint32_t n_outputs = 0;
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (const auto s = check_token(context->owner, tokens[i]); s != KGGML_STATUS_OK) return s;
        if (const auto s = check_seq(context, seq_ids[i]); s != KGGML_STATUS_OK) return s;
        if (outputs[i] != 0) ++n_outputs;
    }
    if (n_outputs > context->n_outputs_max) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, (std::to_string(n_outputs) + " outputs exceed n_outputs_max (" +
                                                    std::to_string(context->n_outputs_max) + ")")
                                                       .c_str());
    }
    return KGGML_STATUS_OK;
}

/// The decode of kggml_llama_decode_batch() (arguments validated there): one batch, each token at the next position of
/// its sequence. `ends` holds the first free position of every sequence.
kggml_status decode_sequences(kggml_llama_context * context, const kggml_llama_token * tokens, const int32_t * seq_ids,
                              const int32_t * outputs, int32_t n_tokens, std::vector<llama_pos> ends) {
    context->logits_valid = false;
    context->seq_outputs.clear();
    context->batch_outputs.clear();
    context->outputs_first = 0;
    context->outputs_count = 0;
    if (abort_requested(context)) return fail(KGGML_STATUS_CANCELLED, "decode cancelled");
    llama_batch_ext * batch = context->batch;
    llama_batch_ext_clear(batch);
    std::vector<int32_t> rows;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const llama_pos pos = ends[static_cast<size_t>(seq_ids[i])]++;
        const int32_t idx = llama_batch_ext_add_token(batch, seq_ids[i], tokens[i]);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
            (outputs[i] != 0 && !llama_batch_ext_set_output_logits(batch, idx, true))) {
            return fail(
                KGGML_STATUS_NATIVE_FAILURE,
                ("llama_batch_ext rejected token " + std::to_string(i) + " (" + std::to_string(idx) + ")").c_str());
        }
        if (outputs[i] != 0) rows.push_back(idx);
    }
    if (const auto s = process_batch(context, batch); s != KGGML_STATUS_OK) return s;
    context->logits_valid = !rows.empty();
    context->outputs_count = static_cast<int32_t>(rows.size());
    context->batch_outputs = std::move(rows);
    return KGGML_STATUS_OK;
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
/// kggml_llama_test_warmup_mode(): 0 = warm up GPU contexts only, 1 = every context, 2 = every context and fail.
std::atomic<int32_t> g_warmup_mode{0};
#endif

/// Logs `message` at warning level through ggml's logger (logcat on Android, stderr elsewhere).
void log_warn(const std::string & message) {
    ggml_log_callback callback = nullptr;
    void * user_data = nullptr;
    ggml_log_get(&callback, &user_data);
    if (callback != nullptr) {
        callback(GGML_LOG_LEVEL_WARN, message.c_str(), user_data);
    }
}

/// Batch widths the load-time warm-up decodes (see warm_up()).
constexpr std::array<int32_t, 9> kWarmupWidths = {1, 2, 3, 4, 5, 6, 7, 8, 64};
constexpr int32_t kWarmupMaxTokens = 64;

bool should_warm_up(const kggml_llama_model * model) {
    // Encoder-only models (encoder-decoder ones get no context) have no generation decodes to warm up.
    if (llama_model_has_encoder(model->model)) return false;
#if defined(KGGML_LLAMA_TEST_HOOKS)
    if (g_warmup_mode.load(std::memory_order_relaxed) != 0) return true;
#endif
    return model->uses_gpu;
}

/// Load-time warm-up of a GPU context (#223): decodes BOS tokens at several batch widths and clears the memory, so
/// the backend builds the compute pipelines generation and prompt processing use now. ggml's GPU backends create
/// pipelines lazily on first use, and one the driver cannot build (Vulkan createComputePipeline on Adreno) would
/// otherwise fail the first generation instead of the load. Widths 1-8 reach the matrix-vector kernels (one variant
/// per column count: generation, prompt tails), min(64, n_ubatch) the matrix-matrix ones (prompt prefill). Returns an
/// empty string on success, else why it failed. The context is left empty: memory cleared, no logits, no abort polls.
std::string warm_up(kggml_llama_context * context) {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    if (g_warmup_mode.load(std::memory_order_relaxed) == 2) {
        return "injected warm-up failure (test hook)";
    }
#endif
    const llama_vocab * vocab = context->owner->vocab;
    llama_token token = llama_vocab_bos(vocab);
    if (token < 0 || token >= llama_vocab_n_tokens(vocab)) token = 0;
    const std::vector<llama_token> tokens(kWarmupMaxTokens, token);
    const int32_t limit =
        std::min({static_cast<int32_t>(llama_n_ubatch(context->ctx)), usable_positions(context), kWarmupMaxTokens});
    std::string why;
    int32_t done = 0;
    try {
        for (const int32_t width : kWarmupWidths) {
            const int32_t n = std::min(width, limit);
            if (n <= done) break;
            done = n;
            clear_memory_data(context);
            if (decode_tokens(context, tokens.data(), n, 0, 0, DecodeOutputs::LAST) != KGGML_STATUS_OK) {
                why = "decode failed (" + std::to_string(n) + " tokens): " + last_error();
                break;
            }
        }
        clear_memory_data(context);
    } catch (const std::exception & e) {
        // e.g. ggml-vulkan's vk::SystemError from a pipeline the driver cannot build; the context is discarded.
        why = std::string("decode threw (") + std::to_string(done) + " tokens): " + e.what();
    }
    context->logits_valid = false;
    context->abort_polls.store(0, std::memory_order_relaxed);
    return why;
}

// ---- Model sources (#418) ----------------------------------------------------------------------------------

/// Where kggml_llama_model_load*() reads the model from; used only during the load.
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
    /// Finds what can be reported better than llama.cpp does, which returns NULL for every failure.
    virtual kggml_status prepare() = 0;
    /// NULL when llama.cpp rejects the model; `problem` holds the reason when it is known.
    virtual llama_model * load(const llama_model_params & params, source::Result & problem) = 0;
};

/// A model file opened by llama.cpp.
class PathInput final : public ModelInput {
public:
    explicit PathInput(const char * path) : path_(path), name_(std::string("'") + path + "'") {}

    [[nodiscard]] const std::string & name() const override { return name_; }
    kggml_status prepare() override {
        std::FILE * f = std::fopen(path_, "rb");
        if (f == nullptr) {
            return fail(KGGML_STATUS_MODEL_LOAD_FAILED, ("cannot open model file " + name_).c_str());
        }
        // Read-only existence probe: a failing fclose() cannot lose data.
        static_cast<void>(std::fclose(f));
        return KGGML_STATUS_OK;
    }
    llama_model * load(const llama_model_params & params, source::Result & /*problem*/) override {
        return llama_model_load_from_file(path_, params);
    }

private:
    const char * path_;
    std::string name_;
};

/// A descriptor range or a buffer.
class ReaderInput final : public ModelInput {
public:
    ReaderInput(source::ModelReader & reader, std::string name) : reader_(&reader), name_(std::move(name)) {}

    [[nodiscard]] const std::string & name() const override { return name_; }
    kggml_status prepare() override {
        const source::Result r = check_gguf(*reader_, name_, layout_);
        return r.ok() ? KGGML_STATUS_OK : fail(r.status, r.message.c_str());
    }
    llama_model * load(const llama_model_params & params, source::Result & problem) override {
        return load_from_reader(*reader_, name_, layout_, params, problem);
    }

private:
    source::ModelReader * reader_;
    std::string name_;
    GgufLayout layout_;
};

/// Loads `input`'s model with validated parameters `p`: kggml_llama_model_load() / _from_fd() / _from_buffer().
kggml_status load_model(ModelInput & input, const kggml_llama_model_params & p, kggml_llama_model ** out_model) {
    auto model = std::make_unique<kggml_llama_model>();
    const kggml_status rt = kggml_runtime_init();
    if (rt != KGGML_STATUS_OK) {
        return fail(rt, (std::string("kggml_runtime_init failed: ") + kggml_runtime_last_error()).c_str());
    }
    model->holds_runtime_ref = true;

    ResolvedDevices resolved;
    if (const auto s = resolve_devices(p, resolved); s != KGGML_STATUS_OK) return s;

    if (const auto s = input.prepare(); s != KGGML_STATUS_OK) return s;
    llama_model_params mparams = llama_model_default_params();
    mparams.devices = resolved.devices.data(); // decided before the model (and any backend buffer) exists
    mparams.n_gpu_layers = resolved.n_gpu_layers;
    mparams.split_mode = LLAMA_SPLIT_MODE_NONE;
    // Index into `devices`; -1 (CPU) makes llama.cpp drop every device, so nothing is ever offloaded.
    mparams.main_gpu = p.backend == KGGML_BACKEND_CPU ? -1 : 0;
    if (p.use_mmap != 0 && p.use_mlock != 0) {
        mparams.load_mode = LLAMA_LOAD_MODE_MMAP_MLOCK;
    } else if (p.use_mmap != 0) {
        mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    } else if (p.use_mlock != 0) {
        mparams.load_mode = LLAMA_LOAD_MODE_MLOCK;
    } else {
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    }
    mparams.vocab_only = p.vocab_only != 0;

    ProgressBridge bridge{p.progress_callback, p.progress_user_data};
    if (p.progress_callback != nullptr) {
        mparams.progress_callback = progress_trampoline;
        mparams.progress_callback_user_data = &bridge;
    }

    source::Result problem;
    model->backend = p.backend; // before the load: the ComputeLock depends on it
    {
        const ComputeLock lock(model.get());
        model->model = input.load(mparams, problem);
    }
    if (model->model == nullptr) {
        if (bridge.cancelled) {
            return fail(KGGML_STATUS_CANCELLED, "model load cancelled by the progress callback");
        }
        if (!problem.ok()) return fail(problem.status, problem.message.c_str());
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                    ("llama.cpp could not load model " + input.name() + " (invalid or unsupported GGUF)").c_str());
    }
    model->vocab = llama_model_get_vocab(model->model);
    if (model->vocab == nullptr) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED, "model has no vocabulary");
    }
    model->uses_gpu = p.backend != KGGML_BACKEND_CPU;
    model->edits_use_backend = kggml::llama::edits_use_backend(model->model);
    *out_model = model.release();
    return KGGML_STATUS_OK;
}

} // namespace
} // namespace kggml::llama

using kggml::llama::fail;
using kggml::llama::guarded;

extern "C" {

// ---------------------------------------------------------------------------------------------------------
// Versions
// ---------------------------------------------------------------------------------------------------------

KGGML_LLAMA_API const char * kggml_llama_version(void) {
    return KGGML_LLAMA_VERSION_STRING;
}

KGGML_LLAMA_API const char * kggml_llama_upstream_version(void) {
    return KGGML_LLAMA_UPSTREAM_VERSION;
}

KGGML_LLAMA_API const char * kggml_llama_upstream_commit(void) {
    return KGGML_LLAMA_UPSTREAM_COMMIT;
}

KGGML_LLAMA_API const char * kggml_llama_system_info(void) {
    try {
        // Needs no init, but on Android the CPU backend is a module the runtime registers first (issue #159);
        // without it the CPU features are missing. No-op where the CPU backend is linked; idempotent.
        (void) kggml_runtime_load_cpu_backend();
        const char * info = llama_print_system_info();
        return info != nullptr ? info : "";
    } catch (...) {
        return "";
    }
}

// ---------------------------------------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------------------------------------

KGGML_LLAMA_API kggml_status kggml_llama_model_default_params(kggml_llama_model_params * params) {
    return guarded(__func__, [&] {
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        *params = kggml::llama::default_model_params();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_model_load(const char * model_path, const kggml_llama_model_params * params,
                                                    kggml_llama_model ** out_model) {
    return guarded(__func__, [&] {
        if (out_model == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_model is NULL");
        *out_model = nullptr;
        if (model_path == nullptr || model_path[0] == '\0') {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "model_path is NULL or empty");
        }
        const kggml_llama_model_params p = params != nullptr ? *params : kggml::llama::default_model_params();
        if (const auto s = kggml::llama::validate_model_params(p); s != KGGML_STATUS_OK) return s;
        kggml::llama::PathInput input(model_path);
        return kggml::llama::load_model(input, p, out_model);
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_model_load_from_fd(int32_t fd, int64_t offset, int64_t length,
                                                            const kggml_llama_model_params * params,
                                                            kggml_llama_model ** out_model) {
    return guarded(__func__, [&] {
        if (out_model == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_model is NULL");
        *out_model = nullptr;
        const kggml_llama_model_params p = params != nullptr ? *params : kggml::llama::default_model_params();
        if (const auto s = kggml::llama::validate_model_params(p); s != KGGML_STATUS_OK) return s;
        kggml::source::ModelReader reader;
        if (const auto r = kggml::source::ModelReader::open_fd(fd, offset, length, reader); !r.ok()) {
            return fail(r.status, r.message.c_str());
        }
        kggml::llama::ReaderInput input(reader, "file descriptor " + std::to_string(fd) + " at offset " +
                                                    std::to_string(offset));
        return kggml::llama::load_model(input, p, out_model);
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_model_load_from_buffer(const void * data, size_t size,
                                                                const kggml_llama_model_params * params,
                                                                kggml_llama_model ** out_model) {
    return guarded(__func__, [&] {
        if (out_model == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_model is NULL");
        *out_model = nullptr;
        const kggml_llama_model_params p = params != nullptr ? *params : kggml::llama::default_model_params();
        if (const auto s = kggml::llama::validate_model_params(p); s != KGGML_STATUS_OK) return s;
        kggml::source::ModelReader reader;
        if (const auto r = kggml::source::ModelReader::open_memory(data, size, reader); !r.ok()) {
            return fail(r.status, r.message.c_str());
        }
        kggml::llama::ReaderInput input(reader, "in memory (" + std::to_string(size) + " bytes)");
        return kggml::llama::load_model(input, p, out_model);
    });
}

KGGML_LLAMA_API void kggml_llama_model_free(kggml_llama_model * model) {
    try {
        delete model;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
        // llama_model_free never throws in practice; never let anything escape.
    }
}

KGGML_LLAMA_API kggml_status kggml_llama_model_get_info(const kggml_llama_model * model,
                                                        kggml_llama_model_info * out_info) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_model(model); s != KGGML_STATUS_OK) return s;
        if (out_info == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_info is NULL");
        kggml_llama_model_info info{};
        info.n_vocab = llama_vocab_n_tokens(model->vocab);
        info.n_ctx_train = llama_model_n_ctx_train(model->model);
        info.n_embd = llama_model_n_embd_out(model->model);
        info.n_layer = llama_model_n_layer(model->model);
        info.has_encoder = llama_model_has_encoder(model->model) ? 1 : 0;
        info.has_decoder = llama_model_has_decoder(model->model) ? 1 : 0;
        info.backend = model->backend;
        info.uses_gpu = model->uses_gpu ? 1 : 0;
        info.size_bytes = llama_model_size(model->model);
        info.n_params = llama_model_n_params(model->model);
        info.bos = llama_vocab_bos(model->vocab);
        info.eos = llama_vocab_eos(model->vocab);
        info.n_pos_max = kggml::llama::position_limit(model);
        *out_info = info;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_model_desc(const kggml_llama_model * model, char * buffer, size_t capacity,
                                                    size_t * out_length) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_model(model); s != KGGML_STATUS_OK) return s;
        if (out_length == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_length is NULL");
        char tmp[256];
        const int32_t n = llama_model_desc(model->model, tmp, sizeof(tmp));
        if (n < 0) return fail(KGGML_STATUS_NATIVE_FAILURE, "llama_model_desc failed");
        const size_t len = std::min(static_cast<size_t>(n), sizeof(tmp) - 1);
        *out_length = len;
        if (buffer != nullptr && capacity > 0) {
            const size_t copied = std::min(len, capacity - 1);
            std::memcpy(buffer, tmp, copied);
            buffer[copied] = '\0';
        }
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API int32_t kggml_llama_token_is_eog(const kggml_llama_model * model, kggml_llama_token token) {
    try {
        if (model == nullptr || model->vocab == nullptr) return 0;
        if (token < 0 || token >= llama_vocab_n_tokens(model->vocab)) return 0;
        return llama_vocab_is_eog(model->vocab, token) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

KGGML_LLAMA_API kggml_status kggml_llama_tokenize(const kggml_llama_model * model, const char * text, size_t text_len,
                                                  int32_t add_special, int32_t parse_special,
                                                  kggml_llama_token * out_tokens, int32_t capacity,
                                                  int32_t * out_count) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_model(model); s != KGGML_STATUS_OK) return s;
        if (out_count == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_count is NULL");
        if (capacity < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "capacity must be >= 0");
        if (text == nullptr && text_len > 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "text is NULL");
        if (text_len > static_cast<size_t>(INT32_MAX)) return fail(KGGML_STATUS_INVALID_ARGUMENT, "text too long");
        const char * t = text != nullptr ? text : "";
        // llama_tokenize returns -(required) when the buffer is too small.
        const int32_t n = llama_tokenize(model->vocab, t, static_cast<int32_t>(text_len), out_tokens,
                                         out_tokens != nullptr ? capacity : 0, add_special != 0, parse_special != 0);
        if (n == INT32_MIN) return fail(KGGML_STATUS_NATIVE_FAILURE, "tokenization overflowed int32");
        if (n < 0) {
            *out_count = -n;
            return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                        ("token buffer too small, need " + std::to_string(-n) + " entries").c_str());
        }
        *out_count = n;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_token_to_piece(const kggml_llama_model * model, kggml_llama_token token,
                                                        int32_t special, char * buffer, int32_t capacity,
                                                        int32_t * out_length) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_model(model); s != KGGML_STATUS_OK) return s;
        if (out_length == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_length is NULL");
        if (capacity < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "capacity must be >= 0");
        if (const auto s = kggml::llama::check_token(model, token); s != KGGML_STATUS_OK) return s;
        const int32_t n =
            llama_token_to_piece(model->vocab, token, buffer, buffer != nullptr ? capacity : 0, 0, special != 0);
        if (n < 0) {
            *out_length = -n;
            return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                        ("piece buffer too small, need " + std::to_string(-n) + " bytes").c_str());
        }
        *out_length = n;
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------------------------------------

KGGML_LLAMA_API kggml_status kggml_llama_context_default_params(kggml_llama_context_params * params) {
    return guarded(__func__, [&] {
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        *params = kggml::llama::default_context_params();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_context_create(kggml_llama_model * model,
                                                        const kggml_llama_context_params * params,
                                                        kggml_llama_context ** out_context) {
    return guarded(__func__, [&] {
        if (out_context == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_context is NULL");
        *out_context = nullptr;
        if (const auto s = kggml::llama::check_model(model); s != KGGML_STATUS_OK) return s;
        const kggml_llama_context_params p = params != nullptr ? *params : kggml::llama::default_context_params();
        if (p.n_batch == 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_batch must be > 0");
        if (p.n_seq_max == 0 || p.n_seq_max > llama_max_parallel_sequences()) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("n_seq_max must be in [1, " + std::to_string(llama_max_parallel_sequences()) + "]").c_str());
        }
        if (p.n_outputs_max != 0 && p.n_outputs_max < p.n_seq_max) {
            // llama.cpp reserves n_seq_max output rows when the context is created and asserts they fit (#395).
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("n_outputs_max must be 0 or >= n_seq_max (" + std::to_string(p.n_seq_max) + "), was " +
                         std::to_string(p.n_outputs_max))
                            .c_str());
        }
        if (p.embeddings != 0 && p.n_outputs_max != 0 && p.n_outputs_max < p.n_batch) {
            // An embeddings context outputs every token of a batch.
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_outputs_max must be 0 or >= n_batch with embeddings = 1");
        }
        if (p.n_threads < 0 || p.n_threads_batch < 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_threads and n_threads_batch must be >= 0");
        }
        if (p.flash_attn < -1 || p.flash_attn > 1)
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "flash_attn must be -1, 0 or 1");
        if (p.pooling < KGGML_LLAMA_POOLING_UNSPECIFIED || p.pooling > KGGML_LLAMA_POOLING_RANK) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("unknown pooling " + std::to_string(p.pooling)).c_str());
        }
        if (p.pooling == KGGML_LLAMA_POOLING_RANK && !kggml::llama::is_reranker(model)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "pooling RANK needs a model with a classification head");
        }
        if (llama_model_n_layer(model->model) == 0 || llama_model_n_embd(model->model) == 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "model was loaded with vocab_only = 1 (no weights)");
        }
        if (llama_model_has_encoder(model->model) && llama_model_has_decoder(model->model)) {
            // Nothing here runs llama.cpp's encode pass, and its decoder aborts the process without an encoder output.
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "encoder-decoder models (e.g. T5) are not supported: their decoder needs an encoder pass, "
                        "which kggml does not run");
        }
        if (const std::string why = kggml::llama::check_kv_cache_types(model->model, p); !why.empty()) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, why.c_str());
        }

        auto context = std::make_unique<kggml_llama_context>();
        context->owner = model;
        context->n_seq_max = p.n_seq_max;
        context->embeddings = p.embeddings != 0;

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = p.n_ctx;
        cparams.n_batch = p.n_batch;
        cparams.n_ubatch = p.n_ubatch == 0 ? p.n_batch : p.n_ubatch;
        cparams.n_seq_max = p.n_seq_max;
        cparams.n_outputs_max = p.n_outputs_max;
        cparams.n_threads = kggml::llama::resolve_threads(p.n_threads);
        cparams.n_threads_batch = p.n_threads_batch > 0 ? p.n_threads_batch : cparams.n_threads;
        cparams.flash_attn_type = static_cast<llama_flash_attn_type>(p.flash_attn);
        cparams.embeddings = p.embeddings != 0;
        // Several sequences share n_ctx: kggml_llama_embed_batch() (#417) and kggml_llama_decode_batch() (#421) take
        // sequences of any length, and kggml_llama_memory_seq_cp() shares the copied cells instead of duplicating them.
        // Split caches would cap each sequence at n_ctx / n_seq_max.
        cparams.kv_unified = p.n_seq_max > 1;
        if (cparams.kv_unified && cparams.embeddings) {
            if (cparams.n_ctx == 0) cparams.n_ctx = static_cast<uint32_t>(llama_model_n_ctx_train(model->model));
            kggml::llama::align_batch_to_sequences(cparams);
        }
        cparams.pooling_type = static_cast<enum llama_pooling_type>(p.pooling);
        cparams.type_k = static_cast<ggml_type>(p.type_k);
        cparams.type_v = static_cast<ggml_type>(p.type_v);
        cparams.no_perf = true;
        cparams.abort_callback = kggml::llama::abort_callback;
        cparams.abort_callback_data = context.get();
        if (!model->uses_gpu) {
            // CPU model: keep the KV cache and every op on the CPU, never touch a GPU backend.
            cparams.offload_kqv = false;
            cparams.op_offload = false;
        }

        {
            const kggml::llama::ComputeLock lock(model);
            context->ctx = llama_init_from_model(model->model, cparams);
            if (context->ctx != nullptr && !llama_get_causal_attn(context->ctx) &&
                llama_n_ubatch(context->ctx) < llama_n_batch(context->ctx)) {
                // Non-causal attention needs every batch in one micro-batch (llama.cpp aborts the process otherwise).
                // Only the context knows the model's attention type, so it is created again.
                cparams.n_ubatch = llama_n_batch(context->ctx);
                llama_free(context->ctx);
                context->ctx = nullptr;
                context->ctx = llama_init_from_model(model->model, cparams);
            }
        }
        if (context->ctx == nullptr) {
            const std::string message =
                "llama_init_from_model failed (invalid context parameters or KV cache / compute buffer allocation)" +
                kggml::llama::kv_cache_types_note(p);
            return fail(KGGML_STATUS_NATIVE_FAILURE, message.c_str());
        }
        // The cap llama.cpp applied (llama-context.cpp: 0 and models with an encoder mean n_batch, which may itself be
        // clamped to n_ctx); score_tokens() never puts more output rows than this in one llama_decode() call.
        const uint32_t n_batch = llama_n_batch(context->ctx);
        context->n_outputs_max = p.n_outputs_max == 0 || llama_model_has_encoder(model->model)
                                     ? n_batch
                                     : std::min(p.n_outputs_max, n_batch);
        // Registered again explicitly so the abort hook does not depend on llama_context_params plumbing.
        llama_set_abort_callback(context->ctx, kggml::llama::abort_callback, context.get());

        context->batch = llama_batch_ext_init(context->ctx);
        if (context->batch == nullptr) return fail(KGGML_STATUS_OUT_OF_MEMORY, "llama_batch_ext_init failed");
        // A pending shift on a cache that cannot shift is a GGML_ABORT in llama.cpp, and recurrent / hybrid memories
        // report can_shift but cannot remove part of a sequence: kggml_llama_memory_seq_shift() refuses both (#290).
        context->can_shift = llama_memory_can_shift(llama_get_memory(context->ctx)) &&
                             !llama_model_is_recurrent(model->model) && !llama_model_is_hybrid(model->model);

        if (kggml::llama::should_warm_up(model)) {
            // Fail the context (and let LlamaEngine fall back along ComputeBackend.fallback) rather than the first
            // generation when the backend cannot run this model (#223).
            const std::string why = kggml::llama::warm_up(context.get());
            if (!why.empty()) {
                const std::string message = std::string(kggml::llama::backend_name(model->backend)) +
                                            " backend failed the load-time warm-up: " + why;
                kggml::llama::log_warn("kggml_llama: " + message + "\n");
                return fail(KGGML_STATUS_BACKEND_UNAVAILABLE, message.c_str());
            }
        }

        *out_context = context.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API void kggml_llama_context_free(kggml_llama_context * context) {
    try {
        delete context;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
    }
}

KGGML_LLAMA_API kggml_status kggml_llama_context_n_ctx(const kggml_llama_context * context, uint32_t * out_n_ctx) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_n_ctx == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_n_ctx is NULL");
        *out_n_ctx = llama_n_ctx(context->ctx);
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------
// Abort
// ---------------------------------------------------------------------------------------------------------

KGGML_LLAMA_API void kggml_llama_request_abort(kggml_llama_context * context) {
    if (context != nullptr) {
        context->abort.store(true, std::memory_order_release);
    }
}

KGGML_LLAMA_API void kggml_llama_clear_abort(kggml_llama_context * context) {
    if (context != nullptr) {
        context->abort.store(false, std::memory_order_release);
    }
}

KGGML_LLAMA_API int32_t kggml_llama_abort_requested(const kggml_llama_context * context) {
    return context != nullptr && kggml::llama::abort_requested(context) ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------------------------------------

KGGML_LLAMA_API kggml_status kggml_llama_decode(kggml_llama_context * context, const kggml_llama_token * tokens,
                                                int32_t n_tokens, int32_t pos0, int32_t seq_id, int32_t logits_last) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (tokens == nullptr || n_tokens <= 0)
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "tokens is NULL or n_tokens <= 0");
        if (pos0 < 0 || n_tokens > INT32_MAX - pos0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "invalid pos0");
        if (const auto s = kggml::llama::check_seq(context, seq_id); s != KGGML_STATUS_OK) return s;
        for (int32_t i = 0; i < n_tokens; ++i) {
            if (const auto s = kggml::llama::check_token(context->owner, tokens[i]); s != KGGML_STATUS_OK) return s;
        }

        // A pooled embedding is computed over the last llama_decode() batch only: a longer input would silently pool
        // just its last slice (#387).
        const auto n_batch = static_cast<int32_t>(llama_n_batch(context->ctx));
        if (context->embeddings && llama_pooling_type(context->ctx) != LLAMA_POOLING_TYPE_NONE && n_tokens > n_batch) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("a pooled embedding needs all " + std::to_string(n_tokens) + " tokens in one batch (n_batch " +
                         std::to_string(n_batch) + ")")
                            .c_str());
        }
        if (const auto s = kggml::llama::check_pooled_micro_batch(context, n_tokens); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::llama::check_positions(context->owner, pos0, n_tokens); s != KGGML_STATUS_OK) {
            return s;
        }

        llama_memory_t memory = llama_get_memory(context->ctx);
        const llama_pos stored_before = llama_memory_seq_pos_max(memory, seq_id);
        // A failure after some n_batch slices (or micro-batches) were stored must not leave them in the cache: the
        // caller gets no count of what was stored, and a retry at pos0 would collide with it (#387). Memories without
        // partial removal (recurrent models) keep them; the status (and its message) still reports the failure.
        // Positions the sequence held before this call are never touched.
        const auto roll_back = [&]() noexcept {
            const llama_pos first = std::max<llama_pos>(pos0, stored_before + 1);
            if (first < pos0 + n_tokens) {
                try {
                    const kggml::llama::ComputeLock lock = kggml::llama::memory_lock(context);
                    static_cast<void>(llama_memory_seq_rm(memory, seq_id, first, pos0 + n_tokens));
                } catch (...) { // NOLINT(bugprone-empty-catch): best effort, the original failure is reported
                }
            }
        };
        kggml_status status = KGGML_STATUS_OK;
        try {
            status = kggml::llama::decode_tokens(context, tokens, n_tokens, pos0, seq_id,
                                                 logits_last != 0 ? kggml::llama::DecodeOutputs::LAST
                                                                  : kggml::llama::DecodeOutputs::NONE);
        } catch (...) {
            roll_back(); // an exception (e.g. std::bad_alloc in a later slice) is a failure too: guarded maps it
            throw;
        }
        // llama_decode() applies pending K rotations before the batch: after a successful decode none is left.
        if (status == KGGML_STATUS_OK) {
            context->shift_pending = false;
        } else if (status != KGGML_STATUS_CANCELLED) { // a cancelled decode keeps its batches (documented)
            roll_back();
        }
        return status;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_get_logits(kggml_llama_context * context, const float ** out_logits,
                                                    int32_t * out_n_vocab) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_logits == nullptr || out_n_vocab == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_logits / out_n_vocab is NULL");
        }
        *out_logits = nullptr;
        *out_n_vocab = 0;
        if (!context->logits_valid) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "no logits: the last decode did not request logits_last");
        }
        const float * logits = llama_get_logits_ith(context->ctx, -1);
        if (logits == nullptr) return fail(KGGML_STATUS_NATIVE_FAILURE, "llama_get_logits_ith returned NULL");
        *out_logits = logits;
        *out_n_vocab = llama_vocab_n_tokens(context->owner->vocab);
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_decode_batch(kggml_llama_context * context, const kggml_llama_token * tokens,
                                                      const int32_t * seq_ids, const int32_t * outputs,
                                                      int32_t n_tokens) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (context->embeddings) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "an embeddings = 1 context has no logits to decode for");
        }
        if (tokens == nullptr || seq_ids == nullptr || outputs == nullptr || n_tokens <= 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "tokens, seq_ids or outputs is NULL or empty");
        }
        if (const auto s = kggml::llama::check_decode_batch(context, tokens, seq_ids, outputs, n_tokens);
            s != KGGML_STATUS_OK) {
            return s;
        }
        llama_memory_t memory = llama_get_memory(context->ctx);
        std::vector<llama_pos> ends(context->n_seq_max);
        for (uint32_t s = 0; s < context->n_seq_max; ++s) {
            ends[s] = llama_memory_seq_pos_max(memory, static_cast<llama_seq_id>(s)) + 1;
        }
        if (const auto s = kggml::llama::check_batch_positions(context, seq_ids, n_tokens, ends);
            s != KGGML_STATUS_OK) {
            return s;
        }
        // As in kggml_llama_decode(): a failure after some micro-batches were stored must not leave them in the cache.
        const auto roll_back = [&]() noexcept {
            for (int32_t i = 0; i < n_tokens; ++i) {
                try {
                    const kggml::llama::ComputeLock lock = kggml::llama::memory_lock(context);
                    static_cast<void>(
                        llama_memory_seq_rm(memory, seq_ids[i], ends[static_cast<size_t>(seq_ids[i])], -1));
                } catch (...) { // NOLINT(bugprone-empty-catch): best effort, the original failure is reported
                }
            }
        };
        kggml_status status = KGGML_STATUS_OK;
        try {
            status = kggml::llama::decode_sequences(context, tokens, seq_ids, outputs, n_tokens, ends);
        } catch (...) {
            roll_back();
            throw;
        }
        if (status == KGGML_STATUS_OK) {
            context->shift_pending = false;
        } else {
            roll_back();
        }
        return status;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_score(kggml_llama_context * context, const kggml_llama_token * tokens,
                                               int32_t n_tokens, int32_t seq_id, int32_t first_scored, int32_t top_k,
                                               const kggml_llama_token * queries, int32_t n_queries,
                                               float * out_token_logprobs, kggml_llama_token * out_top_tokens,
                                               float * out_top_logprobs, float * out_query_logprobs) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (context->embeddings) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "scoring needs logits: the context was created with embeddings = 1");
        }
        if (tokens == nullptr || n_tokens <= 0)
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "tokens is NULL or n_tokens <= 0");
        if (const auto s = kggml::llama::check_seq(context, seq_id); s != KGGML_STATUS_OK) return s;
        if (first_scored < 1 || first_scored > n_tokens) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "first_scored must be in [1, n_tokens]");
        }
        const int32_t n_vocab = llama_vocab_n_tokens(context->owner->vocab);
        if (top_k < 0 || top_k > n_vocab) return fail(KGGML_STATUS_INVALID_ARGUMENT, "top_k must be in [0, n_vocab]");
        if (top_k > 0 && (out_top_tokens == nullptr || out_top_logprobs == nullptr)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "top_k > 0 needs out_top_tokens and out_top_logprobs");
        }
        if (n_queries < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_queries must be >= 0");
        if (n_queries > 0 && (queries == nullptr || out_query_logprobs == nullptr)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_queries > 0 needs queries and out_query_logprobs");
        }
        for (int32_t i = 0; i < n_tokens; ++i) {
            if (const auto s = kggml::llama::check_token(context->owner, tokens[i]); s != KGGML_STATUS_OK) return s;
        }
        if (const auto s = kggml::llama::check_positions(context->owner, 0, n_tokens); s != KGGML_STATUS_OK) return s;
        const auto n_rows = static_cast<int64_t>(n_tokens) - first_scored + 1;
        const int64_t n_query_ids = n_rows * n_queries;
        for (int64_t i = 0; i < n_query_ids; ++i) {
            if (const auto s = kggml::llama::check_token(context->owner, queries[i]); s != KGGML_STATUS_OK) return s;
        }
        const kggml::llama::ScoreOutputs out{tokens,           n_tokens,          first_scored,       top_k,
                                             queries,          n_queries,         out_token_logprobs, out_top_tokens,
                                             out_top_logprobs, out_query_logprobs};
        return kggml::llama::score_tokens(context, seq_id, out);
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_memory_seq_rm(kggml_llama_context * context, int32_t seq_id, int32_t p0,
                                                       int32_t p1) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (seq_id >= 0) {
            if (const auto s = kggml::llama::check_seq(context, seq_id); s != KGGML_STATUS_OK) return s;
        }
        if (p0 < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "p0 must be >= 0");
        const kggml::llama::ComputeLock lock = kggml::llama::memory_lock(context);
        if (!llama_memory_seq_rm(llama_get_memory(context->ctx), seq_id < 0 ? -1 : seq_id, p0, p1 < 0 ? -1 : p1)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "partial sequence removal is not supported by this model's memory");
        }
        context->logits_valid = false;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_memory_seq_cp(kggml_llama_context * context, int32_t seq_src,
                                                       int32_t seq_dst) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::llama::check_seq(context, seq_src); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::llama::check_seq(context, seq_dst); s != KGGML_STATUS_OK) return s;
        if (seq_src == seq_dst) return fail(KGGML_STATUS_INVALID_ARGUMENT, "seq_src and seq_dst are the same sequence");
        llama_memory_t memory = llama_get_memory(context->ctx);
        const kggml::llama::ComputeLock lock = kggml::llama::memory_lock(context);
        // Whole sequences only: every memory type can copy and remove those (a partial copy asserts in some).
        if (!llama_memory_seq_rm(memory, seq_dst, -1, -1)) {
            return fail(KGGML_STATUS_NATIVE_FAILURE, "llama_memory_seq_rm could not empty seq_dst");
        }
        llama_memory_seq_cp(memory, seq_src, seq_dst, -1, -1);
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_memory_clear(kggml_llama_context * context) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        kggml::llama::clear_memory_data(context);
        context->logits_valid = false;
        context->shift_pending = false;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_memory_seq_pos_max(kggml_llama_context * context, int32_t seq_id,
                                                            int32_t * out_pos) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::llama::check_seq(context, seq_id); s != KGGML_STATUS_OK) return s;
        if (out_pos == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_pos is NULL");
        *out_pos = llama_memory_seq_pos_max(llama_get_memory(context->ctx), seq_id);
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_context_can_shift(const kggml_llama_context * context,
                                                           int32_t * out_can_shift) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_can_shift == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_can_shift is NULL");
        *out_can_shift = context->can_shift ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_memory_seq_shift(kggml_llama_context * context, int32_t seq_id, int32_t n_keep,
                                                          int32_t n_discard) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::llama::check_seq(context, seq_id); s != KGGML_STATUS_OK) return s;
        // Checked before anything touches the cache: llama.cpp aborts the process on a shift it cannot apply.
        if (!context->can_shift) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "this model's memory does not support context shifting");
        }
        if (n_keep < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_keep must be >= 0");
        if (n_discard < 1) return fail(KGGML_STATUS_INVALID_ARGUMENT, "n_discard must be >= 1");
        llama_memory_t memory = llama_get_memory(context->ctx);
        const int64_t n_pos = static_cast<int64_t>(llama_memory_seq_pos_max(memory, seq_id)) + 1;
        if (static_cast<int64_t>(n_keep) + n_discard > n_pos) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("n_keep + n_discard (" + std::to_string(n_keep) + " + " + std::to_string(n_discard) +
                         ") exceeds the " + std::to_string(n_pos) + " stored positions")
                            .c_str());
        }
        const llama_pos end = n_keep + n_discard;
        const kggml::llama::ComputeLock lock = kggml::llama::memory_lock(context);
        if (!llama_memory_seq_rm(memory, seq_id, n_keep, end)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "partial sequence removal is not supported by this model's memory");
        }
        llama_memory_seq_add(memory, seq_id, end, -1, -n_discard);
        context->logits_valid = false;
        context->shift_pending = true;
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------
// Embeddings
// ---------------------------------------------------------------------------------------------------------

KGGML_LLAMA_API kggml_status kggml_llama_embed_batch(kggml_llama_context * context, const kggml_llama_token * tokens,
                                                     int32_t n_tokens, const int32_t * seq_lengths, int32_t n_seqs) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (!context->embeddings) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "the context was not created with embeddings = 1");
        }
        if (tokens == nullptr || n_tokens <= 0 || seq_lengths == nullptr || n_seqs <= 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "tokens or seq_lengths is NULL or empty");
        }
        if (const auto s = kggml::llama::check_embed_batch(context, tokens, n_tokens, seq_lengths, n_seqs);
            s != KGGML_STATUS_OK) {
            return s;
        }
        return kggml::llama::embed_sequences(context, tokens, seq_lengths, n_seqs);
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_get_embeddings(kggml_llama_context * context, int32_t seq_id,
                                                        int32_t normalize, float * out, int32_t capacity,
                                                        int32_t * out_count) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::llama::check_seq(context, seq_id); s != KGGML_STATUS_OK) return s;
        if (!context->logits_valid) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "no embeddings: the last decode did not request logits_last");
        }
        const float * emb = nullptr;
        if (llama_pooling_type(context->ctx) == LLAMA_POOLING_TYPE_NONE) {
            const std::vector<int32_t> & outputs = context->seq_outputs;
            if (outputs.empty()) {
                emb = llama_get_embeddings_ith(context->ctx, -1);
            } else if (static_cast<size_t>(seq_id) < outputs.size()) {
                emb = llama_get_embeddings_ith(context->ctx, outputs[static_cast<size_t>(seq_id)]);
            }
        } else {
            emb = llama_get_embeddings_seq(context->ctx, seq_id);
        }
        if (emb == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "no embeddings available (create the context with embeddings = 1 and decode the sequence)");
        }
        // RANK pooling (rerankers) stores n_cls_out scores per sequence, not an n_embd vector (#387).
        const bool rank = llama_pooling_type(context->ctx) == LLAMA_POOLING_TYPE_RANK;
        const auto n = rank ? static_cast<size_t>(llama_model_n_cls_out(context->owner->model))
                            : static_cast<size_t>(llama_model_n_embd_out(context->owner->model));
        if (normalize == 0 || rank) {
            return kggml::llama::copy_out(emb, n, out, capacity, out_count, "embedding");
        }
        double norm = 0.0;
        for (size_t i = 0; i < n; ++i) norm += static_cast<double>(emb[i]) * emb[i];
        norm = std::sqrt(norm);
        std::vector<float> tmp(emb, emb + n);
        if (norm > 0.0) {
            for (float & v : tmp) v = static_cast<float>(v / norm);
        }
        return kggml::llama::copy_out(tmp.data(), n, out, capacity, out_count, "embedding");
    });
}

// ---------------------------------------------------------------------------------------------------------
// State serialization
// ---------------------------------------------------------------------------------------------------------

KGGML_LLAMA_API kggml_status kggml_llama_state_size(kggml_llama_context * context, int32_t seq_id, size_t * out_size) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_size == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_size is NULL");
        if (seq_id < 0) {
            *out_size = llama_state_get_size(context->ctx);
        } else {
            if (const auto s = kggml::llama::check_seq(context, seq_id); s != KGGML_STATUS_OK) return s;
            *out_size = llama_state_seq_get_size(context->ctx, seq_id);
        }
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_state_save(kggml_llama_context * context, int32_t seq_id, uint8_t * buffer,
                                                    size_t capacity, size_t * out_written) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_written == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_written is NULL");
        if (context->shift_pending) {
            // llama.cpp would write the moved positions with the keys still rotated for the old ones.
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "a context shift is pending: decode at least one token after kggml_llama_memory_seq_shift() "
                        "before saving the state");
        }
        if (seq_id >= 0) {
            if (const auto s = kggml::llama::check_seq(context, seq_id); s != KGGML_STATUS_OK) return s;
        }
        const size_t needed =
            seq_id < 0 ? llama_state_get_size(context->ctx) : llama_state_seq_get_size(context->ctx, seq_id);
        *out_written = needed;
        if (buffer == nullptr || capacity < needed) {
            return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                        ("state buffer too small, need " + std::to_string(needed) + " bytes").c_str());
        }
        const kggml::llama::ComputeLock lock(context->owner);
        const size_t written = seq_id < 0 ? llama_state_get_data(context->ctx, buffer, capacity)
                                          : llama_state_seq_get_data(context->ctx, buffer, capacity, seq_id);
        if (written == 0 && needed != 0) return fail(KGGML_STATUS_NATIVE_FAILURE, "state serialization failed");
        *out_written = written;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_state_load(kggml_llama_context * context, int32_t seq_id, const uint8_t * data,
                                                    size_t size) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (data == nullptr || size == 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "data is NULL or empty");
        context->logits_valid = false;
        size_t read = 0;
        if (seq_id < 0) {
            // A whole-context state starts with the model architecture as a u32 length + bytes. llama.cpp
            // (llama_io_read_i::read_string) allocates that length before checking it against the data, so a corrupt
            // length up to 4 GiB would be allocated first (fuzz_llama_state, #204): reject it here instead.
            // Rejected like any other whole-context state: the cache is left empty (#387).
            uint32_t arch_len = 0;
            if (size >= sizeof arch_len) std::memcpy(&arch_len, data, sizeof arch_len);
            if (size < sizeof arch_len || arch_len > size - sizeof arch_len) {
                kggml::llama::clear_memory_data(context);
                context->shift_pending = false;
                return fail(KGGML_STATUS_INVALID_ARGUMENT, size < sizeof arch_len
                                                               ? "state data is truncated (no model info)"
                                                               : "state data is corrupt or truncated (model info "
                                                                 "longer than the data)");
            }
            const kggml::llama::ComputeLock lock(context->owner);
            read = llama_state_set_data(context->ctx, data, size);
        } else {
            if (const auto s = kggml::llama::check_seq(context, seq_id); s != KGGML_STATUS_OK) return s;
            const kggml::llama::ComputeLock lock(context->owner);
            read = llama_state_seq_set_data(context->ctx, data, size, seq_id);
        }
        if (read == 0) {
            if (seq_id < 0) {
                // llama.cpp can fail a whole-context load after restoring part of the cells: leave an empty cache
                // rather than a half-restored one (#387). (A sequence load clears its sequence itself.)
                kggml::llama::clear_memory_data(context);
                context->shift_pending = false;
            }
            return fail(
                KGGML_STATUS_INVALID_ARGUMENT,
                "llama.cpp rejected the state data (corrupt, truncated or from an incompatible model / context)");
        }
        // A whole-context state replaces every cell; a sequence state holds unrotated positions of its own.
        if (seq_id < 0) context->shift_pending = false;
        return KGGML_STATUS_OK;
    });
}

// ---------------------------------------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------------------------------------

KGGML_LLAMA_API kggml_status kggml_llama_sampler_default_params(kggml_llama_sampler_params * params) {
    return guarded(__func__, [&] {
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        *params = kggml::llama::default_sampler_params();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_sampler_create(const kggml_llama_model * model,
                                                        const kggml_llama_sampler_params * params,
                                                        kggml_llama_sampler ** out_sampler) {
    return guarded(__func__, [&] {
        if (out_sampler == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_sampler is NULL");
        *out_sampler = nullptr;
        if (const auto s = kggml::llama::check_model(model); s != KGGML_STATUS_OK) return s;
        const kggml_llama_sampler_params p = params != nullptr ? *params : kggml::llama::default_sampler_params();
        const bool has_grammar = p.grammar != nullptr && p.grammar[0] != '\0';
        if (const auto s = kggml::llama::validate_sampler_params(p, model->vocab, has_grammar); s != KGGML_STATUS_OK) {
            return s;
        }

        auto sampler = std::make_unique<kggml_llama_sampler>();
        sampler->vocab = model->vocab;
        sampler->n_top_logprobs = p.n_top_logprobs;
        if (has_grammar) {
            const char * root = p.grammar_root != nullptr && p.grammar_root[0] != '\0' ? p.grammar_root : "root";
            const bool root_defined = kggml::llama::defines_root(model->vocab, p.grammar, root);
            if (root_defined && p.grammar_lazy == 1) {
                // #408: llama.cpp compiles each trigger pattern with std::regex, which throws for an invalid one.
                std::vector<const char *> patterns(p.grammar_trigger_patterns,
                                                   p.grammar_trigger_patterns + p.n_grammar_trigger_patterns);
                try {
                    sampler->grammar = llama_sampler_init_grammar_lazy_patterns(
                        model->vocab, p.grammar, root, patterns.data(), patterns.size(), p.grammar_trigger_tokens,
                        static_cast<size_t>(p.n_grammar_trigger_tokens));
                } catch (const std::bad_alloc &) {
                    throw;
                } catch (const std::exception & e) {
                    return fail(KGGML_STATUS_INVALID_ARGUMENT,
                                (std::string("invalid grammar trigger pattern: ") + e.what()).c_str());
                }
            } else if (root_defined) {
                sampler->grammar = llama_sampler_init_grammar(model->vocab, p.grammar, root);
            }
            if (sampler->grammar == nullptr) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT,
                            (std::string("invalid GBNF grammar (parse error or undefined root symbol '") + root + "')")
                                .c_str());
            }
            if (p.grammar_lazy == 0 && p.n_grammar_prefill > 0) {
                sampler->grammar_prefill.assign(p.grammar_prefill, p.grammar_prefill + p.n_grammar_prefill);
                if (const auto s = kggml::llama::prefill_grammar(*sampler); s != KGGML_STATUS_OK) return s;
            }
        }

        llama_sampler_chain_params chain_params = llama_sampler_chain_default_params();
        chain_params.no_perf = true;
        sampler->chain = llama_sampler_chain_init(chain_params);
        if (sampler->chain == nullptr) return fail(KGGML_STATUS_NATIVE_FAILURE, "llama_sampler_chain_init failed");
        kggml::llama::build_sampler_chain(sampler->chain, p, model->vocab);
        sampler->candidates.reserve(static_cast<size_t>(llama_vocab_n_tokens(model->vocab)));
        *out_sampler = sampler.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API void kggml_llama_sampler_free(kggml_llama_sampler * sampler) {
    try {
        delete sampler;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
    }
}

} // extern "C"

namespace kggml::llama {

kggml_status check_live_sampler(const kggml_llama_sampler * sampler) noexcept {
    return check_sampler(sampler);
}

void clear_sample_records(kggml_llama_sampler * sampler) noexcept {
    sampler->records.clear();
}

kggml_status sample_into(kggml_llama_sampler * sampler, kggml_llama_context * context, int32_t idx,
                         kggml_llama_token * out_token) {
    if (const auto s = check_context(context); s != KGGML_STATUS_OK) return s;
    if (out_token == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_token is NULL");
    if (sampler->vocab != context->owner->vocab) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "sampler and context belong to different models");
    }
    if (!context->logits_valid) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "no logits: the last decode did not request logits_last");
    }
    if (idx < -1 || idx >= context->outputs_count) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("idx " + std::to_string(idx) + " out of range [-1, " +
                                                    std::to_string(context->outputs_count) + ") of the last decode")
                                                       .c_str());
    }
    int32_t row = -1;
    if (idx >= 0) {
        const auto & rows = context->batch_outputs;
        row = rows.empty() ? context->outputs_first + idx : rows[static_cast<size_t>(idx)];
    }
    const float * logits = llama_get_logits_ith(context->ctx, row);
    if (logits == nullptr) return fail(KGGML_STATUS_NATIVE_FAILURE, "llama_get_logits_ith returned NULL");

    const int32_t n_vocab = llama_vocab_n_tokens(sampler->vocab);
    LogprobRecord record;
    double lse = 0.0;
    if (sampler->n_top_logprobs > 0) {
        // From the raw logits, before the grammar and the chain change the candidates (#298).
        lse = begin_logprob_record(logits, n_vocab, sampler->n_top_logprobs, record, sampler->order);
    }
    auto & cand = sampler->candidates;
    cand.resize(static_cast<size_t>(n_vocab));
    for (int32_t t = 0; t < n_vocab; ++t) {
        cand[static_cast<size_t>(t)] = llama_token_data{t, logits[t], 0.0f};
    }
    llama_token_data_array arr{cand.data(), cand.size(), -1, false};

    // The grammar runs first and on its own, so "no admissible token" is reported instead of reaching
    // llama.cpp's GGML_ASSERT on an empty selection.
    if (sampler->grammar != nullptr) {
        llama_sampler_apply(sampler->grammar, &arr);
        if (!any_admissible(arr)) {
            return fail(KGGML_STATUS_NATIVE_FAILURE, "the grammar admits no token in the current state");
        }
    }
    llama_sampler_apply(sampler->chain, &arr);
    if (arr.selected < 0 || static_cast<size_t>(arr.selected) >= arr.size) {
        return fail(KGGML_STATUS_NATIVE_FAILURE, "sampler chain selected no token");
    }
    if (!std::isfinite(arr.data[arr.selected].logit)) {
        // Every candidate was banned (logit biases of -INFINITY, possibly together with a grammar): never return
        // a banned token.
        return fail(KGGML_STATUS_NATIVE_FAILURE, "no admissible token: every candidate is banned");
    }
    const llama_token token = arr.data[arr.selected].id;
    if (sampler->grammar != nullptr) {
        llama_sampler_accept(sampler->grammar, token);
    }
    llama_sampler_accept(sampler->chain, token);
    if (sampler->n_top_logprobs > 0) {
        record.logprob = log_probability(logits[token], lse);
        sampler->records.push_back(std::move(record));
    }
    *out_token = token;
    return KGGML_STATUS_OK;
}

} // namespace kggml::llama

extern "C" {

KGGML_LLAMA_API kggml_status kggml_llama_sampler_sample(kggml_llama_sampler * sampler, kggml_llama_context * context,
                                                        int32_t idx, kggml_llama_token * out_token) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_sampler(sampler); s != KGGML_STATUS_OK) return s;
        sampler->records.clear(); // the records describe the most recent call, even a failed one
        return kggml::llama::sample_into(sampler, context, idx, out_token);
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_sampler_accept(kggml_llama_sampler * sampler, kggml_llama_token token,
                                                        int32_t apply_grammar) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_sampler(sampler); s != KGGML_STATUS_OK) return s;
        return kggml::llama::accept_token(sampler, token, apply_grammar);
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_sampler_accept_tokens(kggml_llama_sampler * sampler,
                                                               const kggml_llama_token * tokens, int32_t n,
                                                               int32_t apply_grammar) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_sampler(sampler); s != KGGML_STATUS_OK) return s;
        if (n < 0 || (n > 0 && tokens == nullptr)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "n must be >= 0, and tokens non-NULL when it is > 0");
        }
        for (int32_t i = 0; i < n; ++i) {
            if (const auto s = kggml::llama::accept_token(sampler, tokens[i], apply_grammar); s != KGGML_STATUS_OK) {
                return s;
            }
        }
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_sampler_get_logprobs(const kggml_llama_sampler * sampler, int32_t record,
                                                              float * out_logprob, kggml_llama_token * out_top_tokens,
                                                              float * out_top_logprobs, int32_t capacity,
                                                              int32_t * out_count) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_sampler(sampler); s != KGGML_STATUS_OK) return s;
        if (sampler->n_top_logprobs <= 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "the sampler was created with n_top_logprobs = 0");
        }
        if (record < 0 || static_cast<size_t>(record) >= sampler->records.size()) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("record " + std::to_string(record) + " out of range [0, " +
                                                        std::to_string(sampler->records.size()) + ")")
                                                           .c_str());
        }
        if (out_logprob == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_logprob is NULL");
        const auto & r = sampler->records[static_cast<size_t>(record)];
        const size_t n = r.top_tokens.size();
        if (const auto s =
                kggml::llama::copy_out(r.top_tokens.data(), n, out_top_tokens, capacity, out_count, "top tokens");
            s != KGGML_STATUS_OK) {
            return s;
        }
        if (n > 0 && out_top_logprobs == nullptr) {
            return fail(KGGML_STATUS_BUFFER_TOO_SMALL, "top logprobs buffer is NULL");
        }
        std::copy(r.top_logprobs.begin(), r.top_logprobs.end(), out_top_logprobs);
        *out_logprob = r.logprob;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_sampler_reset(kggml_llama_sampler * sampler) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_sampler(sampler); s != KGGML_STATUS_OK) return s;
        if (sampler->grammar != nullptr) llama_sampler_reset(sampler->grammar);
        llama_sampler_reset(sampler->chain);
        sampler->records.clear();
        return kggml::llama::prefill_grammar(*sampler);
    });
}

// ---------------------------------------------------------------------------------------------------------
// Test hooks
// ---------------------------------------------------------------------------------------------------------

#if defined(KGGML_LLAMA_TEST_HOOKS)

KGGML_LLAMA_API kggml_status kggml_llama_test_poll_abort(kggml_llama_context * context, int32_t * out_abort) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_abort == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_abort is NULL");
        *out_abort = kggml::llama::abort_callback(context) ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_test_abort_after_polls(kggml_llama_context * context, int32_t n) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        context->abort_after_polls.store(n < 0 ? -1 : context->abort_polls.load() + n, std::memory_order_relaxed);
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_test_abort_poll_count(const kggml_llama_context * context,
                                                               int64_t * out_polls) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (out_polls == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_polls is NULL");
        *out_polls = context->abort_polls.load(std::memory_order_relaxed);
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API int64_t kggml_llama_test_live_objects(void) {
    return kggml::llama::g_live_objects.load(std::memory_order_relaxed);
}

KGGML_LLAMA_API kggml_status kggml_llama_test_resolve_devices(const kggml_llama_model_params * params,
                                                              int32_t * out_n_devices, int32_t * out_n_gpu_layers) {
    return guarded(__func__, [&] {
        if (params == nullptr || out_n_devices == nullptr || out_n_gpu_layers == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "NULL argument");
        }
        if (const auto s = kggml::llama::validate_model_params(*params); s != KGGML_STATUS_OK) return s;
        const kggml_status rt = kggml_runtime_init();
        if (rt != KGGML_STATUS_OK) return fail(rt, "kggml_runtime_init failed");
        kggml::llama::ResolvedDevices resolved;
        const kggml_status s = kggml::llama::resolve_devices(*params, resolved);
        kggml_runtime_shutdown();
        if (s != KGGML_STATUS_OK) return s;
        *out_n_devices = static_cast<int32_t>(resolved.devices.size()) - 1; // minus the NULL terminator
        *out_n_gpu_layers = resolved.n_gpu_layers;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API void kggml_llama_test_warmup_mode(int32_t mode) {
    kggml::llama::g_warmup_mode.store(mode, std::memory_order_relaxed);
}

KGGML_LLAMA_API kggml_status kggml_llama_test_force_no_shift(kggml_llama_context * context) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        context->can_shift = false;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_test_sampler_chain(kggml_llama_sampler * sampler, char * buf, size_t cap,
                                                            size_t * out_len) {
    return guarded(__func__, [&] {
        if (const auto s = kggml::llama::check_sampler(sampler); s != KGGML_STATUS_OK) return s;
        if (out_len == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_len is NULL");
        std::string names;
        const int32_t n = llama_sampler_chain_n(sampler->chain);
        for (int32_t i = 0; i < n; ++i) {
            if (i > 0) names += ',';
            names += llama_sampler_name(llama_sampler_chain_get(sampler->chain, i));
        }
        *out_len = names.size();
        if (buf == nullptr || cap < names.size() + 1) {
            return fail(KGGML_STATUS_BUFFER_TOO_SMALL, "chain name buffer too small");
        }
        std::memcpy(buf, names.c_str(), names.size() + 1);
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_test_top_logprobs(const float * logits, int32_t n_vocab, int32_t n,
                                                           kggml_llama_token * out_tokens, float * out_logprobs,
                                                           float * out_token0_logprob) {
    return guarded(__func__, [&] {
        if (logits == nullptr || n_vocab <= 0 || n <= 0 || n > n_vocab || out_tokens == nullptr ||
            out_logprobs == nullptr || out_token0_logprob == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "invalid arguments");
        }
        kggml::llama::LogprobRecord record;
        std::vector<int32_t> order;
        const double lse = kggml::llama::begin_logprob_record(logits, n_vocab, n, record, order);
        std::copy(record.top_tokens.begin(), record.top_tokens.end(), out_tokens);
        std::copy(record.top_logprobs.begin(), record.top_logprobs.end(), out_logprobs);
        *out_token0_logprob = kggml::llama::log_probability(logits[0], lse);
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API void kggml_llama_test_fd_no_reopen(int32_t no_reopen) {
    kggml::llama::test_fd_no_reopen(no_reopen != 0);
}

KGGML_LLAMA_API int32_t kggml_llama_test_last_load_mapped(void) {
    return kggml::llama::test_last_load_mapped() ? 1 : 0;
}

#endif // KGGML_LLAMA_TEST_HOOKS

} // extern "C"
