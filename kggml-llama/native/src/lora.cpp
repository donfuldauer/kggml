// lora.cpp - LoRA adapters of kggml_llama (#296): load with a header pre-check, identity, free, set on a context.
//
// llama_adapter_lora_init() returns NULL for every failure and only logs the reason, so kggml_llama_lora_load() reads
// the adapter's GGUF header first (gguf_* of the :kggml-runtime ggml, no tensor data) to report the common mistakes
// as typed statuses: a file that is not an adapter, another adapter type, another architecture, an activated LoRA,
// or header keys of the wrong type (which llama.cpp's own reader would GGML_ASSERT on). The tensor name / shape checks
// stay llama.cpp's.
#include "guard.hpp"
#include "internal.hpp"

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

kggml_llama_lora::~kggml_llama_lora() {
    if (adapter != nullptr) {
        llama_adapter_lora_free(adapter);
    }
}

namespace kggml::llama {
namespace {

constexpr const char * kKeyGeneralType = "general.type";
constexpr const char * kKeyArchitecture = "general.architecture";
constexpr const char * kKeyAdapterType = "adapter.type";
constexpr const char * kKeyAlpha = "adapter.lora.alpha";
constexpr const char * kKeyAloraTokens = "adapter.alora.invocation_tokens";

constexpr uint64_t kFnvOffset = 0xcbf29ce484222325ULL;
constexpr uint64_t kFnvPrime = 0x100000001b3ULL;

/// FNV-1a 64, fed byte by byte.
struct Fnv1a {
    uint64_t hash = kFnvOffset;

    void bytes(const void * data, size_t n) {
        const auto * p = static_cast<const unsigned char *>(data);
        for (size_t i = 0; i < n; ++i) {
            hash ^= p[i];
            hash *= kFnvPrime;
        }
    }

    /// `value` as `n_bytes` little-endian bytes.
    void little_endian(uint64_t value, int n_bytes) {
        for (int i = 0; i < n_bytes; ++i) {
            const auto b = static_cast<unsigned char>((value >> (8 * i)) & 0xFFU);
            bytes(&b, 1);
        }
    }
};

struct GgufDeleter {
    void operator()(gguf_context * ctx) const noexcept { gguf_free(ctx); }
};
using GgufPtr = std::unique_ptr<gguf_context, GgufDeleter>;

struct FileCloser {
    void operator()(std::FILE * f) const noexcept {
        // Read-only: a failing fclose() cannot lose data.
        static_cast<void>(std::fclose(f));
    }
};

/// Size of the file at `path` in bytes, or -1 if it cannot be opened / measured. Opened like gguf / llama.cpp do
/// (ggml_fopen: UTF-8 paths on Windows too).
int64_t file_size(const char * path) {
    std::unique_ptr<std::FILE, FileCloser> f(ggml_fopen(path, "rb"));
    if (!f) return -1;
#if defined(_WIN32)
    if (_fseeki64(f.get(), 0, SEEK_END) != 0) return -1;
    return static_cast<int64_t>(_ftelli64(f.get()));
#else
    if (std::fseek(f.get(), 0, SEEK_END) != 0) return -1;
    return static_cast<int64_t>(ftello(f.get()));
#endif
}

/// The string value of `key`: OK and `*present` = false when absent, INVALID_ARGUMENT when it is not a string.
kggml_status string_kv(const gguf_context * gguf, const char * key, std::string & out, bool & present) {
    present = false;
    const int64_t id = gguf_find_key(gguf, key);
    if (id < 0) return KGGML_STATUS_OK;
    if (gguf_get_kv_type(gguf, id) != GGUF_TYPE_STRING) {
        return fail(
            KGGML_STATUS_INVALID_ARGUMENT,
            (std::string("adapter key '") + key + "' is not a string, the file is not a valid LoRA adapter").c_str());
    }
    out = gguf_get_val_str(gguf, id);
    present = true;
    return KGGML_STATUS_OK;
}

/// The header checks of kggml_llama_lora_load() (status table in kggml_llama.h); fills `info` on success.
kggml_status precheck(const kggml_llama_model * model, const char * path, kggml_llama_lora_info & info) {
    const int64_t size = file_size(path);
    if (size < 0) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED, (std::string("cannot open adapter file '") + path + "'").c_str());
    }
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = nullptr;
    const GgufPtr gguf(gguf_init_from_file(path, params));
    if (!gguf) {
        return fail(KGGML_STATUS_MODEL_LOAD_FAILED,
                    (std::string("'") + path + "' is not a readable GGUF file (corrupt or not GGUF)").c_str());
    }

    std::string general_type;
    bool present = false;
    if (const auto s = string_kv(gguf.get(), kKeyGeneralType, general_type, present); s != KGGML_STATUS_OK) return s;
    if (general_type != "adapter") {
        return fail(
            KGGML_STATUS_INVALID_ARGUMENT,
            (std::string("'") + path + "' is not a LoRA adapter (general.type = '" + general_type + "')").c_str());
    }
    std::string adapter_type;
    if (const auto s = string_kv(gguf.get(), kKeyAdapterType, adapter_type, present); s != KGGML_STATUS_OK) return s;
    if (adapter_type != "lora") {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    (std::string("adapter type '") + adapter_type + "' is not supported (only 'lora')").c_str());
    }
    std::string arch;
    if (const auto s = string_kv(gguf.get(), kKeyArchitecture, arch, present); s != KGGML_STATUS_OK) return s;
    std::array<char, 128> model_arch{};
    if (llama_model_meta_val_str(model->model, kKeyArchitecture, model_arch.data(), model_arch.size()) < 0) {
        model_arch[0] = '\0';
    }
    if (arch != model_arch.data()) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    (std::string("adapter is for '") + arch + "', the model is '" + model_arch.data() + "'").c_str());
    }
    if (gguf_find_key(gguf.get(), kKeyAloraTokens) >= 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "activated LoRA (aLoRA) adapters are not supported");
    }

    float alpha = 0.0f;
    if (const int64_t id = gguf_find_key(gguf.get(), kKeyAlpha); id >= 0) {
        if (gguf_get_kv_type(gguf.get(), id) != GGUF_TYPE_FLOAT32) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "adapter key 'adapter.lora.alpha' is not a float32");
        }
        alpha = gguf_get_val_f32(gguf.get(), id);
    }

    Fnv1a fnv;
    fnv.little_endian(static_cast<uint64_t>(size), 8);
    uint32_t alpha_bits = 0;
    static_assert(sizeof(alpha_bits) == sizeof(alpha), "float is 32 bits");
    std::memcpy(&alpha_bits, &alpha, sizeof(alpha_bits));
    fnv.little_endian(alpha_bits, 4);
    uint64_t total = 0;
    const int64_t n_tensors = gguf_get_n_tensors(gguf.get());
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gguf.get(), i);
        const size_t tensor_size = gguf_get_tensor_size(gguf.get(), i);
        fnv.bytes(name, std::strlen(name) + 1); // with its NUL
        fnv.little_endian(static_cast<uint64_t>(tensor_size), 8);
        total += static_cast<uint64_t>(tensor_size);
    }
    info.identity = fnv.hash;
    info.size_bytes = total;
    info.alpha = alpha;
    return KGGML_STATUS_OK;
}

} // namespace
} // namespace kggml::llama

using kggml::llama::fail;
using kggml::llama::guarded;

extern "C" {

KGGML_LLAMA_API kggml_status kggml_llama_lora_load(kggml_llama_model * model, const char * path,
                                                   kggml_llama_lora ** out_lora) {
    return guarded(__func__, [&]() -> kggml_status {
        if (out_lora == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_lora is NULL");
        *out_lora = nullptr;
        if (model == nullptr || model->model == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "model is NULL");
        if (path == nullptr || path[0] == '\0') return fail(KGGML_STATUS_INVALID_ARGUMENT, "path is NULL or empty");

        auto lora = std::make_unique<kggml_llama_lora>();
        if (const auto s = kggml::llama::precheck(model, path, lora->info); s != KGGML_STATUS_OK) return s;
        lora->adapter = llama_adapter_lora_init(model->model, path);
        if (lora->adapter == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        (std::string("llama.cpp rejected the adapter '") + path +
                         "': its tensors do not match the base model (wrong base model?), the file is truncated, or "
                         "its buffer could not be allocated; see the native log")
                            .c_str());
        }
        lora->owner = model;
        *out_lora = lora.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API void kggml_llama_lora_free(kggml_llama_lora * lora) {
    try {
        delete lora;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
    }
}

KGGML_LLAMA_API kggml_status kggml_llama_lora_get_info(const kggml_llama_lora * lora,
                                                       kggml_llama_lora_info * out_info) {
    return guarded(__func__, [&]() -> kggml_status {
        if (lora == nullptr || lora->adapter == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "lora is NULL");
        if (out_info == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_info is NULL");
        *out_info = lora->info;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_API kggml_status kggml_llama_context_set_loras(kggml_llama_context * context,
                                                           kggml_llama_lora * const * loras, const float * scales,
                                                           int32_t n) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama::check_context(context); s != KGGML_STATUS_OK) return s;
        if (n < 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "n must be >= 0");
        if (n > 0 && (loras == nullptr || scales == nullptr)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "loras / scales is NULL");
        }
        const auto count = static_cast<size_t>(n);
        std::vector<llama_adapter_lora *> adapters(count);
        std::vector<float> values(count);
        for (size_t i = 0; i < count; ++i) {
            const kggml_llama_lora * lora = loras[i];
            if (lora == nullptr || lora->adapter == nullptr) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT, ("adapter " + std::to_string(i) + " is NULL").c_str());
            }
            if (lora->owner != context->owner) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT,
                            ("adapter " + std::to_string(i) + " was loaded for another model").c_str());
            }
            if (!std::isfinite(scales[i])) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT, ("scale " + std::to_string(i) + " is not finite").c_str());
            }
            adapters[i] = lora->adapter;
            values[i] = scales[i];
        }
        // (NULL, 0, NULL) clears: llama.cpp asserts on NULL arrays only with n_adapters > 0.
        if (llama_set_adapters_lora(context->ctx, count > 0 ? adapters.data() : nullptr, count,
                                    count > 0 ? values.data() : nullptr) != 0) {
            return fail(KGGML_STATUS_NATIVE_FAILURE, "llama_set_adapters_lora failed");
        }
        return KGGML_STATUS_OK;
    });
}

} // extern "C"
