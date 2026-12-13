// fuzz_lora.cpp - libFuzzer target for LoRA adapter files (#296).
//
// LlamaEngine loads adapter GGUFs an app may have downloaded, so kggml_llama_lora_load() must reject malformed,
// truncated or foreign files with a status instead of aborting (llama.cpp's own reader GGML_ASSERTs on header keys of
// the wrong type, which the pre-check must catch first). The input is the adapter file; it is written to a temporary
// file because kggml_llama_lora_load() takes a path (test-only: inference never writes temporary files, rule 4).
// Invariants: load returns OK, MODEL_LOAD_FAILED or INVALID_ARGUMENT; an accepted adapter can be set on a context,
// which then still decodes, and everything frees.
#include "fuzz_fixture.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#    include <process.h>
#    define KGGML_FUZZ_GETPID _getpid
#else
#    include <unistd.h>
#    define KGGML_FUZZ_GETPID getpid
#endif

namespace f = kggml::llama::fuzz;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    static kggml_llama_context * ctx = f::new_context();
    static const std::vector<kggml_llama_token> prompt = f::letter_prompt(3);
    static const std::string path =
        (std::filesystem::temp_directory_path() / ("kggml-fuzz-lora-" + std::to_string(KGGML_FUZZ_GETPID()) + ".gguf"))
            .string();
    if (size > (1u << 20)) {
        return -1; // the tiny model's adapters are a few KiB
    }
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(size));
        if (!out) return -1;
    }

    kggml_llama_lora * lora = nullptr;
    const kggml_status loaded = kggml_llama_lora_load(f::tiny_model(), path.c_str(), &lora);
    KGGML_LLAMA_FUZZ_CHECK(loaded == KGGML_STATUS_OK || loaded == KGGML_STATUS_MODEL_LOAD_FAILED ||
                           loaded == KGGML_STATUS_INVALID_ARGUMENT);
    KGGML_LLAMA_FUZZ_CHECK((loaded == KGGML_STATUS_OK) == (lora != nullptr));
    if (lora != nullptr) {
        kggml_llama_lora_info info{};
        KGGML_LLAMA_FUZZ_CHECK(kggml_llama_lora_get_info(lora, &info) == KGGML_STATUS_OK);
        kggml_llama_lora * const loras[1] = {lora};
        const float scales[1] = {1.0f};
        KGGML_LLAMA_FUZZ_CHECK(kggml_llama_context_set_loras(ctx, loras, scales, 1) == KGGML_STATUS_OK);
        KGGML_LLAMA_FUZZ_CHECK(kggml_llama_memory_clear(ctx) == KGGML_STATUS_OK);
        const kggml_status decoded =
            kggml_llama_decode(ctx, prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1);
        KGGML_LLAMA_FUZZ_CHECK(decoded == KGGML_STATUS_OK || decoded == KGGML_STATUS_NATIVE_FAILURE);
        KGGML_LLAMA_FUZZ_CHECK(kggml_llama_context_set_loras(ctx, nullptr, nullptr, 0) == KGGML_STATUS_OK);
        kggml_llama_lora_free(lora);
    }
    return 0;
}
