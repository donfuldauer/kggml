// model_source.hpp - INTERNAL: loads a GGUF from a descriptor range or a buffer (#418) through
// llama_model_load_from_file_ptr().
#pragma once

#include <kggml/model_source.hpp>

#include "llama.h"

#include <string>

namespace kggml::llama {

/// What check_gguf() learned about a model.
struct GgufLayout {
    uint64_t data_offset = 0; // of the tensor data, from the start of the model
};

/// Reads the GGUF header through `reader` and checks what llama.cpp does not check, or reports only in its log: that
/// every tensor lies inside the range (llama.cpp compares a mapping with the whole file) and that the model is not a
/// split GGUF, whose other files cannot be found without a path. `name` starts the messages.
source::Result check_gguf(source::ModelReader & reader, const std::string & name, GgufLayout & out);

/// Loads the model `reader` holds with `params`, whose load_mode is the requested one. A descriptor is memory-mapped
/// when mmap is requested and possible: the tensor data must start at a multiple of 32 bytes in the FILE, and pinning
/// (mlock) is only combined with a mapping that starts at the model. Otherwise, and always for a buffer, the weights are
/// read into memory (a warning says so when mmap was requested for a descriptor). NULL when llama.cpp rejects the model;
/// `out` holds the reason when the model could not even be opened.
llama_model * load_from_reader(source::ModelReader & reader, const std::string & name, const GgufLayout & layout,
                               llama_model_params params, source::Result & out);

#if defined(KGGML_LLAMA_TEST_HOOKS)
/// kggml_llama_test_fd_no_reopen(): behaves as if the descriptor's file could not be opened again.
void test_fd_no_reopen(bool no_reopen) noexcept;
/// Whether the last load_from_reader() on this thread memory-mapped the model.
bool test_last_load_mapped() noexcept;
#endif

} // namespace kggml::llama
