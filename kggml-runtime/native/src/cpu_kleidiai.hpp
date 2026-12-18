// cpu_kleidiai.hpp - INTERNAL: whether Arm KleidiAI kernels run in the registered ggml CPU backend (#412), for
// kggml_runtime_cpu_kleidiai_active().
#pragma once

#include "ggml-backend.h"

namespace kggml::detail {

/// True when `features` (a ggml_backend_get_features() list, terminated by a NULL name; NULL counts as empty) holds a
/// feature called `name` with a value other than "0".
bool backend_has_feature(const ggml_backend_feature * features, const char * name) noexcept;

/// True when this CPU has what every KleidiAI kernel ggml ships needs: the Armv8.2 dot product instructions, or SME
/// (ggml's own run-time check, ggml-feats.h). Always false off arm64.
bool cpu_supports_kleidiai() noexcept;

/// True when the ggml backend `reg` (the CPU backend) was built with KleidiAI (feature "KLEIDIAI") and
/// cpu_supports_kleidiai(): ggml then runs the matrix multiplications KleidiAI covers with its kernels. False for NULL.
bool kleidiai_active(ggml_backend_reg_t reg) noexcept;

} // namespace kggml::detail
