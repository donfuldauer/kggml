// Which GPU devices the runtime offers for each backend (internal; not part of the C ABI).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace kggml::runtime {

/// Environment variable that opts PowerVR GPUs back in for Vulkan ("1" = allow). See vulkan_device_allowed.
inline constexpr const char * kAllowPowerVrEnv = "KGGML_VULKAN_ALLOW_POWERVR";

/// Whether a Vulkan device with this ggml description (the driver's device name, e.g. "Adreno (TM) 750" or
/// "PowerVR D-Series DXT-48-1536") counts as usable.
///
/// Imagination PowerVR GPUs (Google Tensor G5 and later, some MediaTek parts) are excluded: their Vulkan drivers run
/// ggml's compute shaders incorrectly (wrong k-quant results reported upstream) and can hang the device queue, so a
/// model load or a generation on them may never finish. Excluded devices make Vulkan unavailable, AUTO falls back to the
/// CPU, and an explicit GPU_VULKAN falls back (or fails when fallback is off). `allow_env` is the value of
/// kAllowPowerVrEnv (nullptr when unset); "1" keeps them, for testing new drivers.
bool vulkan_device_allowed(const char * description, const char * allow_env) noexcept;

/// Why vulkan_device_allowed drops a device with this description, as reported by the runtime and logged once per
/// device (#244): the PowerVR exclusion and how to lift it. Diagnostic text, not a stable format.
std::string vulkan_exclusion_reason(const char * description);

/// The kggml_backend_kind of a ggml backend registry name ("MTL" / "Metal", "Vulkan", "OpenCL"; case-insensitive prefix,
/// as the engines match devices), or -1 for any other registry (CPU, BLAS, ...).
int32_t registry_backend_kind(const char * reg_name) noexcept;

/// Environment variable that opts excluded Metal devices back in ("1" = allow). See metal_device_exclusion.
inline constexpr const char * kAllowMetalSimulatorEnv = "KGGML_METAL_ALLOW_SIMULATOR";

/// Why a Metal device is not offered, or nullptr when it is usable (#242).
///
/// The iOS simulator's Metal device (`MTLSimDevice`) reports `recommendedMaxWorkingSetSize = 0`, aborts the process
/// when ggml allocates a shared buffer (`_xpc_shmem_create_with_prot`, SIGTRAP while whisper.cpp loads) and returns
/// garbage from llama.cpp's kernels. So the runtime offers no Metal device on the simulator (`simulator`, the build's
/// TARGET_OS_SIMULATOR) nor on any device whose `recommended_max_working_set` (ggml's reported total memory) is 0:
/// Metal is then unavailable, AUTO picks the CPU, and an explicit GPU_METAL falls back (or fails when fallback is off).
/// `allow_env` is the value of kAllowMetalSimulatorEnv (nullptr when unset); "1" keeps such devices, for experiments.
const char * metal_device_exclusion(bool simulator, std::size_t recommended_max_working_set,
                                    const char * allow_env) noexcept;

} // namespace kggml::runtime
