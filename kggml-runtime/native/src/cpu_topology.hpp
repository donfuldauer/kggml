// cpu_topology.hpp - INTERNAL CPU topology probing for kggml_runtime_performance_thread_count().
#pragma once

#include <string>

namespace kggml::detail {

/// std::thread::hardware_concurrency(), at least 1.
int hardware_threads() noexcept;

/// Linux/Android sysfs probe rooted at `cpu_root` (normally "/sys/devices/system/cpu"): number of physical cores
/// (SMT siblings counted once) worth running inference threads on. When the cores report differing cpu_capacity
/// (ARM big.LITTLE / DynamIQ phones), the cores with at least 75% of the highest capacity (the top tiers, never the
/// efficiency cores), at most 4 of them, highest capacity first; otherwise the cores whose cpufreq/cpuinfo_max_freq
/// is at least 90% of the highest one (per-core boost). Returns 0 when nothing usable could be read.
/// Exposed for tests (fake sysfs trees).
int performance_cores_from_sysfs(const std::string & cpu_root);

/// Platform dispatch (sysfs / sysctl / GetLogicalProcessorInformationEx), clamped to [1, hardware_threads()].
int performance_cores();

} // namespace kggml::detail
