### Fixes

- **llama on Android OpenCL** (#312): ggml's OpenCL backend generates wrong tokens for Qwen2.5-0.5B (Q4_0 and Q4_K_M)
  on an Adreno 730 (Galaxy S22+). `BackendConfig.DEFAULT` already runs llama on the CPU there (the Galaxy S22+ device
  profile picks `CPU_ONLY`, and Android's `AUTO` policy does too). When `AUTO` reaches that policy (no device profile,
  or `useDeviceProfile = false`) with a GPU available, its logged `backendFallbackReason` now names this issue as well.
  An explicit `GPU_OPENCL` request is still honoured and is listed under the known limitations.
