### Fixes

- **llama on Android OpenCL** (#312): ggml's OpenCL backend generates wrong tokens for Qwen2.5-0.5B (Q4_0 and Q4_K_M)
  on an Adreno 730 (Galaxy S22+). `AUTO` already resolves llama to the CPU on Android, and its logged fallback reason
  (`backendFallbackReason`) now names this as well; an explicit `GPU_OPENCL` request is still honoured and is listed
  under the known limitations.
