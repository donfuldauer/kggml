### Fixes

- **llama on Android OpenCL** (#312, #339): `BackendConfig.DEFAULT` runs llama on the CPU on a Galaxy S22+ (the device
  profile picks `CPU_ONLY`), and so does Android's `AUTO` policy. When `AUTO` reaches that policy (no device profile,
  or `useDeviceProfile = false`) with a GPU available, its logged `backendFallbackReason` now says why: OpenCL is slower
  there (#245), and its Adreno kernel fix (#343) is not yet verified on a device. Qwen2.5-0.5B's greedy text on
  `GPU_OPENCL` leaving the CPU's early on an Adreno 730, first reported as wrong output, turned out to be a near-tie
  (two candidates within 0.04 logits) that backends round differently; its token distribution matches the CPU's as
  closely as another CPU kernel's. That was measured on upstream builds at Kggml's pins (without Kggml's OpenCL
  patches, against another CPU variant); the comparison on a Kggml build is still pending, so `GPU_OPENCL` is not yet
  verified in Kggml (see the known limitations). An explicit `GPU_OPENCL` request is still honoured.
