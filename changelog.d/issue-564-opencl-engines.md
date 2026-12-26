### Fixes

- **Engines of different modules on OpenCL at the same time** (`kggml-runtime-opencl`): two engines on `GPU_OPENCL` that loaded, or were created and closed, at the same moment could create the device's OpenCL context twice and use kernels that were still being compiled. They now wait for each other there too, as they already did for computing and tensor transfers, and closing an engine no longer leaks a small object (#564).
