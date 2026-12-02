# Module kggml-runtime-opencl

Optional Android GPU add-on: ggml's OpenCL backend (Adreno kernels) as a dynamically loaded backend module linked against the shared `libggml-base` of `kggml-runtime` and the device vendor's `libOpenCL.so` (API 28+). It backs `ComputeBackend.GPU_OPENCL`, which `ComputeBackend.AUTO` prefers over Vulkan when both add-ons are present.
