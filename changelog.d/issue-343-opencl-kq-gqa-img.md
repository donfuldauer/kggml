### Fixes

- **llama on Android OpenCL** (#343): on an Adreno 730, two Adreno image kernels of ggml's OpenCL backend
  (`kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img`, `kernel_mul_mat_f16_f32_l4_x8_gqa4_img`) give wrong results for the
  single-token decode attention products (KQ) of head dim 128 with a GQA ratio of 4 or 8, as ggml's `test-backend-ops`
  shows. Models with that shape (Llama 3.1 8B, Mistral 7B and similar), decoding on `GPU_OPENCL` with flash attention
  off, are potentially affected. `kggml-runtime-opencl` now turns both kernels off, so those products use the generic
  matrix-multiply path.

### Upgrading

- **`kggml-runtime-opencl`** (#343): the two Adreno KQ GQA image kernels are now off by default (upstream ggml turns
  them on). To turn them back on, set `GGML_OPENCL_MM_KQ_GQA_R4_IMG=1` (GQA ratio 4) and / or
  `GGML_OPENCL_MM_KQ_GQA_IMG=1` (ratio 8) in the process environment before the first OpenCL graph runs.
