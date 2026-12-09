### Fixes

- **llama on Android OpenCL** (#343): ggml's OpenCL backend computed wrong attention scores during decoding for models
  with head dim 128 and a GQA ratio of 4 or 8 (Llama 3.1 8B, Mistral 7B and similar) on Adreno GPUs, with flash
  attention off. `kggml-runtime-opencl` now turns off the two Adreno image kernels responsible
  (`kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img`, `kernel_mul_mat_f16_f32_l4_x8_gqa4_img`), so those products use the
  generic matrix-multiply path. Setting `GGML_OPENCL_MM_KQ_GQA_R4_IMG=1` / `GGML_OPENCL_MM_KQ_GQA_IMG=1` in the process
  environment turns them back on.
