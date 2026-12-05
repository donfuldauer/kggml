## Kggml device benchmarks

### android-1796495811847-903619 — android samsung SM-S906U1 SM8450

Suite `full`, runtime 0.2.0, CPU variant `libggml-cpu-android_armv8.6_1.so`, 4 performance threads, emulator: False, 2314 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / mismatch / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | CPU_ONLY, 4 threads, FA on | 885.9 ms | CPU_ONLY, 4 threads, FA on | 885.9 ms | 1.00× | 8 / 0 / 2 |
| whisper-base.en-q5_1 | CPU_ONLY, 4 threads, FA on | 2182.1 ms | CPU_ONLY, 4 threads, FA on | 2182.1 ms | 1.00× | 8 / 0 / 2 |
| smollm2-135m-q4_0 | CPU_ONLY, 4 threads, FA on | 136.8 tok/s | GPU_OPENCL, FA off | 12.9 tok/s | 10.62× | 7 / 0 / 3 |
| smollm2-135m-q4_k_m | CPU_ONLY, 4 threads, FA off | 105.0 tok/s | GPU_OPENCL, FA off | 9.3 tok/s | 11.31× | 7 / 0 / 3 |
| smollm2-135m-q8_0 | CPU_ONLY, 4 threads, FA off | 128.1 tok/s | GPU_OPENCL, FA off | 12.5 tok/s | 10.21× | 7 / 0 / 3 |
| qwen2.5-0.5b-q4_0 | CPU_ONLY, 4 threads, FA off | 58.2 tok/s | GPU_OPENCL, FA off | 12.4 tok/s | 4.70× | 3 / 4 / 3 |
| qwen2.5-0.5b-q4_k_m | CPU_ONLY, 4 threads, FA off | 37.9 tok/s | GPU_OPENCL, FA on | 4.0 tok/s | 9.58× | 3 / 5 / 2 |

Mismatches and errors:

- smollm2-135m-q4_0 GPU_OPENCL, FA on: **too_slow** one run exceeded the 30000 ms budget
- smollm2-135m-q4_k_m GPU_OPENCL, FA on: **too_slow** one run exceeded the 30000 ms budget
- smollm2-135m-q8_0 GPU_OPENCL, FA on: **too_slow** one run exceeded the 30000 ms budget
- qwen2.5-0.5b-q4_0 CPU_ONLY, 4 threads, FA on: **mismatch**
- qwen2.5-0.5b-q4_0 CPU_ONLY, 8 threads, FA on: **mismatch**
- qwen2.5-0.5b-q4_0 CPU_ONLY, 2 threads, FA on: **mismatch**
- qwen2.5-0.5b-q4_0 GPU_OPENCL, FA off: **mismatch**
- qwen2.5-0.5b-q4_0 GPU_OPENCL, FA on: **too_slow** one run exceeded the 30253 ms budget
- qwen2.5-0.5b-q4_k_m CPU_ONLY, 4 threads, FA on: **mismatch**
- qwen2.5-0.5b-q4_k_m CPU_ONLY, 8 threads, FA on: **mismatch**
- qwen2.5-0.5b-q4_k_m CPU_ONLY, 2 threads, FA on: **mismatch**
- qwen2.5-0.5b-q4_k_m GPU_OPENCL, FA off: **mismatch**
- qwen2.5-0.5b-q4_k_m GPU_OPENCL, FA on: **mismatch**
