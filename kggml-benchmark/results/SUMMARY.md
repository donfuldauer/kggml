## Kggml device benchmarks

### ios-1796499850909-306319 — ios Apple iPhone14,5

Suite `full`, runtime 0.2.0, CPU variant `None`, 2 performance threads, emulator: False, 1157 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / mismatch / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | NPU_COREML, FA on | 243.2 ms | NPU_COREML, FA on | 243.2 ms | 1.00× | 10 / 0 / 0 |
| whisper-base.en-q5_1 | NPU_COREML, FA on | 395.3 ms | NPU_COREML, FA on | 395.3 ms | 1.00× | 10 / 0 / 0 |
| smollm2-135m-q4_0 | CPU_ONLY, 2 threads, FA off | 190.6 tok/s | GPU_METAL, FA on | 105.8 tok/s | 1.80× | 8 / 0 / 0 |
| smollm2-135m-q4_k_m | CPU_ONLY, 2 threads, FA off | 130.5 tok/s | GPU_METAL, FA on | 104.5 tok/s | 1.25× | 8 / 0 / 0 |
| smollm2-135m-q8_0 | CPU_ONLY, 2 threads, FA off | 140.8 tok/s | GPU_METAL, FA on | 68.4 tok/s | 2.06× | 8 / 0 / 0 |
| qwen2.5-0.5b-q4_0 | CPU_ONLY, 2 threads, FA off | 64.0 tok/s | GPU_METAL, FA on | 55.3 tok/s | 1.16× | 8 / 0 / 0 |
| qwen2.5-0.5b-q4_k_m | CPU_ONLY, 2 threads, FA off | 38.4 tok/s | GPU_METAL, FA on | 37.6 tok/s | 1.02× | 8 / 0 / 0 |

### ios-1796498966232-808115 — ios Apple iPhone14,5

Suite `smoke`, runtime 0.2.0, CPU variant `None`, 2 performance threads, emulator: False, 26 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / mismatch / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | NPU_COREML, FA default | 232.4 ms | NPU_COREML, FA default | 232.4 ms | 1.00× | 3 / 0 / 0 |
| smollm2-135m-q4_0 | CPU_ONLY, 2 threads, FA default | 209.4 tok/s | GPU_METAL, FA default | 121.7 tok/s | 1.72× | 2 / 0 / 0 |

### ios-1796499303290-102378 — ios Apple iPhone14,5

Suite `standard`, runtime 0.2.0, CPU variant `None`, 2 performance threads, emulator: False, 236 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / mismatch / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | CPU_ONLY, 6 threads, FA on | 228.0 ms | NPU_COREML, FA on | 295.8 ms | 1.30× | 10 / 0 / 0 |
| whisper-base.en-q5_1 | NPU_COREML, FA on | 389.8 ms | NPU_COREML, FA on | 389.8 ms | 1.00× | 10 / 0 / 0 |
| smollm2-135m-q4_0 | CPU_ONLY, 2 threads, FA off | 191.6 tok/s | GPU_METAL, FA on | 134.4 tok/s | 1.43× | 8 / 0 / 0 |
| smollm2-135m-q4_k_m | CPU_ONLY, 2 threads, FA off | 142.4 tok/s | GPU_METAL, FA on | 122.0 tok/s | 1.17× | 8 / 0 / 0 |
| smollm2-135m-q8_0 | CPU_ONLY, 2 threads, FA off | 145.8 tok/s | GPU_METAL, FA on | 109.9 tok/s | 1.33× | 8 / 0 / 0 |

### jvm-1796493835005-855511 — jvm

Suite `standard`, runtime 0.2.0, CPU variant `None`, 10 performance threads, emulator: False, 220 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / mismatch / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | GPU_METAL, FA on | 46.7 ms | GPU_METAL, FA on | 46.7 ms | 1.00× | 8 / 0 / 0 |
| whisper-base.en-q5_1 | GPU_METAL, FA on | 70.5 ms | GPU_METAL, FA on | 70.5 ms | 1.00× | 8 / 0 / 0 |
| smollm2-135m-q4_0 | CPU_ONLY, 5 threads, FA on | 561.9 tok/s | GPU_METAL, FA on | 532.5 tok/s | 1.06× | 8 / 0 / 0 |
| smollm2-135m-q4_k_m | CPU_ONLY, 5 threads, FA on | 494.8 tok/s | GPU_METAL, FA on | 472.0 tok/s | 1.05× | 8 / 0 / 0 |
| smollm2-135m-q8_0 | CPU_ONLY, 5 threads, FA on | 500.3 tok/s | GPU_METAL, FA on | 475.2 tok/s | 1.05× | 8 / 0 / 0 |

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

### android-1796494260795-635992 — android samsung SM-S906U1 SM8450

Suite `smoke`, runtime 0.2.0, CPU variant `libggml-cpu-android_armv8.6_1.so`, 4 performance threads, emulator: False, 76 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / mismatch / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | CPU_ONLY, 4 threads, FA default | 797.8 ms | CPU_ONLY, 4 threads, FA default | 797.8 ms | 1.00× | 2 / 0 / 1 |
| smollm2-135m-q4_0 | CPU_ONLY, 4 threads, FA default | 184.5 tok/s | GPU_OPENCL, FA default | 10.0 tok/s | 18.41× | 2 / 0 / 1 |

### android-1796494645623-820582 — android samsung SM-S906U1 SM8450

Suite `standard`, runtime 0.2.0, CPU variant `libggml-cpu-android_armv8.6_1.so`, 4 performance threads, emulator: False, 852 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / mismatch / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | CPU_ONLY, 4 threads, FA on | 843.6 ms | CPU_ONLY, 4 threads, FA on | 843.6 ms | 1.00× | 8 / 0 / 2 |
| whisper-base.en-q5_1 | CPU_ONLY, 4 threads, FA on | 2105.6 ms | CPU_ONLY, 4 threads, FA on | 2105.6 ms | 1.00× | 8 / 0 / 2 |
| smollm2-135m-q4_0 | CPU_ONLY, 4 threads, FA on | 157.5 tok/s | GPU_OPENCL, FA on | 3.9 tok/s | 39.89× | 8 / 0 / 2 |
| smollm2-135m-q4_k_m | CPU_ONLY, 4 threads, FA on | 114.5 tok/s | GPU_OPENCL, FA on | 3.3 tok/s | 35.01× | 8 / 0 / 2 |
| smollm2-135m-q8_0 | CPU_ONLY, 4 threads, FA on | 139.4 tok/s | GPU_OPENCL, FA on | 3.8 tok/s | 36.23× | 8 / 0 / 2 |
