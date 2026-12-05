## Kggml device benchmarks

### android-1796494645623-820582 — android samsung SM-S906U1 SM8450

Suite `standard`, runtime 0.2.0, CPU variant `libggml-cpu-android_armv8.6_1.so`, 4 performance threads, emulator: False, 852 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / drift / mismatch / substituted / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | CPU_ONLY, 4 threads, FA on | 843.6 ms | CPU_ONLY, 4 threads, FA on (ok) | 843.6 ms | 1.00× | 8 / 0 / 0 / 0 / 2 |
| whisper-base.en-q5_1 | CPU_ONLY, 4 threads, FA on | 2105.6 ms | CPU_ONLY, 4 threads, FA on (ok) | 2105.6 ms | 1.00× | 8 / 0 / 0 / 0 / 2 |
| smollm2-135m-q4_0 | CPU_ONLY, 4 threads, FA off | 156.7 tok/s | CPU_ONLY, 4 threads, FA on (drift) | 157.5 tok/s | 0.99× | 3 / 5 / 0 / 0 / 2 |
| smollm2-135m-q4_k_m | CPU_ONLY, 4 threads, FA on | 114.5 tok/s | CPU_ONLY, 4 threads, FA on (ok) | 114.5 tok/s | 1.00× | 8 / 0 / 0 / 0 / 2 |
| smollm2-135m-q8_0 | CPU_ONLY, 4 threads, FA on | 139.4 tok/s | CPU_ONLY, 4 threads, FA on (ok) | 139.4 tok/s | 1.00× | 8 / 0 / 0 / 0 / 2 |

Mismatches and errors:

- smollm2-135m-q4_0 CPU_ONLY, 4 threads, FA on: **drift**
- smollm2-135m-q4_0 CPU_ONLY, 8 threads, FA on: **drift**
- smollm2-135m-q4_0 CPU_ONLY, 2 threads, FA on: **drift**
- smollm2-135m-q4_0 GPU_OPENCL, FA off: **drift**
- smollm2-135m-q4_0 GPU_OPENCL, FA on: **drift**
