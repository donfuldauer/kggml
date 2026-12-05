## Kggml device benchmarks

### android-1796494645623-820582 — android samsung SM-S906U1 SM8450

Suite `standard`, runtime 0.2.0, CPU variant `libggml-cpu-android_armv8.6_1.so`, 4 performance threads, emulator: False, 852 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / mismatch / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | CPU_ONLY, 4 threads, FA on | 843.6 ms | CPU_ONLY, 4 threads, FA on | 843.6 ms | 1.00× | 8 / 0 / 2 |
| whisper-base.en-q5_1 | CPU_ONLY, 4 threads, FA on | 2105.6 ms | CPU_ONLY, 4 threads, FA on | 2105.6 ms | 1.00× | 8 / 0 / 2 |
| smollm2-135m-q4_0 | CPU_ONLY, 4 threads, FA on | 157.5 tok/s | GPU_OPENCL, FA on | 3.9 tok/s | 39.89× | 8 / 0 / 2 |
| smollm2-135m-q4_k_m | CPU_ONLY, 4 threads, FA on | 114.5 tok/s | GPU_OPENCL, FA on | 3.3 tok/s | 35.01× | 8 / 0 / 2 |
| smollm2-135m-q8_0 | CPU_ONLY, 4 threads, FA on | 139.4 tok/s | GPU_OPENCL, FA on | 3.8 tok/s | 36.23× | 8 / 0 / 2 |
