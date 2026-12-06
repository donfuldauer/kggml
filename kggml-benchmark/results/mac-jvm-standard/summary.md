## Kggml device benchmarks

### jvm-1796493835005-855511 — jvm

Suite `standard`, runtime 0.2.0, CPU variant `None`, 10 performance threads, emulator: False, 220 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / drift / mismatch / substituted / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | GPU_METAL, FA on | 46.7 ms | GPU_METAL, FA on (ok) | 46.7 ms | 1.00× | 8 / 0 / 0 / 0 / 0 |
| whisper-base.en-q5_1 | GPU_METAL, FA on | 70.5 ms | GPU_METAL, FA on (ok) | 70.5 ms | 1.00× | 8 / 0 / 0 / 0 / 0 |
| smollm2-135m-q4_0 | CPU_ONLY, 5 threads, FA on | 561.9 tok/s | GPU_METAL, FA on (ok) | 532.5 tok/s | 1.06× | 8 / 0 / 0 / 0 / 0 |
| smollm2-135m-q4_k_m | CPU_ONLY, 5 threads, FA on | 494.8 tok/s | GPU_METAL, FA on (ok) | 472.0 tok/s | 1.05× | 8 / 0 / 0 / 0 / 0 |
| smollm2-135m-q8_0 | CPU_ONLY, 5 threads, FA on | 500.3 tok/s | GPU_METAL, FA on (ok) | 475.2 tok/s | 1.05× | 8 / 0 / 0 / 0 / 0 |
