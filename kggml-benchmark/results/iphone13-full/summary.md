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
