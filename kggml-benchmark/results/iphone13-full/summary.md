## Kggml device benchmarks

### ios-1796499850909-306319 — ios Apple iPhone14,5

Suite `full`, runtime 0.2.0, CPU variant `None`, 2 performance threads, emulator: False, 1157 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / drift / mismatch / substituted / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | CPU_ONLY, 6 threads, FA on | 255.6 ms | GPU_METAL, FA on (ok) | 275.2 ms | 1.08× | 8 / 0 / 0 / 2 / 0 |
| whisper-base.en-q5_1 | GPU_METAL, FA on | 402.9 ms | GPU_METAL, FA on (ok) | 402.9 ms | 1.00× | 8 / 0 / 0 / 2 / 0 |
| smollm2-135m-q4_0 | CPU_ONLY, 2 threads, FA off | 190.6 tok/s | GPU_METAL, FA on (ok) | 105.8 tok/s | 1.80× | 8 / 0 / 0 / 0 / 0 |
| smollm2-135m-q4_k_m | CPU_ONLY, 2 threads, FA off | 130.5 tok/s | GPU_METAL, FA on (ok) | 104.5 tok/s | 1.25× | 8 / 0 / 0 / 0 / 0 |
| smollm2-135m-q8_0 | CPU_ONLY, 2 threads, FA off | 140.8 tok/s | GPU_METAL, FA on (ok) | 68.4 tok/s | 2.06× | 8 / 0 / 0 / 0 / 0 |
| qwen2.5-0.5b-q4_0 | CPU_ONLY, 2 threads, FA off | 64.0 tok/s | GPU_METAL, FA on (ok) | 55.3 tok/s | 1.16× | 8 / 0 / 0 / 0 / 0 |
| qwen2.5-0.5b-q4_k_m | CPU_ONLY, 2 threads, FA off | 38.4 tok/s | GPU_METAL, FA on (drift) | 37.6 tok/s | 1.02× | 5 / 3 / 0 / 0 / 0 |

Mismatches and errors:

- whisper-tiny.en-q5_1 NPU_COREML, FA off: **substituted**
- whisper-tiny.en-q5_1 NPU_COREML, FA on: **substituted**
- whisper-base.en-q5_1 NPU_COREML, FA off: **substituted**
- whisper-base.en-q5_1 NPU_COREML, FA on: **substituted**
- qwen2.5-0.5b-q4_k_m CPU_ONLY, 6 threads, FA on: **drift**
- qwen2.5-0.5b-q4_k_m GPU_METAL, FA off: **drift**
- qwen2.5-0.5b-q4_k_m GPU_METAL, FA on: **drift**
