## Kggml device benchmarks

### ios-1796499303290-102378 — ios Apple iPhone14,5

Suite `standard`, runtime 0.2.0, CPU variant `None`, 2 performance threads, emulator: False, 236 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / drift / mismatch / substituted / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | CPU_ONLY, 6 threads, FA on | 228.0 ms | GPU_METAL, FA on (ok) | 271.0 ms | 1.19× | 8 / 0 / 0 / 2 / 0 |
| whisper-base.en-q5_1 | GPU_METAL, FA on | 400.8 ms | GPU_METAL, FA on (ok) | 400.8 ms | 1.00× | 8 / 0 / 0 / 2 / 0 |
| smollm2-135m-q4_0 | CPU_ONLY, 2 threads, FA off | 191.6 tok/s | GPU_METAL, FA on (ok) | 134.4 tok/s | 1.43× | 8 / 0 / 0 / 0 / 0 |
| smollm2-135m-q4_k_m | CPU_ONLY, 2 threads, FA off | 142.4 tok/s | GPU_METAL, FA on (ok) | 122.0 tok/s | 1.17× | 8 / 0 / 0 / 0 / 0 |
| smollm2-135m-q8_0 | CPU_ONLY, 2 threads, FA off | 145.8 tok/s | GPU_METAL, FA on (ok) | 109.9 tok/s | 1.33× | 8 / 0 / 0 / 0 / 0 |

Mismatches and errors:

- whisper-tiny.en-q5_1 NPU_COREML, FA off: **substituted**
- whisper-tiny.en-q5_1 NPU_COREML, FA on: **substituted**
- whisper-base.en-q5_1 NPU_COREML, FA off: **substituted**
- whisper-base.en-q5_1 NPU_COREML, FA on: **substituted**
