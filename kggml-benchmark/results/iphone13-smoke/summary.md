## Kggml device benchmarks

### ios-1796498966232-808115 — ios Apple iPhone14,5

Suite `smoke`, runtime 0.2.0, CPU variant `None`, 2 performance threads, emulator: False, 26 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / drift / mismatch / substituted / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | GPU_METAL, FA default | 299.3 ms | GPU_METAL, FA default (ok) | 299.3 ms | 1.00× | 2 / 0 / 0 / 1 / 0 |
| smollm2-135m-q4_0 | CPU_ONLY, 2 threads, FA default | 209.4 tok/s | GPU_METAL, FA default (ok) | 121.7 tok/s | 1.72× | 2 / 0 / 0 / 0 / 0 |

Mismatches and errors:

- whisper-tiny.en-q5_1 NPU_COREML, FA default: **substituted**
