## Kggml device benchmarks

### android-1796494260795-635992 — android samsung SM-S906U1 SM8450

Suite `smoke`, runtime 0.2.0, CPU variant `libggml-cpu-android_armv8.6_1.so`, 4 performance threads, emulator: False, 76 s.

| Model | Fastest correct config | Headline | Today's default | Headline | Speed-up | Runs (ok / drift / mismatch / substituted / failed) |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-tiny.en-q5_1 | CPU_ONLY, 4 threads, FA default | 797.8 ms | CPU_ONLY, 4 threads, FA default (ok) | 797.8 ms | 1.00× | 2 / 0 / 0 / 0 / 1 |
| smollm2-135m-q4_0 | CPU_ONLY, 4 threads, FA default | 184.5 tok/s | CPU_ONLY, 4 threads, FA default (ok) | 184.5 tok/s | 1.00× | 2 / 0 / 0 / 0 / 1 |
